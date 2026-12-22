"""Pure-PyTorch S2 OLMoE trainer for two resident pipeline stages."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
from pathlib import Path

# Reuse the same CUDA arena across variable-length packs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from autoresearch.harness.hooks_api import BenchTelemetry

from data import load_frozen_sft_records, pack_step
from model import OlmoeCausalLM
from parallel import (
    cleanup_distributed,
    global_grad_norm,
    init_distributed,
    pipeline_backward,
)


def cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone S2 OLMoE-1B-7B MoE SFT Trainer")
    p.add_argument("--mode", choices=["stage_a", "stage_b"], required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--train-data", type=Path, required=True)
    p.add_argument("--output-ckpt", type=Path, required=True)
    p.add_argument("--max-steps", type=int, required=True)
    p.add_argument("--warmup-steps", type=int, required=True)
    p.add_argument("--lr-total-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=2.0e-5)
    p.add_argument("--global-batch-size", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--micro-batch-size", type=int, default=1,
                   help="Logical samples per microbatch. The pipeline balances singleton records across two packs.")
    p.add_argument("--profile-dir", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    dist_ctx = init_distributed()
    torch.manual_seed(args.seed)
    if dist_ctx.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    dtype = torch.bfloat16 if dist_ctx.device.type == "cuda" else torch.float32
    records = load_frozen_sft_records(args.train_data, max_seq_len=args.max_seq_len)
    n_records = len(records)

    stage = dist_ctx.rank if dist_ctx.is_distributed else None
    model = OlmoeCausalLM.from_hf_safetensors(args.model_dir, dtype=dtype, stage=stage).to(dist_ctx.device)
    model.train()

    # Keep moments and gradient buffers resident on the owning stage.
    model.prepare_grad_buffers()
    opt_args = dict(lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    fused_update = dist_ctx.device.type == "cuda" and dtype == torch.bfloat16
    late_params = frozenset()
    finish_update = None
    if fused_update:
        from bf16_adamw import BF16AdamW
        import kernel_tuning

        optimizer = BF16AdamW(model.parameters(), **opt_args)
        if stage == 0 and not model.cfg.tie_word_embeddings:
            optimizer.track_embedding(model.model.embed_tokens.weight)
        if stage == 0 and model.model.spans[-1]:
            # Give the middle rank an earlier start on the first pack. Two
            # layers of direct expert dW survive the next prefix and can be
            # updated after posting both transfers, before any suffix work.
            deferred = []
            for i in model.model.spans[-1][-2:]:
                mlp = model.model.layers[i].mlp
                if mlp.expert_grads is not None:
                    deferred.extend((mlp.expert_gate, mlp.expert_up, mlp.expert_down))
            if deferred:
                late_params = frozenset(deferred)
                finish_update = optimizer.finish_deferred
    else:
        optimizer = torch.optim.AdamW(model.parameters(), foreach=False, **opt_args)
    lr_total = args.lr_total_steps or args.max_steps
    sched_warmup = max(1, int(lr_total * 0.1)) if lr_total > 1 else 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_lr_lambda(s, sched_warmup, max(lr_total, 1)),
    )

    telemetry = BenchTelemetry(warmup_steps=args.warmup_steps, total_steps=args.max_steps)

    prof_wait = max(0, args.warmup_steps - 3)
    prof_ctx = (
        telemetry.profiler_context(str(args.profile_dir), wait=prof_wait, warmup=1, active=2)
        if args.profile_dir is not None and args.warmup_steps >= 3
        else contextlib.nullcontext()
    )

    balance = args.micro_batch_size == 1 and dist_ctx.is_distributed
    pack_size = 4 if args.micro_batch_size == 1 else args.micro_batch_size
    if balance:
        pack_size = args.global_batch_size

    if fused_update:
        host_metrics = torch.empty(2, dtype=torch.float32, pin_memory=True)
        metrics_ready = torch.cuda.Event()

    with prof_ctx as prof:
        for step in range(args.max_steps):
            telemetry.on_step_begin(step)
            tune = step == 0 and args.warmup_steps > 0 and fused_update and stage is not None
            if tune:
                optimizer.tune_large_updates(model._expert_grads)
                cfg = model.cfg
                if (cfg.hidden_size == 2048 and cfg.num_attention_heads == cfg.num_key_value_heads
                        and not cfg.attention_bias):
                    from attention_kernels import tune_attention
                    plans = tune_attention(dist_ctx.device)
                    for i in model.model.attn_indices:
                        model.model.layers[i].self_attn.projection_plans = plans
                    if stage == 0:
                        from head_kernels import tune_head
                        model.head_plans = tune_head(model.lm_head.weight)
                kernel_tuning.set_tuning(True)
            start = step * args.global_batch_size
            samples = [records[(start + j) % n_records] for j in range(args.global_batch_size)]
            # Both stages process these same examples. Report IDs once at the
            # pipeline input because telemetry gathers IDs across all ranks.
            step_sample_ids = [item["sample_id"] for item in samples] if dist_ctx.rank == 0 else []
            batches = pack_step(samples, dist_ctx.device, max_samples=pack_size, balance=balance,
                                compact_embedding=fused_update and stage == 0)
            rows = optimizer.mark_inputs(samples) if fused_update else None
            model.reset_grad_buffers(len(batches), pipeline=stage is not None, input_rows=rows)
            metrics = pipeline_backward(model, batches, dist_ctx, finish_update)
            if tune:
                kernel_tuning.set_tuning(False)
            if fused_update:
                # The loss is ready before clipping and AdamW. Copy it in
                # stream order so CPU reporting can overlap the update.
                host_metrics.copy_(metrics, non_blocking=True)
                metrics_ready.record()
            norm = global_grad_norm(model, dist_ctx)
            if fused_update:
                # Drain the entire update at both timing and checkpoint boundaries.
                drain = step + 1 in (args.warmup_steps, args.max_steps)
                optimizer.step(total_norm=norm, defer=frozenset() if drain else late_params)
            else:
                torch.nn.utils.clip_grads_with_norm_(model.parameters(), max_norm=1.0, total_norm=norm)
                optimizer.step()
            scheduler.step()

            if fused_update:
                metrics_ready.synchronize()
                step_loss, step_aux_loss = host_metrics.tolist()
            else:
                step_loss, step_aux_loss = metrics.tolist()
            telemetry.on_step_end(
                step=step,
                loss=step_loss,
                sample_ids=step_sample_ids,
                extra={"aux_loss": round(step_aux_loss, 6)},
            )
            if prof is not None and hasattr(prof, "step"):
                prof.step()

    telemetry.finalize()

    model.export_hf_safetensors(args.model_dir, args.output_ckpt)
    cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
