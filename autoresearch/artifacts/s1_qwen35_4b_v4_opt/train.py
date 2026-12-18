"""Pure-PyTorch standalone S1 Qwen3.5-4B Full SFT trainer."""

from __future__ import annotations

import argparse
import contextlib
import math
import os
from pathlib import Path

# Variable-length batches otherwise strand large blocks in the CUDA cache.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

from autoresearch.harness.hooks_api import BenchTelemetry

from data import collate_padded_microbatch, load_frozen_sft_records
from model import Qwen35CausalLM
from parallel import (
    PipelineStage,
    cleanup_distributed,
    gather_full_state_dict_on_rank0,
    init_distributed,
    make_microbatches,
    wrap_model_fsdp2,
)


def cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone S1 Qwen3.5-4B Full SFT Trainer")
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
    p.add_argument("--micro-batch-size", type=int, default=2)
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

    base_model = Qwen35CausalLM.from_hf_safetensors(args.model_dir, dtype=dtype)
    pipeline = dist_ctx.world_size == 2
    if pipeline:
        model = PipelineStage(base_model, dist_ctx)
        groups = model.optimizer_groups()
    else:
        model = wrap_model_fsdp2(base_model, dist_ctx)
        groups = [{"params": model.parameters()}]
    model.train()

    fused_update = pipeline and dtype == torch.bfloat16
    optimizer_cls = torch.optim.AdamW
    if fused_update:
        from pipeline_adamw import PipelineAdamW

        optimizer_cls = PipelineAdamW
    optimizer = optimizer_cls(
        groups,
        lr=args.lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
    )
    lr_total = args.lr_total_steps or args.max_steps
    sched_warmup = max(1, int(lr_total * 0.1)) if lr_total > 1 else 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: cosine_lr_lambda(s, sched_warmup, max(lr_total, 1)),
    )

    telemetry = BenchTelemetry(warmup_steps=args.warmup_steps, total_steps=args.max_steps)

    per_rank_bs = args.global_batch_size // dist_ctx.world_size
    if per_rank_bs <= 0 or args.global_batch_size % dist_ctx.world_size != 0:
        raise ValueError(
            f"global_batch_size={args.global_batch_size} must be divisible by world_size={dist_ctx.world_size}"
        )
    mbs = min(args.micro_batch_size, per_rank_bs)
    if mbs <= 0 or per_rank_bs % mbs:
        raise ValueError("micro_batch_size must divide the per-rank batch size")
    grad_accum = per_rank_bs // mbs

    # Capture 2-step profiler trace during warmup so timed window [warmup_steps, max_steps) has ZERO profiler overhead
    prof_wait = max(0, args.warmup_steps - 3)
    prof_ctx = (
        telemetry.profiler_context(str(args.profile_dir), wait=prof_wait, warmup=1, active=2)
        if args.profile_dir is not None and args.warmup_steps >= 3
        else contextlib.nullcontext()
    )

    with prof_ctx as prof:
        for step in range(args.max_steps):
            telemetry.on_step_begin(step)
            optimizer.zero_grad(set_to_none=True)

            step_offset = step * args.global_batch_size
            batch = [records[(step_offset + j) % n_records] for j in range(args.global_batch_size)]
            start = dist_ctx.rank * per_rank_bs
            local = batch[start:start + per_rank_bs]
            # Pipeline stages share a batch. Telemetry gathers one disjoint
            # slice per rank so each example is reported exactly once.
            step_sample_ids = [r["sample_id"] for r in local]
            if pipeline:
                step_loss, total_norm = model.train_batch(make_microbatches(batch, mbs, dist_ctx.device))
                if fused_update:
                    optimizer.step(total_norm=total_norm)
                else:
                    torch.nn.utils.clip_grads_with_norm_(model.parameters(), 1.0, total_norm)
                    optimizer.step()
            else:
                step_loss = torch.zeros((), device=dist_ctx.device, dtype=torch.float64)
                for i in range(0, per_rank_bs, mbs):
                    ids, mask, labels, _ = collate_padded_microbatch(local[i:i + mbs], device=dist_ctx.device)
                    _, loss = model(input_ids=ids, attention_mask=mask, labels=labels)
                    scaled_loss = loss / grad_accum
                    scaled_loss.backward()
                    step_loss += scaled_loss.detach()
                if dist_ctx.is_distributed:
                    torch.distributed.all_reduce(step_loss, op=torch.distributed.ReduceOp.AVG)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            telemetry.on_step_end(step=step, loss=step_loss.item(), sample_ids=step_sample_ids)
            if prof is not None and hasattr(prof, "step"):
                prof.step()

    telemetry.finalize()

    optimizer.zero_grad(set_to_none=True)
    full_sd = model.gather_for_export(base_model) if pipeline else gather_full_state_dict_on_rank0(model, dist_ctx)
    if dist_ctx.rank == 0 and full_sd is not None:
        base_model.export_hf_safetensors(args.model_dir, args.output_ckpt, state_dict_override=full_sd)

    cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
