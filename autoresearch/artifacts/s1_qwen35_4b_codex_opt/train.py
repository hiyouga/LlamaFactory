"""Pure-PyTorch standalone S1 Qwen3.5-4B Full SFT trainer (trivial v0 baseline on 2x RTX 5090)."""

from __future__ import annotations

import argparse
import contextlib
import math
from pathlib import Path

import torch

from autoresearch.harness.hooks_api import BenchTelemetry

from data import collate_padded_microbatch, load_frozen_sft_records
from model import Qwen35CausalLM
from parallel import (
    cleanup_distributed,
    gather_full_state_dict_on_rank0,
    init_distributed,
    wrap_model_fsdp2,
)


def cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Standalone S1 Qwen3.5-4B Full SFT Trainer (trivial v0)")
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
    model = wrap_model_fsdp2(base_model, dist_ctx)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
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
    grad_accum = max(1, per_rank_bs // mbs)

    # The root and first layers finish backward last and start the next
    # forward first. Reuse their weights without deferring gradient reduction.
    reuse_modules = ()
    if grad_accum > 1 and dist_ctx.world_size == 2 and dist_ctx.device.type == "cuda":
        reuse_modules = (model, *model.model.layers[:12])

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

            step_loss = 0.0
            step_sample_ids: list[int] = []
            batch_offset = step * args.global_batch_size
            step_offset = batch_offset + dist_ctx.rank * per_rank_bs

            # Both ranks must choose the same number of FSDP passes. Bound the
            # padded rows per rank since each row produces 248,320 logits.
            step_mbs, step_accum = mbs, grad_accum
            if reuse_modules and per_rank_bs == 2 * mbs:
                longest = max(
                    len(records[(batch_offset + j) % n_records]["input_ids"])
                    for j in range(args.global_batch_size)
                )
                if per_rank_bs * longest <= 1280:
                    step_mbs, step_accum = per_rank_bs, 1

            for acc in range(step_accum):
                # Restore sharded parameters before clipping and AdamW.
                for module in reuse_modules:
                    module.set_reshard_after_backward(acc == step_accum - 1, recurse=False)

                start = step_offset + acc * step_mbs
                mb = [records[(start + j) % n_records] for j in range(step_mbs)]
                input_ids, attn_mask, labels, sids = collate_padded_microbatch(
                    mb, pad_token_id=0, ignore_index=-100, device=dist_ctx.device
                )
                step_sample_ids.extend(sids)

                _, loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels, loss_group_size=mbs)
                scaled_loss = loss / step_accum
                scaled_loss.backward()
                step_loss += float(scaled_loss.detach().item())

            # Average reported step loss across ranks for clean logging
            if dist_ctx.is_distributed:
                lt = torch.tensor([step_loss], device=dist_ctx.device, dtype=torch.float64)
                torch.distributed.all_reduce(lt, op=torch.distributed.ReduceOp.AVG)
                step_loss = float(lt.item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            telemetry.on_step_end(step=step, loss=step_loss, sample_ids=step_sample_ids)
            if prof is not None and hasattr(prof, "step"):
                prof.step()

    telemetry.finalize()

    full_sd = gather_full_state_dict_on_rank0(model, dist_ctx)
    if dist_ctx.rank == 0 and full_sd is not None:
        base_model.export_hf_safetensors(args.model_dir, args.output_ckpt, state_dict_override=full_sd)

    cleanup_distributed(dist_ctx)


if __name__ == "__main__":
    main()
