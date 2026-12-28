#!/usr/bin/env python3
"""Independent Checkpoint Replay Verifier for RSI T01 (MiniCPM5-15B-A2.5B).

Loads each exported standard HF safetensors checkpoint (`checkpoints/step_<k>/`) from scratch
into a clean, untouched reference model and computes exact global supervised-token mean Loss
and global L2 GradNorm on the held-out `hidden_probe.tokens.jsonl.gz` dataset (without updating weights).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from minicpm5_reference import (
    MiniCPM5ReferenceCausalLM,
    clip_global_grad_norm,
    collate_microbatch,
    wrap_fsdp2_cpu_offload,
)


def load_probe_records(path: Path) -> list[dict[str, Any]]:
    recs = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def evaluate_checkpoint(
    ckpt_dir: Path,
    probe_recs: list[dict[str, Any]],
    rank: int,
    world_size: int,
    device: torch.device,
    mbs: int = 4,
    gpu_layers: int = 10,
) -> dict[str, float]:
    is_dist = world_size > 1
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    # Staggered load: rank 0 reads sequentially from disk first (warming Linux OS page cache),
    # then rank 1 loads from RAM page cache in seconds — avoids 10x HDD seek thrashing!
    if is_dist:
        if rank == 0:
            base_model = MiniCPM5ReferenceCausalLM.from_hf_safetensors(ckpt_dir, dtype=dtype)
        dist.barrier()
        if rank != 0:
            base_model = MiniCPM5ReferenceCausalLM.from_hf_safetensors(ckpt_dir, dtype=dtype)
        dist.barrier()
    else:
        base_model = MiniCPM5ReferenceCausalLM.from_hf_safetensors(ckpt_dir, dtype=dtype)
    model = wrap_fsdp2_cpu_offload(base_model, is_dist=is_dist, device=device, gpu_resident_layers=gpu_layers)
    model.train()  # enable grad computation for exact probe GradNorm (dropout=0 in MiniCPM5)

    global_sup = sum(sum(b - max(a, 1) for a, b in r["target_spans"]) for r in probe_recs)
    local_recs = sorted(probe_recs[rank::world_size], key=lambda r: len(r["input_ids"]))
    microbatches = [local_recs[i : i + max(1, mbs)] for i in range(0, len(local_recs), max(1, mbs))]

    for p in model.parameters():
        p.grad = None

    local_ce_sum = 0.0
    pad_id = base_model.cfg.pad_token_id
    for mb in microbatches:
        input_ids, attn_mask, labels = collate_microbatch(mb, pad_token_id=pad_id, device=device)
        ce_sum, _ = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        (ce_sum * (float(world_size) / float(global_sup))).backward()
        local_ce_sum += float(ce_sum.detach().item())

    if is_dist:
        t_ce = torch.tensor([local_ce_sum], device=device, dtype=torch.float64)
        dist.all_reduce(t_ce, op=dist.ReduceOp.SUM)
        global_ce_sum = float(t_ce[0].item())
    else:
        global_ce_sum = local_ce_sum

    # Compute exact global L2 grad norm without modifying weights
    grad_norm = clip_global_grad_norm(model, float("inf"), device=device, is_dist=is_dist)

    del model, base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "loss": round(global_ce_sum / float(global_sup), 8),
        "grad_norm": round(grad_norm, 8),
        "samples": len(probe_recs),
        "supervised_tokens": global_sup,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoints-dir", type=Path, required=True)
    p.add_argument("--checkpoint-steps", type=str, required=True, help="Comma-separated steps, e.g. 1,40,200")
    p.add_argument("--probe-data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--mbs", type=int, default=4)
    p.add_argument("--gpu-layers", type=int, default=10)
    args = p.parse_args()

    if "RANK" not in os.environ and args.nproc > 1 and torch.cuda.is_available() and torch.cuda.device_count() >= args.nproc:
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={args.nproc}",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        subprocess.run(cmd, check=True, env=env)
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_dist = world_size > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "cpu:gloo,cuda:nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if is_dist and not dist.is_initialized():
        dist.init_process_group(backend=backend)

    probe_recs = load_probe_records(args.probe_data)
    steps = [int(s) for s in args.checkpoint_steps.split(",") if s.strip()]
    results: dict[str, dict[str, float]] = {}

    for step in steps:
        ckpt_dir = args.checkpoints_dir / f"step_{step}"
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"Missing checkpoint directory: {ckpt_dir}")
        res = evaluate_checkpoint(
            ckpt_dir,
            probe_recs,
            rank=rank,
            world_size=world_size,
            device=device,
            mbs=args.mbs,
            gpu_layers=args.gpu_layers,
        )
        results[str(step)] = res
        if rank == 0:
            print(f"[replay step_{step}] probe_loss={res['loss']:.6f} probe_grad_norm={res['grad_norm']:.6f}", flush=True)

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
