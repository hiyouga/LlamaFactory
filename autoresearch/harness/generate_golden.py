"""Generate Golden Snapshot (baseline loss, ckpt_step1, ckpt_final, eval_probe_loss, throughput) on GPU/NPU.

Run ONCE per (task, tier, hardware) on the target machine (e.g. RTX 5090) to establish the frozen oracle.
Uses pure HuggingFace AutoModelForCausalLM / LLaMA-Factory standard semantics on the exact frozen dataset slice.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

from .device_utils import DeviceBackend
from .metrics import compute_effective_tps, compute_mfu_pct
from .task_spec import load_task_spec
from .verifier import run_frozen_eval_probe


def _extract_model_stats(model: Any) -> dict[str, Any]:
    cfg = model.config
    total_params = sum(p.numel() for p in model.parameters())
    hidden = int(getattr(cfg, "hidden_size", 0))
    num_heads = int(getattr(cfg, "num_attention_heads", 1))
    head_dim = int(getattr(cfg, "head_dim", hidden // max(num_heads, 1)))
    return {
        "total_params": int(total_params),
        "active_params": int(total_params),
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
        "num_attention_heads": num_heads,
        "head_dim": head_dim,
        "vocab_size": int(getattr(cfg, "vocab_size", 0)),
    }


def _collate_padded(batch: list[dict[str, Any]], pad_id: int, ignore_index: int, device: Any):
    import torch  # type: ignore

    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long, device=device)
    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long, device=device)
    return input_ids, attention_mask, labels


def generate_golden(
    task_path: Path,
    tier_name: str,
    frozen_data_dir: Path,
    golden_out_dir: Path,
    micro_batch_size: int = 2,
) -> dict[str, Any]:
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    manifest = json.loads((frozen_data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    train_records = [
        json.loads(line)
        for line in (frozen_data_dir / "train_slice.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    backend = DeviceBackend()
    device = backend.current_device()
    dtype = torch.bfloat16 if spec.algorithm.precision == "bf16" else torch.float16
    if backend.kind == "cpu":
        dtype = torch.float32

    torch.manual_seed(spec.algorithm.seed)
    golden_out_dir.mkdir(parents=True, exist_ok=True)
    init_dir = golden_out_dir / "ckpt_init"
    step1_dir = golden_out_dir / "ckpt_step1"
    final_dir = golden_out_dir / "ckpt_final"

    tokenizer = AutoTokenizer.from_pretrained(tier.model_name_or_path, trust_remote_code=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    model = AutoModelForCausalLM.from_pretrained(
        tier.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    # Save exact initial weights locally so ΔW comparisons are 100% deterministic
    model.save_pretrained(str(init_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(init_dir))
    model_stats = _extract_model_stats(model)

    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=spec.algorithm.lr,
        betas=spec.algorithm.betas,
        eps=spec.algorithm.eps,
        weight_decay=spec.algorithm.weight_decay,
    )
    num_warmup = max(1, int(tier.total_steps * spec.algorithm.warmup_ratio))

    def _cosine_lr(step_idx: int) -> float:
        if num_warmup > 0 and step_idx < num_warmup:
            return float(step_idx + 1) / float(num_warmup)
        progress = float(step_idx - num_warmup) / float(max(1, tier.total_steps - num_warmup))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cosine_lr)

    gbs = tier.global_batch_size
    grad_accum = max(1, gbs // micro_batch_size)
    n_train = len(train_records)

    step_losses: list[float] = []
    window_start = 0.0
    window_end = 0.0
    t0 = time.perf_counter()

    for step in range(tier.total_steps):
        if step == tier.warmup_steps:
            backend.synchronize()
            backend.reset_peak_memory()
            window_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        base_idx = step * gbs
        for acc in range(grad_accum):
            mb = [
                train_records[(base_idx + acc * micro_batch_size + j) % n_train]
                for j in range(micro_batch_size)
            ]
            input_ids, attn_mask, labels = _collate_padded(
                mb, pad_id=pad_id, ignore_index=spec.algorithm.ignore_index, device=device
            )
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            step_loss_val += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), spec.algorithm.max_grad_norm)
        optimizer.step()
        scheduler.step()
        step_losses.append(round(step_loss_val, 6))

        if step == spec.gates.stage_a.steps - 1:
            model.save_pretrained(str(step1_dir), safe_serialization=True)

        if step == tier.total_steps - 1:
            backend.synchronize()
            window_end = time.perf_counter()

    peak_mem = backend.peak_memory_gb()
    model.save_pretrained(str(final_dir), safe_serialization=True)
    del model
    if backend.kind == "cuda":
        torch.cuda.empty_cache()

    eval_res = run_frozen_eval_probe(
        ckpt_dir=final_dir,
        eval_probe_jsonl=frozen_data_dir / "eval_probe.jsonl",
        ignore_index=spec.algorithm.ignore_index,
        precision=spec.algorithm.precision,
    )

    timed_sec = max(window_end - window_start, 1e-6)
    timed_tokens = int(manifest["stage_b_timed_input_tokens"])
    eff_tps = compute_effective_tps(timed_tokens, timed_sec, num_devices=tier.num_devices)
    mfu = compute_mfu_pct(
        effective_tps_per_device=eff_tps,
        model_stats=model_stats,
        scenario_type=spec.scenario_type,
        avg_seq_len=float(manifest["avg_seq_len"]),
        hardware_profile_name=tier.hardware_profile,
    )
    tail_k = max(1, min(5, len(step_losses)))

    snapshot = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "backend": backend.kind,
        "device_name": backend.device_name(),
        "model_name_or_path": tier.model_name_or_path,
        "model_stats": model_stats,
        "step0_loss": step_losses[0],
        "step_losses": step_losses,
        "train_loss_tail_mean": round(sum(step_losses[-tail_k:]) / tail_k, 6),
        "eval_probe_loss": eval_res["eval_probe_loss"],
        "eval_probe_ppl": eval_res["eval_probe_ppl"],
        "baseline_effective_tps_per_device": round(eff_tps, 2),
        "baseline_mfu_pct": mfu,
        "baseline_peak_mem_allocated_gb": peak_mem["allocated_gb"],
        "baseline_peak_mem_reserved_gb": peak_mem["reserved_gb"],
        "baseline_timed_window_sec": round(timed_sec, 4),
        "baseline_startup_and_warmup_sec": round(window_start - t0, 4),
        "init_ckpt_dir": str(init_dir.resolve()),
        "step1_ckpt_dir": str(step1_dir.resolve()),
        "final_ckpt_dir": str(final_dir.resolve()),
    }
    snap_path = golden_out_dir / "golden_snapshot.json"
    snap_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    return snapshot


def main():
    parser = argparse.ArgumentParser(description="Generate Golden Baseline Snapshot for a Benchmark Task.")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--tier", type=str, required=True)
    parser.add_argument("--frozen-data-dir", type=Path, default=None)
    parser.add_argument("--golden-dir", type=Path, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    args = parser.parse_args()

    task_dir = args.task.resolve().parent
    frozen_data_dir = args.frozen_data_dir or (task_dir / "frozen_data" / args.tier)
    golden_dir = args.golden_dir or (task_dir / "golden" / args.tier)

    snap = generate_golden(
        task_path=args.task,
        tier_name=args.tier,
        frozen_data_dir=frozen_data_dir,
        golden_out_dir=golden_dir,
        micro_batch_size=args.micro_batch_size,
    )
    print(json.dumps(snap, indent=2))


if __name__ == "__main__":
    main()
