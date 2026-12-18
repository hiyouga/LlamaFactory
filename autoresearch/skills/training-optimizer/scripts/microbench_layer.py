#!/usr/bin/env python3
"""Fast (~3s) A/B forward+backward microbenchmark comparing git HEAD vs workspace/model.py.

Catches negative-speedup refactors (e.g., slower expert loops or unvectorized math) locally
BEFORE spending 5-15 minutes running the full Frozen Judge.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

# Reuse discovery helpers from sibling equiv_check.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from equiv_check import _build_tiny_config, _discover_model_and_config, _load_git_file, _load_module_from_file


def _bench_model(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    labels: torch.Tensor,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, betas=(0.9, 0.95), foreach=False)

    def _step() -> None:
        opt.zero_grad(set_to_none=True)
        _, loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        loss.backward()
        opt.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    for _ in range(warmup):
        _step()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(iters):
            _step()
        end_ev.record()
        torch.cuda.synchronize(device)
        total_ms = float(start_ev.elapsed_time(end_ev))
        peak_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    else:
        t0 = time.perf_counter()
        for _ in range(iters):
            _step()
        total_ms = (time.perf_counter() - t0) * 1000.0
        peak_mb = 0.0

    return {
        "ms_per_iter": round(total_ms / max(1, iters), 3),
        "peak_mem_mb": round(peak_mb, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Fast A/B forward+backward+step microbenchmark (HEAD vs workspace).")
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    p.add_argument("--workspace", type=Path, default=Path("workspace"))
    p.add_argument("--ref-commit", type=str, default="HEAD")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--hidden-size", type=int, default=256)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iters", type=int, default=6)
    args = p.parse_args()

    repo_root = args.repo_root.resolve()
    ws_dir = args.workspace.resolve() if args.workspace.is_absolute() else (repo_root / args.workspace).resolve()
    rel_model = (ws_dir / "model.py").relative_to(repo_root).as_posix()
    for p_str in (str(ws_dir), str(repo_root)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    with tempfile.TemporaryDirectory(prefix="autoresearch_bench_") as tmp:
        tmp_dir = Path(tmp)
        ref_path = tmp_dir / "ref_model.py"
        ref_path.write_text(_load_git_file(repo_root, args.ref_commit, rel_model), encoding="utf-8")

        ref_mod = _load_module_from_file(ref_path, "autoresearch_bench_ref")
        cand_mod = _load_module_from_file(ws_dir / "model.py", "autoresearch_bench_cand")

        ref_cls, ref_cfg_cls = _discover_model_and_config(ref_mod)
        cand_cls, cand_cfg_cls = _discover_model_and_config(cand_mod)

        tiny_ref_cfg = _build_tiny_config(ref_cfg_cls)
        field_names = {f.name for f in dataclasses.fields(tiny_ref_cfg)}
        if "hidden_size" in field_names:
            tiny_ref_cfg = dataclasses.replace(tiny_ref_cfg, hidden_size=args.hidden_size)
            if "intermediate_size" in field_names:
                tiny_ref_cfg = dataclasses.replace(tiny_ref_cfg, intermediate_size=args.hidden_size * 2)
            if "head_dim" in field_names and "num_attention_heads" in field_names:
                tiny_ref_cfg = dataclasses.replace(
                    tiny_ref_cfg, head_dim=args.hidden_size // max(1, tiny_ref_cfg.num_attention_heads)
                )

        cand_cfg = cand_cfg_cls(**dataclasses.asdict(tiny_ref_cfg))

        torch.manual_seed(42)
        ref_model = ref_cls(tiny_ref_cfg).to(device=device, dtype=dtype)
        torch.manual_seed(42)
        cand_model = cand_cls(cand_cfg).to(device=device, dtype=dtype)

        vocab = getattr(tiny_ref_cfg, "vocab_size", 256)
        input_ids = torch.randint(1, vocab, (args.batch_size, args.seq_len), device=device)
        attn_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, :4] = -100

        ref_res = _bench_model(ref_model, input_ids, attn_mask, labels, args.warmup, args.iters, device)
        cand_res = _bench_model(cand_model, input_ids, attn_mask, labels, args.warmup, args.iters, device)
        speedup = round(ref_res["ms_per_iter"] / max(cand_res["ms_per_iter"], 1e-6), 4)

        print(
            json.dumps(
                {
                    "device": str(device),
                    "dtype": args.dtype,
                    "ref": ref_res,
                    "cand": cand_res,
                    "speedup_x": speedup,
                    "verdict": "FASTER_OR_PARITY" if speedup >= 0.98 else "SLOWER_REGRESSION",
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
