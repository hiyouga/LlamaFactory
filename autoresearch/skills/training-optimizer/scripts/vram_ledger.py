#!/usr/bin/env python3
"""Zero-dependency VRAM & Roofline ledger calculator for LLM training optimization.

Reads a HuggingFace `config.json` (supporting Dense, Qwen3.5 Hybrid, OLMoE, DeepSeek MoE)
or explicit CLI dimensions, and compares memory footprints across FSDP2 / CPU-Offload / EP / Chunked-CE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _extract_text_cfg(raw: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw.get("text_config"), dict):
        merged = dict(raw)
        merged.update(raw["text_config"])
        return merged
    return raw


def _estimate_params_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    h = int(cfg.get("hidden_size", 2560))
    L = int(cfg.get("num_hidden_layers", 32))
    v = int(cfg.get("vocab_size", 151936))
    tie = bool(cfg.get("tie_word_embeddings", False))
    num_experts = int(cfg.get("num_experts") or cfg.get("n_routed_experts") or 0)
    top_k = int(cfg.get("num_experts_per_tok") or (1 if num_experts else 0))
    n_shared = int(cfg.get("n_shared_experts") or 0)
    inter = int(cfg.get("intermediate_size", h * 4))
    moe_inter = int(cfg.get("moe_intermediate_size") or inter)

    # Approximate per-layer attention params (QKV + O + norms)
    attn_per_layer = 4 * h * h
    if num_experts > 0:
        mlp_per_layer = (num_experts + n_shared) * (3 * h * moe_inter) + h * num_experts
        active_mlp_per_layer = (top_k + n_shared) * (3 * h * moe_inter) + h * num_experts
    else:
        mlp_per_layer = 3 * h * inter
        active_mlp_per_layer = mlp_per_layer

    embed_params = v * h * (1 if tie else 2)
    total_params = embed_params + L * (attn_per_layer + mlp_per_layer)
    active_params = embed_params + L * (attn_per_layer + active_mlp_per_layer)
    expert_params = L * num_experts * (3 * h * moe_inter) if num_experts > 0 else 0
    dense_params = total_params - expert_params

    return {
        "hidden_size": h,
        "num_layers": L,
        "vocab_size": v,
        "num_experts": num_experts,
        "top_k": top_k,
        "total_params": total_params,
        "active_params": active_params,
        "expert_params": expert_params,
        "dense_params": dense_params,
    }


def _gb(num_bytes: float) -> float:
    return num_bytes / (1024.0 ** 3)


def compute_ledger(
    stats: dict[str, Any],
    num_gpus: int,
    vram_budget_gb: float,
    mbs: int,
    seq_len: int,
    ce_chunk_tokens: int = 1024,
) -> str:
    P = float(stats["total_params"])
    P_act = float(stats["active_params"])
    P_exp = float(stats["expert_params"])
    P_dense = float(stats["dense_params"])
    L = int(stats["num_layers"])
    h = int(stats["hidden_size"])
    v = int(stats["vocab_size"])
    N = max(1, int(num_gpus))

    # Logits memory: [mbs, seq_len, vocab] in BF16 + FP32 cast for cross_entropy
    tokens = mbs * seq_len
    logits_full_gb = _gb(tokens * v * (2 + 4))
    logits_chunked_gb = _gb(min(tokens, ce_chunk_tokens) * v * (2 + 4))

    # Rough activation memory per layer (BF16) with vs without checkpointing
    act_no_ckpt_gb = _gb(L * tokens * h * 16 * 2)
    act_with_ckpt_gb = _gb((L * tokens * h * 2) + (tokens * h * 16 * 2))

    # 1 gathered decoder layer buffer (BF16)
    one_layer_bf16_gb = _gb((P - v * h) / max(1, L) * 2)
    all_layers_bf16_gb = _gb(P * 2)

    # Strategy calculations (per GPU)
    # A) FSDP2 + CPUOffload (reshard_after_forward=True)
    fsdp_cpu_offload_gb = one_layer_bf16_gb * 2 + act_with_ckpt_gb + logits_full_gb + 1.2
    # B) FSDP2 GPU-Resident (BF16 weights 2B + BF16 grads 2B + FP32 AdamW m/v 8B = 12 B/param sharded by N;
    #    note pure-BF16 FSDP2 without separate FP32 master copy = 12B/N, with FP32 master copy = 16B/N)
    fsdp_gpu_12b_gb = _gb((P * 12) / N) + one_layer_bf16_gb * 2 + act_with_ckpt_gb + logits_chunked_gb + 1.2
    fsdp_gpu_16b_gb = _gb((P * 16) / N) + one_layer_bf16_gb * 2 + act_with_ckpt_gb + logits_chunked_gb + 1.2
    # C) FSDP2 GPU-Resident + BF16 optimizer states (2+2+4 = 8 B/param sharded by N)
    fsdp_gpu_8b_gb = _gb((P * 8) / N) + one_layer_bf16_gb * 2 + act_with_ckpt_gb + logits_chunked_gb + 1.2

    lines = [
        "# VRAM & Roofline Ledger",
        f"- **Model Estimate**: total=`{P/1e9:.2f}B`, active=`{P_act/1e9:.2f}B`, layers=`{L}`, hidden=`{h}`, vocab=`{v}`, experts=`{stats['num_experts']}` (top-{stats['top_k']})",
        f"- **Hardware**: `{N} GPU(s)`, per-GPU budget=`{vram_budget_gb:.1f} GB`, `mbs={mbs}`, `seq_len={seq_len}` (`{tokens}` tok/microbatch)",
        "",
        "## Dynamic Memory Breakdown (Per GPU)",
        f"- **Full Logits + FP32 CE (`[{mbs}, {seq_len}, {v}]`)**: `{logits_full_gb:.2f} GB`  ← **Chunked CE (`{ce_chunk_tokens}` tok)** cuts this to **`{logits_chunked_gb:.2f} GB`** (saves `{max(0.0, logits_full_gb - logits_chunked_gb):.2f} GB`!)",
        f"- **Activations (No Checkpointing)**: `~{act_no_ckpt_gb:.2f} GB` | **With Layer Checkpointing**: `~{act_with_ckpt_gb:.2f} GB`",
        f"- **All BF16 Weights (Unsharded)**: `{all_layers_bf16_gb:.2f} GB` | **1 Decoder Layer (BF16)**: `{one_layer_bf16_gb:.2f} GB`",
        "",
        "## Parallelism & State Placement Options (Est. Peak Reserved / GPU)",
        "| Strategy | Static States / GPU | Est. Peak (Chunked CE + Ckpt) | Headroom vs Budget | Notes |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| FSDP2 + `CPUOffloadPolicy` | `0.00 GB` (CPU) | `{fsdp_cpu_offload_gb:.2f} GB` | `{vram_budget_gb - fsdp_cpu_offload_gb:+.2f} GB` | Slow: PCIe H2D/D2H + CPU AdamW dominates (>70% runtime) |",
        f"| FSDP2 GPU-Resident (12 B/p, BF16 params + FP32 m/v) | `{_gb(P*12/N):.2f} GB` | `{fsdp_gpu_12b_gb:.2f} GB` | `{vram_budget_gb - fsdp_gpu_12b_gb:+.2f} GB` | **Watch `AdamW(foreach=True)` temp buffers**; use `fused=True` or `foreach=False` if tight |",
        f"| FSDP2 GPU-Resident (16 B/p, FP32 master + m/v) | `{_gb(P*16/N):.2f} GB` | `{fsdp_gpu_16b_gb:.2f} GB` | `{vram_budget_gb - fsdp_gpu_16b_gb:+.2f} GB` | Fits if headroom > 2 GB; else partial offload K layers only |",
        f"| FSDP2 GPU-Resident (8 B/p, BF16 states) | `{_gb(P*8/N):.2f} GB` | `{fsdp_gpu_8b_gb:.2f} GB` | `{vram_budget_gb - fsdp_gpu_8b_gb:+.2f} GB` | Verify Stage A `ΔW` & Eval Probe before keeping |",
    ]

    if stats["num_experts"] > 0:
        # EP=N splits experts across N GPUs (no AllGather of expert weights!), dense sharded by FSDP2
        ep_static_12b = _gb((P_exp * 12) / N + (P_dense * 12) / N)
        ep_peak_12b = ep_static_12b + act_with_ckpt_gb + logits_chunked_gb + 1.2
        # Partial CPU offload: keep K layers on GPU, offload remaining
        per_layer_12b_gpu = _gb((P / max(1, L)) * 12 / N)
        max_gpu_layers = min(L, max(0, int((vram_budget_gb - act_with_ckpt_gb - logits_chunked_gb - 3.5) / max(1e-6, per_layer_12b_gpu))))
        lines.extend(
            [
                f"| **EP={N} (Local {stats['num_experts']//N} Experts/GPU) + FSDP2 Dense (12 B/p)** | `{ep_static_12b:.2f} GB` | `{ep_peak_12b:.2f} GB` | `{vram_budget_gb - ep_peak_12b:+.2f} GB` | Eliminates expert AllGather + combines cleanly with 3D `torch._grouped_mm` |",
                "",
                "## MoE-Specific Memory Insight",
                f"- Sharded 12 B/param per decoder layer on `{N}` GPUs = **`{per_layer_12b_gpu:.2f} GB/layer`**.",
                f"- Within `{vram_budget_gb:.1f} GB` budget, up to **`{max_gpu_layers}/{L}` layers** fit GPU-resident (12 B/p). "
                + (
                    "ALL layers fit on GPU without CPU offload if you avoid `foreach=True` temporary buffers (use `fused=True` or `foreach=False`)!"
                    if max_gpu_layers == L
                    else f"Keep `{max_gpu_layers}` layers GPU-resident and offload only `{L - max_gpu_layers}` layers instead of offloading all `{L}` layers."
                ),
            ]
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Compute VRAM & Roofline ledger for LLM training optimization.")
    p.add_argument("--config-json", type=Path, default=None, help="Path to HF model config.json")
    p.add_argument("--total-params-b", type=float, default=None, help="Override total params in billions")
    p.add_argument("--num-layers", type=int, default=32)
    p.add_argument("--hidden-size", type=int, default=2560)
    p.add_argument("--vocab-size", type=int, default=151936)
    p.add_argument("--num-experts", type=int, default=0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--num-gpus", type=int, default=2)
    p.add_argument("--vram-budget-gb", type=float, default=30.0)
    p.add_argument("--mbs", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--ce-chunk-tokens", type=int, default=1024)
    args = p.parse_args()

    if args.config_json is not None and args.config_json.exists():
        raw = json.loads(args.config_json.read_text(encoding="utf-8"))
        stats = _extract_text_cfg(raw)
        stats = _estimate_params_from_config(stats)
    else:
        stats = _estimate_params_from_config(
            {
                "num_hidden_layers": args.num_layers,
                "hidden_size": args.hidden_size,
                "vocab_size": args.vocab_size,
                "num_experts": args.num_experts,
                "num_experts_per_tok": args.top_k,
            }
        )

    if args.total_params_b is not None:
        stats["total_params"] = int(args.total_params_b * 1e9)
        if stats["num_experts"] == 0:
            stats["active_params"] = stats["total_params"]
            stats["dense_params"] = stats["total_params"]

    print(
        compute_ledger(
            stats=stats,
            num_gpus=args.num_gpus,
            vram_budget_gb=args.vram_budget_gb,
            mbs=args.mbs,
            seq_len=args.seq_len,
            ce_chunk_tokens=args.ce_chunk_tokens,
        )
    )


if __name__ == "__main__":
    main()
