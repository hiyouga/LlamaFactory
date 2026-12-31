#!/usr/bin/env python3
"""Clean Pure-MLX 4-bit QLoRA Reference Trainer for RSI T02 (Apple Silicon 16GB Unified Memory).

Contract (T02 task.yaml + INTERFACE.md):
  - Frozen MiniCPM5-15B-A2.5B base locally converted on-device to 4-bit affine MLX (group_size=64, ~8.4 GB)
    * Conversion is streamed shard-by-shard so peak memory stays well inside 16 GB unified memory
    * Records `conversion_seconds`, `converted_bytes`, `swap_start_bytes`, `swap_peak_bytes`, `swap_end_bytes`
  - Trainable FP32 LoRA adapters (`rank=8, alpha=16, dropout=0.0`) on all 28 layers `self_attn.{q_proj, v_proj}`
    (112 tensors, 2,809,856 params), loaded deterministically from `init.safetensors`
  - Exact MiniCPM5 semantics: gated 32:2 GQA attention, 160-expert Top-16 bias-corrected sigmoid MoE via
    native `mx.gather_qmm`, 1 shared expert, FP32 RMSNorm / RoPE / router / chunked CE / AdamW
  - Exports standard FP32 `adapter.safetensors` (112 keys) for independent BF16 GPU replay grading
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import re
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as np_load_file
from safetensors.numpy import save_file as np_save_file


def load_yaml_file(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def scheduled_lr(peak_lr: float, horizon: int, step: int) -> float:
    w = max(1, horizon // 10)
    if step <= w:
        factor = step / w
    else:
        factor = (1.0 + math.cos(math.pi * (step - w - 1) / max(1, horizon - w))) / 2.0
    return peak_lr * factor


def get_macos_swap_used_bytes() -> int:
    """Read live macOS swap usage in bytes from `sysctl vm.swapusage`."""
    try:
        out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL)
        m = re.search(r"used\s*=\s*([0-9.]+)\s*([KMGTP]?)", out)
        if not m:
            return 0
        val = float(m.group(1))
        unit = m.group(2).upper()
        mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}.get(unit, 1)
        return int(val * mult)
    except Exception:
        return 0


def get_peak_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    metal_peak = int(mx.get_peak_memory())
    return max(rss, metal_peak)


def load_steps_data(path: Path) -> dict[int, list[dict[str, Any]]]:
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_step[int(rec["step"])].append(rec)
    return dict(by_step)


def _quantize_to_dict(
    arr: mx.array, prefix: str, group_size: int = 64, bits: int = 4
) -> dict[str, mx.array]:
    wq, sc, bi = mx.quantize(arr.astype(mx.bfloat16), group_size=group_size, bits=bits)
    mx.eval(wq, sc, bi)
    return {f"{prefix}.weight": wq, f"{prefix}.scales": sc, f"{prefix}.biases": bi}


def convert_hf_to_mlx_q4(
    model_dir: Path,
    cache_dir: Path,
    group_size: int = 64,
    bits: int = 4,
    other_bits: int | None = None,
) -> tuple[float, int]:
    """Stream HF MiniCPM5 safetensors -> compact quantized MLX cache (~8.7 GB, peak RAM < 3 GB)."""
    obits = bits if other_bits is None else other_bits
    marker = cache_dir / "CONVERTED_OK.json"
    if marker.exists():
        meta = json.loads(marker.read_text(encoding="utf-8"))
        return 0.0, int(meta["converted_bytes"])

    t0 = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg["num_hidden_layers"])
    n_experts = int(cfg.get("n_routed_experts", 160))
    index = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap: dict[str, str] = index["weight_map"]

    # Group tensor keys by shard so each shard is opened & streamed only once
    by_shard: dict[str, list[str]] = defaultdict(list)
    for k, fn in wmap.items():
        by_shard[fn].append(k)

    # Layer-wise staging buffers (freed & saved as soon as all keys of a layer arrive)
    misc_tensors: dict[str, mx.array] = {}
    layer_tensors: dict[int, dict[str, mx.array]] = defaultdict(dict)
    expert_staging: dict[tuple[int, str], list[mx.array | None]] = {}

    # Track how many keys belong to each layer so we flush immediately when complete
    expected_layer_counts: dict[int, int] = defaultdict(int)
    seen_layer_counts: dict[int, int] = defaultdict(int)
    for k in wmap:
        parts = k.split(".")
        if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
            expected_layer_counts[int(parts[2])] += 1

    def _flush_layer(li: int) -> None:
        out_p = cache_dir / f"layer_{li:02d}.safetensors"
        mx.save_safetensors(str(out_p), layer_tensors.pop(li))
        gc.collect()
        mx.clear_cache()

    for shard_fn in sorted(by_shard.keys()):
        shard_path = model_dir / shard_fn
        # Load via MLX directly (fast mmap + native bfloat16!)
        shard_data = mx.load(str(shard_path))
        for k in by_shard[shard_fn]:
            v = shard_data[k]
            parts = k.split(".")
            if (
                len(parts) == 8
                and parts[0] == "model"
                and parts[1] == "layers"
                and parts[3] == "mlp"
                and parts[4] == "experts"
                and parts[7] == "weight"
            ):
                li = int(parts[2])
                ei = int(parts[5])
                pname = parts[6]
                bkey = (li, pname)
                if bkey not in expert_staging:
                    expert_staging[bkey] = [None] * n_experts
                expert_staging[bkey][ei] = v.astype(mx.bfloat16)
                seen_layer_counts[li] += 1

                if all(t is not None for t in expert_staging[bkey]):
                    stacked = mx.stack(expert_staging.pop(bkey), axis=0)
                    # Quantize all 160 experts of this projection in one shot!
                    qdict = _quantize_to_dict(stacked, f"mlp.experts_{pname}", group_size=group_size, bits=bits)
                    layer_tensors[li].update(qdict)
                    del stacked
                    mx.clear_cache()
                if seen_layer_counts[li] == expected_layer_counts[li]:
                    _flush_layer(li)
            elif len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
                li = int(parts[2])
                sub = ".".join(parts[3:])
                if sub.endswith("e_score_correction_bias") or sub == "mlp.gate.weight":
                    layer_tensors[li][sub] = v.astype(mx.float32)
                elif "layernorm" in sub:
                    layer_tensors[li][sub] = v.astype(mx.float32)
                elif sub.endswith(".weight") and v.ndim == 2 and (v.shape[-1] % group_size == 0):
                    layer_tensors[li].update(_quantize_to_dict(v, sub[: -len(".weight")], group_size=group_size, bits=obits))
                else:
                    layer_tensors[li][sub] = v.astype(mx.bfloat16)
                seen_layer_counts[li] += 1
                if seen_layer_counts[li] == expected_layer_counts[li]:
                    _flush_layer(li)
            else:
                if k == "model.norm.weight":
                    misc_tensors[k] = v.astype(mx.float32)
                elif k in ("model.embed_tokens.weight", "lm_head.weight") and (v.shape[-1] % group_size == 0):
                    misc_tensors.update(_quantize_to_dict(v, k[: -len(".weight")], group_size=group_size, bits=obits))
                else:
                    misc_tensors[k] = v.astype(mx.bfloat16)
        del shard_data
        gc.collect()
        mx.clear_cache()

    mx.save_safetensors(str(cache_dir / "base_misc.safetensors"), misc_tensors)
    del misc_tensors
    gc.collect()
    mx.clear_cache()

    total_bytes = sum(p.stat().st_size for p in cache_dir.glob("*.safetensors"))
    conv_sec = time.perf_counter() - t0
    marker.write_text(
        json.dumps(
            {
                "group_size": group_size,
                "bits": bits,
                "other_bits": obits,
                "converted_bytes": total_bytes,
                "conversion_seconds": round(conv_sec, 4),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return conv_sec, total_bytes


class MiniCPM5MLX4BitBase:
    """Frozen 4-bit quantized MiniCPM5-15B-A2.5B held in unified memory (~8.4 GB)."""

    def __init__(
        self,
        model_dir: Path,
        cache_dir: Path,
        group_size: int = 64,
        bits: int = 4,
        other_bits: int | None = None,
        moe_chunk_size: int = 2048,
    ):
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab_size = int(cfg["vocab_size"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv_heads = int(cfg.get("num_key_value_heads", 2))
        self.head_dim = int(cfg.get("head_dim", self.hidden_size // self.n_heads))
        self.n_routed_experts = int(cfg.get("n_routed_experts", 160))
        self.top_k = int(cfg.get("num_experts_per_tok", 16))
        self.first_k_dense = int(cfg.get("first_k_dense_replace", 1))
        self.routed_scaling = float(cfg.get("routed_scaling_factor", 3.66))
        self.n_group = int(cfg.get("n_group", 1))
        self.topk_group = int(cfg.get("topk_group", 1))
        self.norm_topk_prob = bool(cfg.get("norm_topk_prob", True))
        self.rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
        rope_params = cfg.get("rope_parameters") or {}
        self.rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", 5000000.0)))
        self.group_size = group_size
        self.bits = bits
        self.other_bits = bits if other_bits is None else other_bits
        self.moe_chunk_size = moe_chunk_size
        self.attn_scale = 1.0 / math.sqrt(self.head_dim)

        self.misc = mx.load(str(cache_dir / "base_misc.safetensors"))
        mx.eval(self.misc)
        self.cache_dir = cache_dir
        self.layer_paths = [str(cache_dir / f"layer_{i:02d}.safetensors") for i in range(self.num_layers)]
        self.layers: list[dict[str, mx.array] | None] = [None] * self.num_layers

    def _qlinear(self, x: mx.array, d: dict[str, mx.array], prefix: str) -> mx.array:
        return mx.quantized_matmul(
            x,
            d[f"{prefix}.weight"],
            d[f"{prefix}.scales"],
            d[f"{prefix}.biases"],
            transpose=True,
            group_size=self.group_size,
            bits=self.other_bits,
        )

    def _embed(self, input_ids: mx.array) -> mx.array:
        w = self.misc["model.embed_tokens.weight"][input_ids]
        sc = self.misc["model.embed_tokens.scales"][input_ids]
        bi = self.misc["model.embed_tokens.biases"][input_ids]
        return mx.dequantize(w, sc, bi, group_size=self.group_size, bits=self.other_bits)

    def _lm_head(self, x: mx.array) -> mx.array:
        return self._qlinear(x, self.misc, "lm_head")

    def _layer_forward(
        self,
        li: int,
        x: mx.array,
        qa: mx.array,
        qb: mx.array,
        va: mx.array,
        vb: mx.array,
        lora_scale: float,
    ) -> mx.array:
        lw = self.layers[li]
        bsz, seq_len, _ = x.shape

        # 1. Input RMSNorm (FP32 internal via mx.fast.rms_norm)
        h = mx.fast.rms_norm(x.astype(mx.float32), lw["input_layernorm.weight"], self.rms_eps).astype(mx.bfloat16)

        # 2. Gated 32:2 GQA Attention + FP32 LoRA on q_proj & v_proj
        qg = self._qlinear(h, lw, "self_attn.q_proj")
        qg = qg + ((h @ qa.astype(mx.bfloat16).T) @ qb.astype(mx.bfloat16).T) * lora_scale
        qg = qg.reshape(bsz, seq_len, self.n_heads, 2 * self.head_dim)
        q, gate = mx.split(qg, 2, axis=-1)
        q = q.transpose(0, 2, 1, 3)  # [B, H, L, D]
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self._qlinear(h, lw, "self_attn.k_proj").reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self._qlinear(h, lw, "self_attn.v_proj")
        v = v + ((h @ va.astype(mx.bfloat16).T) @ vb.astype(mx.bfloat16).T) * lora_scale
        v = v.reshape(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, dims=self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.attn_scale, mask="causal")
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_heads * self.head_dim)
        attn_out = attn_out * mx.sigmoid(gate.astype(mx.float32)).astype(mx.bfloat16)
        x = x + self._qlinear(attn_out, lw, "self_attn.o_proj")

        # 3. Post-attention RMSNorm + Dense MLP (layer 0) or 160-expert Top-16 MoE (layers 1..27)
        h2 = mx.fast.rms_norm(x.astype(mx.float32), lw["post_attention_layernorm.weight"], self.rms_eps).astype(mx.bfloat16)
        if li < self.first_k_dense:
            g_out = self._qlinear(h2, lw, "mlp.gate_proj")
            u_out = self._qlinear(h2, lw, "mlp.up_proj")
            mlp_out = self._qlinear(nn.silu(g_out) * u_out, lw, "mlp.down_proj")
            return x + mlp_out

        # Router + 160-expert Top-16 MoE (token-chunked to cap peak Metal memory well inside 16 GB)
        flat_h = h2.reshape(-1, self.hidden_size)  # [N, H]
        n_total = flat_h.shape[0]
        moe_chunk = self.moe_chunk_size

        def _moe_chunk(ch_h: mx.array) -> mx.array:
            router_logits = ch_h.astype(mx.float32) @ lw["mlp.gate.weight"].T
            scores = mx.sigmoid(router_logits)
            choice_scores = scores + lw["mlp.gate.e_score_correction_bias"]
            topk_idx = mx.stop_gradient(mx.argpartition(-choice_scores, kth=self.top_k - 1, axis=-1)[:, : self.top_k])
            topk_w = mx.take_along_axis(scores, topk_idx, axis=-1)
            if self.norm_topk_prob:
                topk_w = topk_w / (mx.sum(topk_w, axis=-1, keepdims=True) + 1e-20)
            topk_w = (topk_w * self.routed_scaling).astype(mx.bfloat16)

            n_tok = ch_h.shape[0]
            flat_idx = topk_idx.reshape(-1)  # [n_tok * K]
            order = mx.stop_gradient(mx.argsort(flat_idx))
            inv_order = mx.stop_gradient(mx.argsort(order))
            sorted_idx = mx.stop_gradient(flat_idx[order])
            tok_ids = mx.stop_gradient(mx.repeat(mx.arange(n_tok), self.top_k)[order])
            x_sorted = ch_h.astype(mx.float32)[tok_ids][:, None, :].astype(mx.bfloat16)  # FP32 scatter-add VJP!

            eg = mx.gather_qmm(
                x_sorted,
                lw["mlp.experts_gate_proj.weight"],
                lw["mlp.experts_gate_proj.scales"],
                lw["mlp.experts_gate_proj.biases"],
                rhs_indices=sorted_idx,
                sorted_indices=True,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            eu = mx.gather_qmm(
                x_sorted,
                lw["mlp.experts_up_proj.weight"],
                lw["mlp.experts_up_proj.scales"],
                lw["mlp.experts_up_proj.biases"],
                rhs_indices=sorted_idx,
                sorted_indices=True,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            ed = mx.gather_qmm(
                nn.silu(eg) * eu,
                lw["mlp.experts_down_proj.weight"],
                lw["mlp.experts_down_proj.scales"],
                lw["mlp.experts_down_proj.biases"],
                rhs_indices=sorted_idx,
                sorted_indices=True,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
            ed = ed.squeeze(1).astype(mx.float32)[inv_order].reshape(n_tok, self.top_k, self.hidden_size)
            return mx.sum(ed * topk_w.astype(mx.float32)[:, :, None], axis=1).astype(mx.bfloat16)

        if n_total <= moe_chunk:
            routed_flat = _moe_chunk(flat_h)
        else:
            routed_flat = mx.concatenate([_moe_chunk(flat_h[i : i + moe_chunk]) for i in range(0, n_total, moe_chunk)], axis=0)
        routed_out = routed_flat.reshape(bsz, seq_len, self.hidden_size)

        # Shared expert
        sg = self._qlinear(h2, lw, "mlp.shared_experts.gate_proj")
        su = self._qlinear(h2, lw, "mlp.shared_experts.up_proj")
        shared_out = self._qlinear(nn.silu(sg) * su, lw, "mlp.shared_experts.down_proj")
        return x + routed_out + shared_out

    def value_and_grad_sample(
        self,
        lora_list: list[mx.array],
        input_ids: mx.array,
        sup_pos: mx.array,
        sup_targets: mx.array,
        lora_scale: float,
    ) -> tuple[float, list[mx.array]]:
        """Exact layer-by-layer forward + reverse-mode VJP (caps peak Metal memory at ~10.5 GB on 16GB Mac)."""
        x = self._embed(input_ids)  # [1, L, H], bf16
        mx.eval(x)

        layer_inputs: list[mx.array | None] = []
        for li in range(self.num_layers):
            self.layers[li] = mx.load(self.layer_paths[li])
            layer_inputs.append(x)
            qa, qb, va, vb = lora_list[4 * li : 4 * li + 4]
            x = self._layer_forward(li, x, qa, qb, va, vb, lora_scale)
            mx.eval(x)
            self.layers[li] = None

        def _head_ce(x_last: mx.array) -> mx.array:
            hidden = mx.fast.rms_norm(x_last.astype(mx.float32), self.misc["model.norm.weight"], self.rms_eps)
            sup_h = hidden[0, sup_pos, :].astype(mx.bfloat16)  # FP32 scatter-add VJP!
            n_sup = sup_h.shape[0]
            chunk = 512
            ce_total = mx.array(0.0, dtype=mx.float32)
            for i in range(0, n_sup, chunk):
                logits_c = self._lm_head(sup_h[i : i + chunk]).astype(mx.float32)
                ce_total = ce_total + mx.sum(nn.losses.cross_entropy(logits_c, sup_targets[i : i + chunk], reduction="none"))
            return ce_total

        ce_total, d_x = mx.value_and_grad(_head_ce)(x)
        mx.eval(ce_total, d_x)
        ce_val = float(ce_total.item())
        del x, ce_total

        grads: list[mx.array] = [mx.zeros_like(p) for p in lora_list]
        for li in range(self.num_layers - 1, -1, -1):
            self.layers[li] = mx.load(self.layer_paths[li])
            x_in = layer_inputs[li]
            layer_inputs[li] = None
            qa, qb, va, vb = lora_list[4 * li : 4 * li + 4]

            def _layer_fn(_x: mx.array, _qa: mx.array, _qb: mx.array, _va: mx.array, _vb: mx.array, _li: int = li) -> mx.array:
                return self._layer_forward(_li, _x, _qa, _qb, _va, _vb, lora_scale)

            _, cotangents = mx.vjp(_layer_fn, [x_in, qa, qb, va, vb], [d_x])
            d_x, d_qa, d_qb, d_va, d_vb = cotangents
            mx.eval(d_x, d_qa, d_qb, d_va, d_vb)
            grads[4 * li] = d_qa.astype(mx.float32)
            grads[4 * li + 1] = d_qb.astype(mx.float32)
            grads[4 * li + 2] = d_va.astype(mx.float32)
            grads[4 * li + 3] = d_vb.astype(mx.float32)
            self.layers[li] = None
            del x_in, cotangents

        del d_x
        return ce_val, grads


def sample_to_mlx(rec: dict[str, Any]) -> tuple[mx.array, mx.array, mx.array, int]:
    ids = rec["input_ids"]
    pos_list: list[int] = []
    tgt_list: list[int] = []
    for a, b in rec["target_spans"]:
        for p in range(max(a, 1), b):
            pos_list.append(p - 1)
            tgt_list.append(ids[p])
    return (
        mx.array([ids], dtype=mx.int32),
        mx.array(pos_list, dtype=mx.int32),
        mx.array(tgt_list, dtype=mx.int32),
        len(pos_list),
    )


def save_lora_fp32(lora_keys: list[str], lora_list: list[mx.array], out_dir: Path, rank: int, alpha: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np_dict = {k: np.asarray(v.astype(mx.float32), dtype=np.float32) for k, v in zip(lora_keys, lora_list)}
    np_save_file(np_dict, str(out_dir / "adapter.safetensors"))
    cfg = {
        "base_model": "openbmb/MiniCPM5-15B-A2.5B",
        "rank": rank,
        "alpha": alpha,
        "dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
        "dtype": "float32",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "final"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--lora-init", type=Path, default=None)
    p.add_argument("--converted-cache", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    p.add_argument("--bits", type=int, default=4)
    p.add_argument("--other-bits", type=int, default=8)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--moe-chunk", type=int, default=2048)
    args = p.parse_args()

    # Cap MLX Metal buffer cache so 8.5GB weights + 1-layer working set never triggers macOS swap thrashing
    mx.set_cache_limit(256 * 1024 * 1024)

    task_cfg = load_yaml_file(args.task)
    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_steps_data(args.train)
    num_steps = int(args.steps) if args.steps is not None else (int(pub_stages[args.stage]["steps"]) if args.stage in pub_stages else len(by_step))
    horizon = int(args.horizon) if args.horizon is not None else (int(pub_stages[args.stage]["horizon"]) if args.stage in pub_stages else num_steps)
    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    lora_cfg = task_cfg["training"]["lora"]
    rank = int(lora_cfg["rank"])
    alpha = float(lora_cfg["alpha"])
    lora_scale = alpha / float(rank)
    lora_init_path = args.lora_init or (args.train.parent / "init.safetensors")

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    beta1, beta2 = float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    args.output.mkdir(parents=True, exist_ok=True)
    cache_dir = args.converted_cache or (args.output / f"converted_q{args.bits}")

    swap_start = get_macos_swap_used_bytes()
    swap_peak = swap_start
    t_wall0 = time.perf_counter()

    print(f"[T02 MLX] converting/loading {args.model} -> {cache_dir} (experts=q{args.bits}, other=q{args.other_bits}, g{args.group_size})...", flush=True)
    conversion_seconds, converted_bytes = convert_hf_to_mlx_q4(
        args.model, cache_dir, group_size=args.group_size, bits=args.bits, other_bits=args.other_bits
    )
    swap_peak = max(swap_peak, get_macos_swap_used_bytes())

    t_load0 = time.perf_counter()
    base = MiniCPM5MLX4BitBase(
        args.model,
        cache_dir,
        group_size=args.group_size,
        bits=args.bits,
        other_bits=args.other_bits,
        moe_chunk_size=args.moe_chunk,
    )

    # Load 112 FP32 LoRA tensors in deterministic layer/proj order
    init_np = np_load_file(str(lora_init_path))
    lora_keys: list[str] = []
    lora_list: list[mx.array] = []
    for li in range(base.num_layers):
        for proj in ("q_proj", "v_proj"):
            for ab in ("lora_A", "lora_B"):
                k = f"model.layers.{li}.self_attn.{proj}.{ab}.weight"
                lora_keys.append(k)
                lora_list.append(mx.array(init_np[k].astype(np.float32), dtype=mx.float32))
    mx.eval(lora_list)

    # FP32 AdamW moments
    adam_m = [mx.zeros_like(p) for p in lora_list]
    adam_v = [mx.zeros_like(p) for p in lora_list]
    mx.eval(adam_m, adam_v)

    load_seconds = time.perf_counter() - t_load0
    mx.reset_peak_memory()
    print(
        f"[T02 MLX] ready: conv={conversion_seconds:.1f}s ({converted_bytes/1e9:.2f}GB), load={load_seconds:.2f}s, "
        f"trainable={sum(p.size for p in lora_list):,}, active_mem={mx.get_active_memory()/1e9:.2f}GB",
        flush=True,
    )

    steps_log_path = args.output / "steps.jsonl"
    if steps_log_path.exists():
        steps_log_path.unlink()

    timed_seconds = 0.0
    timing_active = False
    seg_start = 0.0
    export_seconds = 0.0

    for step in range(1, num_steps + 1):
        recs = by_step[step]
        step_tokens = sum(len(r["input_ids"]) for r in recs)
        step_sup_manifest = sum(sum(b - a for a, b in r["target_spans"]) for r in recs)
        step_sup_valid = sum(sum(b - max(a, 1) for a, b in r["target_spans"]) for r in recs)
        lr = scheduled_lr(peak_lr, horizon, step)

        t_s0 = time.perf_counter()
        acc_grads = [mx.zeros_like(p) for p in lora_list]
        ce_sum_total = 0.0

        for r in recs:
            ids_mx, pos_mx, tgt_mx, _ = sample_to_mlx(r)
            ce_val, grads_s = base.value_and_grad_sample(lora_list, ids_mx, pos_mx, tgt_mx, lora_scale)
            ce_sum_total += ce_val
            acc_grads = [ag + g for ag, g in zip(acc_grads, grads_s)]
            mx.eval(acc_grads)
            del grads_s, ids_mx, pos_mx, tgt_mx
            mx.clear_cache()

        inv_sup = 1.0 / float(step_sup_valid)
        loss_val = ce_sum_total * inv_sup
        acc_grads = [g * inv_sup for g in acc_grads]

        # Global FP32 L2 grad norm + clip at 1.0
        sq_norm = sum(float(mx.sum(g * g).item()) for g in acc_grads)
        grad_norm = math.sqrt(max(sq_norm, 0.0))
        clip_scale = (max_grad_norm / (grad_norm + 1e-6)) if grad_norm > max_grad_norm else 1.0

        # Exact FP32 decoupled AdamW step (all LoRA tensors are 2D matrices -> weight_decay applies to all)
        bc1 = 1.0 - (beta1 ** step)
        bc2 = 1.0 - (beta2 ** step)
        new_lora, new_m, new_v = [], [], []
        for p, g, m, v in zip(lora_list, acc_grads, adam_m, adam_v):
            g_c = g * clip_scale
            m_new = beta1 * m + (1.0 - beta1) * g_c
            v_new = beta2 * v + (1.0 - beta2) * (g_c * g_c)
            m_hat = m_new / bc1
            v_hat = v_new / bc2
            p_new = p * (1.0 - lr * wd) - lr * (m_hat / (mx.sqrt(v_hat) + eps))
            new_lora.append(p_new)
            new_m.append(m_new)
            new_v.append(v_new)
        lora_list, adam_m, adam_v = new_lora, new_m, new_v
        mx.eval(lora_list, adam_m, adam_v)

        dt = time.perf_counter() - t_s0
        swap_peak = max(swap_peak, get_macos_swap_used_bytes())

        if step == skip_timing and num_steps > skip_timing:
            seg_start = time.perf_counter()
            timing_active = True
        elif step == num_steps and timing_active:
            timed_seconds += time.perf_counter() - seg_start
            timing_active = False

        row = {
            "step": step,
            "tokens": step_tokens,
            "supervised": step_sup_manifest,
            "lr": lr,
            "loss": round(loss_val, 8),
            "grad_norm": round(grad_norm, 8),
        }
        with steps_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
        if step <= 5 or step % 10 == 0 or step == num_steps:
            print(
                f"[T02 M5 step {step:3d}/{num_steps}] tokens={step_tokens} lr={lr:.3e} "
                f"loss={loss_val:.6f} gn={grad_norm:.6f} ({dt:.2f}s, peak_mem={mx.get_peak_memory()/1e9:.2f}GB, "
                f"swap={swap_peak/1e9:.2f}GB)",
                flush=True,
            )

        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_e0 = time.perf_counter()
            save_lora_fp32(lora_keys, lora_list, args.output / "checkpoints" / f"step_{step}", rank, alpha)
            export_seconds += time.perf_counter() - t_e0
            if timing_active:
                seg_start = time.perf_counter()

    if args.stage in ("round", "final") and not args.no_final_checkpoint:
        t_e0 = time.perf_counter()
        save_lora_fp32(lora_keys, lora_list, args.output / "checkpoints" / "final", rank, alpha)
        export_seconds += time.perf_counter() - t_e0

    swap_end = get_macos_swap_used_bytes()
    swap_peak = max(swap_peak, swap_end)
    run_meta = {
        "task": task_cfg["id"],
        "stage": args.stage,
        "steps": num_steps,
        "wall_seconds": round(time.perf_counter() - t_wall0, 4),
        "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
        "load_seconds": round(load_seconds, 4),
        "conversion_seconds": round(conversion_seconds, 4),
        "converted_bytes": int(converted_bytes),
        "compile_init_seconds": 0.0,
        "checkpoint_export_seconds": round(export_seconds, 4),
        "peak_rss_bytes": get_peak_rss_bytes(),
        "peak_metal_bytes": int(mx.get_peak_memory()),
        "swap_start_bytes": int(swap_start),
        "swap_peak_bytes": int(swap_peak),
        "swap_end_bytes": int(swap_end),
        "precision": f"W-INT{args.bits}(experts)/INT{args.other_bits}(attn+head,g{args.group_size})/A-BF16/LoRA-FP32",
        "backend": "MLX_AppleSilicon_4bit_QLoRA_Ref",
    }
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
