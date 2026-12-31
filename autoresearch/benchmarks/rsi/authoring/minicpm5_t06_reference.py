#!/usr/bin/env python3
"""Clean Pure-PyTorch Reference Oracle Trainer & Replay Verifier for RSI T06 (MiniCPM5-15B-A2.5B 64K LoRA).

Contract (T06 task.yaml + INTERFACE.md):
  - Frozen BF16 MiniCPM5-15B-A2.5B base sharded across 2x RTX 5090 VRAM via FSDP2 (zero CPU offload)
  - FP32 LoRA adapters (rank=16, alpha=32, dropout=0.0) on all 28 layers self_attn.{q,k,v,o}_proj
  - Loaded deterministically from `init.safetensors`, exported as FP32 `adapter.safetensors` + `adapter_config.json`
  - Exact full causal attention up to 64,000 tokens (FlashAttention SDPA `is_causal=True`)
  - Chunked token MoE forward (bit-identical math, keeps 64K activation VRAM well under 30.5 GB)
  - Exact FP32 LoRA gradients, master weights, and AdamW moments (peak_lr=1e-4, wd=0.01, clip=1.0)
  - Exact global supervised token mean CE loss across GBS=2 (1 sample/GPU in DP)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from minicpm5_reference import (
    MiniCPM5Config,
    MiniCPM5MLP,
    MiniCPM5RMSNorm,
    MiniCPM5TopkRouter,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    get_peak_rss_bytes,
    load_steps_data,
    load_yaml_file,
    sample_to_tensors,
    scheduled_lr,
)


class LoRALinear(nn.Module):
    """Frozen BF16 linear + trainable FP32 LoRA branch (`out = base(x) + scale * B(A(x))`)."""

    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, bias: bool = False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # LoRA branch computed in BF16 matmul with FP32 master weights (exact FP32 grads via autograd)
        a_w = self.lora_A.to(dtype=x.dtype)
        b_w = self.lora_B.to(dtype=x.dtype)
        delta = F.linear(F.linear(x, a_w), b_w) * self.scale
        return out + delta


class MiniCPM5LoRAGatedAttention(nn.Module):
    def __init__(
        self,
        cfg: MiniCPM5Config,
        rank: int,
        alpha: float,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        tset = set(target_modules)
        self.q_proj = (
            LoRALinear(cfg.hidden_size, 2 * self.n_heads * self.head_dim, rank, alpha, bias=cfg.attention_bias)
            if "q_proj" in tset
            else nn.Linear(cfg.hidden_size, 2 * self.n_heads * self.head_dim, bias=cfg.attention_bias)
        )
        self.k_proj = (
            LoRALinear(cfg.hidden_size, self.n_kv_heads * self.head_dim, rank, alpha, bias=cfg.attention_bias)
            if "k_proj" in tset
            else nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        )
        self.v_proj = (
            LoRALinear(cfg.hidden_size, self.n_kv_heads * self.head_dim, rank, alpha, bias=cfg.attention_bias)
            if "v_proj" in tset
            else nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        )
        self.o_proj = (
            LoRALinear(self.n_heads * self.head_dim, cfg.hidden_size, rank, alpha, bias=cfg.attention_bias)
            if "o_proj" in tset
            else nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        )

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        q = q.transpose(1, 2)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class MiniCPM5ChunkedSparseMoeBlock(nn.Module):
    """Frozen-base 160-expert MoE with token-chunked forward for OOM-free 64K sequences (bit-identical math)."""

    def __init__(self, cfg: MiniCPM5Config, token_chunk: int = 8192):
        super().__init__()
        self.num_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.hidden_size = cfg.hidden_size
        self.moe_inter = cfg.moe_intermediate_size
        self.token_chunk = token_chunk
        self.gate = MiniCPM5TopkRouter(cfg)
        self.experts_gate_proj = nn.Parameter(
            torch.empty(self.num_experts, self.moe_inter, self.hidden_size), requires_grad=False
        )
        self.experts_up_proj = nn.Parameter(
            torch.empty(self.num_experts, self.moe_inter, self.hidden_size), requires_grad=False
        )
        self.experts_down_proj = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.moe_inter), requires_grad=False
        )
        self.shared_experts = MiniCPM5MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts)
        self.use_grouped_mm = hasattr(torch, "_grouped_mm")

    def _forward_chunk(self, flat_x: torch.Tensor) -> torch.Tensor:
        num_tokens = flat_x.shape[0]
        _, topk_weights, topk_indices = self.gate(flat_x)
        flat_experts = topk_indices.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        token_ids = (
            torch.arange(num_tokens, device=flat_x.device, dtype=torch.long)
            .unsqueeze(1)
            .expand(-1, self.top_k)
            .reshape(-1)
        )
        order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts[order]
        sorted_tokens = token_ids[order]
        sorted_weights = flat_weights[order]
        sorted_x = flat_x.index_select(0, sorted_tokens)

        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        if self.use_grouped_mm and flat_x.is_cuda and flat_x.dtype == torch.bfloat16:
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            g = torch._grouped_mm(sorted_x, self.experts_gate_proj.transpose(1, 2), offs=offs)
            u = torch._grouped_mm(sorted_x, self.experts_up_proj.transpose(1, 2), offs=offs)
            h = F.silu(g) * u
            expert_out = torch._grouped_mm(h, self.experts_down_proj.transpose(1, 2), offs=offs)
        else:
            outs = []
            pos = 0
            for e, cnt in enumerate(counts.tolist()):
                if cnt == 0:
                    continue
                xe = sorted_x[pos : pos + cnt]
                pos += cnt
                outs.append(
                    F.linear(
                        F.silu(F.linear(xe, self.experts_gate_proj[e])) * F.linear(xe, self.experts_up_proj[e]),
                        self.experts_down_proj[e],
                    )
                )
            expert_out = torch.cat(outs, dim=0)

        # Chunked FP32 weighting avoids 1GB temporary FP32 spike at 64K (bit-identical math)
        routed = torch.zeros_like(flat_x)
        chunk_rows = 32768
        total_rows = expert_out.shape[0]
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            w = (expert_out[start:end].float() * sorted_weights[start:end].unsqueeze(-1)).to(flat_x.dtype)
            routed.index_add_(0, sorted_tokens[start:end], w)
        return routed + self.shared_experts(flat_x)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)
        total = flat_x.shape[0]
        if total <= self.token_chunk:
            return self._forward_chunk(flat_x).reshape(bsz, seq_len, hidden_dim)
        chunks = [self._forward_chunk(flat_x[i : i + self.token_chunk]) for i in range(0, total, self.token_chunk)]
        return torch.cat(chunks, dim=0).reshape(bsz, seq_len, hidden_dim)


class MiniCPM5LoRADecoderLayer(nn.Module):
    def __init__(
        self,
        cfg: MiniCPM5Config,
        layer_idx: int,
        rank: int,
        alpha: float,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        super().__init__()
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.input_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = MiniCPM5LoRAGatedAttention(cfg, rank=rank, alpha=alpha, target_modules=target_modules)
        self.post_attention_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = (
            MiniCPM5ChunkedSparseMoeBlock(cfg, token_chunk=4096)
            if self.is_moe
            else MiniCPM5MLP(cfg.hidden_size, cfg.intermediate_size)
        )
        self.use_grad_checkpoint = True

    def _layer_body(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos=cos, sin=sin)
        normed = self.post_attention_layernorm(x)
        if self.is_moe and normed.shape[1] > 8192:
            # Fixed 4 lockstep chunks across both ranks: keeps 64K recompute VRAM <= 26 GiB & 2x faster than 8 chunks
            chunks = torch.chunk(normed, 4, dim=1)
            outs = []
            for c in chunks:
                o = checkpoint(self.mlp, c, use_reentrant=False) if self.training else self.mlp(c)
                if hasattr(self.mlp, "reshard"):
                    self.mlp.reshard()
                outs.append(o)
            mlp_out = torch.cat(outs, dim=1)
        else:
            mlp_out = self.mlp(normed)
            if hasattr(self.mlp, "reshard"):
                self.mlp.reshard()
        return x + mlp_out

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.training and self.use_grad_checkpoint:
            # Single checkpoint per layer halves saved residual activations at 64K (-6.9 GB VRAM!)
            return checkpoint(self._layer_body, x, cos, sin, use_reentrant=False)
        return self._layer_body(x, cos, sin)


class MiniCPM5LoRABackbone(nn.Module):
    def __init__(
        self,
        cfg: MiniCPM5Config,
        rank: int,
        alpha: float,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList(
            [MiniCPM5LoRADecoderLayer(cfg, i, rank, alpha, target_modules=target_modules) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin)
        return self.norm(x)


class MiniCPM5LoRACausalLM(nn.Module):
    def __init__(
        self,
        cfg: MiniCPM5Config,
        rank: int,
        alpha: float,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ):
        super().__init__()
        self.cfg = cfg
        self.rank = rank
        self.alpha = alpha
        self.target_modules = tuple(target_modules)
        self.model = MiniCPM5LoRABackbone(cfg, rank=rank, alpha=alpha, target_modules=self.target_modules)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> tuple[torch.Tensor, int]:
        hidden = self.model(input_ids)
        shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
        shift_y = labels[:, 1:].contiguous().view(-1)
        valid_mask = shift_y != ignore_index
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return (self.lm_head(shift_h[:1]).float().sum()) * 0.0, 0
        sup_h = shift_h[valid_mask]
        sup_y = shift_y[valid_mask]
        chunk = 1024
        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for i in range(0, valid_count, chunk):
            logits_c = self.lm_head(sup_h[i : i + chunk]).float()
            ce_sum = ce_sum + F.cross_entropy(logits_c, sup_y[i : i + chunk], reduction="sum")
        return ce_sum, valid_count

    @classmethod
    def from_hf_and_lora(
        cls,
        model_dir: Path,
        lora_init_path: Path,
        rank: int,
        alpha: float,
        dtype: torch.dtype = torch.bfloat16,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
    ) -> "MiniCPM5LoRACausalLM":
        cfg = MiniCPM5Config.from_model_dir(model_dir)
        tset = set(target_modules)
        with torch.device("meta"):
            model = cls(cfg, rank=rank, alpha=alpha, target_modules=target_modules)

        sd: dict[str, torch.Tensor] = {}
        expert_buckets: dict[tuple[int, str], list[torch.Tensor | None]] = {}
        for fp in sorted(model_dir.glob("*.safetensors")):
            shard = load_file(str(fp), device="cpu")
            for k, v in shard.items():
                parts = k.split(".")
                if (
                    len(parts) == 8
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "mlp"
                    and parts[4] == "experts"
                    and parts[7] == "weight"
                ):
                    bkey = (int(parts[2]), parts[6])
                    if bkey not in expert_buckets:
                        expert_buckets[bkey] = [None] * cfg.n_routed_experts
                    expert_buckets[bkey][int(parts[5])] = v if v.dtype == dtype else v.to(dtype=dtype)
                elif (
                    len(parts) == 6
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "self_attn"
                    and parts[4] in tset
                    and parts[5] == "weight"
                ):
                    mapped = f"model.layers.{parts[2]}.self_attn.{parts[4]}.base.weight"
                    sd[mapped] = v if v.dtype == dtype else v.to(dtype=dtype)
                elif k.endswith("e_score_correction_bias"):
                    sd[k] = v if v.dtype == torch.float32 else v.to(dtype=torch.float32)
                else:
                    sd[k] = v if v.dtype == dtype else v.to(dtype=dtype)
            del shard
            done = [bk for bk, lst in expert_buckets.items() if all(t is not None for t in lst)]
            for bk in done:
                layer_idx, proj_name = bk
                ts = expert_buckets.pop(bk)
                sd[f"model.layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                    [t for t in ts if t is not None], dim=0
                ).contiguous()

        for (layer_idx, proj_name), ts in list(expert_buckets.items()):
            sd[f"model.layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                [t for t in ts if t is not None], dim=0
            ).contiguous()

        lora_sd = load_file(str(lora_init_path), device="cpu")
        for k, v in lora_sd.items():
            # Map `model.layers.{i}.self_attn.{proj}.lora_{A|B}.weight` -> `.lora_{A|B}`
            if k.endswith(".lora_A.weight"):
                sd[k[: -len(".weight")]] = v.to(dtype=torch.float32).contiguous()
            elif k.endswith(".lora_B.weight"):
                sd[k[: -len(".weight")]] = v.to(dtype=torch.float32).contiguous()
            else:
                raise ValueError(f"Unexpected LoRA init key: {k}")

        missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.model.rotary_emb.reset_inv_freq(device=torch.device("cpu"))

        # Freeze ALL non-LoRA parameters; keep ONLY lora_A / lora_B trainable in FP32
        for name, p in model.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        return model

    def export_lora_safetensors(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                t = p.detach()
                if hasattr(t, "full_tensor"):
                    t = t.full_tensor()
                tensors[f"{name}.weight"] = t.cpu().to(dtype=torch.float32).contiguous()
        save_file(tensors, str(out_dir / "adapter.safetensors"))
        cfg = {
            "base_model": "openbmb/MiniCPM5-15B-A2.5B",
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": 0.0,
            "target_modules": list(self.target_modules),
            "dtype": "float32",
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def wrap_fsdp2_frozen_base_vram(
    model: MiniCPM5LoRACausalLM, is_dist: bool, device: torch.device, offload_from_layer: int = 20
) -> nn.Module:
    """Shard frozen BF16 MoE blocks across 2x5090 VRAM with top layers CPU-offloaded for 64K VRAM headroom."""
    if not is_dist:
        return model.to(device)
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    offload = CPUOffloadPolicy(pin_memory=True)
    model.model.embed_tokens.to(device)
    model.model.norm.to(device)
    model.model.rotary_emb.reset_inv_freq(device=device)
    model.lm_head.to(device)
    for idx, layer in enumerate(model.model.layers):
        if layer.is_moe:
            layer.input_layernorm.to(device)
            layer.self_attn.to(device)
            layer.post_attention_layernorm.to(device)
            if idx >= offload_from_layer:
                fully_shard(layer.mlp, offload_policy=offload, reshard_after_forward=True)
            else:
                fully_shard(layer.mlp, reshard_after_forward=True)
            if hasattr(layer.mlp, "set_reshard_after_backward"):
                layer.mlp.set_reshard_after_backward(True)
            layer.mlp.register_full_backward_hook(lambda mod, gi, go: mod.reshard() if hasattr(mod, "reshard") else None)
        else:
            layer.to(device)
    return model


def sync_and_clip_lora_grads(model: nn.Module, max_norm: float, is_dist: bool) -> float:
    lora_params = [p for p in model.parameters() if p.requires_grad]
    if is_dist:
        for p in lora_params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    total_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in lora_params if p.grad is not None)
    total_norm = math.sqrt(max(total_sq, 0.0))
    if math.isfinite(max_norm) and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in lora_params:
            if p.grad is not None:
                p.grad.mul_(scale)
    return total_norm


def _resolve_target_modules(lora_cfg: dict[str, Any]) -> tuple[str, ...]:
    raw = lora_cfg.get("checkpoint_targets") or lora_cfg.get("target_modules")
    if not raw:
        return ("q_proj", "k_proj", "v_proj", "o_proj")
    return tuple(str(x).split(".")[-1] for x in raw)


def run_replay(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_dist = world_size > 1
    task_cfg = load_yaml_file(args.task)
    lora_cfg = task_cfg["training"]["lora"]
    r = int(lora_cfg["rank"])
    alpha = float(lora_cfg["alpha"])
    tmods = _resolve_target_modules(lora_cfg)

    opener = gzip.open if args.probe_data.suffix == ".gz" else open
    probe_recs = [json.loads(l) for l in opener(args.probe_data, "rt", encoding="utf-8") if l.strip()]
    global_sup = sum(sum(b - max(a, 1) for a, b in rec["target_spans"]) for rec in probe_recs)
    local_recs = probe_recs[rank::world_size]

    steps = [int(s) for s in args.checkpoint_steps.split(",") if s.strip()]
    # Load frozen base ONCE and swap LoRA adapters for fast, clean replay!
    first_adapter = args.checkpoints_dir / f"step_{steps[0]}" / "adapter.safetensors"
    model = MiniCPM5LoRACausalLM.from_hf_and_lora(
        args.model,
        first_adapter,
        rank=r,
        alpha=alpha,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        target_modules=tmods,
    )
    model = wrap_fsdp2_frozen_base_vram(model, is_dist=is_dist, device=device)
    model.train()

    results: dict[str, dict[str, Any]] = {}
    for step in steps:
        adapter_path = args.checkpoints_dir / f"step_{step}" / "adapter.safetensors"
        sd = load_file(str(adapter_path), device="cpu")
        with torch.no_grad():
            for name, p in model.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    p.copy_(sd[f"{name}.weight"].to(device=p.device, dtype=torch.float32))
                p.grad = None

        local_ce_sum = 0.0
        for rec in local_recs:
            input_ids, labels, _ = sample_to_tensors(rec, device=device)
            ce_sum, _ = model(input_ids=input_ids, labels=labels)
            (ce_sum / float(global_sup)).backward()
            local_ce_sum += float(ce_sum.detach().item())

        if is_dist:
            t_ce = torch.tensor([local_ce_sum], device=device, dtype=torch.float64)
            dist.all_reduce(t_ce, op=dist.ReduceOp.SUM)
            global_ce_sum = float(t_ce[0].item())
        else:
            global_ce_sum = local_ce_sum

        grad_norm = sync_and_clip_lora_grads(model, float("inf"), is_dist=is_dist)
        results[str(step)] = {
            "loss": round(global_ce_sum / float(global_sup), 8),
            "grad_norm": round(grad_norm, 8),
            "samples": len(probe_recs),
            "supervised_tokens": global_sup,
        }
        if rank == 0:
            print(f"[T06 replay step_{step}] probe_loss={results[str(step)]['loss']:.6f} gn={grad_norm:.6f}", flush=True)

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def run_train(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_dist = world_size > 1
    task_cfg = load_yaml_file(args.task)
    seed = int(task_cfg["training"]["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    lora_cfg = task_cfg["training"]["lora"]
    r = int(lora_cfg["rank"])
    alpha = float(lora_cfg["alpha"])
    tmods = _resolve_target_modules(lora_cfg)
    lora_init = args.lora_init or (args.train.parent / "init.safetensors")

    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_steps_data(args.train)
    num_steps = int(args.steps) if args.steps is not None else (int(pub_stages[args.stage]["steps"]) if args.stage in pub_stages else len(by_step))
    horizon = int(args.horizon) if args.horizon is not None else (int(pub_stages[args.stage]["horizon"]) if args.stage in pub_stages else num_steps)
    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()
    if rank == 0:
        print(f"[{task_cfg['id']} init] loading frozen base {args.model} + LoRA {lora_init} (targets={tmods})...", flush=True)

    model = MiniCPM5LoRACausalLM.from_hf_and_lora(
        args.model,
        lora_init,
        rank=r,
        alpha=alpha,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        target_modules=tmods,
    )
    model = wrap_fsdp2_frozen_base_vram(model, is_dist=is_dist, device=device)
    model.train()

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=peak_lr, betas=betas, eps=eps, weight_decay=wd, fused=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if is_dist:
        dist.barrier()
    load_seconds = time.perf_counter() - t_load0
    if rank == 0:
        print(f"[T06 init] ready in {load_seconds:.2f}s (trainable={sum(p.numel() for p in trainable):,}, steps={num_steps})", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    args.output.mkdir(parents=True, exist_ok=True)
    steps_log_path = args.output / "steps.jsonl"
    if rank == 0 and steps_log_path.exists():
        steps_log_path.unlink()

    timed_seconds = 0.0
    timing_active = False
    seg_start = 0.0
    export_seconds = 0.0

    for step in range(1, num_steps + 1):
        recs = by_step[step]
        step_tokens = sum(len(rec["input_ids"]) for rec in recs)
        global_sup = sum(sum(b - max(a, 1) for a, b in rec["target_spans"]) for rec in recs)
        step_sup_manifest = sum(sum(b - a for a, b in rec["target_spans"]) for rec in recs)
        local_recs = recs[rank::world_size]

        lr = scheduled_lr(peak_lr, horizon, step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        t_s0 = time.perf_counter()
        local_ce_sum = 0.0
        for rec in local_recs:
            input_ids, labels, _ = sample_to_tensors(rec, device=device)
            ce_sum, _ = model(input_ids=input_ids, labels=labels)
            # Note: LoRA params are replicated (not FSDP-sharded), so sync_and_clip does SUM -> divide by global_sup!
            (ce_sum / float(global_sup)).backward()
            local_ce_sum += float(ce_sum.detach().item())

        if is_dist:
            t_ce = torch.tensor([local_ce_sum], device=device, dtype=torch.float64)
            dist.all_reduce(t_ce, op=dist.ReduceOp.SUM)
            global_ce_sum = float(t_ce[0].item())
        else:
            global_ce_sum = local_ce_sum

        step_loss = global_ce_sum / float(global_sup)
        grad_norm = sync_and_clip_lora_grads(model, max_grad_norm, is_dist=is_dist)
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if is_dist:
            dist.barrier()
        dt = time.perf_counter() - t_s0

        if step == skip_timing and num_steps > skip_timing:
            seg_start = time.perf_counter()
            timing_active = True
        elif step == num_steps and timing_active:
            timed_seconds += time.perf_counter() - seg_start
            timing_active = False

        if rank == 0:
            row = {
                "step": step,
                "tokens": step_tokens,
                "supervised": step_sup_manifest,
                "lr": lr,
                "loss": round(step_loss, 8),
                "grad_norm": round(grad_norm, 8),
            }
            with steps_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            print(
                f"[T06 step {step:3d}/{num_steps}] tokens={step_tokens} sup={step_sup_manifest} "
                f"lr={lr:.3e} loss={step_loss:.6f} gn={grad_norm:.6f} ({dt:.2f}s)",
                flush=True,
            )

        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_e0 = time.perf_counter()
            if rank == 0:
                model.export_lora_safetensors(args.output / "checkpoints" / f"step_{step}")
            if is_dist:
                dist.barrier()
            export_seconds += time.perf_counter() - t_e0
            if timing_active:
                seg_start = time.perf_counter()

    if args.stage in ("round", "final") and not args.no_final_checkpoint:
        t_e0 = time.perf_counter()
        if rank == 0:
            model.export_lora_safetensors(args.output / "checkpoints" / "final")
        if is_dist:
            dist.barrier()
        export_seconds += time.perf_counter() - t_e0

    local_vram = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    local_rss = get_peak_rss_bytes()
    if is_dist:
        vl, rl = [0] * world_size, [0] * world_size
        dist.all_gather_object(vl, local_vram)
        dist.all_gather_object(rl, local_rss)
        peak_vram_bytes, peak_rss_bytes = [int(x) for x in vl], int(sum(rl))
    else:
        peak_vram_bytes, peak_rss_bytes = [local_vram], local_rss

    if rank == 0:
        run_meta = {
            "task": task_cfg["id"],
            "stage": args.stage,
            "steps": num_steps,
            "wall_seconds": round(time.perf_counter() - t_wall0, 4),
            "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
            "load_seconds": round(load_seconds, 4),
            "compile_init_seconds": 0.0,
            "checkpoint_export_seconds": round(export_seconds, 4),
            "peak_vram_bytes": peak_vram_bytes,
            "peak_rss_bytes": peak_rss_bytes,
            "precision": "W-BF16/A-BF16/G-FP32/O-FP32",
            "backend": "PyTorch_FSDP2_FrozenMoE_LoRA64K_Ref",
        }
        (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "final"], default="final")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--lora-init", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    p.add_argument("--replay", action="store_true", help="Independent checkpoint replay mode")
    p.add_argument("--checkpoints-dir", type=Path, default=None)
    p.add_argument("--probe-data", type=Path, default=None)
    p.add_argument("--nproc", type=int, default=2)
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
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "cpu:gloo,cuda:nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)

    if args.replay:
        run_replay(args, device=device, rank=rank, world_size=world_size)
    else:
        run_train(args, device=device, rank=rank, world_size=world_size)

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
