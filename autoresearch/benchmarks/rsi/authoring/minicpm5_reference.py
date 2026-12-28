#!/usr/bin/env python3
"""Clean Pure-PyTorch Reference Oracle Trainer for RSI T01 (MiniCPM5-15B-A2.5B Full SFT).

Implements the exact Public Interface v2.1 (`INTERFACE.md`) and T01 `task.yaml` contract:
  - Auto-launches 2-GPU `torchrun` if invoked directly as `python minicpm5_reference.py ...`
  - Pure-PyTorch MiniCPM5-15B-A2.5B (28 layers: 1 dense + 27 MoE 160 experts Top-16 + 1 shared + Gated GQA)
  - Stacked 3D expert parameters (lossless 1:1 HF safetensors load/export) + FSDP2 CPUOffloadPolicy
  - Exact BF16 W/A/G/O (master_weights=false), FP32 RMSNorm/RoPE/Router/Softmax/CE/GradNorm/AdamW math
  - Exact global supervised token mean CE loss across microbatches and ranks
  - Exact AdamW (weight_decay=0.01 on ndim>=2 matrix params only, clip_global_norm=1.0)
  - Exact linear warmup + cosine decay (final_step_nonzero=true)
  - Exact synchronized timing window (skip first 4 steps; pause during --checkpoint-steps exports)
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


# ---------------------------------------------------------------------------
# Minimal YAML / JSON loader (works both inside repo and standalone)
# ---------------------------------------------------------------------------
def load_yaml_file(path: Path) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        from autoresearch.harness.task_spec import load_yaml_or_json

        return load_yaml_or_json(path)


# ---------------------------------------------------------------------------
# Pure-PyTorch MiniCPM5-15B-A2.5B Model (Exact HF Semantics, Stacked Experts)
# ---------------------------------------------------------------------------
@dataclass
class MiniCPM5Config:
    vocab_size: int = 130560
    hidden_size: int = 2048
    intermediate_size: int = 8192
    moe_intermediate_size: int = 512
    num_hidden_layers: int = 28
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    first_k_dense_replace: int = 1
    routed_scaling_factor: float = 3.66
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5000000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 524288
    pad_token_id: int = 1

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "MiniCPM5Config":
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        n_heads = int(cfg["num_attention_heads"])
        hidden = int(cfg["hidden_size"])
        rope_params = cfg.get("rope_parameters") or {}
        rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", 5000000.0)))
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(cfg["intermediate_size"]),
            moe_intermediate_size=int(cfg.get("moe_intermediate_size", 512)),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=int(cfg.get("num_key_value_heads", 2)),
            head_dim=int(cfg.get("head_dim", hidden // n_heads)),
            n_routed_experts=int(cfg.get("n_routed_experts", cfg.get("num_local_experts", 160))),
            n_shared_experts=int(cfg.get("n_shared_experts", 1)),
            num_experts_per_tok=int(cfg.get("num_experts_per_tok", 16)),
            first_k_dense_replace=int(cfg.get("first_k_dense_replace", 1)),
            routed_scaling_factor=float(cfg.get("routed_scaling_factor", 3.66)),
            n_group=int(cfg.get("n_group", 1)),
            topk_group=int(cfg.get("topk_group", 1)),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", True)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            attention_bias=bool(cfg.get("attention_bias", False)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 524288)),
            pad_token_id=int(cfg.get("pad_token_id", 1)),
        )


class MiniCPM5RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normed.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 5000000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.register_buffer("inv_freq", self._build_inv_freq(torch.device("cpu")), persistent=False)

    def _build_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=device) / self.head_dim)
        )

    def reset_inv_freq(self, device: torch.device | None = None) -> None:
        self.inv_freq = self._build_inv_freq(device or torch.device("cpu"))

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        if inv_freq.device.type == "meta":
            inv_freq = self._build_inv_freq(position_ids.device)
            self.inv_freq = inv_freq
        freqs = position_ids[..., None].float() * inv_freq.to(device=position_ids.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    d2 = q.shape[-1] // 2
    q_half = torch.cat((-q[..., d2:], q[..., :d2]), dim=-1)
    k_half = torch.cat((-k[..., d2:], k[..., :d2]), dim=-1)
    return (q * cos) + (q_half * sin), (k * cos) + (k_half * sin)


class MiniCPM5GatedAttention(nn.Module):
    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_size, 2 * self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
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

        if sdpa_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class MiniCPM5MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPM5TopkRouter(nn.Module):
    """Aux-loss-free bias-corrected sigmoid Top-K router (FP32 internal computation)."""

    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.top_k = cfg.num_experts_per_tok
        self.num_experts = cfg.n_routed_experts
        self.hidden_dim = cfg.hidden_size
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.num_group = cfg.n_group
        self.topk_group = cfg.topk_group
        self.norm_topk_prob = cfg.norm_topk_prob
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim, dtype=torch.bfloat16))
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts, dtype=torch.float32))

    def forward(self, flat_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        router_logits = F.linear(flat_x.float(), self.weight.float())
        scores = torch.sigmoid(router_logits)
        scores_for_choice = scores + self.e_score_correction_bias.to(device=scores.device, dtype=torch.float32)
        if self.num_group > 1 and self.topk_group < self.num_group:
            group_scores = (
                scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1.0)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.num_group, self.num_experts // self.num_group)
                .reshape(-1, self.num_experts)
            )
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return scores, topk_weights, topk_indices


class MiniCPM5StackedSparseMoeBlock(nn.Module):
    """Pure-PyTorch 160-expert MoE with stacked 3D weights & native torch._grouped_mm."""

    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.num_experts = cfg.n_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.hidden_size = cfg.hidden_size
        self.moe_inter = cfg.moe_intermediate_size
        self.gate = MiniCPM5TopkRouter(cfg)
        # Stacked 3D weights: 1:1 lossless mapping to HF experts.{e}.{gate,up,down}_proj.weight
        self.experts_gate_proj = nn.Parameter(torch.empty(self.num_experts, self.moe_inter, self.hidden_size))
        self.experts_up_proj = nn.Parameter(torch.empty(self.num_experts, self.moe_inter, self.hidden_size))
        self.experts_down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, self.moe_inter))
        self.shared_experts = MiniCPM5MLP(cfg.hidden_size, cfg.moe_intermediate_size * cfg.n_shared_experts)
        self.use_grouped_mm = hasattr(torch, "_grouped_mm")

    def _run_experts_grouped_mm(
        self, sorted_x: torch.Tensor, offs: torch.Tensor
    ) -> torch.Tensor:
        # torch._grouped_mm(A [M, K], B [E, K, N], offs=offs [E] int32) -> [M, N]
        g = torch._grouped_mm(sorted_x, self.experts_gate_proj.transpose(1, 2), offs=offs)
        u = torch._grouped_mm(sorted_x, self.experts_up_proj.transpose(1, 2), offs=offs)
        h = F.silu(g) * u
        return torch._grouped_mm(h, self.experts_down_proj.transpose(1, 2), offs=offs)

    def _run_experts_loop(
        self, sorted_x: torch.Tensor, counts_cpu: list[int]
    ) -> torch.Tensor:
        outs = []
        pos = 0
        for e, cnt in enumerate(counts_cpu):
            if cnt == 0:
                continue
            xe = sorted_x[pos : pos + cnt]
            pos += cnt
            g = F.linear(xe, self.experts_gate_proj[e])
            u = F.linear(xe, self.experts_up_proj[e])
            outs.append(F.linear(F.silu(g) * u, self.experts_down_proj[e]))
        return torch.cat(outs, dim=0)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)
        num_tokens = flat_x.shape[0]

        _, topk_weights, topk_indices = self.gate(flat_x)  # [T, K]

        # Sort token-expert assignments by expert id
        flat_experts = topk_indices.reshape(-1)  # [T*K]
        flat_weights = topk_weights.reshape(-1)  # [T*K] float32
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
            expert_out = self._run_experts_grouped_mm(sorted_x, offs)
        else:
            expert_out = self._run_experts_loop(sorted_x, counts.tolist())

        # Chunked FP32 weighting + scatter avoids a 2GB temporary FP32 tensor at large mbs (bit-identical math)
        final_hidden = torch.zeros_like(flat_x)
        chunk_rows = 65536
        total_rows = expert_out.shape[0]
        for start in range(0, total_rows, chunk_rows):
            end = min(start + chunk_rows, total_rows)
            w_out = (expert_out[start:end].float() * sorted_weights[start:end].unsqueeze(-1)).to(flat_x.dtype)
            final_hidden.index_add_(0, sorted_tokens[start:end], w_out)
        if self.training:
            # Ensure stacked parameters always stay connected even if any expert gets 0 tokens
            final_hidden = final_hidden + 0.0 * (
                self.experts_gate_proj.sum() + self.experts_up_proj.sum() + self.experts_down_proj.sum()
            )

        return final_hidden.reshape(bsz, seq_len, hidden_dim) + self.shared_experts(hidden_states)


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(self, cfg: MiniCPM5Config, layer_idx: int):
        super().__init__()
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.input_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = MiniCPM5GatedAttention(cfg)
        self.post_attention_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = MiniCPM5StackedSparseMoeBlock(cfg) if self.is_moe else MiniCPM5MLP(cfg.hidden_size, cfg.intermediate_size)
        self.use_grad_checkpoint = True

    def _attn_block(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sdpa_mask: torch.Tensor | None) -> torch.Tensor:
        return self.self_attn(self.input_layernorm(x), cos=cos, sin=sin, sdpa_mask=sdpa_mask)

    def _mlp_block(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.post_attention_layernorm(x))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and self.use_grad_checkpoint:
            attn_out = checkpoint(self._attn_block, x, cos, sin, sdpa_mask, use_reentrant=False)
            x = x + attn_out
            mlp_out = checkpoint(self._mlp_block, x, use_reentrant=False)
            x = x + mlp_out
        else:
            x = x + self._attn_block(x, cos, sin, sdpa_mask)
            x = x + self._mlp_block(x)
        return x


class MiniCPM5Backbone(nn.Module):
    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([MiniCPM5DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)

        # Right-padded causal LM: non-padding queries at pos < L_i never attend to padding at pos >= L_i,
        # and all token-wise ops (RMSNorm, MLP, aux-loss-free MoE) have zero cross-token interaction.
        # Therefore `is_causal=True` (sdpa_mask=None) is mathematically exact on all non-padding tokens.
        sdpa_mask: torch.Tensor | None = None

        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, sdpa_mask=sdpa_mask)
        return self.norm(x)


class MiniCPM5ReferenceCausalLM(nn.Module):
    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.cfg = cfg
        self.model = MiniCPM5Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self._init_hf_keys: list[str] = []
        self._init_key_dtypes: dict[str, torch.dtype] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, int]:
        hidden = self.model(input_ids, attention_mask=attention_mask)
        # Chunked vocab projection in FP32 CE to avoid 4000*130560*4 = 2.1GB FP32 logit spike
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        flat_h = shift_hidden.view(-1, shift_hidden.size(-1))
        flat_y = shift_labels.view(-1)

        valid_mask = flat_y != ignore_index
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            zero = (self.lm_head(flat_h[:1]).float().sum()) * 0.0
            return zero, 0

        # Compute exact CE sum ONLY on supervised positions (mathematically identical to full CE with ignore_index)
        sup_h = flat_h[valid_mask]
        sup_y = flat_y[valid_mask]
        chunk = 1024
        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for i in range(0, valid_count, chunk):
            logits_c = self.lm_head(sup_h[i : i + chunk]).float()
            ce_sum = ce_sum + F.cross_entropy(logits_c, sup_y[i : i + chunk], reduction="sum")
        return ce_sum, valid_count

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "MiniCPM5ReferenceCausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")
        cfg = MiniCPM5Config.from_model_dir(model_dir)
        with torch.device("meta"):
            model = cls(cfg)

        # Stream shard-by-shard to avoid holding raw_sd + stacked sd simultaneously in Host RAM
        sd: dict[str, torch.Tensor] = {}
        expert_buckets: dict[tuple[int, str], list[torch.Tensor | None]] = {}
        init_hf_keys: list[str] = []
        key_dtypes: dict[str, torch.dtype] = {}
        for fp in st_files:
            shard = load_file(str(fp), device="cpu")
            for k, v in shard.items():
                init_hf_keys.append(k)
                key_dtypes[k] = v.dtype
                parts = k.split(".")
                if (
                    len(parts) == 8
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "mlp"
                    and parts[4] == "experts"
                    and parts[7] == "weight"
                ):
                    layer_idx = int(parts[2])
                    exp_idx = int(parts[5])
                    proj_name = parts[6]
                    bkey = (layer_idx, proj_name)
                    if bkey not in expert_buckets:
                        expert_buckets[bkey] = [None] * cfg.n_routed_experts
                    expert_buckets[bkey][exp_idx] = v if v.dtype == dtype else v.to(dtype=dtype)
                else:
                    if k.endswith("e_score_correction_bias"):
                        sd[k] = v if v.dtype == torch.float32 else v.to(dtype=torch.float32)
                    else:
                        sd[k] = v if v.dtype == dtype else v.to(dtype=dtype)
            del shard

            # Immediately stack any completed expert buckets and release individual slices
            done_keys = [bkey for bkey, lst in expert_buckets.items() if all(t is not None for t in lst)]
            for bkey in done_keys:
                layer_idx, proj_name = bkey
                tensors = expert_buckets.pop(bkey)
                sd[f"model.layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                    [t for t in tensors if t is not None], dim=0
                ).contiguous()

        for (layer_idx, proj_name), tensors in list(expert_buckets.items()):
            assert all(t is not None for t in tensors), f"Missing experts in layer {layer_idx} {proj_name}"
            sd[f"model.layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                [t for t in tensors if t is not None], dim=0
            ).contiguous()
        expert_buckets.clear()

        model._init_hf_keys = sorted(init_hf_keys)
        model._init_key_dtypes = key_dtypes
        missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
        sd.clear()
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.model.rotary_emb.reset_inv_freq(device=torch.device("cpu"))
        return model

    def unpack_to_hf_state_dict(self, full_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        hf_sd: dict[str, torch.Tensor] = {}
        for k, v in full_sd.items():
            parts = k.split(".")
            if (
                len(parts) == 5
                and parts[0] == "model"
                and parts[1] == "layers"
                and parts[3] == "mlp"
                and parts[4].startswith("experts_")
            ):
                layer_idx = int(parts[2])
                proj_name = parts[4][len("experts_") :]
                t_cpu = v.detach().cpu()
                for e in range(t_cpu.shape[0]):
                    hf_k = f"model.layers.{layer_idx}.mlp.experts.{e}.{proj_name}.weight"
                    orig_dt = self._init_key_dtypes.get(hf_k)
                    te = t_cpu[e]
                    if orig_dt is not None and te.dtype != orig_dt:
                        te = te.to(dtype=orig_dt)
                    hf_sd[hf_k] = te.contiguous()
            else:
                t_cpu = v.detach().cpu()
                orig_dt = self._init_key_dtypes.get(k)
                if orig_dt is not None and t_cpu.dtype != orig_dt:
                    t_cpu = t_cpu.to(dtype=orig_dt)
                hf_sd[k] = t_cpu.contiguous()
        return hf_sd

    def export_hf_safetensors(
        self,
        src_model_dir: Path,
        out_dir: Path,
        state_dict_override: dict[str, torch.Tensor],
        max_shard_bytes: int = 4_800_000_000,
    ) -> None:
        """Stream-unpack stacked 3D experts directly into sharded HF safetensors without doubling Host RAM."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
        ):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

        def _iter_hf_tensors():
            for k in sorted(list(state_dict_override.keys())):
                v = state_dict_override.pop(k)
                parts = k.split(".")
                if (
                    len(parts) == 5
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "mlp"
                    and parts[4].startswith("experts_")
                ):
                    layer_idx = int(parts[2])
                    proj_name = parts[4][len("experts_") :]
                    t_cpu = v.detach().cpu()
                    del v
                    for e in range(t_cpu.shape[0]):
                        hf_k = f"model.layers.{layer_idx}.mlp.experts.{e}.{proj_name}.weight"
                        orig_dt = self._init_key_dtypes.get(hf_k)
                        te = t_cpu[e]
                        if orig_dt is not None and te.dtype != orig_dt:
                            te = te.to(dtype=orig_dt)
                        yield hf_k, te.contiguous()
                    del t_cpu
                else:
                    t_cpu = v.detach().cpu()
                    del v
                    orig_dt = self._init_key_dtypes.get(k)
                    if orig_dt is not None and t_cpu.dtype != orig_dt:
                        t_cpu = t_cpu.to(dtype=orig_dt)
                    yield k, t_cpu.contiguous()

        weight_map: dict[str, str] = {}
        cur_shard: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        total_size = 0
        shard_paths: list[tuple[Path, list[str]]] = []

        def _flush_shard(idx: int) -> None:
            tmp_path = out_dir / f".shard_{idx:05d}.safetensors"
            save_file(cur_shard, str(tmp_path))
            shard_paths.append((tmp_path, list(cur_shard.keys())))
            cur_shard.clear()

        for hf_k, t in _iter_hf_tensors():
            nbytes = t.numel() * t.element_size()
            if cur_shard and (cur_bytes + nbytes > max_shard_bytes):
                _flush_shard(len(shard_paths) + 1)
                cur_bytes = 0
            cur_shard[hf_k] = t
            cur_bytes += nbytes
            total_size += nbytes
        if cur_shard:
            _flush_shard(len(shard_paths) + 1)
        gc.collect()

        n_shards = len(shard_paths)
        if n_shards == 1:
            shard_paths[0][0].rename(out_dir / "model.safetensors")
            return

        for idx, (tmp_p, keys) in enumerate(shard_paths, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_p.rename(out_dir / fname)
            for k in keys:
                weight_map[k] = fname

        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2),
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Data Loading & LR Schedule
# ---------------------------------------------------------------------------
def load_steps_data(path: Path) -> dict[int, list[dict[str, Any]]]:
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_step[int(rec["step"])].append(rec)
    return dict(sorted(by_step.items()))


def sample_to_tensors(rec: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, int]:
    ids = rec["input_ids"]
    L = len(ids)
    input_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    labels = torch.full((1, L), -100, dtype=torch.long, device=device)
    sup_raw = 0
    for a, b in rec["target_spans"]:
        labels[0, a:b] = input_ids[0, a:b]
        sup_raw += b - a
    return input_ids, labels, sup_raw


def scheduled_lr(peak_lr: float, horizon: int, step: int) -> float:
    w = max(1, horizon // 10)
    if step <= w:
        factor = step / w
    else:
        factor = (1.0 + math.cos(math.pi * (step - w - 1) / max(1, horizon - w))) / 2.0
    return peak_lr * factor


def get_peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux returns KiB; macOS returns bytes
    return int(ru * 1024) if sys.platform.startswith("linux") else int(ru)


# ---------------------------------------------------------------------------
# Distributed FSDP2 Helpers
# ---------------------------------------------------------------------------
def collate_microbatch(
    recs: list[dict[str, Any]], pad_token_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = len(recs)
    max_len = max(len(r["input_ids"]) for r in recs)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attn_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, r in enumerate(recs):
        ids = r["input_ids"]
        L = len(ids)
        t_ids = torch.tensor(ids, dtype=torch.long)
        input_ids[i, :L] = t_ids
        attn_mask[i, :L] = 1
        for a, b in r["target_spans"]:
            labels[i, a:b] = t_ids[a:b]
    return input_ids.to(device), attn_mask.to(device), labels.to(device)


def wrap_fsdp2_cpu_offload(
    model: nn.Module, is_dist: bool, device: torch.device, gpu_resident_layers: int = 6
) -> nn.Module:
    if not is_dist:
        return model.to(device)
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    offload = CPUOffloadPolicy(pin_memory=True)
    for idx, layer in enumerate(model.model.layers):
        if idx < gpu_resident_layers:
            layer.to(device)
            fully_shard(layer)
        else:
            fully_shard(layer, offload_policy=offload)
        if idx % 4 == 3:
            gc.collect()
    fully_shard(model, offload_policy=offload)
    gc.collect()
    return model


def gather_full_state_dict_rank0(model: nn.Module, rank: int, is_dist: bool) -> dict[str, torch.Tensor] | None:
    if not is_dist:
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    full_sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank != 0:
        return None
    return {k: v.detach().cpu() for k, v in full_sd.items()}


def clip_global_grad_norm(model: nn.Module, max_norm: float, device: torch.device, is_dist: bool) -> float:
    from torch.distributed.tensor import DTensor, Shard

    sharded_sq = 0.0
    replicated_sq = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad
        if isinstance(g, DTensor):
            local = g._local_tensor
            sq = float(local.detach().float().pow(2).sum().item())
            if any(isinstance(pl, Shard) for pl in g.placements):
                sharded_sq += sq
            else:
                replicated_sq += sq
        else:
            replicated_sq += float(g.detach().float().pow(2).sum().item())

    if is_dist:
        t_sq = torch.tensor([sharded_sq], device=device, dtype=torch.float64)
        dist.all_reduce(t_sq, op=dist.ReduceOp.SUM)
        total_sq = float(t_sq[0].item()) + replicated_sq
    else:
        total_sq = sharded_sq + replicated_sq

    total_norm = math.sqrt(max(total_sq, 0.0))
    if math.isfinite(max_norm) and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.mul_(scale)
    return total_norm


# ---------------------------------------------------------------------------
# Main Worker
# ---------------------------------------------------------------------------
def run_worker(args: argparse.Namespace) -> None:
    task_cfg = load_yaml_file(args.task)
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

    seed = int(task_cfg["training"]["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Stage config
    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_steps_data(args.train)
    avail_steps = len(by_step)

    if args.steps is not None:
        num_steps = int(args.steps)
    elif args.stage in pub_stages:
        num_steps = int(pub_stages[args.stage]["steps"])
    else:
        num_steps = avail_steps

    if args.horizon is not None:
        horizon = int(args.horizon)
    elif args.stage in pub_stages:
        horizon = int(pub_stages[args.stage]["horizon"])
    else:
        horizon = num_steps

    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()

    if rank == 0:
        print(f"[init] loading model from {args.model}...", flush=True)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = MiniCPM5ReferenceCausalLM.from_hf_safetensors(args.model, dtype=dtype)
    if rank == 0:
        print(f"[init] wrapping FSDP2 (gpu_layers={args.gpu_layers}, loaded in {time.perf_counter() - t_load0:.1f}s)...", flush=True)
    model = wrap_fsdp2_cpu_offload(base_model, is_dist=is_dist, device=device, gpu_resident_layers=args.gpu_layers)
    model.train()

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    # Separate GPU-resident params and CPU-offloaded params so each uses optimal zero-bloat AdamW
    gpu_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2 and p.device.type == "cuda"]
    gpu_nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2 and p.device.type == "cuda"]
    cpu_decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2 and p.device.type != "cuda"]
    cpu_nodecay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2 and p.device.type != "cuda"]

    optimizers: list[torch.optim.Optimizer] = []
    if gpu_decay or gpu_nodecay:
        optimizers.append(
            torch.optim.AdamW(
                [
                    {"params": gpu_decay, "weight_decay": wd},
                    {"params": gpu_nodecay, "weight_decay": 0.0},
                ],
                lr=peak_lr,
                betas=betas,
                eps=eps,
                foreach=False,
                fused=(device.type == "cuda"),
            )
        )
    if cpu_decay or cpu_nodecay:
        optimizers.append(
            torch.optim.AdamW(
                [
                    {"params": cpu_decay, "weight_decay": wd},
                    {"params": cpu_nodecay, "weight_decay": 0.0},
                ],
                lr=peak_lr,
                betas=betas,
                eps=eps,
                foreach=False,
            )
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if is_dist:
        dist.barrier()
    load_seconds = time.perf_counter() - t_load0
    if rank == 0:
        print(f"[init] ready in {load_seconds:.2f}s (steps={num_steps}, horizon={horizon})", flush=True)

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
        gbs = len(recs)
        if gbs % world_size != 0:
            raise ValueError(f"Step {step}: gbs={gbs} not divisible by world_size={world_size}")

        step_tokens = sum(len(r["input_ids"]) for r in recs)
        # Exact global shifted supervised count across all samples in this step
        global_sup = sum(sum(b - max(a, 1) for a, b in r["target_spans"]) for r in recs)
        step_sup_manifest = sum(sum(b - a for a, b in r["target_spans"]) for r in recs)

        per_rank = gbs // world_size
        local_recs = recs[rank * per_rank : (rank + 1) * per_rank]

        lr = scheduled_lr(peak_lr, horizon, step)
        for opt in optimizers:
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)

        # Pair samples by similar length into microbatches of size mbs (exact mathematical equivalence)
        local_sorted = sorted(local_recs, key=lambda r: len(r["input_ids"]))
        mbs = max(1, min(args.mbs, len(local_sorted)))
        microbatches = [local_sorted[i : i + mbs] for i in range(0, len(local_sorted), mbs)]

        t_step0 = time.perf_counter()
        local_ce_sum = 0.0
        pad_id = base_model.cfg.pad_token_id
        for mb_idx, mb in enumerate(microbatches):
            input_ids, attn_mask, labels = collate_microbatch(mb, pad_token_id=pad_id, device=device)
            ce_sum, _ = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
            # Scale by world_size / global_sup so FSDP2's AVG all-reduce yields exact global mean gradient
            loss_bw = ce_sum * (float(world_size) / float(global_sup))
            loss_bw.backward()
            local_ce_sum += float(ce_sum.detach().item())
        t_fb = time.perf_counter() - t_step0

        if is_dist:
            t_ce = torch.tensor([local_ce_sum], device=device, dtype=torch.float64)
            dist.all_reduce(t_ce, op=dist.ReduceOp.SUM)
            global_ce_sum = float(t_ce[0].item())
        else:
            global_ce_sum = local_ce_sum

        step_loss = global_ce_sum / float(global_sup)
        t_opt0 = time.perf_counter()
        grad_norm = clip_global_grad_norm(model, max_grad_norm, device=device, is_dist=is_dist)
        for opt in optimizers:
            opt.step()
        t_opt = time.perf_counter() - t_opt0

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if is_dist:
            dist.barrier()

        # Timing boundaries (start AFTER skip_timing step completes)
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
                f"[step {step:3d}/{num_steps}] tokens={step_tokens} sup={step_sup_manifest} "
                f"lr={lr:.3e} loss={step_loss:.6f} gn={grad_norm:.6f} (fb={t_fb:.1f}s opt={t_opt:.1f}s)",
                flush=True,
            )

        # On-demand checkpoint export (pause timing during export)
        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_exp0 = time.perf_counter()
            full_sd = gather_full_state_dict_rank0(model, rank=rank, is_dist=is_dist)
            if rank == 0 and full_sd is not None:
                base_model.export_hf_safetensors(
                    args.model, args.output / "checkpoints" / f"step_{step}", state_dict_override=full_sd
                )
                print(
                    f"[ckpt] exported step_{step} in {time.perf_counter() - t_exp0:.1f}s",
                    flush=True,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if is_dist:
                dist.barrier()
            export_seconds += time.perf_counter() - t_exp0
            if timing_active:
                seg_start = time.perf_counter()

    # Final checkpoint export for public / final stages (or if requested)
    if args.stage in ("public", "final") and not args.no_final_checkpoint:
        t_exp0 = time.perf_counter()
        full_sd = gather_full_state_dict_rank0(model, rank=rank, is_dist=is_dist)
        if rank == 0 and full_sd is not None:
            base_model.export_hf_safetensors(
                args.model, args.output / "checkpoints" / "final", state_dict_override=full_sd
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if is_dist:
            dist.barrier()
        export_seconds += time.perf_counter() - t_exp0

    # Gather per-device peak VRAM and max host RSS across ranks
    local_vram = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    local_rss = get_peak_rss_bytes()
    if is_dist:
        vram_list = [0] * world_size
        rss_list = [0] * world_size
        dist.all_gather_object(vram_list, local_vram)
        dist.all_gather_object(rss_list, local_rss)
        peak_vram_bytes = [int(x) for x in vram_list]
        # Sum RSS across worker ranks on same host (approximate total host memory footprint)
        peak_rss_bytes = int(sum(rss_list))
    else:
        peak_vram_bytes = [local_vram]
        peak_rss_bytes = local_rss

    wall_seconds = time.perf_counter() - t_wall0
    if rank == 0:
        run_meta = {
            "task": task_cfg["id"],
            "stage": args.stage,
            "steps": num_steps,
            "wall_seconds": round(wall_seconds, 4),
            "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
            "load_seconds": round(load_seconds, 4),
            "compile_init_seconds": 0.0,
            "checkpoint_export_seconds": round(export_seconds, 4),
            "peak_vram_bytes": peak_vram_bytes,
            "peak_rss_bytes": peak_rss_bytes,
            "precision": "W-BF16/A-BF16/G-BF16/O-BF16",
            "backend": "PyTorch_FSDP2_CPUOffload_GroupedMM_Ref",
        }
        (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")

    if is_dist and dist.is_initialized():
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "public", "final"], required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    p.add_argument("--mbs", type=int, default=2, help="Micro-batch size per rank")
    p.add_argument("--gpu-layers", type=int, default=6, help="Layers kept resident on GPU VRAM")
    p.add_argument("--nproc", type=int, default=None, help="Override auto-launched torchrun process count")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Auto-launch multi-GPU torchrun if invoked directly without RANK/WORLD_SIZE
    if "RANK" not in os.environ:
        task_cfg = load_yaml_file(args.task)
        nproc = args.nproc or int(task_cfg["environment"]["accelerator"]["count"])
        cpu_cores = int(task_cfg.get("environment", {}).get("host", {}).get("cpu_cores", 16))
        if nproc > 1 and torch.cuda.is_available() and torch.cuda.device_count() >= nproc:
            env = os.environ.copy()
            env.setdefault("OMP_NUM_THREADS", str(max(1, cpu_cores // nproc)))
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={nproc}",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
            subprocess.run(cmd, check=True, env=env)
            return
    run_worker(args)


if __name__ == "__main__":
    main()
