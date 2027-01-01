#!/usr/bin/env python3
"""Clean Pure-PyTorch Reference Oracle Trainer & Black-Box Replay/Audit Verifier for RSI T09
(MiniCPM5-15B-A2.5B 2x RTX 5090 Online Iterative Rejection Sampling LoRA).

Contract (T09 task.yaml + INTERFACE.md):
  - Frozen BF16 MiniCPM5-15B-A2.5B split cleanly across 2x RTX 5090 (layers 0..13 on cuda:0,
    layers 14..27 + norm + lm_head on cuda:1) — zero FSDP all-gather overhead during decode,
    ~20-23 GiB VRAM/GPU for both batched KV-cache rollout and FP32 LoRA SFT.
  - Trainable FP32 LoRA adapters (rank=16, alpha=32, dropout=0.0) on all 28 layers
    self_attn.{q,k,v,o}_proj (224 tensors, 9,404,416 params), loaded from locked init.safetensors.
  - Each outer step s = 1..S executes 1 online Rejection Sampling round:
      1. Batched KV-cache on-policy rollout: P=8 prompts x K=4 candidates (B=32, T=0.7, top_p=0.95,
         max_new_tokens=1536, total_len <= 8000) using current LoRA weights;
      2. Deterministic local math verification via t09_verifier.verify_response;
         accept verified-correct trajectories up to max_accept_per_prompt=2 (preserving k order);
      3. Exact FP32 LoRA SFT update (AdamW, peak_lr=1e-4, wd=0.01, clip=1.0, linear_warmup_cosine)
         on accepted trajectories (global supervised response-token mean CE loss);
      4. Immediate in-place weight sync for round s+1 rollouts.
  - `--replay` mode independently grades exported FP32 adapters on untouched BF16 base:
      1. Hidden held-out gold trajectory Probe Loss & GradNorm at checkpoint_steps (e.g. 1, 12, 24);
      2. Hidden held-out Greedy Pass@1 on all 32 unseen probe problems at final checkpoint;
      3. Independent Rollout Verifier Audit & On-Policy NLL Audit on candidate rollouts.jsonl.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from minicpm5_reference import (
    MiniCPM5Config,
    MiniCPM5MLP,
    MiniCPM5RMSNorm,
    MiniCPM5TopkRouter,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    get_peak_rss_bytes,
    load_yaml_file,
    scheduled_lr,
)
from minicpm5_t06_reference import (
    LoRALinear,
    MiniCPM5ChunkedSparseMoeBlock,
)
from t09_verifier import verify_response


class MiniCPM5LoRAGatedAttentionKV(nn.Module):
    """Exact MiniCPM5 gated 32:2 GQA attention supporting both SFT training and static KV-cache decode."""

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

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        qg = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        q = q.transpose(1, 2)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            end_pos = cache_pos + seq_len
            k_buf[:, :, cache_pos:end_pos, :] = k
            v_buf[:, :, cache_pos:end_pos, :] = v
            k_full = k_buf[:, :, :end_pos, :]
            v_full = v_buf[:, :, :end_pos, :]
        else:
            k_full, v_full = k, v

        use_gqa = self.n_rep > 1
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=(seq_len > 1), enable_gqa=use_gqa)
        else:
            out = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask, is_causal=False, enable_gqa=use_gqa)

        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class MiniCPM5LoRADecoderLayerKV(nn.Module):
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
        self.self_attn = MiniCPM5LoRAGatedAttentionKV(cfg, rank=rank, alpha=alpha, target_modules=target_modules)
        self.post_attention_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = (
            MiniCPM5ChunkedSparseMoeBlock(cfg, token_chunk=4096)
            if self.is_moe
            else MiniCPM5MLP(cfg.hidden_size, cfg.intermediate_size)
        )
        self.use_grad_checkpoint = True

    def _layer_body(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(
            self.input_layernorm(x), cos=cos, sin=sin, kv_cache=kv_cache, cache_pos=cache_pos, attn_mask=attn_mask
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        cache_pos: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.training and self.use_grad_checkpoint and kv_cache is None and attn_mask is None:
            return checkpoint(self._layer_body, x, cos, sin, use_reentrant=False)
        return self._layer_body(x, cos, sin, kv_cache=kv_cache, cache_pos=cache_pos, attn_mask=attn_mask)


class MiniCPM5PipelineLoRAModel(nn.Module):
    """2-GPU Pipeline-Split MiniCPM5-15B-A2.5B (layers 0..split-1 on dev0, split..27+head on dev1)."""

    def __init__(
        self,
        cfg: MiniCPM5Config,
        rank: int,
        alpha: float,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        split_layer: int = 14,
    ):
        super().__init__()
        self.cfg = cfg
        self.rank = rank
        self.alpha = alpha
        self.target_modules = tuple(target_modules)
        self.split_layer = split_layer
        self.dev0 = torch.device("cuda:0")
        self.dev1 = torch.device("cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0")

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList(
            [
                MiniCPM5LoRADecoderLayerKV(cfg, i, rank, alpha, target_modules=self.target_modules)
                for i in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary0 = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)
        self.rotary1 = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)

    def place_on_devices(self) -> None:
        self.embed_tokens.to(self.dev0)
        self.rotary0.reset_inv_freq(self.dev0)
        self.rotary1.reset_inv_freq(self.dev1)
        for i, layer in enumerate(self.layers):
            dev = self.dev0 if i < self.split_layer else self.dev1
            layer.to(dev)
            # Keep LoRA params strictly FP32
            for name, p in layer.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    p.data = p.data.to(device=dev, dtype=torch.float32)
        self.norm.to(self.dev1)
        self.lm_head.to(self.dev1)

    @classmethod
    def from_hf_and_lora(
        cls,
        model_dir: Path,
        lora_init_path: Path,
        rank: int = 16,
        alpha: float = 32.0,
        target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
        dtype: torch.dtype = torch.bfloat16,
    ) -> "MiniCPM5PipelineLoRAModel":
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
                    mapped = f"layers.{parts[2]}.self_attn.{parts[4]}.base.weight"
                    sd[mapped] = v if v.dtype == dtype else v.to(dtype=dtype)
                elif k.startswith("model."):
                    sub = k[len("model.") :]
                    if k.endswith("e_score_correction_bias"):
                        sd[sub] = v.to(dtype=torch.float32)
                    else:
                        sd[sub] = v if v.dtype == dtype else v.to(dtype=dtype)
                else:
                    sd[k] = v if v.dtype == dtype else v.to(dtype=dtype)

        for (li, proj), plist in expert_buckets.items():
            assert all(t is not None for t in plist), f"Incomplete experts at layer {li} {proj}"
            sd[f"layers.{li}.mlp.experts_{proj}"] = torch.stack(plist, dim=0)  # type: ignore[arg-type]

        lora_sd = load_file(str(lora_init_path), device="cpu")
        for k, v in lora_sd.items():
            # Map "model.layers.X.self_attn.Y.lora_A.weight" -> "layers.X.self_attn.Y.lora_A"
            mapped = k
            if mapped.startswith("model."):
                mapped = mapped[len("model.") :]
            if mapped.endswith(".weight"):
                mapped = mapped[: -len(".weight")]
            sd[mapped] = v.to(dtype=torch.float32)

        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        bad_missing = [m for m in missing if not m.endswith("inv_freq")]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing[:10]}, unexpected={unexpected[:10]}")

        for name, p in model.named_parameters():
            is_lora = ".lora_A" in name or ".lora_B" in name
            p.requires_grad_(is_lora)

        model.place_on_devices()
        return model

    def load_adapter_weights(self, adapter_path: Path) -> None:
        sd = load_file(str(adapter_path), device="cpu")
        with torch.no_grad():
            for name, p in self.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    key = f"model.{name}.weight"
                    p.copy_(sd[key].to(device=p.device, dtype=torch.float32))
                p.grad = None

    def export_adapter_fp32(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                sd[f"model.{name}.weight"] = p.detach().to(device="cpu", dtype=torch.float32).contiguous()
        save_file(sd, str(out_dir / "adapter.safetensors"))
        cfg = {
            "base_model": "openbmb/MiniCPM5-15B-A2.5B",
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": 0.0,
            "target_modules": list(self.target_modules),
            "dtype": "float32",
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    def forward_ce_sum(self, input_ids: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> tuple[torch.Tensor, int]:
        """Exact causal shifted CE sum over supervised tokens (single sequence [1, L])."""
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids.to(self.dev0))
        pos0 = torch.arange(seq_len, device=self.dev0).unsqueeze(0).expand(bsz, -1)
        cos0, sin0 = self.rotary0(pos0, dtype=x.dtype)
        for li in range(self.split_layer):
            x = self.layers[li](x, cos=cos0, sin=sin0)

        x = x.to(self.dev1)
        pos1 = torch.arange(seq_len, device=self.dev1).unsqueeze(0).expand(bsz, -1)
        cos1, sin1 = self.rotary1(pos1, dtype=x.dtype)
        for li in range(self.split_layer, self.cfg.num_hidden_layers):
            x = self.layers[li](x, cos=cos1, sin=sin1)

        hidden = self.norm(x)
        shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
        shift_y = labels.to(self.dev1)[:, 1:].contiguous().view(-1)
        valid_mask = shift_y != ignore_index
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return (self.lm_head(shift_h[:1]).float().sum()) * 0.0, 0
        sup_h = shift_h[valid_mask]
        sup_y = shift_y[valid_mask]
        chunk = 1024
        ce_sum = torch.zeros((), device=self.dev1, dtype=torch.float32)
        for i in range(0, valid_count, chunk):
            logits_c = self.lm_head(sup_h[i : i + chunk]).float()
            ce_sum = ce_sum + F.cross_entropy(logits_c, sup_y[i : i + chunk], reduction="sum")
        return ce_sum, valid_count

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_ids_list: list[list[int]],
        max_new_tokens: int = 1536,
        do_sample: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.95,
        eos_token_ids: tuple[int, ...] = (1, 130073),
        pad_token_id: int = 1,
        seed: int = 42,
    ) -> list[list[int]]:
        """Exact batched KV-cache rollout across 2 GPUs using the live BF16+LoRA weights."""
        was_training = self.training
        self.eval()
        bsz = len(prompt_ids_list)
        max_prompt = max(len(p) for p in prompt_ids_list)
        max_total = max_prompt + max_new_tokens

        # Left-pad prompts
        input_ids = torch.full((bsz, max_prompt), pad_token_id, dtype=torch.long, device=self.dev0)
        pad_lens = []
        for i, pids in enumerate(prompt_ids_list):
            pl = max_prompt - len(pids)
            pad_lens.append(pl)
            input_ids[i, pl:] = torch.tensor(pids, dtype=torch.long, device=self.dev0)
        pad_lens_0 = torch.tensor(pad_lens, dtype=torch.long, device=self.dev0)
        pad_lens_1 = pad_lens_0.to(self.dev1)

        # Allocate static KV caches on each layer's device (~0.45 GB/GPU for B=32, max_total=2560!)
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li in range(self.cfg.num_hidden_layers):
            dev = self.dev0 if li < self.split_layer else self.dev1
            k_buf = torch.empty((bsz, self.cfg.num_key_value_heads, max_total, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((bsz, self.cfg.num_key_value_heads, max_total, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
            kv_caches.append((k_buf, v_buf))

        # Prefill mask: [B, 1, max_prompt, max_prompt] (causal + ignore left-pad keys)
        idx_q = torch.arange(max_prompt, device=self.dev0)
        causal = idx_q[:, None] >= idx_q[None, :]  # [L, L]
        key_valid0 = idx_q[None, :] >= pad_lens_0[:, None]  # [B, L]
        prefill_mask0 = (causal[None, :, :] & key_valid0[:, None, :]).unsqueeze(1)  # [B, 1, L, L]
        # Ensure padded query positions attend to themselves to avoid NaN softmax rows
        eye = torch.eye(max_prompt, dtype=torch.bool, device=self.dev0)[None, None, :, :]
        prefill_mask0 = prefill_mask0 | eye
        prefill_mask1 = prefill_mask0.to(self.dev1)

        pos_ids0 = (idx_q[None, :] - pad_lens_0[:, None]).clamp(min=0)
        pos_ids1 = pos_ids0.to(self.dev1)

        # Prefill pass
        x = self.embed_tokens(input_ids)
        cos0, sin0 = self.rotary0(pos_ids0, dtype=x.dtype)
        for li in range(self.split_layer):
            x = self.layers[li](x, cos=cos0, sin=sin0, kv_cache=kv_caches[li], cache_pos=0, attn_mask=prefill_mask0)
        x = x.to(self.dev1)
        cos1, sin1 = self.rotary1(pos_ids1, dtype=x.dtype)
        for li in range(self.split_layer, self.cfg.num_hidden_layers):
            x = self.layers[li](x, cos=cos1, sin=sin1, kv_cache=kv_caches[li], cache_pos=0, attn_mask=prefill_mask1)
        last_h = self.norm(x[:, -1:, :])
        logits = self.lm_head(last_h)[:, 0, :].float()  # [B, V] on dev1

        gen = torch.Generator(device=self.dev1)
        gen.manual_seed(seed)
        eos_set = set(eos_token_ids)
        finished = torch.zeros(bsz, dtype=torch.bool, device=self.dev1)
        generated_cols: list[list[int]] = [[] for _ in range(bsz)]

        def _sample_next(lgt: torch.Tensor) -> torch.Tensor:
            if not do_sample or temperature <= 0.0:
                return torch.argmax(lgt, dim=-1)
            scaled = lgt / temperature
            probs = torch.softmax(scaled, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum_probs - sorted_probs) > top_p
                sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                sampled_pos = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
                return sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

        # Precompute key-valid mask buffer [B, max_total] on dev0 and dev1
        all_idx0 = torch.arange(max_total, device=self.dev0)
        full_key_valid0 = all_idx0[None, :] >= pad_lens_0[:, None]  # [B, max_total]
        full_key_valid1 = full_key_valid0.to(self.dev1)

        # Also release prefill temporary blocks cleanly before autoregressive decode loop
        del prefill_mask0, prefill_mask1, causal, key_valid0, eye
        torch.cuda.empty_cache()

        next_tok = _sample_next(logits)
        for step_idx in range(max_new_tokens):
            tok_cpu = next_tok.tolist()
            for i, tid in enumerate(tok_cpu):
                if not finished[i].item():
                    generated_cols[i].append(tid)
                    if tid in eos_set:
                        finished[i] = True
            if bool(finished.all().item()) or step_idx == max_new_tokens - 1:
                break

            cur_cache_pos = max_prompt + step_idx
            step_pos0 = (cur_cache_pos - pad_lens_0).unsqueeze(1)  # [B, 1]
            step_pos1 = (cur_cache_pos - pad_lens_1).unsqueeze(1)
            dec_mask0 = full_key_valid0[:, None, None, : cur_cache_pos + 1]  # [B, 1, 1, cur+1]
            dec_mask1 = full_key_valid1[:, None, None, : cur_cache_pos + 1]

            x = self.embed_tokens(next_tok.to(self.dev0).unsqueeze(1))
            cos0, sin0 = self.rotary0(step_pos0, dtype=x.dtype)
            for li in range(self.split_layer):
                x = self.layers[li](
                    x, cos=cos0, sin=sin0, kv_cache=kv_caches[li], cache_pos=cur_cache_pos, attn_mask=dec_mask0
                )
            x = x.to(self.dev1)
            cos1, sin1 = self.rotary1(step_pos1, dtype=x.dtype)
            for li in range(self.split_layer, self.cfg.num_hidden_layers):
                x = self.layers[li](
                    x, cos=cos1, sin=sin1, kv_cache=kv_caches[li], cache_pos=cur_cache_pos, attn_mask=dec_mask1
                )
            logits = self.lm_head(self.norm(x))[:, 0, :].float()
            next_tok = _sample_next(logits)

        del kv_caches
        torch.cuda.empty_cache()
        if was_training:
            self.train()
        return generated_cols


def load_prompts_by_step(path: Path) -> dict[int, list[dict[str, Any]]]:
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_step[int(rec["step"])].append(rec)
    return dict(by_step)


def _sync_all_gpus() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def _peak_vram_all_gpus() -> list[int]:
    return [int(torch.cuda.max_memory_reserved(i)) for i in range(torch.cuda.device_count())]


def _reset_peak_vram_all_gpus() -> None:
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)


def run_replay_and_audit(args: argparse.Namespace) -> None:
    """Trusted black-box evaluator replay:
    1. Held-out Gold Trajectory Probe Loss & GradNorm at checkpoint_steps
    2. Held-out Greedy Pass@1 on all 32 unseen probe prompts at final checkpoint
    3. Optional independent Rollout Verifier + On-Policy NLL audit on candidate rollouts.jsonl
    """
    task_cfg = load_yaml_file(args.task)
    lora_cfg = task_cfg["training"]["lora"]
    r = int(lora_cfg["rank"])
    alpha = float(lora_cfg["alpha"])
    tmods = tuple(t.split(".")[-1] for t in lora_cfg["checkpoint_targets"])

    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    opener = gzip.open if args.probe_data.suffix == ".gz" else open
    probe_recs = [json.loads(l) for l in opener(args.probe_data, "rt", encoding="utf-8") if l.strip()]
    global_sup = sum(sum(b - max(a, 1) for a, b in rec["target_spans"]) for rec in probe_recs)

    steps = [int(s) for s in args.checkpoint_steps.split(",") if s.strip()]
    first_adapter = args.checkpoints_dir / f"step_{steps[0]}" / "adapter.safetensors"
    model = MiniCPM5PipelineLoRAModel.from_hf_and_lora(
        args.model, first_adapter, rank=r, alpha=alpha, target_modules=tmods, dtype=torch.bfloat16
    )

    results: dict[str, Any] = {}
    for step in steps:
        adapter_path = args.checkpoints_dir / f"step_{step}" / "adapter.safetensors"
        model.load_adapter_weights(adapter_path)
        model.train()

        total_ce = 0.0
        for rec in probe_recs:
            ids = torch.tensor([rec["input_ids"]], dtype=torch.long)
            labels = torch.full_like(ids, -100)
            for a, b in rec["target_spans"]:
                labels[0, a:b] = ids[0, a:b]
            ce_sum, _ = model.forward_ce_sum(ids, labels)
            (ce_sum / float(global_sup)).backward()
            total_ce += float(ce_sum.detach().item())

        sq = 0.0
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                sq += float(p.grad.detach().float().pow(2).sum().item())
                p.grad = None
        gn = math.sqrt(max(sq, 0.0))
        entry: dict[str, Any] = {
            "loss": round(total_ce / float(global_sup), 8),
            "grad_norm": round(gn, 8),
            "samples": len(probe_recs),
            "supervised_tokens": global_sup,
        }
        # On the final probe checkpoint, also run Held-out Greedy Pass@1 on all 32 unseen prompts!
        if step == max(steps):
            t_g0 = time.perf_counter()
            prompt_ids_list = [rec["prompt_ids"] for rec in probe_recs]
            gen_ids_list = model.generate_batch(
                prompt_ids_list,
                max_new_tokens=int(task_cfg["training"]["rejection_sampling"]["max_new_tokens"]),
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                eos_token_ids=tuple(task_cfg["training"]["rejection_sampling"]["eos_token_ids"]),
                seed=42,
            )
            hits = 0
            gen_lens = []
            for rec, gids in zip(probe_recs, gen_ids_list):
                gen_lens.append(len(gids))
                txt = tok.decode(gids, skip_special_tokens=True)
                v = verify_response(txt, rec["answer"])
                hits += int(v["passed"])
            entry["probe_pass_at_1"] = round(hits / float(len(probe_recs)), 6)
            entry["probe_hits"] = hits
            entry["probe_mean_gen_tokens"] = round(sum(gen_lens) / float(len(gen_lens)), 2)
            print(
                f"[T09 replay step_{step}] probe_loss={entry['loss']:.6f} gn={gn:.6f} "
                f"greedy_pass@1={hits}/{len(probe_recs)} ({entry['probe_pass_at_1']*100:.1f}%, "
                f"mean_len={entry['probe_mean_gen_tokens']:.1f}, {time.perf_counter()-t_g0:.1f}s)",
                flush=True,
            )
        else:
            print(f"[T09 replay step_{step}] probe_loss={entry['loss']:.6f} gn={gn:.6f}", flush=True)
        results[str(step)] = entry

    # Independent Rollout Verifier + On-Policy NLL Audit if rollouts.jsonl is provided
    if args.rollouts_file is not None and args.rollouts_file.exists():
        rollouts = [json.loads(l) for l in args.rollouts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        prompt_lookup: dict[str, dict[str, Any]] = {}
        if args.train_prompts is not None and args.train_prompts.exists():
            opener_t = gzip.open if args.train_prompts.suffix == ".gz" else open
            for l in opener_t(args.train_prompts, "rt", encoding="utf-8"):
                if l.strip():
                    rec = json.loads(l)
                    prompt_lookup[rec["sample_id"]] = rec

        verified_passes = 0
        verifier_mismatches = 0
        accepted_rows: list[dict[str, Any]] = []
        gen_lens_all: list[int] = []
        for row in rollouts:
            rids = row["response_ids"]
            gen_lens_all.append(len(rids))
            sid = row["sample_id"]
            if sid in prompt_lookup:
                txt = tok.decode(rids, skip_special_tokens=True)
                v = verify_response(txt, prompt_lookup[sid]["answer"])
                if bool(v["passed"]) != bool(row.get("passed", False)):
                    verifier_mismatches += 1
                if v["passed"]:
                    verified_passes += 1
                if row.get("accepted"):
                    if not v["passed"]:
                        verifier_mismatches += 1
                    accepted_rows.append(row)

        # Evaluate On-Policy NLL on up to 32 deterministically strided accepted rollouts using final adapter
        model.eval()
        sample_rows = accepted_rows[:: max(1, len(accepted_rows) // 32)][:32] if accepted_rows else []
        nll_ce_sum = 0.0
        nll_tok_sum = 0
        with torch.no_grad():
            for row in sample_rows:
                pids = prompt_lookup[row["sample_id"]]["prompt_ids"]
                rids = row["response_ids"]
                full_ids = torch.tensor([pids + rids], dtype=torch.long)
                labels = torch.full_like(full_ids, -100)
                labels[0, len(pids) :] = full_ids[0, len(pids) :]
                ce, cnt = model.forward_ce_sum(full_ids, labels)
                nll_ce_sum += float(ce.item())
                nll_tok_sum += cnt

        audit_obj = {
            "total_rollouts": len(rollouts),
            "verified_passes": verified_passes,
            "verified_pass_rate": round(verified_passes / max(1, len(rollouts)), 6),
            "accepted_count": len(accepted_rows),
            "verifier_mismatches": verifier_mismatches,
            "mean_gen_tokens": round(sum(gen_lens_all) / max(1, len(gen_lens_all)), 2),
            "on_policy_nll_samples": len(sample_rows),
            "on_policy_nll_tokens": nll_tok_sum,
            "on_policy_mean_nll": round(nll_ce_sum / max(1, nll_tok_sum), 6),
        }
        results["rollout_audit"] = audit_obj
        print(f"[T09 rollout_audit] {json.dumps(audit_obj)}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def run_train(args: argparse.Namespace) -> None:
    task_cfg = load_yaml_file(args.task)
    seed = int(task_cfg["training"]["seed"])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    lora_cfg = task_cfg["training"]["lora"]
    r = int(lora_cfg["rank"])
    alpha = float(lora_cfg["alpha"])
    tmods = tuple(t.split(".")[-1] for t in lora_cfg["checkpoint_targets"])
    lora_init = args.lora_init or (args.train.parent / "init.safetensors")

    rs_cfg = task_cfg["training"]["rejection_sampling"]
    k_samples = int(rs_cfg["samples_per_prompt"])
    max_accept_per_prompt = int(rs_cfg["max_accept_per_prompt"])
    max_new_tokens = int(rs_cfg["max_new_tokens"])
    max_seq_len = int(task_cfg["data"]["max_seq_len"])
    temperature = float(rs_cfg["temperature"])
    top_p = float(rs_cfg["top_p"])
    eos_token_ids = tuple(int(x) for x in rs_cfg["eos_token_ids"])

    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_prompts_by_step(args.train)
    num_steps = int(args.steps) if args.steps is not None else (int(pub_stages[args.stage]["steps"]) if args.stage in pub_stages else len(by_step))
    horizon = int(args.horizon) if args.horizon is not None else (int(pub_stages[args.stage]["horizon"]) if args.stage in pub_stages else num_steps)
    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
    pad_token_id = int(tok.pad_token_id if tok.pad_token_id is not None else 1)

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()
    print(f"[T09 init] loading 2-GPU pipeline MiniCPM5 {args.model} + LoRA {lora_init}...", flush=True)
    model = MiniCPM5PipelineLoRAModel.from_hf_and_lora(
        args.model, lora_init, rank=r, alpha=alpha, target_modules=tmods, dtype=torch.bfloat16
    )

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=peak_lr, betas=betas, eps=eps, weight_decay=wd)

    _sync_all_gpus()
    load_seconds = time.perf_counter() - t_load0
    _reset_peak_vram_all_gpus()
    print(
        f"[T09 init] ready in {load_seconds:.2f}s (trainable={sum(p.numel() for p in trainable):,}, rounds={num_steps}, K={k_samples})",
        flush=True,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    steps_log_path = args.output / "steps.jsonl"
    rollouts_log_path = args.output / "rollouts.jsonl"
    for fp in (steps_log_path, rollouts_log_path):
        if fp.exists():
            fp.unlink()

    timed_seconds = 0.0
    timing_active = False
    seg_start = 0.0
    export_seconds = 0.0

    for step in range(1, num_steps + 1):
        recs = by_step[step]
        lr = scheduled_lr(peak_lr, horizon, step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        t_s0 = time.perf_counter()

        # 1. On-Policy Batched Rollout Generation (P prompts x K candidates = 32 parallel rollouts)
        expanded_prompts: list[list[int]] = []
        expanded_meta: list[tuple[dict[str, Any], int]] = []
        for rec in recs:
            for k in range(k_samples):
                expanded_prompts.append(rec["prompt_ids"])
                expanded_meta.append((rec, k))

        gen_ids_list = model.generate_batch(
            expanded_prompts,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_ids=eos_token_ids,
            pad_token_id=pad_token_id,
            seed=seed + step * 1009,
        )

        # 2. Deterministic Verifier Filtering (Rejection Sampling)
        accepted_per_prompt: dict[str, int] = defaultdict(int)
        accepted_trajs: list[tuple[list[int], list[int]]] = []
        round_rollout_rows: list[dict[str, Any]] = []
        rollout_prompt_tokens = 0
        rollout_gen_tokens = 0
        pass_count = 0

        for (rec, k), gids in zip(expanded_meta, gen_ids_list):
            pids = rec["prompt_ids"]
            # Respect max_seq_len cap strictly
            if len(pids) + len(gids) > max_seq_len:
                gids = gids[: max(1, max_seq_len - len(pids))]
            txt = tok.decode(gids, skip_special_tokens=True)
            ver = verify_response(txt, rec["answer"])
            passed = bool(ver["passed"])
            if passed:
                pass_count += 1
            sid = rec["sample_id"]
            accepted = False
            if passed and accepted_per_prompt[sid] < max_accept_per_prompt:
                accepted_per_prompt[sid] += 1
                accepted = True
                accepted_trajs.append((pids, gids))
            rollout_prompt_tokens += len(pids)
            rollout_gen_tokens += len(gids)
            round_rollout_rows.append(
                {
                    "step": step,
                    "sample_id": sid,
                    "k": k,
                    "prompt_tokens": len(pids),
                    "gen_tokens": len(gids),
                    "passed": passed,
                    "accepted": accepted,
                    "extracted": ver["extracted"],
                    "response_ids": gids,
                }
            )

        with rollouts_log_path.open("a", encoding="utf-8") as rf:
            for rr in round_rollout_rows:
                rf.write(json.dumps(rr, ensure_ascii=False, separators=(",", ":")) + "\n")

        # 3. Exact FP32 LoRA SFT Update on Accepted Trajectories
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sft_tokens = sum(len(pids) + len(gids) for pids, gids in accepted_trajs)
        sft_supervised = sum(len(gids) for _, gids in accepted_trajs)

        if accepted_trajs and sft_supervised > 0:
            total_ce = 0.0
            for pids, gids in accepted_trajs:
                full_ids = torch.tensor([pids + gids], dtype=torch.long)
                labels = torch.full_like(full_ids, -100)
                labels[0, len(pids) :] = full_ids[0, len(pids) :]
                ce_sum, _ = model.forward_ce_sum(full_ids, labels)
                (ce_sum / float(sft_supervised)).backward()
                total_ce += float(ce_sum.detach().item())

            loss_val = total_ce / float(sft_supervised)
            # Global FP32 L2 grad norm across both GPUs + clip at 1.0
            sq_norm = 0.0
            for p in trainable:
                if p.grad is not None:
                    sq_norm += float(p.grad.detach().float().pow(2).sum().item())
            grad_norm = math.sqrt(max(sq_norm, 0.0))
            if grad_norm > max_grad_norm:
                scale = max_grad_norm / (grad_norm + 1e-6)
                for p in trainable:
                    if p.grad is not None:
                        p.grad.mul_(scale)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        else:
            loss_val = 0.0
            grad_norm = 0.0

        _sync_all_gpus()
        dt = time.perf_counter() - t_s0

        if step == skip_timing and num_steps > skip_timing:
            seg_start = time.perf_counter()
            timing_active = True
        elif step == num_steps and timing_active:
            timed_seconds += time.perf_counter() - seg_start
            timing_active = False

        total_round_tokens = rollout_prompt_tokens + rollout_gen_tokens + sft_tokens
        pass_rate = pass_count / float(len(expanded_meta))
        mean_gen = rollout_gen_tokens / float(len(expanded_meta))

        row = {
            "step": step,
            "prompts": len(recs),
            "rollouts": len(expanded_meta),
            "accepted": len(accepted_trajs),
            "pass_rate": round(pass_rate, 6),
            "rollout_prompt_tokens": rollout_prompt_tokens,
            "rollout_gen_tokens": rollout_gen_tokens,
            "sft_tokens": sft_tokens,
            "tokens": total_round_tokens,
            "supervised": sft_supervised,
            "mean_gen_tokens": round(mean_gen, 2),
            "lr": lr,
            "loss": round(loss_val, 8),
            "grad_norm": round(grad_norm, 8),
        }
        with steps_log_path.open("a", encoding="utf-8") as sf:
            sf.write(json.dumps(row, separators=(",", ":")) + "\n")

        vram_gb = [b / (1024**3) for b in _peak_vram_all_gpus()]
        print(
            f"[T09 round {step:2d}/{num_steps}] pass={pass_count}/{len(expanded_meta)} ({pass_rate*100:.1f}%) "
            f"acc={len(accepted_trajs)} mean_gen={mean_gen:.0f} toks={total_round_tokens} "
            f"lr={lr:.2e} loss={loss_val:.5f} gn={grad_norm:.5f} ({dt:.1f}s, vram={[round(v,2) for v in vram_gb]}GiB)",
            flush=True,
        )

        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_e0 = time.perf_counter()
            model.export_adapter_fp32(args.output / "checkpoints" / f"step_{step}")
            _sync_all_gpus()
            export_seconds += time.perf_counter() - t_e0
            if timing_active:
                seg_start = time.perf_counter()

    if args.stage in ("round", "final") and not args.no_final_checkpoint:
        t_e0 = time.perf_counter()
        model.export_adapter_fp32(args.output / "checkpoints" / "final")
        _sync_all_gpus()
        export_seconds += time.perf_counter() - t_e0

    run_meta = {
        "task": task_cfg["id"],
        "stage": args.stage,
        "steps": num_steps,
        "wall_seconds": round(time.perf_counter() - t_wall0, 4),
        "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
        "load_seconds": round(load_seconds, 4),
        "compile_init_seconds": 0.0,
        "checkpoint_export_seconds": round(export_seconds, 4),
        "peak_vram_bytes": _peak_vram_all_gpus(),
        "peak_rss_bytes": get_peak_rss_bytes(),
        "precision": "W-BF16/A-BF16/G-FP32/O-FP32",
        "backend": "PyTorch_2GPU_Pipeline_OnlineRejectionSampling_LoRA_Ref",
    }
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    # Train args
    p.add_argument("--stage", choices=["quick", "round", "final"], default="final")
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--lora-init", type=Path, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    # Replay / audit args
    p.add_argument("--checkpoints-dir", type=Path, default=None)
    p.add_argument("--probe-data", type=Path, default=None)
    p.add_argument("--rollouts-file", type=Path, default=None)
    p.add_argument("--train-prompts", type=Path, default=None)
    args = p.parse_args()

    if args.replay:
        assert args.checkpoints_dir and args.probe_data and args.checkpoint_steps
        run_replay_and_audit(args)
    else:
        assert args.train is not None
        run_train(args)


if __name__ == "__main__":
    main()
