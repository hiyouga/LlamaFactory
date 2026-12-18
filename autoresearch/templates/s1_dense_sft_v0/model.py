"""Pure-PyTorch standalone Dense Transformer (Qwen2.5 / Qwen3 / Llama compatible) v0 scaffold.

Zero dependency on `transformers` modeling code or `LLaMA-Factory` runtime.
Loads directly from HF `config.json` + `*.safetensors` and exports lossless HF `safetensors`.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class DenseModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True
    attention_bias: bool = True
    qk_norm: bool = False

    @classmethod
    def from_model_dir(cls, model_dir: Path, state_dict_keys: set[str] | None = None) -> "DenseModelConfig":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        hidden = int(raw["hidden_size"])
        n_heads = int(raw["num_attention_heads"])
        n_kv = int(raw.get("num_key_value_heads", n_heads))
        head_dim = int(raw.get("head_dim", hidden // n_heads))

        # Auto-detect QKV bias & QK-Norm directly from checkpoint keys when available
        if state_dict_keys is not None:
            attn_bias = any(k.endswith("self_attn.q_proj.bias") for k in state_dict_keys)
            qk_norm = any(k.endswith("self_attn.q_norm.weight") for k in state_dict_keys)
        else:
            model_type = str(raw.get("model_type", "")).lower()
            attn_bias = bool(raw.get("attention_bias", model_type.startswith("qwen2")))
            qk_norm = model_type.startswith("qwen3")

        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            attention_bias=attn_bias,
            qk_norm=qk_norm,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 1000000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self.register_buffer("cos_cached", torch.empty(0), persistent=False)
        self.register_buffer("sin_cached", torch.empty(0), persistent=False)
        self._build_cache(min(max_seq_len, 8192))

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos_cached = emb.cos()
        self.sin_cached = emb.sin()
        self._cached_len = seq_len

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        max_pos = int(position_ids.max().item()) + 1
        if max_pos > self._cached_len or self.cos_cached.device != position_ids.device:
            self._build_cache(max(max_pos, self._cached_len))
        cos = self.cos_cached[position_ids].to(dtype)
        sin = self.sin_cached[position_ids].to(dtype)
        return cos, sin


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, S, D]; cos, sin: [B, S, D]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        d2 = x.shape[-1] // 2
        return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)

    q_out = (q * cos) + (rotate_half(q) * sin)
    k_out = (k * cos) + (rotate_half(k) * sin)
    return q_out, k_out


class Attention(nn.Module):
    def __init__(self, cfg: DenseModelConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: DenseModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: DenseModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask=attn_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class DenseTransformerBackbone(nn.Module):
    def __init__(self, cfg: DenseModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.max_position_embeddings, cfg.rope_theta)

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
        cos, sin = self.rotary_emb(position_ids, x.dtype)

        # Build additive causal + padding mask only if padding is present
        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.all()):
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
            key_ok = attention_mask[:, None, None, :].bool()
            allowed = causal[None, None, :, :] & key_ok
            sdpa_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=x.dtype, device=input_ids.device)
            sdpa_mask = sdpa_mask.masked_fill(~allowed, torch.finfo(x.dtype).min)

        for layer in self.layers:
            x = layer(x, cos, sin, attn_mask=sdpa_mask)
        return self.norm(x)


class DenseCausalLM(nn.Module):
    """Exact HuggingFace state_dict naming (`model.*` + `lm_head.weight`)."""

    def __init__(self, cfg: DenseModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = DenseTransformerBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._init_saved_keys: list[str] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=ignore_index,
            )
        return logits, loss

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "DenseCausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")
        sd: dict[str, torch.Tensor] = {}
        for fp in st_files:
            sd.update(load_file(str(fp), device="cpu"))

        cfg = DenseModelConfig.from_model_dir(model_dir, state_dict_keys=set(sd.keys()))
        model = cls(cfg)
        model._init_saved_keys = sorted(sd.keys())

        # If tie_word_embeddings=True and checkpoint omits lm_head.weight, load cleanly
        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
        return model.to(dtype=dtype)

    def export_hf_safetensors(self, src_model_dir: Path, out_dir: Path) -> None:
        """Lossless export back to standard HuggingFace safetensors + config files."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

        raw_sd = self.state_dict()
        # Preserve exact key set from init checkpoint to avoid safetensors shared-memory errors
        export_keys = self._init_saved_keys or list(raw_sd.keys())
        out_sd: dict[str, torch.Tensor] = {}
        seen_ptrs: set[int] = set()
        for k in export_keys:
            if k not in raw_sd:
                continue
            t = raw_sd[k].detach().cpu().contiguous()
            ptr = t.data_ptr()
            if ptr in seen_ptrs:
                t = t.clone()
            seen_ptrs.add(t.data_ptr())
            out_sd[k] = t

        save_file(out_sd, str(out_dir / "model.safetensors"))
