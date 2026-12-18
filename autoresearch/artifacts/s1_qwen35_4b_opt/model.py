"""Optimized Qwen3.5-4B standalone pure-PyTorch model (Iter 1: Chunked 248K CE + Compiled Norms/MLP + Zero CPU Sync)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


@dataclass
class Qwen35Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    layer_types: tuple[str, ...]
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    attention_bias: bool = False
    tie_word_embeddings: bool = True
    max_position_embeddings: int = 262144

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "Qwen35Config":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        cfg = raw.get("text_config", raw)
        rope_p = cfg.get("rope_parameters", {})
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg["num_key_value_heads"]),
            head_dim=int(cfg.get("head_dim", int(cfg["hidden_size"]) // int(cfg["num_attention_heads"]))),
            layer_types=tuple(cfg["layer_types"]),
            linear_num_key_heads=int(cfg["linear_num_key_heads"]),
            linear_num_value_heads=int(cfg["linear_num_value_heads"]),
            linear_key_head_dim=int(cfg["linear_key_head_dim"]),
            linear_value_head_dim=int(cfg["linear_value_head_dim"]),
            linear_conv_kernel_dim=int(cfg.get("linear_conv_kernel_dim", 4)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_p.get("rope_theta", cfg.get("rope_theta", 10000000.0))),
            partial_rotary_factor=float(rope_p.get("partial_rotary_factor", 0.25)),
            attention_bias=bool(cfg.get("attention_bias", False)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True))),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 262144)),
        )


@torch.compile(dynamic=True)
def _rmsnorm_fn(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (out * (1.0 + weight.float())).type_as(x)


@torch.compile(dynamic=True)
def _rmsnorm_gated_fn(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = weight * normed.to(orig_dtype)
    return (out * F.silu(gate.float())).to(orig_dtype)


@torch.compile(dynamic=True)
def _swiglu_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


class Qwen35RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rmsnorm_fn(x, self.weight, self.eps)


class Qwen35RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _rmsnorm_gated_fn(x, gate, self.weight, self.eps)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    orig_dtype = query.dtype
    bsz, seq_len, n_k_heads, k_dim = query.shape
    _, _, n_v_heads, v_dim = value.shape
    if n_v_heads != n_k_heads:
        rep = n_v_heads // n_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q, k, v, b, decay = [
        t.transpose(1, 2).to(torch.float32).contiguous()
        for t in (query, key, value, beta, g)
    ]
    q = _l2norm(q, dim=-1, eps=1e-6) * (k_dim ** -0.5)
    k = _l2norm(k, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        b = F.pad(b, (0, pad_size))
        decay = F.pad(decay, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size

    v_beta = v * b.unsqueeze(-1)
    k_beta = k * b.unsqueeze(-1)

    q = q.reshape(bsz, n_v_heads, num_chunks, chunk_size, k_dim)
    k = k.reshape(bsz, n_v_heads, num_chunks, chunk_size, k_dim)
    k_beta = k_beta.reshape(bsz, n_v_heads, num_chunks, chunk_size, k_dim)
    v_beta = v_beta.reshape(bsz, n_v_heads, num_chunks, chunk_size, v_dim)
    decay = decay.reshape(bsz, n_v_heads, num_chunks, chunk_size)

    upper_mask = torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pair_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pair_decay
    intra_attn = (q @ k.transpose(-1, -2)) * pair_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    q = q * cum_decay.exp().unsqueeze(-1)
    k = k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    state = torch.zeros((bsz, n_v_heads, k_dim, v_dim), dtype=torch.float32, device=q.device)
    out_chunks = []
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        inter = q[:, :, i] @ state
        out_chunks.append(inter + intra_attn[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new

    out = torch.stack(out_chunks, dim=2).reshape(bsz, n_v_heads, total_len, v_dim)
    return out[:, :, :seq_len].transpose(1, 2).to(orig_dtype).contiguous()


class Qwen35GatedDeltaNet(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
        self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)

        bsz, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)
        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        v = v.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        core = chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
        core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        core = core.reshape(bsz, seq_len, self.value_dim)
        return self.out_proj(core)


class PartialRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, partial_factor: float, theta: float):
        super().__init__()
        self.rotary_dim = int(head_dim * partial_factor)
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


@torch.compile(dynamic=True)
def apply_partial_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    rdim = cos.shape[-1]
    d2 = rdim // 2

    q_rot, q_pass = q[..., :rdim], q[..., rdim:]
    k_rot, k_pass = k[..., :rdim], k[..., rdim:]
    q_half = torch.cat((-q_rot[..., d2:], q_rot[..., :d2]), dim=-1)
    k_half = torch.cat((-k_rot[..., d2:], k_rot[..., :d2]), dim=-1)
    q_out = torch.cat([(q_rot * cos) + (q_half * sin), q_pass], dim=-1)
    k_out = torch.cat([(k_rot * cos) + (k_half * sin), k_pass], dim=-1)
    return q_out, k_out


class Qwen35GatedAttention(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q_and_gate = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_partial_rotary(q, k, cos, sin)
        if sdpa_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_rep > 1))
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False, enable_gqa=(self.n_rep > 1))

        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(_swiglu_act(self.gate_proj(x), self.up_proj(x)))


class Qwen35DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen35Config, layer_idx: int):
        super().__init__()
        self.block_type = cfg.layer_types[layer_idx]
        self.input_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen35GatedDeltaNet(cfg)
        else:
            self.self_attn = Qwen35GatedAttention(cfg)
        self.post_attention_layernorm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        sdpa_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        if self.block_type == "linear_attention":
            x = x + self.linear_attn(h, attention_mask=attention_mask)
        else:
            x = x + self.self_attn(h, cos=cos, sin=sin, sdpa_mask=sdpa_mask)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen35Backbone(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen35DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = Qwen35RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = PartialRotaryEmbedding(cfg.head_dim, cfg.partial_rotary_factor, cfg.rope_theta)
        self.use_grad_checkpoint = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        has_padding: bool = False,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, x.dtype)

        # Eliminate GPU->CPU `.all()` sync by receiving host-known `has_padding` flag from collator
        sdpa_mask: torch.Tensor | None = None
        if has_padding and attention_mask is not None:
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
            allowed = causal[None, None, :, :] & attention_mask[:, None, None, :].bool()
            sdpa_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=x.dtype, device=input_ids.device)
            sdpa_mask = sdpa_mask.masked_fill(~allowed, torch.finfo(x.dtype).min)

        eff_attn_mask = attention_mask if has_padding else None
        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    layer, x, cos, sin, eff_attn_mask, sdpa_mask, use_reentrant=False
                )
            else:
                x = layer(x, cos, sin, attention_mask=eff_attn_mask, sdpa_mask=sdpa_mask)
        return self.norm(x)


def _chunked_ce_block(
    hidden_chunk: torch.Tensor,
    labels_chunk: torch.Tensor,
    weight: torch.Tensor,
    ignore_index: int,
) -> torch.Tensor:
    logits = F.linear(hidden_chunk, weight).float()
    return F.cross_entropy(logits, labels_chunk, ignore_index=ignore_index, reduction="sum")


class Qwen35CausalLM(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.cfg = cfg
        self.model = Qwen35Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self._init_saved_keys: list[str] | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        has_padding: bool = False,
        position_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        hidden = self.model(
            input_ids,
            attention_mask=attention_mask,
            has_padding=has_padding,
            position_ids=position_ids,
        )
        if labels is None:
            return self.lm_head(hidden), None

        # Chunked Linear Cross-Entropy: avoids materializing [B, S, 248320] FP32 logits!
        # Match baseline micro-batch=2 reduction cleanly even when running mbs=4 (grad_accum=1)
        w = self.lm_head.weight
        chunk_size = 512

        def _chunked_group_loss(h_grp: torch.Tensor, l_grp: torch.Tensor) -> torch.Tensor:
            sh = h_grp[:, :-1, :].reshape(-1, h_grp.size(-1))
            sl = l_grp[:, 1:].reshape(-1)
            vc = (sl != ignore_index).sum().clamp_min(1)
            acc = torch.zeros((), dtype=torch.float32, device=h_grp.device)
            for start in range(0, sh.size(0), chunk_size):
                end = start + chunk_size
                if self.training:
                    cl = torch.utils.checkpoint.checkpoint(
                        _chunked_ce_block, sh[start:end], sl[start:end], w, ignore_index, use_reentrant=False
                    )
                else:
                    cl = _chunked_ce_block(sh[start:end], sl[start:end], w, ignore_index)
                acc = acc + cl
            return acc / vc

        if hidden.size(0) == 4:
            loss = 0.5 * (_chunked_group_loss(hidden[:2], labels[:2]) + _chunked_group_loss(hidden[2:], labels[2:]))
        else:
            loss = _chunked_group_loss(hidden, labels)

        return None, loss

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "Qwen35CausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")
        sd: dict[str, torch.Tensor] = {}
        for fp in st_files:
            sd.update(load_file(str(fp), device="cpu"))

        cfg = Qwen35Config.from_model_dir(model_dir)
        model = cls(cfg)
        model._init_saved_keys = sorted(sd.keys())

        missing, unexpected = model.load_state_dict(sd, strict=False)
        allowed_missing = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={bad_missing[:5]}, unexpected={unexpected[:5]}")
        return model.to(dtype=dtype)

    def export_hf_safetensors(
        self,
        src_model_dir: Path,
        out_dir: Path,
        state_dict_override: dict[str, torch.Tensor] | None = None,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)

        raw_sd = state_dict_override if state_dict_override is not None else self.state_dict()
        export_keys = self._init_saved_keys or list(raw_sd.keys())
        out_sd: dict[str, torch.Tensor] = {}
        seen_ptrs: set[int] = set()
        for k in export_keys:
            if k not in raw_sd:
                continue
            t = raw_sd[k].detach().cpu().contiguous()
            if t.data_ptr() in seen_ptrs:
                t = t.clone()
            seen_ptrs.add(t.data_ptr())
            out_sd[k] = t

        save_file(out_sd, str(out_dir / "model.safetensors"))
