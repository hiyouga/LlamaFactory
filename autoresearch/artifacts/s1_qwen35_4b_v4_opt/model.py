"""Pure-PyTorch standalone Qwen3.5-4B (3:1 Gated DeltaNet + Gated Full Attention).

Zero dependency on `transformers` modeling code, `LLaMA-Factory`, or `accelerate`.
Loads directly from HF `config.json` + `*.safetensors` and exports lossless HF `safetensors`.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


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


class Qwen35RMSNorm(nn.Module):
    """Zero-centered RMSNorm matching Qwen3.5: norm(x_fp32) * (1 + weight_fp32)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16 and x.stride(-1) == 1:
            from fast_norm import FusedRMSNorm

            return FusedRMSNorm.apply(x, self.weight, self.eps, None)
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = out * (1.0 + self.weight.float())
        return out.type_as(x)


class Qwen35RMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if (x.is_cuda and x.dtype == gate.dtype == self.weight.dtype == torch.bfloat16
                and x.stride(-1) == 1 and gate.is_contiguous()):
            from fast_norm import FusedRMSNorm

            return FusedRMSNorm.apply(x, self.weight, self.eps, gate)
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = self.weight * normed.to(orig_dtype)
        out = out * F.silu(gate.float())
        return out.to(orig_dtype)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


class _Compact(torch.autograd.Function):
    """The indices are unique, so the adjoint needs no atomic scatter-add."""

    @staticmethod
    def forward(ctx, x, indices):
        ctx.save_for_backward(indices)
        ctx.shape = x.shape
        return x.flatten(0, 1).index_select(0, indices).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        dx = grad.new_zeros(ctx.shape)
        dx.flatten(0, 1).index_copy_(0, indices, grad.squeeze(0))
        return dx, None


@dataclass
class DeltaLayout:
    """Active 64-token chunks, time-major with the longer sequence first."""

    split: int
    widths: tuple[int, ...]
    rows: torch.Tensor
    indices: torch.Tensor

    @classmethod
    def pair(cls, first: int, second: int, device: torch.device) -> "DeltaLayout":
        # Map each chunk row to the original compact projection, or -1 for
        # a partial chunk. The inverse is shared by all output gathers.
        streams = sorted(((first, 0), (second, first)), reverse=True)
        long_steps, short_steps = ((n + 63) // 64 for n, _ in streams)
        widths = (2,) * short_steps + (1,) * (long_steps - short_steps)
        rows = torch.full((long_steps + short_steps, 64), -1, dtype=torch.int32)
        indices = torch.empty(first + second, dtype=torch.int32)
        for stream, (length, offset) in enumerate(streams):
            t = torch.arange(length, dtype=torch.int32)
            chunk = t // 64
            block = chunk + chunk.clamp_max(short_steps) + stream
            pos = block * 64 + t % 64
            indices[offset:offset + length] = pos
            rows.view(-1)[pos.long()] = t + offset
        return cls(first, widths, rows.to(device, non_blocking=True), indices.to(device, non_blocking=True))


@dataclass
class TokenLayout:
    """Mapping between [1, real tokens, D] and right-padded [B, S, D]."""

    batch_size: int
    length: int
    indices: torch.Tensor
    delta: DeltaLayout | None = None
    cu_seqlens: torch.Tensor | None = None

    def compact(self, x: torch.Tensor) -> torch.Tensor:
        return _Compact.apply(x, self.indices)

    def restore(self, x: torch.Tensor) -> torch.Tensor:
        out = x.new_zeros((self.batch_size * self.length, x.size(-1)))
        out.index_copy_(0, self.indices, x.squeeze(0))
        return out.view(self.batch_size, self.length, -1)


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Chunked gated delta rule with FP32 solves and recurrence."""
    orig_dtype = query.dtype
    _, seq_len, n_k_heads, k_dim = query.shape
    n_v_heads = value.size(2)
    if n_v_heads != n_k_heads:
        rep = n_v_heads // n_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q, k, v = [
        t.transpose(1, 2).to(torch.float32, copy=True, memory_format=torch.contiguous_format)
        for t in (query, key, value)
    ]
    q = _l2norm(q, dim=-1, eps=1e-6) * (k_dim ** -0.5)
    k = _l2norm(k, dim=-1, eps=1e-6)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))

    def chunk_major(x):
        return x.view(-1, x.size(2) // chunk_size, chunk_size, x.size(-1)).transpose(0, 1).contiguous()

    return _delta_core(chunk_major(q), chunk_major(k), chunk_major(v), g, beta, orig_dtype, chunk_size)


def _time_slices(x, sizes):
    return x.unbind() if sizes is None else x.flatten(0, 1).split(sizes)


class _DeltaRecurrence(torch.autograd.Function):
    """FP32 recurrence with contiguous [chunk, batch * heads, ...] tensors.

    For state H entering a chunk, R = V - C H, O = A R + Q H and
    H_next = fade * H + K.T R. Store only internal boundaries. When
    processing unequal sequences, the shorter one occupies the second
    slot until it drops out. Only that transition needs a narrower view.
    """

    @staticmethod
    def forward(ctx, values, corrections, q, k, fades, local, widths=None):
        n, bh, _, width = q.shape
        first = widths[0] if widths else 1
        sizes = tuple(w * bh for w in widths) if widths else None
        ctx.sizes = sizes
        ctx.first = first
        states = q.new_empty((n - first, bh, width, values.size(-1)))
        residual = torch.empty_like(values, memory_format=torch.contiguous_format)
        vs, rs, cs, ks, fs = (_time_slices(x, sizes) for x in (values, residual, corrections, k, fades))
        hs = _time_slices(states, sizes[1:] if sizes else None)
        rs[0].copy_(vs[0])
        for j, h in enumerate(hs):
            if sizes and sizes[j] != sizes[j + 1]:
                active = sizes[j + 1]
                torch.bmm(ks[j][:active].mT, rs[j][:active], out=h)
                if j:
                    h.addcmul_(hs[j - 1][:active], fs[j][:active])
            else:
                torch.bmm(ks[j].mT, rs[j], out=h)
                if j:
                    h.addcmul_(hs[j - 1], fs[j])
            torch.bmm(cs[j + 1], h, out=rs[j + 1])
            torch.sub(vs[j + 1], rs[j + 1], out=rs[j + 1])

        out = torch.bmm(local.flatten(0, 1), residual.flatten(0, 1)).view_as(residual)
        out[first:].flatten(0, 1).baddbmm_(q[first:].flatten(0, 1), states.flatten(0, 1))
        ctx.save_for_backward(residual, corrections, q, k, fades, local, states)
        return out

    @staticmethod
    def backward(ctx, grad):
        residual, corrections, q, k, fades, local, states = ctx.saved_tensors
        first, sizes = ctx.first, ctx.sizes
        grad = grad.contiguous()
        dy = grad.flatten(0, 1)
        r = residual.flatten(0, 1)
        dlocal = torch.bmm(dy, r.transpose(1, 2)).view_as(local)
        dr = torch.bmm(local.flatten(0, 1).transpose(1, 2), dy).view_as(residual)

        # Only dH and dR feed earlier chunks. Save the unscaled dH for
        # the K and fade gradients.
        # Q_i.T @ dO_i is independent of the reverse scan. Batch all
        # boundary contributions, then add the propagated terms in place.
        dstates = torch.bmm(
            q[first:].flatten(0, 1).transpose(1, 2), grad[first:].flatten(0, 1)
        ).view_as(states)
        dhs = _time_slices(dstates, sizes[1:] if sizes else None)
        cs, ks, fs, drs = (
            _time_slices(x, sizes) for x in (corrections, k, fades, dr)
        )
        for i in range(len(dhs), 0, -1):
            dh = dhs[i - 1]
            if i < len(dhs):
                if sizes and sizes[i] != sizes[i + 1]:
                    dh[:sizes[i + 1]].addcmul_(dhs[i], fs[i][:sizes[i + 1]])
                else:
                    dh.addcmul_(dhs[i], fs[i])
            dh.baddbmm_(cs[i].transpose(1, 2), drs[i], alpha=-1.)
            if sizes and sizes[i - 1] != sizes[i]:
                drs[i - 1][:sizes[i]].baddbmm_(ks[i - 1][:sizes[i]], dh)
            else:
                drs[i - 1].baddbmm_(ks[i - 1], dh)

        dc = torch.empty_like(corrections, memory_format=torch.contiguous_format)
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        dc[:first].zero_()
        dq[:first].zero_()
        ht = states.flatten(0, 1).transpose(1, 2)
        torch.bmm(grad[first:].flatten(0, 1), ht, out=dq[first:].flatten(0, 1))
        # R = V - C H. Apply the minus sign in the GEMM epilogue.
        dc[first:].flatten(0, 1).baddbmm_(dr[first:].flatten(0, 1), ht, beta=0., alpha=-1.)
        df = torch.zeros_like(fades)
        # The list of predecessors skips the terminal chunk of each
        # sequence. Batch the products on either side of the first gap.
        end = k.size(0) - 1
        terminals = (min(2 * sizes.count(sizes[0]) - 1, end - 1), end) if sizes else (end,)
        start = offset = 0
        for stop in terminals:
            dk[stop].zero_()
            if stop > start:
                dh = dstates[offset:offset + stop - start]
                torch.bmm(residual[start:stop].flatten(0, 1), dh.flatten(0, 1).mT,
                          out=dk[start:stop].flatten(0, 1))
                # Each first fade multiplies the zero initial state.
                lo = max(start, first)
                if stop > lo:
                    torch.sum(dh[lo - start:].mul_(states[lo - first:stop - first]),
                              dim=(-2, -1), keepdim=True, out=df[lo:stop])
                offset += stop - start
            start = stop + 1
        return dr, dc, dq, dk, df, dlocal, None


def _delta_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    orig_dtype: torch.dtype,
    chunk_size: int,
    layout: TokenLayout | None = None,
) -> torch.Tensor:
    """Run chunk-major FP32 DeltaNet and return only the requested tokens."""
    bsz, seq_len, n_v_heads = beta.shape
    num_chunks = q.size(0)
    v_dim = v.size(-1)
    if (q.is_cuda and orig_dtype == torch.bfloat16 and chunk_size == 64
            and num_chunks > 1 and q.size(-1) == v_dim == 128
            and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
            and g.is_contiguous() and beta.is_contiguous()):
        from delta_factors import DeltaFactors

        out = _DeltaRecurrence.apply(*DeltaFactors.apply(q, k, v, g, beta))
        if layout is not None and n_v_heads % 8 == 0:
            from delta_layout import CompactDeltaOutput

            return CompactDeltaOutput.apply(out, layout.indices, seq_len, n_v_heads)
    else:
        out = _delta_chunks(q, k, v, g, beta, chunk_size)

    out = out.view(num_chunks, bsz, n_v_heads, chunk_size, v_dim).permute(1, 0, 3, 2, 4)
    out = out.to(orig_dtype, memory_format=torch.contiguous_format, copy=True)
    out = out.view(bsz, num_chunks * chunk_size, n_v_heads, v_dim)[:, :seq_len]
    return layout.compact(out.flatten(2)) if layout is not None else out


def _delta_chunks(q, k, v, g, beta, chunk_size):
    """PyTorch reference path for a single chunk or general head shapes."""
    bsz, seq_len, n_v_heads = beta.shape
    num_chunks = q.size(0)
    pad_size = num_chunks * chunk_size - seq_len

    def gate_chunks(x):
        if pad_size:
            x = F.pad(x, (0, 0, 0, pad_size))
        # Cast beta while transposing directly from the gate projections.
        x = x.view(bsz, num_chunks, chunk_size, n_v_heads).permute(1, 0, 3, 2)
        return x.to(torch.float32, memory_format=torch.contiguous_format, copy=True).flatten(1, 2)

    b = gate_chunks(beta).unsqueeze(-1)
    decay = gate_chunks(g)
    v_beta = v * b
    k_beta = k * b

    upper_mask = torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=q.device).triu(1)
    cum_decay = decay.cumsum(dim=-1)
    pair_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pair_decay
    intra_attn = (q @ k.transpose(-1, -2)) * pair_decay
    values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    if num_chunks == 1:
        out = intra_attn @ values
    else:
        # Keep the two solves separate to preserve the FP32 reduction order
        # in their backward passes.
        prefix = cum_decay.exp().unsqueeze(-1)
        decayed_k_beta = k_beta * prefix
        corrections = torch.linalg.solve_triangular(
            ut_system, decayed_k_beta, upper=False, unitriangular=True
        )
        suffix = (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        fades = cum_decay[..., -1].exp()[..., None, None]
        out = _DeltaRecurrence.apply(values, corrections, q * prefix, k * suffix, fades, intra_attn)

    return out


class DecoderLinear(nn.Linear):
    """Allow a pipeline stage to schedule the weight product separately."""

    project: Callable | None = None

    def forward(self, x):
        if self.project is not None and self.bias is None and torch.is_grad_enabled():
            return self.project(x, self.weight)
        return F.linear(x, self.weight, self.bias)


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

        self.in_proj_qkv = DecoderLinear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = DecoderLinear(cfg.hidden_size, self.value_dim, bias=False)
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
        self.out_proj = DecoderLinear(self.value_dim, cfg.hidden_size, bias=False)

    def _compact_pair(self, x, mixed_qkv, layout: DeltaLayout):
        from delta_factors import DeltaFactors
        from delta_layout import CompactCausalConv, CompactDeltaOutput, CompactGates, PrepareDeltaQKV

        conv = F.silu(CompactCausalConv.apply(mixed_qkv, self.conv1d.weight, layout.split))
        b = self.in_proj_b(x)
        g, beta = CompactGates.apply(self.in_proj_a(x), b, self.A_log, self.dt_bias)

        # The chunk list is flat only for the independent per-chunk
        # products. The scan explicitly tracks which streams are active.
        padded = layout.rows.numel()
        q, k, v = PrepareDeltaQKV.apply(conv, self.num_k_heads, self.head_k_dim, padded, layout.rows)
        factors = DeltaFactors.apply(q, k, v, g, beta, layout.rows)
        out = _DeltaRecurrence.apply(*factors, layout.widths)
        return CompactDeltaOutput.apply(out, layout.indices, padded, self.num_v_heads)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None,
        layout: TokenLayout | None = None,
    ) -> torch.Tensor:
        if layout is None and attention_mask is not None and attention_mask.ndim == 2:
            hidden_states = hidden_states * attention_mask[:, :, None].to(hidden_states.dtype)

        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states)
        if (layout is not None and layout.delta is not None and mixed_qkv.is_cuda
                and mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.is_contiguous()
                and self.num_v_heads == 2 * self.num_k_heads == 32
                and self.head_k_dim == self.head_v_dim == 128 and self.conv_kernel_size == 4):
            core = self._compact_pair(hidden_states, mixed_qkv, layout.delta)
            core = self.norm(core.view(-1, self.head_v_dim), z.view(-1, self.head_v_dim))
            return self.out_proj(core.view_as(z))
        # Restore separate sequences before the causal convolution and
        # recurrence. The two narrow gate projections share the restored input.
        if layout is not None:
            mixed_qkv = layout.restore(mixed_qkv)
            gate_input = layout.restore(hidden_states)
        else:
            gate_input = hidden_states
        bsz, seq_len, _ = mixed_qkv.shape
        b = self.in_proj_b(gate_input)
        a = self.in_proj_a(gate_input)

        # Causal depthwise conv1d + SiLU
        mixed_qkv = mixed_qkv.transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())

        if (mixed_qkv.is_cuda and mixed_qkv.dtype == torch.bfloat16 and mixed_qkv.is_contiguous()
                and self.num_v_heads == 2 * self.num_k_heads and self.head_k_dim == self.head_v_dim == 128):
            from delta_layout import PrepareDeltaQKV

            padded = ((seq_len + 63) // 64) * 64
            q, k, v = PrepareDeltaQKV.apply(mixed_qkv, self.num_k_heads, self.head_k_dim, padded)
            core = _delta_core(q, k, v, g, beta, mixed_qkv.dtype, 64, layout)
        else:
            q, k, v = mixed_qkv.transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
            k = k.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
            v = v.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
            core = chunk_gated_delta_rule(q, k, v, g=g, beta=beta)
            if layout is not None:
                core = layout.compact(core.flatten(2))
        core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core.view_as(z))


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


def apply_partial_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    *, head_axis: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(head_axis)
    sin = sin.unsqueeze(head_axis)
    rdim = cos.shape[-1]

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        d2 = x.shape[-1] // 2
        return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)

    q_rot, q_pass = q[..., :rdim], q[..., rdim:]
    k_rot, k_pass = k[..., :rdim], k[..., rdim:]
    q_out = torch.cat([(q_rot * cos) + (_rot_half(q_rot) * sin), q_pass], dim=-1)
    k_out = torch.cat([(k_rot * cos) + (_rot_half(k_rot) * sin), k_pass], dim=-1)
    return q_out, k_out


def _packed_attention(q, k, v, offsets, max_len):
    """Causal GQA on [tokens, heads, dim], with independent sample histories."""
    if q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and q.size(-1) == 256:
        from torch.nn.attention.varlen import varlen_attn

        return varlen_attn(q, k, v, offsets, offsets, max_len, max_len, window_size=(-1, 0))

    # Portable path for CPU and small test configurations.
    lengths = offsets.diff().tolist()
    parts = []
    for qi, ki, vi in zip(*(x.split(lengths) for x in (q, k, v))):
        part = F.scaled_dot_product_attention(
            qi.transpose(0, 1), ki.transpose(0, 1), vi.transpose(0, 1),
            is_causal=True, enable_gqa=True,
        )
        parts.append(part.transpose(0, 1))
    return torch.cat(parts)


class Qwen35GatedAttention(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.q_proj = DecoderLinear(cfg.hidden_size, self.n_heads * self.head_dim * 2, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = DecoderLinear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        self.q_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen35RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
        layout: TokenLayout | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q_and_gate = self.q_proj(hidden_states).view(bsz, seq_len, self.n_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        if layout is not None and layout.cu_seqlens is not None:
            # Keep native KV heads and token-major strides all the way
            # through attention. Each offset resets the causal window.
            if (q.is_cuda and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
                    and self.head_dim == 256 and cos.size(-1) == 64
                    and self.n_heads % 4 == self.n_kv_heads % 4 == 0
                    and q.is_contiguous() and k.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()):
                from fast_norm import PackedRotary

                q, k = PackedRotary.apply(q, k, cos, sin)
            else:
                q, k = apply_partial_rotary(q, k, cos, sin, head_axis=2)
            out = _packed_attention(
                q.squeeze(0), k.squeeze(0), v.squeeze(0), layout.cu_seqlens, layout.length,
            )
            return self.o_proj(out.reshape_as(gate) * torch.sigmoid(gate))

        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        q, k = apply_partial_rotary(q, k, cos, sin)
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


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: Qwen35Config):
        super().__init__()
        self.gate_proj = DecoderLinear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = DecoderLinear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        # Reserve the slot before down_proj so expanding the gradient
        # norms back into gate and up also preserves their original order.
        self.add_module("gate_up_proj", None)
        self.down_proj = DecoderLinear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    @torch.no_grad()
    def pack_gate_up(self):
        """Pack loaded HF weights once, before pipeline partitioning and AdamW."""
        if self.gate_up_proj is not None:
            return
        gate = self.gate_proj
        combined = DecoderLinear(gate.in_features, 2 * gate.out_features, bias=False, device="meta")
        combined.weight = nn.Parameter(torch.cat((gate.weight, self.up_proj.weight), 0))
        self.gate_up_proj = combined
        del self.gate_proj, self.up_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is None:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        pair = self.gate_up_proj(x)
        if pair.is_cuda and pair.dtype == torch.bfloat16 and pair.is_contiguous() and pair.size(-1) % 2048 == 0:
            from swiglu import PackedSwiGLU

            return self.down_proj(PackedSwiGLU.apply(pair))
        gate, up = pair.chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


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
        layout: TokenLayout | None = None,
    ) -> torch.Tensor:
        h = self.input_layernorm(x)
        if self.block_type == "linear_attention":
            x = x + self.linear_attn(h, attention_mask=attention_mask, layout=layout)
        elif layout is not None and layout.cu_seqlens is not None:
            x = x + self.self_attn(h, cos=cos, sin=sin, layout=layout)
        else:
            if layout is not None:
                h = layout.restore(h)
            h = self.self_attn(h, cos=cos, sin=sin, sdpa_mask=sdpa_mask)
            x = x + (layout.compact(h) if layout is not None else h)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


def run_decoder_layers(
    layers: nn.ModuleList,
    rotary_emb: PartialRotaryEmbedding,
    x: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None = None,
    *,
    checkpoint_layers: int = 0,
    use_reentrant: bool = False,
    layout: TokenLayout | None = None,
) -> torch.Tensor:
    """Run a contiguous range of blocks, with the same positions and masks on either stage."""
    bsz, seq_len = (layout.batch_size, layout.length) if layout is not None else x.shape[:2]
    packed = layout is not None and layout.cu_seqlens is not None
    if packed:
        # Indices address the original right-padded rectangle. The column
        # gives the sample-relative position even after removing padding.
        if position_ids is None:
            position_ids = layout.indices.remainder(seq_len).unsqueeze(0)
        else:
            position_ids = position_ids.expand(bsz, seq_len).flatten().index_select(0, layout.indices)[None]
    elif position_ids is None:
        position_ids = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(bsz, -1)
    cos, sin = rotary_emb(position_ids, x.dtype)
    sdpa_mask = None
    if attention_mask is not None and not packed:
        causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril_()
        allowed = causal[None, None] & attention_mask[:, None, None, :].bool()
        sdpa_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=x.dtype, device=x.device)
        sdpa_mask.masked_fill_(~allowed, torch.finfo(x.dtype).min)
        attention_mask = attention_mask.to(x.dtype)

    for index, layer in enumerate(layers):
        if index < checkpoint_layers:
            # Decoder blocks have no dropout or other random operations.
            x = checkpoint(
                layer, x, cos, sin, attention_mask, sdpa_mask, layout,
                use_reentrant=use_reentrant, preserve_rng_state=False,
            )
        else:
            x = layer(x, cos, sin, attention_mask, sdpa_mask, layout)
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
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if attention_mask is not None and bool(attention_mask.all()):
            attention_mask = None
        recompute = self.use_grad_checkpoint and self.training
        x = run_decoder_layers(
            self.layers, self.rotary_emb, x, attention_mask, position_ids,
            checkpoint_layers=len(self.layers) if recompute else 0,
        )
        return self.norm(x)


def supervised_loss(
    lm_head: Callable[[torch.Tensor], torch.Tensor],
    hidden: torch.Tensor,
    rows: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """Project only supervised next-token rows, keeping one weight GEMM in backward."""
    predictors = hidden[:, :-1].reshape(-1, hidden.size(-1)).index_select(0, rows)
    logits = lm_head(predictors)
    if (logits.is_cuda and logits.dtype == torch.bfloat16 and logits.is_contiguous()
            and targets.is_contiguous() and targets.numel() and logits.size(1) >= 4096):
        from vocab_loss import VocabLoss

        # Keep the microbatch mean outside the kernel. The incoming scalar
        # gradient also includes the pipeline's accumulation factor.
        return VocabLoss.apply(logits, targets) / targets.numel()
    # Limit FP32 log-softmax temporaries without repeatedly computing a
    # vocab-sized weight gradient. Normalize once over the original microbatch.
    if targets.numel() <= 256:
        return F.cross_entropy(logits.float(), targets)
    losses = [F.cross_entropy(part.float(), labels, reduction="sum")
              for part, labels in zip(logits.split(256), targets.split(256))]
    return torch.stack(losses).sum() / targets.numel()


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

        raw_sd = dict(state_dict_override) if state_dict_override is not None else self.state_dict()
        # Split in the same row order used at load time, including after
        # gathering the remote pipeline stage. Both slices are contiguous.
        for i in range(self.cfg.num_hidden_layers):
            prefix = f"model.layers.{i}.mlp."
            packed = raw_sd.pop(prefix + "gate_up_proj.weight", None)
            if packed is not None:
                raw_sd[prefix + "gate_proj.weight"], raw_sd[prefix + "up_proj.weight"] = packed.chunk(2, 0)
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


def load_trivial_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> Qwen35CausalLM:
    """Standard Stage 1 factory entrypoint used by verify_forward_logits_vs_hf."""
    return Qwen35CausalLM.from_hf_safetensors(model_dir, dtype=dtype)
