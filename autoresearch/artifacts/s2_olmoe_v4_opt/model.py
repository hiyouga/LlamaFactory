"""Pure-PyTorch OLMoE with stacked experts and an optional folded pipeline.

Zero dependency on `transformers` modeling code, `LLaMA-Factory`, or `accelerate`.
Loads directly from HF `config.json` + sharded `*.safetensors` and exports lossless HF `safetensors`.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint
from torch.nn.attention.varlen import varlen_attn


@dataclass
class OlmoeConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int = 64
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = False
    router_aux_loss_coef: float = 0.01
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 4096

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> "OlmoeConfig":
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(cfg["vocab_size"]),
            hidden_size=int(cfg["hidden_size"]),
            intermediate_size=int(cfg["intermediate_size"]),
            num_hidden_layers=int(cfg["num_hidden_layers"]),
            num_attention_heads=int(cfg["num_attention_heads"]),
            num_key_value_heads=int(cfg.get("num_key_value_heads", cfg["num_attention_heads"])),
            num_experts=int(cfg["num_experts"]),
            num_experts_per_tok=int(cfg["num_experts_per_tok"]),
            norm_topk_prob=bool(cfg.get("norm_topk_prob", False)),
            router_aux_loss_coef=float(cfg.get("router_aux_loss_coef", 0.01)),
            rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-5)),
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            attention_bias=bool(cfg.get("attention_bias", False)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            max_position_embeddings=int(cfg.get("max_position_embeddings", 4096)),
        )


class OlmoeRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16
                and x.size(-1) == 2048 and x.is_contiguous()):
            if __package__:
                from .norm_kernels import RMSNorm
            else:
                from norm_kernels import RMSNorm
            return RMSNorm.apply(x, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * normed.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=position_ids.device, dtype=torch.float32)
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


def _align_rows(x, target=None):
    # Odd pack lengths can select small 32x32 cuBLAS kernels for all
    # three GEMMs. Only the linear projections see these extra zero rows.
    pad = -x.size(-2) % 16 if target is None else target - x.size(-2)
    return F.pad(x, (0, 0, 0, pad)) if pad else x


class _DeferredLinear(torch.autograd.Function):
    """Return dX immediately. Queue this pack's BF16 dW on the owning stage."""

    @staticmethod
    def forward(ctx, x, weight, pending, plan):
        ctx.save_for_backward(x, weight)
        ctx.pending = pending
        ctx.buffer = weight.grad
        ctx.project = None
        if plan is not None:
            ctx.project, forward, ctx.dx_config = plan
            return ctx.project(x, weight, True, forward)
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dy = dy.contiguous()
        ctx.pending.setdefault(ctx.buffer, []).append(
            (dy.view(-1, dy.size(-1)), x.detach().view(-1, x.size(-1))))
        dx = dy @ weight if ctx.project is None else ctx.project(dy, weight, False, ctx.dx_config)
        return dx, None, None, None


def _project_rows(layer, x, rows, pending, plan=None):
    if pending is not None and layer.bias is None:
        y = _DeferredLinear.apply(x, layer.weight, pending, plan)
    else:
        y = layer(x)
    return y[..., :rows, :] if rows != y.size(-2) else y


class OlmoeAttention(nn.Module):
    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.pending = None
        self.projection_plans = {}

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)
        # OLMoE applies QK-Norm across full projected Q/K dim BEFORE reshaping into heads
        self.q_norm = OlmoeRMSNorm(self.n_heads * self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = OlmoeRMSNorm(self.n_kv_heads * self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
        lengths: tuple[int, ...] | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        aligned = bsz == 1 and lengths is not None and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16
        target, plan = None, None
        if aligned and self.pending is not None:
            target, plan = self.projection_plans.get((seq_len + 15) // 16 * 16, (None, None))
            # The four Triton projections and paired dW all mask their
            # final row tile. Keep identical Q/K/V/O lengths for dW, but
            # avoid padding and the corresponding slice backwards when
            # none of these GEMMs needs cuBLAS row alignment.
            if plan is not None and all(plan):
                target = seq_len
        x = _align_rows(hidden_states, target) if aligned else hidden_states
        if plan is not None:
            if __package__:
                from .attention_kernels import DeferredQKV, output_projection
            else:
                from attention_kernels import DeferredQKV, output_projection
            q, k, v = DeferredQKV.apply(x, self.q_proj.weight, self.k_proj.weight,
                                       self.v_proj.weight, self.pending, plan)
            plan = (output_projection, plan[2], plan[3])
            if seq_len != x.size(1):
                q, k, v = (t.narrow(1, 0, seq_len) for t in (q, k, v))
        else:
            q = _project_rows(self.q_proj, x, seq_len, self.pending)
            k = _project_rows(self.k_proj, x, seq_len, self.pending)
            v = _project_rows(self.v_proj, x, seq_len, self.pending)
        fused_rope = aligned and self.n_rep == 1 and self.head_dim == 128 and q.size(-1) == 2048
        if fused_rope and q.is_contiguous() and k.is_contiguous():
            if __package__:
                from .norm_kernels import QKNormRoPE
            else:
                from norm_kernels import QKNormRoPE
            q, k = QKNormRoPE.apply(q, k, self.q_norm.weight, self.k_norm.weight,
                                    cos, sin, self.q_norm.eps)
        else:
            q, k = self.q_norm(q), self.k_norm(k)
            if fused_rope:
                if __package__:
                    from .packed_kernels import PackedRoPE
                else:
                    from packed_kernels import PackedRoPE
                q, k = PackedRoPE.apply(q, k, cos, sin)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if not fused_rope:
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if cu_seqlens is not None:
            # One causal FlashAttention launch for all independent sequences.
            longest = max(lengths)
            out = varlen_attn(q.transpose(1, 2).squeeze(0), k.transpose(1, 2).squeeze(0),
                              v.transpose(1, 2).squeeze(0), cu_seqlens, cu_seqlens,
                              longest, longest, window_size=(-1, 0))
            out = out.reshape(bsz, seq_len, -1)
            return _project_rows(self.o_proj, _align_rows(out, target), seq_len, self.pending, plan)
        if lengths is not None and len(lengths) > 1:
            # Each subsequence gets exactly its own causal SDPA, including in backward.
            blocks = zip(q.split(lengths, dim=2), k.split(lengths, dim=2), v.split(lengths, dim=2))
            out = torch.cat([F.scaled_dot_product_attention(a, b, c, is_causal=True)
                             for a, b, c in blocks], dim=2)
        elif sdpa_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        return _project_rows(self.o_proj, _align_rows(out, target) if aligned else out, seq_len, self.pending, plan)


class _GroupedLinear(torch.autograd.Function):
    """Grouped linear with a contiguous [experts, out, in] weight gradient."""

    @staticmethod
    def forward(ctx, x, weight, ends):
        ctx.save_for_backward(x, weight, ends)
        return torch._grouped_mm(x, weight.mT, offs=ends)

    @staticmethod
    def backward(ctx, grad):
        x, weight, ends = ctx.saved_tensors
        grad = grad.contiguous()
        dx = torch._grouped_mm(grad, weight, offs=ends)
        # Form dW directly instead of accumulating the transpose of a large
        # [experts, in, out] buffer. CUDA supports this column-major view.
        lhs = grad.T
        if grad.device.type == "cpu" and grad.dtype == torch.bfloat16:
            # CPU BF16 matmul needs a contiguous reduction axis for SIMD.
            # Align the leading stride to 16 bytes without adding any rows.
            alignment = 16 // grad.element_size()
            pad = -grad.size(0) % alignment
            lhs = F.pad(lhs, (0, pad))[:, :grad.size(0)] if pad else lhs.contiguous()
        dw = torch._grouped_mm(lhs, x, offs=ends)
        return dx, dw, None


def _sum_routes(values, positions, reverse=False):
    parts = values.index_select(0, positions.flatten()).view(*positions.shape, -1).unbind(1)
    if reverse:
        return sum(reversed(parts[:-1]), parts[-1])
    return sum(parts[1:], parts[0])


class _Dispatch(torch.autograd.Function):
    """Gather once and accumulate input gradients in reverse expert order."""

    @staticmethod
    def forward(ctx, x, rows, positions):
        ctx.save_for_backward(positions)
        return x.index_select(0, rows)

    @staticmethod
    def backward(ctx, grad):
        (positions,) = ctx.saved_tensors
        return _sum_routes(grad, positions, reverse=True), None, None


class _Combine(torch.autograd.Function):
    """The adjoint of summing routed values is a gather, with no atomic adds."""

    @staticmethod
    def forward(ctx, values, rows, positions):
        ctx.save_for_backward(rows)
        return _sum_routes(values, positions)

    @staticmethod
    def backward(ctx, grad):
        (rows,) = ctx.saved_tensors
        return grad.index_select(0, rows), None, None


@dataclass
class _ExpertGrads:
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    squares: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    remaining: int = 1
    accumulate: bool = False
    pending: list[_ExpertWork] | None = None
    scratch_rows: int | None = None
    packing: tuple = (None, None, None)

    def reserve_projections(self, rows, hidden, intermediate):
        """Lend the first pair its own dW storage until the deferred GEMMs."""
        if self.scratch_rows is None:
            return None, None, None, None
        gate, up, down = self.buffers
        start = self.scratch_rows
        stop = start + rows
        if stop * max(hidden, 2 * intermediate) > gate.numel():
            return None, None, None, None
        self.scratch_rows = stop
        # The two packs can both be live. Keep their route ranges disjoint.
        # Gate, up and Y die in backward. dY must survive through the down
        # weight GEMM, which runs before the up gradient overwrites its slot.
        pair = gate.view(-1)[2 * start * intermediate:2 * stop * intermediate]
        g, u = pair.view(2, rows, intermediate).unbind()
        y = down.view(-1)[start * hidden:stop * hidden].view(rows, hidden)
        dy = up.view(-1)[start * hidden:stop * hidden].view(rows, hidden)
        return g, u, y, dy


@dataclass
class _ExpertWork:
    weight_grad: Callable
    add: bool
    squares: tuple
    ends: torch.Tensor
    x: torch.Tensor
    rows: torch.Tensor
    d_gate: torch.Tensor
    d_up: torch.Tensor
    dy: torch.Tensor
    act: torch.Tensor

    def write(self, buffers, second: _ExpertWork | None = None, packing=(None, None, None)):
        squares = self.squares if second is None else second.squares
        gate_buf, up_buf, down_buf = buffers
        down2 = (second.dy, second.act, second.ends) if second is not None else None
        dw_down = self.weight_grad(self.dy, self.act, self.ends, down_buf, self.add, squares[2], down2, packing[2])
        if (second is not None and not self.add and squares[0] is not None
                and packing[0] is None and packing[1] is None):
            # The down GEMM has consumed both dY views in the up buffer.
            # Both input projections now fully overwrite their own buffers.
            if __package__:
                from .moe_kernels import paired_input_grads
            else:
                from moe_kernels import paired_input_grads
            paired_input_grads(self, second, gate_buf, up_buf)
            return None, None, dw_down
        routed = self.x.index_select(0, self.rows)
        up2 = gate2 = None
        if second is not None:
            routed2 = second.x.index_select(0, second.rows)
            up2 = (second.d_up, routed2, second.ends)
            gate2 = (second.d_gate, routed2, second.ends)
        dw_up = self.weight_grad(self.d_up, routed, self.ends, up_buf, self.add, squares[1], up2, packing[1])
        dw_gate = self.weight_grad(self.d_gate, routed, self.ends, gate_buf, self.add, squares[0], gate2, packing[0])
        return dw_gate, dw_up, dw_down


class _RaggedExperts(torch.autograd.Function):
    """Save projections but rematerialize the routed input and SwiGLU activation."""

    @staticmethod
    def forward(ctx, x, weights, selected, num_experts, w_gate, w_up, w_down, grads):
        if __package__:
            from . import moe_kernels
        else:
            import moe_kernels

        rows, positions, ends, sources, sorted_weights, tiles = moe_kernels.route_layout(
            selected, weights, num_experts)
        gate_out = up_out = y_out = ctx.dy_out = None
        if grads is not None and grads.scratch_rows is not None:
            gate_out, up_out, y_out, ctx.dy_out = grads.reserve_projections(
                rows.numel(), x.size(1), w_gate.size(1))
        gate = moe_kernels.project(x, w_gate, tiles, out=gate_out, rows=rows)
        up = moe_kernels.project(x, w_up, tiles, out=up_out, rows=rows)
        act, _, _ = moe_kernels.swiglu(gate, up)
        y = moe_kernels.project(act, w_down, tiles, out=y_out)
        ctx.save_for_backward(x, rows, positions, ends, tiles, gate, up, w_gate, w_up, w_down,
                              y, sorted_weights, sources)
        ctx.kernels = moe_kernels
        # Both ranks can have two forwards in flight. Decide whether to add only
        # when backward actually runs, including after checkpoint replay.
        ctx.grads = grads
        return moe_kernels.sum_routes(y, positions, sorted_weights)

    @staticmethod
    def backward(ctx, dout):
        (x, rows, positions, ends, tiles, gate, up, w_gate, w_up, w_down,
         y, weights, sources) = ctx.saved_tensors
        grads = ctx.grads
        buffers = grads.buffers if grads is not None else (None, None, None)
        add = grads is not None and grads.accumulate
        squares = grads.squares if grads is not None and grads.remaining == 1 else (None, None, None)
        project = ctx.kernels.project
        weight_grad = ctx.kernels.weight_grad
        dy, dw = ctx.kernels.combine_backward(dout, rows, y, weights, sources, ctx.dy_out)
        d_act = project(dy, w_down, tiles, transpose=False)
        act, d_gate, d_up = ctx.kernels.swiglu(gate, up, d_act)
        del d_act
        work = _ExpertWork(weight_grad, add, squares, ends, x.detach(), rows, d_gate, d_up, dy, act)
        if grads is not None and grads.pending is not None:
            # Only dX is on the path to the preceding stage. Retain compact X
            # instead of its top-k copies until the deferred weight GEMMs run.
            grads.pending.append(work)
            dw_gate = dw_up = dw_down = None
        else:
            dw_gate, dw_up, dw_down = work.write(buffers)
        del work, act
        if grads is not None:
            grads.accumulate = True
            grads.remaining -= 1
        # Round each projection to BF16 before combining, as in the unfused MLP.
        dx = ctx.kernels.expert_input_grad(d_up, w_up, d_gate, w_gate, tiles)
        return ctx.kernels.sum_routes(dx, positions), dw, None, None, dw_gate, dw_up, dw_down, None


class OlmoeSparseMoeBlock(nn.Module):
    """Route once, run ragged grouped GEMMs, then combine in expert order."""

    projections = ("gate", "up", "down")

    def __init__(self, cfg: OlmoeConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.expert_grads = None
        self.gate = nn.Linear(cfg.hidden_size, cfg.num_experts, bias=False)
        h, i = cfg.hidden_size, cfg.intermediate_size
        self.aligned_experts = h % 128 == 0 and i % 128 == 0
        for name in self.projections:
            out_dim, in_dim = (h, i) if name == "down" else (i, h)
            weight = nn.Parameter(torch.empty(cfg.num_experts, out_dim, in_dim))
            nn.init.uniform_(weight, -in_dim**-0.5, in_dim**-0.5)
            self.register_parameter(f"expert_{name}", weight)

    def _experts(self, x, weights, selected):
        if x.is_cuda and x.dtype == torch.bfloat16 and self.aligned_experts:
            return _RaggedExperts.apply(x, weights, selected, self.num_experts, self.expert_gate,
                                        self.expert_up, self.expert_down, self.expert_grads)
        # Slot-major ordering also preserves the reference's within-expert row order.
        groups, order = selected.T.flatten().sort(stable=True)
        rows = order.remainder(x.size(0))
        ends = torch.searchsorted(groups, torch.arange(self.num_experts, device=x.device),
                                  right=True, out_int32=True)
        inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
        positions = inverse.view(self.top_k, -1).T.gather(1, selected.argsort(dim=1))
        route_weights = weights.T.flatten().index_select(0, order)
        routed = _Dispatch.apply(x, rows, positions)
        gate = _GroupedLinear.apply(routed, self.expert_gate, ends)
        up = _GroupedLinear.apply(routed, self.expert_up, ends)
        y = _GroupedLinear.apply(F.silu(gate) * up, self.expert_down, ends)
        y = y * route_weights.unsqueeze(1)

        # Match the original BF16 rounding in ascending expert ID.
        return _Combine.apply(y, rows, positions)

    def forward(self, hidden_states: torch.Tensor, recompute: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        flat_x = hidden_states.reshape(-1, hidden_dim)

        router_logits = self.gate(flat_x)
        if (self.expert_grads is not None and self.num_experts == 64 and self.top_k == 8
                and not self.norm_topk_prob and router_logits.dtype == torch.bfloat16):
            if __package__:
                from .router_kernels import PackedRoutes
            else:
                from router_kernels import PackedRoutes
            top_k_weights, top_k_idx, router_logits = PackedRoutes.apply(router_logits)
        else:
            routing_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
            top_k_weights, top_k_idx = torch.topk(routing_probs, self.top_k, dim=-1)
            if self.norm_topk_prob:
                top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
            top_k_weights = top_k_weights.to(flat_x.dtype)

        if recompute:
            # Retain the exact discrete routing decisions even when memory is tight.
            final_hidden = checkpoint(self._experts, flat_x, top_k_weights, top_k_idx,
                                      use_reentrant=False, preserve_rng_state=False)
        else:
            final_hidden = self._experts(flat_x, top_k_weights, top_k_idx)

        return final_hidden.reshape(bsz, seq_len, hidden_dim), router_logits


def compute_load_balancing_loss(
    all_router_logits: list[torch.Tensor],
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    device = all_router_logits[0].device
    tokens_per_expert = torch.zeros(num_experts, dtype=torch.float32, device=device)
    router_prob_sum = torch.zeros(num_experts, dtype=torch.float32, device=device)
    total_rows = torch.zeros((), dtype=torch.float32, device=device)

    flat_mask = attention_mask.reshape(-1).float() if attention_mask is not None else None
    for layer_logits in all_router_logits:
        probs = F.softmax(layer_logits.float(), dim=-1)
        _, selected = torch.topk(probs, top_k, dim=-1)
        if flat_mask is None:
            ones = torch.ones(selected.numel(), dtype=torch.float32, device=device)
            tokens_per_expert = tokens_per_expert + torch.zeros_like(tokens_per_expert).scatter_add_(
                0, selected.reshape(-1), ones
            )
            router_prob_sum = router_prob_sum + probs.sum(dim=0)
            total_rows = total_rows + float(probs.shape[0])
        else:
            tokens_per_expert = tokens_per_expert + torch.zeros_like(tokens_per_expert).scatter_add_(
                0, selected.reshape(-1), flat_mask.repeat_interleave(top_k)
            )
            router_prob_sum = router_prob_sum + (probs * flat_mask.unsqueeze(-1)).sum(dim=0)
            total_rows = total_rows + flat_mask.sum()

    denom = total_rows.clamp_min(1.0)
    f_i = tokens_per_expert / denom
    p_i = router_prob_sum / denom
    return torch.sum(f_i * p_i) * float(num_experts)


class OlmoeDecoderLayer(nn.Module):
    def __init__(self, cfg: OlmoeConfig, *, attention=True, experts=True):
        super().__init__()
        self.input_layernorm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) if attention else None
        self.self_attn = OlmoeAttention(cfg) if attention else None
        self.post_attention_layernorm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) if experts else None
        self.mlp = OlmoeSparseMoeBlock(cfg) if experts else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sdpa_mask: torch.Tensor | None = None,
        lengths: tuple[int, ...] | None = None,
        recompute: bool = False,
        cu_seqlens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        def attention(h):
            return self.self_attn(self.input_layernorm(h), cos, sin, sdpa_mask, lengths, cu_seqlens)

        if self.self_attn is not None:
            if recompute:
                attn_out = checkpoint(attention, x, use_reentrant=False, preserve_rng_state=False)
            else:
                attn_out = attention(x)
            x = x + attn_out
        if self.mlp is None:
            return x, None
        moe_out, router_logits = self.mlp(self.post_attention_layernorm(x), recompute)
        x = x + moe_out
        return x, router_logits


class _EmbeddingRows(torch.autograd.Function):
    """Accumulate a compact embedding table's gradient into the resident buffer."""

    @staticmethod
    def forward(ctx, weight, unique):
        ctx.save_for_backward(unique)
        ctx.buffer = weight.grad
        return weight.index_select(0, unique)

    @staticmethod
    def backward(ctx, grad):
        (unique,) = ctx.saved_tensors
        # F.embedding has already combined duplicates within this pack.
        # There is exactly one BF16 addition per visited row per pack.
        ctx.buffer.index_add_(0, unique, grad)
        return None, None


class OlmoeBackbone(nn.Module):
    def __init__(self, cfg: OlmoeConfig, stage: int | None = None):
        super().__init__()
        depth = cfg.num_hidden_layers
        # Keep the 5/8/3 expert split. The second prefix and deferred AdamW
        # updates cover the middle forward, including layer 13 attention.
        # Its experts and post-attention norm stay with the output head.
        front = max(1, depth // 3)
        back = front + depth // 2
        attn_back = back + int(depth == 16)
        if stage is None:
            self.spans = (range(depth),)
            self.attn_spans = self.spans
        elif stage == 0:
            self.spans = (range(front), range(back, depth))
            self.attn_spans = (range(front), range(attn_back, depth))
        else:
            self.spans = (range(front, back),)
            self.attn_spans = (range(front, attn_back),)
        # Expert ownership determines router counts, dW arenas and HF splitting.
        self.local_indices = tuple(i for span in self.spans for i in span)
        self.attn_indices = tuple(i for span in self.attn_spans for i in span)
        self.layer_spans = tuple(range(m.start, a.stop) for m, a in zip(self.spans, self.attn_spans))
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size) if stage != 1 else None
        # Keep global layer numbers for the HF state dict on both stages.
        self.layers = nn.ModuleList([
            OlmoeDecoderLayer(cfg, attention=i in self.attn_indices, experts=i in self.local_indices)
            if i in self.local_indices or i in self.attn_indices else None for i in range(depth)
        ])
        self.norm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps) if stage != 1 else None
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        lengths: tuple[int, ...] | None = None,
        hidden: torch.Tensor | None = None,
        keep_layers: int | None = None,
        embedding_layout: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        bsz, seq_len = input_ids.shape
        if hidden is not None:
            x = hidden
        elif embedding_layout is not None and self.embed_tokens.weight.grad is not None:
            unique, inverse = embedding_layout
            x = F.embedding(inverse, _EmbeddingRows.apply(self.embed_tokens.weight, unique))
        else:
            x = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, x.dtype)

        sdpa_mask: torch.Tensor | None = None
        if attention_mask is not None and not bool(attention_mask.all()):
            causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
            allowed = causal[None, None, :, :] & attention_mask[:, None, None, :].bool()
            sdpa_mask = torch.zeros((bsz, 1, seq_len, seq_len), dtype=x.dtype, device=input_ids.device)
            sdpa_mask = sdpa_mask.masked_fill(~allowed, torch.finfo(x.dtype).min)

        cu_seqlens = None
        if lengths is not None and len(lengths) > 1 and bsz == 1 and x.is_cuda and x.dtype == torch.bfloat16:
            cu_seqlens = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32).to(
                x.device, non_blocking=True)
        all_router_logits: list[torch.Tensor] = []
        part = 0 if hidden is None else -1
        span = self.layer_spans[part]
        # Only complete MoE blocks use the expert activation arena.
        full_pack = keep_layers is None or len(self.spans[part]) <= keep_layers
        if (cu_seqlens is not None and x.size(-1) == 2048 and x.is_contiguous() and span
                and full_pack):
            # Carry the residual across the attention and MoE sublayers.
            # Stop at the pipeline cut so only the residual crosses devices.
            if __package__:
                from .norm_kernels import ResidualRMSNorm
            else:
                from norm_kernels import ResidualRMSNorm
            first = self.layers[span.start]
            normed = (first.input_layernorm if first.self_attn is not None else first.post_attention_layernorm)(x)
            for i in span:
                layer = self.layers[i]
                if layer.self_attn is not None:
                    attn = layer.self_attn(normed, cos, sin, sdpa_mask, lengths, cu_seqlens)
                    if layer.mlp is None:
                        # The receiving stage owns the post-attention norm.
                        x = x + attn
                        break
                    post = layer.post_attention_layernorm
                    x, normed = ResidualRMSNorm.apply(x, attn, post.weight, post.eps)
                moe, logits = layer.mlp(normed)
                all_router_logits.append(logits)
                if i + 1 == span.stop:
                    x = x + moe
                else:
                    pre = self.layers[i + 1].input_layernorm
                    x, normed = ResidualRMSNorm.apply(x, moe, pre.weight, pre.eps)
            if self.norm is not None and span is self.layer_spans[-1]:
                x = self.norm(x)
            return x, all_router_logits
        for offset, i in enumerate(span):
            recompute = not full_pack and offset >= keep_layers
            x, r_logits = self.layers[i](x, cos, sin, sdpa_mask, lengths, recompute, cu_seqlens)
            if r_logits is not None:
                all_router_logits.append(r_logits)
        if self.norm is not None and span is self.layer_spans[-1]:
            x = self.norm(x)
        return x, all_router_logits


class OlmoeCausalLM(nn.Module):
    def __init__(self, cfg: OlmoeConfig, stage: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.model = OlmoeBackbone(cfg, stage)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False) if stage != 1 else None
        self.head_plans = {}
        self._init_saved_keys: list[str] | None = None
        self.last_aux_loss: float = 0.0
        self.packed_budget = 4096 if stage == 0 else 7168
        self._pending_dense = [None] * len(self.model.spans)

    def prepare_grad_buffers(self):
        """Allocate gradients together before the variable-length activation buffers."""
        for param in self.parameters():
            param.grad = torch.empty_like(param)
        direct = set()
        self._expert_grads = []
        self._expert_squares = None
        for i in self.model.local_indices:
            mlp = self.model.layers[i].mlp
            if mlp.aligned_experts and mlp.expert_gate.is_cuda and mlp.expert_gate.dtype == torch.bfloat16:
                weights = (mlp.expert_gate, mlp.expert_up, mlp.expert_down)
                direct.update(weights)
                if self._expert_squares is None:
                    # Both ranks can process two deferred packs together.
                    tile_rows = 64 if self.stage is not None else 128
                    tiles = mlp.expert_gate.numel() // (tile_rows * 128)
                    layers = len(self.model.local_indices)
                    self._expert_squares = mlp.expert_gate.new_empty((layers * 3, tiles), dtype=torch.float32)
                start = len(self._expert_grads) * 3
                mlp.expert_grads = _ExpertGrads(tuple(w.grad for w in weights),
                                                self._expert_squares[start:start + 3].unbind())
                self._expert_grads.append(mlp.expert_grads)
        self._dense_grads = [p.grad for p in self.parameters() if p not in direct]
        self._projection_partials = {}
        self._input_rows = None
        self._accum_grads = self._dense_grads
        if direct:
            # Keep up to eight layers per 1536-token pack.
            self.packed_budget = 12288
            if self.stage is not None:
                # On the first pipeline pair, flush_weight_grads writes every
                # element of each deferred projection, even for a singleton.
                overwritten = set()
                for i in self.model.attn_indices:
                    attn = self.model.layers[i].self_attn
                    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                        if proj.bias is None:
                            overwritten.add(proj.weight.grad)
                if self.lm_head is not None:
                    overwritten.add(self.lm_head.weight.grad)
                self._accum_grads = [g for g in self._dense_grads if g not in overwritten]

    def reset_grad_buffers(self, num_packs=1, *, pipeline=False, input_rows=None):
        """First expert backward overwrites all tiles, including unrouted experts."""
        self._projection_partials.clear()
        self._paired_step = pipeline and num_packs == 2
        clear = self._accum_grads if pipeline else self._dense_grads
        if input_rows is not None and self._expert_squares is not None:
            # Initialize the whole buffer once. Only rows written by the
            # previous step need clearing before accumulating the next one.
            embed = self.model.embed_tokens.weight.grad
            if self._input_rows is not None:
                embed.index_fill_(0, self._input_rows, 0)
                clear = [g for g in clear if g is not embed]
            self._input_rows = input_rows
        else:
            self._input_rows = None
        torch._foreach_zero_(clear)
        for grads in self._expert_grads:
            grads.accumulate = False
            grads.remaining = num_packs

    def dense_grad_norms(self):
        # Group the small FP32 partials by grid size. This avoids reading
        # the entire vocabulary and all attention gradients after the pipeline.
        groups = {}
        for grad, squares in self._projection_partials.items():
            groups.setdefault(squares.numel(), []).append(grad)
        norms = {}
        for group in groups.values():
            parts = torch.stack([self._projection_partials[g] for g in group])
            values = parts.sum(1).sqrt().to(group[0].dtype)
            norms.update(zip(group, values.unbind()))

        # All other gradients, including partial accumulations and cuBLAS
        # fallbacks, still use the regular norm. Rows outside the step-wide
        # embedding union are zero, even with nonzero Adam moments.
        remaining = [g for g in self._dense_grads if g not in norms]
        inputs = remaining
        if self._input_rows is not None:
            embed = self.model.embed_tokens.weight.grad
            inputs = [g.index_select(0, self._input_rows) if g is embed else g for g in remaining]
        norms.update(zip(remaining, torch._foreach_norm(inputs, 2)))
        return torch.stack([norms[g] for g in self._dense_grads])

    def defer_weight_grads(self, span):
        if not self._expert_grads:
            return
        pending = self._pending_dense[span] = {}
        for i in self.model.spans[span]:
            layer = self.model.layers[i]
            grads = layer.mlp.expert_grads
            grads.pending = []
            # Subsequent pairs must preserve the already accumulated dW.
            grads.scratch_rows = None if grads.accumulate else 0
        for i in self.model.attn_spans[span]:
            self.model.layers[i].self_attn.pending = pending

    @torch.no_grad()
    def flush_weight_grads(self, span, first_pair):
        pending = self._pending_dense[span]
        if pending is None:
            return
        for i in self.model.attn_spans[span]:
            self.model.layers[i].self_attn.pending = None
        for i in reversed(self.model.spans[span]):
            grads = self.model.layers[i].mlp.expert_grads
            queue = grads.pending
            grads.scratch_rows = None
            if len(queue) == 2 and not queue[0].add:
                # Both packs are resident. The GEMM may reduce both sets of
                # routes in FP32 before storing a single BF16 gradient.
                # Intermediate dW must stay readable by later accumulations.
                # Only AdamW consumes a final gradient with fused partial norms.
                packing = grads.packing if grads.remaining == 0 else (None, None, None)
                queue[0].write(grads.buffers, queue[1], packing)
            else:
                for work in queue:
                    work.write(grads.buffers)
            queue.clear()
            grads.pending = None
        # Only a complete pair has final projection dW at this point.
        partials = self._projection_partials if self._paired_step and first_pair else None
        if first_pair and pending and self.cfg.hidden_size == 2048:
            if __package__:
                from .packed_kernels import flush_attention_dw
            else:
                from packed_kernels import flush_attention_dw
            for i in reversed(self.model.attn_spans[span]):
                flush_attention_dw(self.model.layers[i].self_attn, pending, partials)
        for buf, products in pending.items():
            if (first_pair and len(products) == 2 and buf.shape in ((2048, 2048), (50304, 2048))
                    and buf.is_cuda and buf.dtype == torch.bfloat16
                    and all(x.is_contiguous() and dy.is_contiguous() for dy, x in products)):
                if __package__:
                    from .packed_kernels import paired_linear_dw
                else:
                    from packed_kernels import paired_linear_dw
                paired_linear_dw(buf, *products, partials=partials)
                continue
            # Other shapes, singletons and later accumulations.
            for i, (dy, x) in enumerate(products):
                if first_pair and i == 0:
                    torch.mm(dy.T, x, out=buf)
                else:
                    buf.add_(dy.T @ x)
        pending.clear()
        self._pending_dense[span] = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden, all_router_logits = self.model(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        logits = self.lm_head(hidden)
        if labels is None:
            return logits, None

        shift_logits = logits[:, :-1, :].contiguous().float()
        del logits
        shift_labels = labels[:, 1:].contiguous()
        ce_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=ignore_index,
        )
        aux_loss = compute_load_balancing_loss(
            all_router_logits,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
            attention_mask=attention_mask,
        )
        self.last_aux_loss = float(aux_loss.detach().item())
        loss = ce_loss + self.cfg.router_aux_loss_coef * aux_loss
        return None, loss

    def forward_packed(self, batch, incoming: torch.Tensor | None = None, prefix_logits=None):
        """The outer stage retains its prefix logits until the matching suffix."""
        lengths = batch.lengths
        n = sum(lengths)
        hidden = None
        prior = [] if prefix_logits is None else list(prefix_logits.split(self.cfg.num_experts, dim=1))
        if incoming is not None:
            h = self.cfg.hidden_size
            hidden = incoming[:, :h].contiguous().unsqueeze(0)
            if incoming.size(1) > h:
                prior.extend(incoming[:, h:].split(self.cfg.num_experts, dim=1))

        hidden, routers = self.model(batch.input_ids, position_ids=batch.position_ids,
                                     lengths=lengths, hidden=hidden, keep_layers=self.packed_budget // n,
                                     embedding_layout=batch.embedding_layout)
        if self.stage == 0 and incoming is None:
            return hidden.squeeze(0), torch.cat(routers, dim=1)
        routers = [*prior, *routers]
        if self.stage == 1:
            return torch.cat([hidden.squeeze(0), *routers], dim=1)

        # Baseline uses mbs=1. Normalize CE by *each* example's supervised
        # token count, and compute its router frequencies across all layers.
        if (hidden.is_cuda and hidden.dtype == torch.bfloat16 and batch.loss_rows is not None
                and all(batch.loss_lengths)):
            if __package__:
                from .packed_kernels import TokenCrossEntropy
            else:
                from packed_kernels import TokenCrossEntropy
            rows = batch.loss_rows
            # Keep alignment rows through the head. CE writes their zero
            # gradients directly, avoiding a full vocabulary slice backward.
            active = _align_rows(hidden.squeeze(0).index_select(0, rows))
            logits = _project_rows(self.lm_head, active, active.size(0), self._pending_dense[-1],
                                   self.head_plans.get(active.size(0)))
            per_token = TokenCrossEntropy.apply(logits, batch.targets.index_select(0, rows))
            if (len(routers) == 16 and self.cfg.num_experts == 64 and self.cfg.num_experts_per_tok == 8
                    and batch.bounds is not None and max(lengths) <= 2048):
                if __package__:
                    from .router_kernels import PackedObjective
                else:
                    from router_kernels import PackedObjective
                probs = F.softmax(torch.stack(routers, dim=1).float(), dim=-1)
                return PackedObjective.apply(per_token, probs, batch.bounds, max(lengths),
                                             self.cfg.router_aux_loss_coef)
            ce = torch.stack([part.sum() / part.numel() for part in per_token.split(batch.loss_lengths)])
        else:
            logits = _project_rows(self.lm_head, hidden.squeeze(0), n, self._pending_dense[-1])
            per_token = F.cross_entropy(logits.float(), batch.targets, ignore_index=-100, reduction="none")
            ce = torch.stack([loss.sum() / target.ne(-100).sum()
                              for loss, target in zip(per_token.split(lengths), batch.targets.split(lengths))])
        probs = F.softmax(torch.stack(routers, dim=1).float(), dim=-1)
        selected = probs.topk(self.cfg.num_experts_per_tok, dim=-1).indices
        aux = []
        for p, idx in zip(probs.split(lengths), selected.split(lengths)):
            counts = p.new_zeros(self.cfg.num_experts)
            counts.scatter_add_(0, idx.flatten(), p.new_ones(idx.numel()))
            rows = p.size(0) * p.size(1)
            aux.append(((counts / rows) * p.mean((0, 1))).sum() * self.cfg.num_experts)
        aux = torch.stack(aux)
        return (ce + self.cfg.router_aux_loss_coef * aux).sum(), aux.detach().sum()

    @classmethod
    def from_hf_safetensors(
        cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16, stage: int | None = None
    ) -> "OlmoeCausalLM":
        st_files = sorted(model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors found in {model_dir}")
        sd: dict[str, torch.Tensor] = {}
        for fp in st_files:
            sd.update(load_file(str(fp), device="cpu"))

        cfg = OlmoeConfig.from_model_dir(model_dir)
        # Materialize only this stage's parameters. The non-persistent RoPE
        # buffer has no checkpoint entry and must be built on a real device.
        with torch.device("meta"):
            model = cls(cfg, stage)
        model.model.rotary_emb = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        model._init_saved_keys = sorted(sd.keys())
        for i in model.model.local_indices:
            prefix = f"model.layers.{i}.mlp."
            for name in OlmoeSparseMoeBlock.projections:
                sd[prefix + "expert_" + name] = torch.stack([
                    sd.pop(f"{prefix}experts.{e}.{name}_proj.weight") for e in range(cfg.num_experts)
                ])
        if stage is not None:
            sd = {key: sd[key] for key in model.state_dict()}
        model.load_state_dict(sd, strict=True, assign=True)
        return model.to(dtype=dtype)

    def hf_state_dict(self, state_dict_override=None):
        raw = self.state_dict() if state_dict_override is None else state_dict_override
        out = {k: t.detach().cpu().contiguous() for k, t in raw.items()}
        for i in self.model.local_indices:
            prefix = f"model.layers.{i}.mlp."
            for name in OlmoeSparseMoeBlock.projections:
                weights = out.pop(prefix + "expert_" + name)
                for e, weight in enumerate(weights.unbind()):
                    out[f"{prefix}experts.{e}.{name}_proj.weight"] = weight
        return out

    def export_hf_safetensors(
        self,
        src_model_dir: Path,
        out_dir: Path,
        state_dict_override: dict[str, torch.Tensor] | None = None,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_sd = self.hf_state_dict(state_dict_override)
        if self.stage is None:
            if self._init_saved_keys is not None and sorted(out_sd) != self._init_saved_keys:
                raise ValueError("Exported HF keys differ from the input checkpoint")
            save_file(out_sd, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
        else:
            # Stage ownership is disjoint, so only shard metadata needs gathering.
            name = f"model-{self.stage + 1:05d}-of-00002.safetensors"
            save_file(out_sd, str(out_dir / name), metadata={"format": "pt"})
            shards = [None, None]
            torch.distributed.all_gather_object(shards, (name, list(out_sd), sum(t.nbytes for t in out_sd.values())))
            if self.stage != 0:
                return
            keys = [key for _, names, _ in shards for key in names]
            if sorted(keys) != self._init_saved_keys:
                raise ValueError("Pipeline shards do not exactly cover input HF keys")
            index = {
                "metadata": {"total_size": sum(size for _, _, size in shards)},
                "weight_map": {key: file for file, names, _ in shards for key in names},
            }
            (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        for fname in (
            "config.json",
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ):
            src = src_model_dir / fname
            if src.exists():
                shutil.copy2(src, out_dir / fname)


def load_trivial_model(model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> OlmoeCausalLM:
    return OlmoeCausalLM.from_hf_safetensors(model_dir, dtype=dtype)
