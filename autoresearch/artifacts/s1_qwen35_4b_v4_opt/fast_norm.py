"""Fused BF16 Qwen RMSNorms. Reductions and the SiLU gate use FP32."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=["M"])
def _norm_forward(X, W, Gate, Y, Inv, M, EPS: tl.constexpr,
                  N: tl.constexpr, STRIDE: tl.constexpr, ROWS: tl.constexpr,
                  BLOCK: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    valid = (row[:, None] < M) & (col[None, :] < N)
    src = row[:, None] * STRIDE + col[None, :]
    dst = row[:, None] * N + col[None, :]
    x = tl.load(X + src, valid, 0.).to(tl.float32)
    w = tl.load(W + col, col < N, 0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / N + EPS)
    tl.store(Inv + row, inv, row < M)
    normalized = x * inv[:, None]
    if Gate is None:
        y = normalized * (1. + w[None, :])
    else:
        # The gated variant rounds the normalized input and the weighted
        # product separately, before multiplying by the FP32 activation.
        g = tl.load(Gate + dst, valid, 0.).to(tl.float32)
        u = normalized.to(tl.bfloat16).to(tl.float32)
        weighted = (u * w[None, :]).to(tl.bfloat16).to(tl.float32)
        y = weighted * (g / (1. + tl.exp(-g)))
    tl.store(Y + dst, y, valid)


@triton.jit(do_not_specialize_on_alignment=["M"])
def _norm_backward(X, W, Gate, Inv, DY, DX, DW, DG, M, N: tl.constexpr,
                   STRIDE: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    valid = (row[:, None] < M) & (col[None, :] < N)
    src = row[:, None] * STRIDE + col[None, :]
    dst = row[:, None] * N + col[None, :]
    x = tl.load(X + src, valid, 0.).to(tl.float32)
    w = tl.load(W + col, col < N, 0.).to(tl.float32)
    inv = tl.load(Inv + row, row < M, 0.)
    dy = tl.load(DY + dst, valid, 0.).to(tl.float32)
    u = x * inv[:, None]
    if Gate is None:
        du = dy * (1. + w[None, :])
        dw = dy * u
    else:
        g = tl.load(Gate + dst, valid, 0.).to(tl.float32)
        rounded = u.to(tl.bfloat16).to(tl.float32)
        weighted = (rounded * w[None, :]).to(tl.bfloat16).to(tl.float32)
        denom = 1. + tl.exp(-g)
        sig = 1. / denom
        dg = (dy * weighted) * sig * (1. + g * (1. - sig))
        tl.store(DG + dst, dg, valid)
        dweighted = (dy * (g / denom)).to(tl.bfloat16).to(tl.float32)
        du = (dweighted * w[None, :]).to(tl.bfloat16).to(tl.float32)
        dw = dweighted * rounded
    tl.store(DW + dst, dw, valid)
    dot = tl.sum(du * x, 1)
    correction = -dot * inv * inv * inv / N
    dx = du * inv[:, None] + x * correction[:, None]
    tl.store(DX + dst, dx, valid)


class FusedRMSNorm(torch.autograd.Function):
    """Zero-centered with no gate, ordinary weight with a SiLU gate."""

    @staticmethod
    def forward(ctx, x, weight, eps, gate):
        width = x.size(-1)
        # q_proj interleaves the query and gate, hence a non-unit row pitch.
        flat = x.reshape(-1, width)
        rows = flat.size(0)
        block = triton.next_power_of_2(width)
        group = max(1, 1024 // block)
        ctx.grid = (triton.cdiv(rows, group),)
        ctx.shape_args = (rows, width, flat.stride(0), group, block)
        out = torch.empty(flat.shape, device=x.device, dtype=x.dtype)
        inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        _norm_forward[ctx.grid](flat, weight, gate, out, inv, rows, eps, *ctx.shape_args[1:])
        ctx.save_for_backward(flat, weight, gate, inv)
        return out.view_as(x)

    @staticmethod
    def backward(ctx, dy):
        flat, weight, gate, inv = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(dy)
        dg = torch.empty_like(dy) if gate is not None else None
        # Sum after rounding each gated weight contribution to BF16, as
        # in the broadcast multiply's backward. Plain RMSNorm sums in FP32.
        dw = torch.empty(flat.shape, device=dy.device,
                         dtype=torch.float32 if gate is None else dy.dtype)
        _norm_backward[ctx.grid](flat, weight, gate, inv, dy, dx, dw, dg, *ctx.shape_args)
        return dx, dw.sum(0).to(weight.dtype), None, dg


@triton.jit
def _rotate_qk(Q, K, Cos, Sin, OutQ, OutK, QH: tl.constexpr, KH: tl.constexpr,
               INVERSE: tl.constexpr):
    # Four 256-wide heads per program. RoPE pairs (i, i+32) in the
    # first 64 columns and copies the other 192 without arithmetic.
    token = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, 1024)
    col = lane % 256
    if group < QH // 4:
        src = Q
        dst = OutQ
        base = token * QH * 256 + group * 1024
    else:
        src = K
        dst = OutK
        base = token * KH * 256 + (group - QH // 4) * 1024
    x = tl.load(src + base + lane)
    other = tl.load(src + base + (lane ^ 32), col < 64, 0.).to(tl.float32)
    # Both halves of the rotary table contain the same frequencies.
    pos = token * 64 + col % 32
    c = tl.load(Cos + pos).to(tl.float32)
    s = tl.load(Sin + pos).to(tl.float32)
    if INVERSE:
        s = -s
    a = (x.to(tl.float32) * c).to(tl.bfloat16).to(tl.float32)
    b = (other * s).to(tl.bfloat16).to(tl.float32)
    rot = a + tl.where(col < 32, -b, b)
    tl.store(dst + base + lane, tl.where(col < 64, rot.to(tl.bfloat16), x))


class PackedRotary(torch.autograd.Function):
    """Rotate normalized native Q and KV heads without slice/cat backwards."""

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        ctx.heads = (q.size(2), k.size(2))
        ctx.grid = (q.size(1), sum(ctx.heads) // 4)
        oq, ok = torch.empty_like(q), torch.empty_like(k)
        _rotate_qk[ctx.grid](q, k, cos, sin, oq, ok, *ctx.heads, False)
        return oq, ok

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        dq, dk = dq.contiguous(), dk.contiguous()
        iq, ik = torch.empty_like(dq), torch.empty_like(dk)
        _rotate_qk[ctx.grid](dq, dk, cos, sin, iq, ik, *ctx.heads, True)
        return iq, ik, None, None
