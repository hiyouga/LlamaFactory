"""Compact causal convolution, gates and chunk layout for Qwen3.5 DeltaNet."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit(do_not_specialize_on_alignment=["T"])
def _gates(A, B, LogRate, Bias, G, Beta, DG, DBeta, DA, DB, Partial,
           T, H: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.arange(0, H)
    off = t[:, None] * H + h[None, :]
    mask = t[:, None] < T
    rate = libdevice.exp(tl.load(LogRate + h).to(tl.float32))
    a = tl.load(A + off, mask, 0.).to(tl.float32)
    z = a + tl.load(Bias + h)[None, :].to(tl.float32)
    ez = libdevice.exp(z)
    sp = tl.where(z > 20., z, libdevice.log1p(ez))
    if DG is None:
        b = tl.load(B + off, mask, 0.).to(tl.float32)
        tl.store(G + off, -rate[None, :] * sp, mask)
        tl.store(Beta + off, 1. / (1. + libdevice.exp(-b)), mask)
    else:
        dg = tl.load(DG + off, mask, 0.).to(tl.float32)
        dbeta = tl.load(DBeta + off, mask, 0.).to(tl.float32)
        y = tl.load(Beta + off, mask, 0.).to(tl.float32)
        dsp = -rate[None, :] * dg
        dz = tl.where(z > 20., dsp, dsp * ez / (ez + 1.))
        tl.store(DA + off, dz, mask)
        tl.store(DB + off, dbeta * (1. - y) * y, mask)
        base = tl.program_id(0) * 2 * H + h
        tl.store(Partial + base, -rate * tl.sum(dg * sp, 0))
        tl.store(Partial + base + H, tl.sum(dz, 0))


class CompactGates(torch.autograd.Function):
    """Compute the decay in FP32 and keep the sigmoid gate in BF16."""

    @staticmethod
    def forward(ctx, a, b, log_rate, bias):
        _, t, h = a.shape
        ctx.grid = (triton.cdiv(t, 32),)
        ctx.args = (t, h, 32)
        g = torch.empty_like(a, dtype=torch.float32)
        beta = torch.empty_like(b)
        _gates[ctx.grid](a, b, log_rate, bias, g, beta, None, None, None, None, None, *ctx.args)
        ctx.save_for_backward(a, log_rate, bias, beta)
        return g, beta

    @staticmethod
    def backward(ctx, dg, dbeta):
        a, log_rate, bias, beta = ctx.saved_tensors
        da, db = torch.empty_like(a), torch.empty_like(beta)
        partial = a.new_empty((ctx.grid[0], 2, a.size(2)), dtype=torch.float32)
        _gates[ctx.grid](a, None, log_rate, bias, None, beta, dg.contiguous(), dbeta.contiguous(),
                         da, db, partial, *ctx.args)
        dlog_rate, dbias = partial.sum(0).to(log_rate.dtype).unbind()
        return da, db, dlog_rate, dbias


@triton.jit(do_not_specialize_on_alignment=["T", "Split"])
def _causal_conv(X, W, Y, T, Split, C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # Compact [tokens, channels]. Each row can read up to three previous
    # rows, stopping at the start of its own sequence.
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    start = tl.where(t < Split, 0, Split)
    y = tl.full((BT, BC), 0., tl.float32)
    for i in tl.static_range(4):
        src = t + i - 3
        valid = (t < T) & (src >= start)
        x = tl.load(X + src[:, None] * C + c[None, :], valid[:, None], 0.)
        w = tl.load(W + c * 4 + i)
        y += x.to(tl.float32) * w[None, :].to(tl.float32)
    tl.store(Y + t[:, None] * C + c[None, :], y, t[:, None] < T)


@triton.jit(do_not_specialize_on_alignment=["T", "Split"])
def _causal_conv_backward(X, W, DY, DX, DW, T, Split, C: tl.constexpr,
                          BT: tl.constexpr, BC: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    end = tl.where(t < Split, Split, T)
    off = t[:, None] * C + c[None, :]
    x = tl.load(X + off, t[:, None] < T, 0.).to(tl.float32)
    dx = tl.full((BT, BC), 0., tl.float32)
    for i in tl.static_range(4):
        dst = t + 3 - i
        dy = tl.load(DY + dst[:, None] * C + c[None, :], dst[:, None] < end[:, None], 0.)
        w = tl.load(W + c * 4 + i)
        dx += dy.to(tl.float32) * w[None, :].to(tl.float32)
        dw = tl.sum(x * dy.to(tl.float32), 0)
        tl.store(DW + (tl.program_id(0) * 4 + i) * C + c, dw)
    tl.store(DX + off, dx, t[:, None] < T)


class CompactCausalConv(torch.autograd.Function):
    """Four-tap depthwise convolution without padded, channel-first copies."""

    @staticmethod
    def forward(ctx, x, weight, split):
        _, tokens, channels = x.shape
        ctx.grid = (triton.cdiv(tokens, 16), channels // 128)
        ctx.args = (tokens, split, channels, 16, 128)
        ctx.save_for_backward(x, weight)
        y = torch.empty_like(x)
        _causal_conv[ctx.grid](x, weight, y, *ctx.args)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = torch.empty_like(x)
        dw = x.new_empty((ctx.grid[0], 4, x.size(-1)), dtype=torch.float32)
        _causal_conv_backward[ctx.grid](x, weight, dy.contiguous(), dx, dw, *ctx.args)
        dw = dw.sum(0).to(weight.dtype).t().contiguous().view_as(weight)
        return dx, dw, None


@triton.jit
def _prepare(X, Q, K, V, Rows, S, BH, HEADS: tl.constexpr, D: tl.constexpr,
             TIME: tl.constexpr, SCALE: tl.constexpr):
    # Read [B, 4*H*D, S] or gather [1, tokens, 4*H*D] via Rows.
    bh = tl.program_id(1)
    batch = bh // HEADS
    head = bh % HEADS
    t = tl.program_id(0) * TIME + tl.arange(0, TIME)
    d = tl.arange(0, D)
    if Rows is None:
        pitch = S
        src = ((batch * 4 * HEADS + head) * D + d[None, :]) * S + t[:, None]
        valid = t[:, None] < S
    else:
        pitch = 1
        token = tl.load(Rows + t)
        src = (token[:, None] * 4 * HEADS + head) * D + d[None, :]
        valid = token[:, None] >= 0
    row = (t // 64 * BH + 2 * bh) * 64 + t % 64
    dst = row[:, None] * D + d[None, :]
    q = tl.load(X + src, valid, 0.).to(tl.float32)
    k = tl.load(X + HEADS * D * pitch + src, valid, 0.).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) + 1.e-6)[:, None] * SCALE
    k = k * tl.rsqrt(tl.sum(k * k, 1) + 1.e-6)[:, None]
    values = X + (2 * HEADS + head) * D * pitch
    for i in tl.static_range(2):
        offset = dst + i * 64 * D
        v = tl.load(values + i * D * pitch + src, valid, 0.)
        tl.store(Q + offset, q)
        tl.store(K + offset, k)
        tl.store(V + offset, v)


@triton.jit
def _l2_grad(x, dy, scale: tl.constexpr):
    inv = tl.rsqrt(tl.sum(x * x, 1) + 1.e-6)
    du = dy * scale
    dot = tl.sum(x * du, 1)
    dx = du * inv[:, None] - x * (dot * inv * inv * inv)[:, None]
    # The reference casts each expanded head's gradient back to BF16
    # before the repeat_interleave backward reduces the two heads.
    return dx.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _prepare_backward(X, DQ, DK, DV, DX, Rows, S, BH, HEADS: tl.constexpr,
                      D: tl.constexpr, TIME: tl.constexpr, SCALE: tl.constexpr):
    bh = tl.program_id(1)
    batch = bh // HEADS
    head = bh % HEADS
    t = tl.program_id(0) * TIME + tl.arange(0, TIME)
    d = tl.arange(0, D)
    row = (t // 64 * BH + 2 * bh) * 64 + t % 64
    src = row[:, None] * D + d[None, :]
    if Rows is None:
        pitch = S
        dst = ((batch * 4 * HEADS + head) * D + d[None, :]) * S + t[:, None]
        valid = t[:, None] < S
    else:
        pitch = 1
        token = tl.load(Rows + t)
        dst = (token[:, None] * 4 * HEADS + head) * D + d[None, :]
        valid = token[:, None] >= 0
    q = tl.load(X + dst, valid, 0.).to(tl.float32)
    k = tl.load(X + HEADS * D * pitch + dst, valid, 0.).to(tl.float32)
    dq = tl.zeros((TIME, D), tl.float32)
    dk = tl.zeros((TIME, D), tl.float32)
    for i in tl.static_range(2):
        offset = src + i * 64 * D
        dq += _l2_grad(q, tl.load(DQ + offset), SCALE)
        dk += _l2_grad(k, tl.load(DK + offset), 1.)
        dv = tl.load(DV + offset)
        tl.store(DX + (2 * HEADS + head + i) * D * pitch + dst, dv, valid)
    tl.store(DX + dst, dq, valid)
    tl.store(DX + HEADS * D * pitch + dst, dk, valid)


class PrepareDeltaQKV(torch.autograd.Function):
    """Fuse head expansion, transpose, FP32 normalization and chunk padding."""

    @staticmethod
    def forward(ctx, x, heads, dim, padded, rows=None):
        batch = x.size(0)
        # Logical length of the flat chunk stream. Rows masks its final
        # partial chunks, independent of the real token count's alignment.
        length = x.size(-1) if rows is None else padded
        shape = (padded // 64, batch * 2 * heads, 64, dim)
        q = torch.empty(shape, device=x.device, dtype=torch.float32)
        k, v = torch.empty_like(q), torch.empty_like(q)
        tile = 16
        ctx.grid = (padded // tile, batch * heads)
        ctx.args = (length, batch * 2 * heads, heads, dim, tile, dim ** -0.5)
        ctx.save_for_backward(x, rows)
        _prepare[ctx.grid](x, q, k, v, rows, *ctx.args)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, rows = ctx.saved_tensors
        dx = torch.empty_like(x)
        _prepare_backward[ctx.grid](x, dq.contiguous(), dk.contiguous(), dv.contiguous(),
                                    dx, rows, *ctx.args)
        return dx, None, None, None, None


@triton.jit
def _output_layout(Chunks, Tokens, Indices, S, BH, H: tl.constexpr, BACKWARD: tl.constexpr):
    # Each tile covers eight adjacent value heads of one real token.
    row = tl.program_id(0)
    pos = tl.load(Indices + row).to(tl.int32)
    t = pos % S
    head = tl.program_id(1) * 8 + tl.arange(0, 8)
    col = tl.arange(0, 128)
    group = (t // 64) * BH + (pos // S) * H + head
    chunk = ((group * 64 + t % 64) * 128)[:, None] + col[None, :]
    token = ((row * H + head) * 128)[:, None] + col[None, :]
    if BACKWARD:
        tl.store(Chunks + chunk, tl.load(Tokens + token).to(tl.float32))
    else:
        tl.store(Tokens + token, tl.load(Chunks + chunk))


class CompactDeltaOutput(torch.autograd.Function):
    """Gather chunk-major FP32 outputs straight into the BF16 gate layout."""

    @staticmethod
    def forward(ctx, out, indices, length, heads):
        ctx.save_for_backward(indices)
        ctx.shape = out.shape
        ctx.grid = (indices.numel(), heads // 8)
        ctx.args = (length, out.size(1), heads)
        tokens = out.new_empty((1, indices.numel(), heads * 128), dtype=torch.bfloat16)
        _output_layout[ctx.grid](out, tokens, indices, *ctx.args, False)
        return tokens

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        # Input indices are unique. Unselected padding has zero adjoint.
        dx = grad.new_zeros(ctx.shape, dtype=torch.float32)
        _output_layout[ctx.grid](dx, grad.contiguous(), indices, *ctx.args, True)
        return dx, None, None, None
