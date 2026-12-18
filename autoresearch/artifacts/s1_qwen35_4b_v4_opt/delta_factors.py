"""FP32 chunk factors and their adjoints for 64-token, 128-wide DeltaNet.

Each matrix batch is flattened in (chunk, sample, value head) order.
The recurrent state stays outside this operation, in _DeltaRecurrence.
"""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize_on_alignment=["S"])
def _pack_gates(G, B, Decay, Beta, Rows, S, BH, H: tl.constexpr):
    group = tl.program_id(0)
    lane = tl.arange(0, 64)
    t = group // BH * 64 + lane
    if Rows is None:
        src = ((group % BH // H) * S + t) * H + group % H
        valid = t < S
    else:
        row = tl.load(Rows + t)
        src = row * H + group % H
        valid = row >= 0
    dst = group * 64 + lane
    tl.store(Decay + dst, tl.load(G + src, valid, 0.))
    tl.store(Beta + dst, tl.load(B + src, valid, 0.).to(tl.float32))


@triton.jit
def _prepare(Q, K, V, Beta, Cum, Left, RHS, Qp, Ks, Fade, TILE: tl.constexpr):
    group = tl.program_id(0)
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, 128)
    token = group * 64 + row
    off = token[:, None] * 128 + col[None, :]
    q = tl.load(Q + off)
    k = tl.load(K + off)
    v = tl.load(V + off)
    b = tl.load(Beta + token)
    t = tl.load(Cum + token)
    last = tl.load(Cum + group * 64 + 63)
    prefix = tl.exp(t)
    suffix = tl.exp(last - t)
    kb = k * b[:, None]

    # Stack the left operands of (beta*K) K^T and Q K^T for one bmm.
    left = group * (128 * 128) + row[:, None] * 128 + col[None, :]
    tl.store(Left + left, kb)
    tl.store(Left + left + 64 * 128, q)
    # Column-major RHS permits an in-place TRSM with no packing copy.
    rhs = group * (256 * 64) + col[None, :] * 64 + row[:, None]
    tl.store(RHS + rhs, v * b[:, None])
    tl.store(RHS + rhs + 128 * 64, kb * prefix[:, None])
    tl.store(Qp + off, q * prefix[:, None])
    tl.store(Ks + off, k * suffix[:, None])
    if tl.program_id(1) == 0:
        tl.store(Fade + group, tl.exp(last))


@triton.jit
def _decay_grams(Gram, Cum, System, Local, TILE: tl.constexpr):
    group = tl.program_id(0)
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, 64)
    ti = tl.load(Cum + group * 64 + row)
    tj = tl.load(Cum + group * 64 + col)
    # Mask before exp: above-diagonal differences can be large and positive.
    decay = tl.exp(tl.where(row[:, None] >= col[None, :],
                            ti[:, None] - tj[None, :], -float("inf")))
    ij = row[:, None] * 64 + col[None, :]
    src = Gram + group * (128 * 64) + ij
    dst = group * (64 * 64) + ij
    tl.store(System + dst, tl.load(src) * decay)
    tl.store(Local + dst, tl.load(src + 64 * 64) * decay)


@triton.jit
def _pack_solve_grad(DV, DC, RHS):
    # Both adjoints arrive row-major from the recurrence. Transpose in
    # tiles to avoid strided reads in a cat over two transposed tensors.
    group = tl.program_id(0)
    tile = tl.program_id(1)
    row = (tile % 2) * 32 + tl.arange(0, 32)
    col = (tile // 2) * 32 + tl.arange(0, 32)
    off = (group * 64 + row[:, None]) * 128 + col[None, :]
    dst = (group * 256 + col[:, None]) * 64 + row[None, :]
    tl.store(RHS + dst, tl.trans(tl.load(DV + off)))
    tl.store(RHS + dst + 128 * 64, tl.trans(tl.load(DC + off)))


@triton.jit
def _decay_grams_backward(Cum, System, Local, Product, DLocal, DGram, DT):
    group = tl.program_id(0)
    idx = tl.arange(0, 64)
    ij = idx[:, None] * 64 + idx[None, :]
    src = group * (64 * 64) + ij
    t = tl.load(Cum + group * 64 + idx)
    decay = tl.exp(tl.where(idx[:, None] >= idx[None, :],
                            t[:, None] - t[None, :], -float("inf")))
    # dL = -tril(dRHS @ solution.T, -1). The implicit diagonal is constant.
    dl = tl.where(idx[:, None] > idx[None, :], -tl.load(Product + src), 0.)
    da = tl.load(DLocal + src)
    dst = DGram + group * (128 * 64) + ij
    tl.store(dst, dl * decay)
    tl.store(dst + 64 * 64, da * decay)
    # Each exp(t_i - t_j) contributes to row i and negatively to column j.
    dt = dl * tl.load(System + src) + da * tl.load(Local + src)
    tl.store(DT + group * 64 + idx, tl.sum(dt, 1) - tl.sum(dt, 0))


@triton.jit
def _prepare_backward(Left, K, V, Beta, Cum, DLeft, DRHS, DQp, DKs, DQ, DK, DV,
                      DBeta, DPrefix, DSuffix, TILE: tl.constexpr):
    group = tl.program_id(0)
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, 128)
    token = group * 64 + row
    off = token[:, None] * 128 + col[None, :]
    left = group * (128 * 128) + row[:, None] * 128 + col[None, :]
    rhs = group * (256 * 64) + col[None, :] * 64 + row[:, None]
    b = tl.load(Beta + token)
    t = tl.load(Cum + token)
    last = tl.load(Cum + group * 64 + 63)
    prefix = tl.exp(t)
    suffix = tl.exp(last - t)
    dvb = tl.load(DRHS + rhs)
    dc = tl.load(DRHS + rhs + 128 * 64)
    dkb = tl.load(DLeft + left) + dc * prefix[:, None]
    dqp = tl.load(DQp + off)
    dks = tl.load(DKs + off)
    # DK already contains the right-operand gradient of the stacked bmm.
    dk = tl.load(DK + off) + dks * suffix[:, None] + dkb * b[:, None]
    dq = tl.load(DLeft + left + 64 * 128) + dqp * prefix[:, None]
    tl.store(DQ + off, dq)
    tl.store(DK + off, dk)
    tl.store(DV + off, dvb * b[:, None])
    k = tl.load(K + off)
    v = tl.load(V + off)
    kb = tl.load(Left + left)
    q = tl.load(Left + left + 64 * 128)
    tl.store(DBeta + token, tl.sum(dkb * k, 1) + tl.sum(dvb * v, 1))
    tl.store(DPrefix + token, (tl.sum(dc * kb, 1) + tl.sum(dqp * q, 1)) * prefix)
    tl.store(DSuffix + token, tl.sum(dks * k, 1) * suffix)


@triton.jit(do_not_specialize_on_alignment=["S"])
def _unpack_grads(DT, DPrefix, DSuffix, Fade, DFade, DBeta, DG, DB, Rows, S, BH, H: tl.constexpr):
    group = tl.program_id(0)
    lane = tl.arange(0, 64)
    token = group * 64 + lane
    t = group // BH * 64 + lane
    if Rows is None:
        dst = ((group % BH // H) * S + t) * H + group % H
        valid = t < S
    else:
        row = tl.load(Rows + t)
        dst = row * H + group % H
        valid = row >= 0
    ds = tl.load(DSuffix + token)
    # Suffix and fade both depend on the final (possibly padded) prefix.
    last = tl.sum(ds, 0) + tl.load(Fade + group) * tl.load(DFade + group)
    dt = tl.load(DT + token) + tl.load(DPrefix + token) - ds + tl.where(lane == 63, last, 0.)
    dg = tl.cumsum(dt, 0, reverse=True)
    tl.store(DG + dst, dg, valid)
    tl.store(DB + dst, tl.load(DBeta + token), valid)


class DeltaFactors(torch.autograd.Function):
    """Build both WY factors in one FP32 triangular solve per chunk batch."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta, rows=None):
        n, bh = q.shape[:2]
        groups = n * bh
        s, heads = g.shape[1:]
        decay = q.new_empty((groups, 64))
        b = torch.empty_like(decay)
        _pack_gates[(groups,)](g, beta, decay, b, rows, s, bh, heads, num_warps=1)
        cum = decay.cumsum(-1)

        left = q.new_empty((groups, 128, 128))
        rhs = q.new_empty((groups, 256, 64))
        qp, ks = torch.empty_like(q), torch.empty_like(k)
        fades = q.new_empty((n, bh, 1, 1))
        _prepare[(groups, 4)](q, k, v, b, cum, left, rhs, qp, ks, fades, 16)
        gram = torch.bmm(left, k.view(groups, 64, 128).mT)
        system = q.new_empty((groups, 64, 64))
        local = torch.empty_like(system)
        _decay_grams[(groups, 4)](gram, cum, system, local, 16)
        solution = torch.linalg.solve_triangular(
            system, rhs.mT, upper=False, unitriangular=True, out=rhs.mT,
        )
        values, corrections = solution.view(n, bh, 64, 256).chunk(2, -1)
        ctx.save_for_backward(left, k, v, b, cum, system, local, solution, fades, rows)
        ctx.gate_shape = g.shape
        ctx.beta_dtype = beta.dtype
        return values, corrections, qp, ks, fades, local.view(n, bh, 64, 64)

    @staticmethod
    def backward(ctx, dvalues, dcorrections, dqp, dks, dfades, dlocal):
        left, k, v, b, cum, system, local, solution, fades, rows = ctx.saved_tensors
        n, bh = k.shape[:2]
        groups = n * bh
        # Transpose both gradients while joining into the solve's native layout.
        rhs = k.new_empty((groups, 256, 64))
        _pack_solve_grad[(groups, 8)](dvalues.contiguous(), dcorrections.contiguous(), rhs)
        drhs = torch.linalg.solve_triangular(
            system.mT, rhs.mT, upper=True, unitriangular=True, out=rhs.mT,
        )
        product = torch.bmm(drhs, solution.mT)
        dgram = k.new_empty((groups, 128, 64))
        dt = torch.empty_like(cum)
        _decay_grams_backward[(groups,)](
            cum, system, local, product, dlocal.contiguous(), dgram, dt,
        )
        dleft = torch.bmm(dgram, k.view(groups, 64, 128))
        dk = torch.bmm(dgram.mT, left).view_as(k)
        dq, dv = torch.empty_like(k), torch.empty_like(v)
        db, dp, ds = (torch.empty_like(cum) for _ in range(3))
        _prepare_backward[(groups, 4)](
            left, k, v, b, cum, dleft, rhs, dqp.contiguous(), dks.contiguous(),
            dq, dk, dv, db, dp, ds, 16,
        )
        dg = k.new_empty(ctx.gate_shape)
        dbeta = k.new_empty(ctx.gate_shape, dtype=ctx.beta_dtype)
        _, s, heads = ctx.gate_shape
        _unpack_grads[(groups,)](
            dt, dp, ds, fades, dfades.contiguous(), db, dg, dbeta, rows, s, bh, heads, num_warps=1,
        )
        return dq, dk, dv, dg, dbeta, None
