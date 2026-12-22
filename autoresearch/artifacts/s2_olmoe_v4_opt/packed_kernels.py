"""Tokenwise BF16 training kernels for compact, variable-length packs."""

import torch
import triton
import triton.language as tl

if __package__:
    from . import kernel_tuning
else:
    import kernel_tuning


@triton.jit
def _linear_dw_tile(DY, X, rows, n, k, N: tl.constexpr, H: tl.constexpr,
                    BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    acc = tl.zeros((BN, BK), tl.float32)
    for base in range(0, rows, BM):
        m = base + tl.arange(0, BM)
        dy = tl.load(DY + m[:, None] * N + n[None, :], m[:, None] < rows, 0.)
        x = tl.load(X + m[:, None] * H + k[None, :], m[:, None] < rows, 0.)
        acc = tl.dot(tl.trans(dy), x, acc)
    return acc.to(tl.bfloat16)


@triton.jit
def joint_weight_tile(DY, X, DY2, X2, Rows, Rows2, start, cut, start2, end2,
                      n, k, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                      BK: tl.constexpr, BM: tl.constexpr):
    # dW = [dY1; dY2].T @ [X1; X2] for a projection or a single expert.
    # Shift the second pair of pointers so row 'cut' reads its first row.
    stop = cut + (end2 - start2)
    DY2 = DY2 + (start2 - cut) * N
    if Rows is None:
        X2 = X2 + (start2 - cut) * K
    else:
        Rows2 = Rows2 + (start2 - cut)
    acc = tl.zeros((BN, BK), tl.float32)
    for base in range(start, stop, BM):
        m = base + tl.arange(0, BM)
        # A tile may straddle the cut. Select whole contiguous rows before
        # adding columns, retaining vector loads and only one masked tail.
        dy_row = tl.where(m < cut, DY, DY2) + m * N
        src = m
        if Rows is not None:
            src = tl.load(tl.where(m < cut, Rows, Rows2) + m, m < stop, 0).to(tl.int32)
        x_row = tl.where(m < cut, X, X2) + src * K
        dy = tl.load(dy_row[None, :] + n[:, None], m[None, :] < stop, 0.)
        x = tl.load(x_row[:, None] + k[None, :], m[:, None] < stop, 0.)
        acc = tl.dot(dy, x, acc)
    return acc.to(DY.dtype.element_ty)


@triton.jit
def _plane(i, a, b, c, d):
    return tl.where(i < 2, tl.where(i == 0, a, b), tl.where(i == 2, c, d))


@triton.jit(do_not_specialize=["rows1", "rows2"])
def _paired_linear_dw(DY1, X1, DY2, X2, DW, rows1, rows2, N: tl.constexpr, H: tl.constexpr,
                      BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                      K1=None, K2=None, DK=None, V1=None, V2=None, DV=None,
                      O1=None, O2=None, DO=None, A1=None, A2=None,
                      JOINT: tl.constexpr = False, Squares=None):
    if K1 is not None:
        # Schedule all four projections on one grid so a partial final wave
        # at one projection boundary can run beside the next projection.
        i = tl.program_id(1)
        DY1 = _plane(i, DY1, K1, V1, O1)
        DY2 = _plane(i, DY2, K2, V2, O2)
        DW = _plane(i, DW, DK, DV, DO)
        X1 = tl.where(i == 3, A1, X1)
        X2 = tl.where(i == 3, A2, X2)
    tile = tl.program_id(0)
    n = tile // (H // BK) * BN + tl.arange(0, BN)
    k = tile % (H // BK) * BK + tl.arange(0, BK)
    if JOINT:
        grad = joint_weight_tile(DY1, X1, DY2, X2, None, None, 0, rows1, 0, rows2,
                                 n, k, N, H, BN, BK, BM)
    else:
        a = _linear_dw_tile(DY1, X1, rows1, n, k, N, H, BN, BK, BM)
        b = _linear_dw_tile(DY2, X2, rows2, n, k, N, H, BN, BK, BM)
        grad = (a.to(tl.float32) + b.to(tl.float32)).to(tl.bfloat16)
    tl.store(DW + n[:, None] * H + k[None, :], grad)
    if Squares is not None:
        # Clip the actual rounded gradient, including both packs. Rows
        # correspond to Q,K,V,O in grouped mode, or just one projection.
        g = grad.to(tl.float32)
        tl.store(Squares + tl.program_id(1) * tl.num_programs(0) + tile, tl.sum(g * g))


_LINEAR_DW = (
    (64, 128, 32, 8, 3),
    (64, 128, 32, 4, 3),
    (128, 64, 32, 4, 4),
    (128, 128, 32, 8, 3),
    (64, 128, 64, 4, 3),
    (128, 128, 64, 8, 3),
    (64, 128, 32, 4, 3, True),
    (64, 128, 32, 4, 4, True),
    (128, 64, 32, 4, 4, True),
    (128, 128, 32, 8, 3, True),
    (128, 128, 32, 8, 4, True),
    (128, 128, 64, 8, 3, True),
)
_HEAD_DW = ((0, 0, 0, 0, 0), *_LINEAR_DW)


def paired_linear_dw(buf, first, second, partials=None):
    dy1, x1 = first
    dy2, x2 = second
    n, h = buf.shape
    squares = None

    def launch(bn, bk, bm, warps, stages, joint=False):
        nonlocal squares
        if not bn:
            squares = None
            # Existing vocabulary path is the fallback for short reductions.
            torch.mm(dy1.T, x1, out=buf)
            buf.add_(dy2.T @ x2)
            return
        tiles = (n // bn) * (h // bk)
        if partials is not None:
            squares = buf.new_empty(tiles, dtype=torch.float32)
        _paired_linear_dw[(tiles,)](
            dy1, x1, dy2, x2, buf, x1.size(0), x2.size(0), n, h, bn, bk, bm,
            JOINT=joint, Squares=squares, num_warps=warps, num_stages=stages)

    kernel_tuning.run(('linear_dw', buf.device, n, h, partials is not None),
                      _LINEAR_DW if n == h else _HEAD_DW, launch)
    if squares is not None:
        partials[buf] = squares


_ATTENTION_DW = (
    (0, 0, 0, 0, 0),
    *_LINEAR_DW,
    (64, 64, 32, 4, 4),
    (64, 64, 64, 4, 3),
    (64, 128, 32, 4, 4),
    (128, 64, 32, 4, 3),
)


def flush_attention_dw(attn, pending, partials=None):
    """Collect only complete Q, K, V, O pairs with identical padded row counts."""
    buffers = tuple(proj.weight.grad for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj))
    if any(buf.shape != (2048, 2048) or len(pending.get(buf, ())) != 2 for buf in buffers):
        return
    products = [pending[buf] for buf in buffers]
    (q1, x1), (q2, x2) = products[0]
    for pair in products:
        for (dy, x), ref in zip(pair, (x1, x2)):
            if dy.shape != ref.shape or x.shape != ref.shape or not (dy.is_contiguous() and x.is_contiguous()):
                return
    for pair in products[1:3]:
        if pair[0][1].data_ptr() != x1.data_ptr() or pair[1][1].data_ptr() != x2.data_ptr():
            return
    (k1, _), (k2, _) = products[1]
    (v1, _), (v2, _) = products[2]
    (o1, a1), (o2, a2) = products[3]
    q, k, v, o = buffers
    squares = None

    def launch(bn, bk, bm, warps, stages, joint=False):
        nonlocal squares
        if not bn:
            squares = None
            for buf, pair in zip(buffers, products):
                paired_linear_dw(buf, *pair, partials=partials)
            return
        tiles = (2048 // bn) * (2048 // bk)
        if partials is not None:
            squares = q.new_empty((4, tiles), dtype=torch.float32)
        _paired_linear_dw[(tiles, 4)](
            q1, x1, q2, x2, q, x1.size(0), x2.size(0), 2048, 2048, bn, bk, bm,
            k1, k2, k, v1, v2, v, o1, o2, o, a1, a2, JOINT=joint,
            Squares=squares, num_warps=warps, num_stages=stages)

    kernel_tuning.run(('attention_dw', q.device, partials is not None),
                      _ATTENTION_DW, launch, verify_output=buffers)
    if squares is not None:
        partials.update(zip(buffers, squares.unbind()))
    for buf in buffers:
        del pending[buf]


@triton.jit
def _rotate_pair(X, Out, offset, c, s, HALF: tl.constexpr):
    a = tl.load(X + offset).to(tl.float32)
    b = tl.load(X + offset + HALF).to(tl.float32)
    # Preserve the two BF16 products and the BF16 addition in eager RoPE.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bc = (b * c).to(tl.bfloat16).to(tl.float32)
    ax = (a * s).to(tl.bfloat16).to(tl.float32)
    bx = (b * s).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offset, ac - bx)
    tl.store(Out + offset + HALF, bc + ax)


@triton.jit
def _rope(Q, K, Cos, Sin, QOut, KOut, BACKWARD: tl.constexpr,
          H: tl.constexpr, HALF: tl.constexpr, BLOCK: tl.constexpr):
    # The two halves of each head share the same rotation angles.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head_col = i % HALF
    offset = i // HALF * (2 * HALF) + head_col
    angle = i // (H // 2) * (2 * HALF) + head_col
    c = tl.load(Cos + angle).to(tl.float32)
    s = tl.load(Sin + angle).to(tl.float32)
    if BACKWARD:
        s = -s
    _rotate_pair(Q, QOut, offset, c, s, HALF)
    _rotate_pair(K, KOut, offset, c, s, HALF)


def _rotate(q, k, cos, sin, backward):
    qo, ko = torch.empty_like(q), torch.empty_like(k)
    block = 512
    _rope[(q.numel() // (2 * block),)](
        q, k, cos, sin, qo, ko, backward, q.size(-1), cos.size(-1) // 2, block,
        num_warps=4, enable_fp_fusion=False)
    return qo, ko


class PackedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(q, k, cos, sin, False)

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        q, k = _rotate(dq.contiguous(), dk.contiguous(), cos, sin, True)
        return q, k, None, None


@triton.jit
def _ce_stats(X, Max, Sum, V: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tile // tl.cdiv(V, BLOCK)
    col = (tile % tl.cdiv(V, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * V + col, col < V, -float("inf")).to(tl.float32)
    high = tl.max(x, 0)
    tl.store(Max + tile, high)
    tl.store(Sum + tile, tl.sum(tl.exp(x - high), 0))


@triton.jit
def _ce_loss(X, Target, Max, Sum, High, LogSum, Loss,
             V: tl.constexpr, PARTS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    tile = row * PARTS + col
    m = tl.load(Max + tile, col < PARTS, -float("inf"))
    s = tl.load(Sum + tile, col < PARTS, 0.)
    high = tl.max(m, 0)
    logsum = tl.log(tl.sum(s * tl.exp(m - high), 0))
    label = tl.load(Target + row)
    x = tl.load(X + row * V + label, (label >= 0) & (label < V), float("nan")).to(tl.float32)
    tl.store(High + row, high)
    tl.store(LogSum + row, logsum)
    tl.store(Loss + row, (high - x) + logsum)


@triton.jit(do_not_specialize=["rows"])
def _ce_bwd(X, Target, High, LogSum, DLoss, DX, rows, V: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tile // tl.cdiv(V, BLOCK)
    col = (tile % tl.cdiv(V, BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    idx = row * V + col
    if row >= rows:
        tl.store(DX + idx, 0., col < V)
        return
    x = tl.load(X + idx, col < V, 0.).to(tl.float32)
    label = tl.load(Target + row)
    prob = tl.exp((x - tl.load(High + row)) - tl.load(LogSum + row))
    grad = (prob - (col == label).to(tl.float32)) * tl.load(DLoss + row)
    tl.store(DX + idx, grad, col < V)


class TokenCrossEntropy(torch.autograd.Function):
    """Unreduced CE on supervised rows only. Keep all reductions in FP32."""

    @staticmethod
    def forward(ctx, logits, targets):
        # Only supervised rows have targets. Extra rows align the GEMMs.
        n, vocab = targets.numel(), logits.size(1)
        block = 4096
        parts = triton.cdiv(vocab, block)
        # Keep each FP32 plane 16-byte aligned. Otherwise the changing
        # supervised row count triggers new Triton pointer specializations.
        stride = triton.cdiv(n, 4) * 4
        stats = logits.new_empty((2, stride * parts), dtype=torch.float32)
        high, logsum, loss = logits.new_empty((3, stride), dtype=torch.float32)[:, :n].unbind()
        _ce_stats[(n * parts,)](logits, stats[0], stats[1], vocab, block, num_warps=4)
        _ce_loss[(n,)](logits, targets, stats[0], stats[1], high, logsum, loss,
                       vocab, parts, triton.next_power_of_2(parts), num_warps=1)
        ctx.save_for_backward(logits, targets, high, logsum)
        return loss

    @staticmethod
    def backward(ctx, dloss):
        logits, targets, high, logsum = ctx.saved_tensors
        n, vocab = logits.shape
        dx = torch.empty_like(logits)
        block = 2048
        _ce_bwd[(n * triton.cdiv(vocab, block),)](
            logits, targets, high, logsum, dloss.contiguous(), dx, targets.numel(), vocab, block)
        return dx, None
