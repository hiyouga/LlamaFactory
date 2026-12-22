"""Ragged BF16 expert GEMMs and ordered reductions over top-k routes."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

if __package__:
    from . import grad_codec, kernel_tuning
    from .packed_kernels import joint_weight_tile
else:
    import grad_codec
    import kernel_tuning
    from packed_kernels import joint_weight_tile


_ROWS = 64

# (M, N, K, warps, stages, optional tail N and K). Transposed weights
# load only 64 bytes per row at K=32. Try full 128-byte rows and smaller tiles
# to compensate for their larger shared-memory footprint. All variants
# visit the contraction dimension in increasing order.
_PROJECTIONS = (
    (64, 128, 32, 4, 3),
    (64, 128, 32, 4, 4),
    (64, 128, 64, 4, 3),
    (64, 128, 64, 8, 3),
    (64, 64, 64, 4, 3),
    (64, 64, 64, 4, 4),
    (64, 64, 32, 4, 3),
    (32, 128, 64, 4, 3),
    (32, 64, 64, 4, 3),
    # The last 1..32 routes of an expert can use half-height tiles.
    # Doubling their width also halves the number of live CTAs on that row.
    (64, 64, 64, 4, 3, 128, 64),
    (64, 64, 64, 4, 3, 128, 32),  # keep the full-tile shared memory footprint
    (64, 64, 64, 4, 3, 64, 64),
    (64, 128, 64, 4, 3, 128, 64),
    (64, 128, 64, 8, 3, 128, 64),
    (64, 64, 32, 4, 4, 128, 32),
)

# Zero selects the existing pair of independently launched projections.
_EXPERT_DX = ((0, 0, 0, 0, 0), *_PROJECTIONS)

# One partial norm per 8192 gradients. Packed gradients require 128
# adjacent columns. For dense gradients try both orientations.
_PAIRED_DW = ((32, 8, 3), (32, 4, 3), (32, 4, 4), (64, 8, 3), (64, 4, 3))

# (reduction depth, warps, stages, width, stripe, joint reduction, height)
# One accumulator leaves room for taller tiles or more pipeline stages.
_JOINT_DW = (
    (32, 4, 3, 128, 1, True), (32, 4, 4, 128, 1, True),
    (32, 4, 5, 128, 1, True), (64, 4, 3, 128, 1, True),
    (32, 8, 3, 128, 1, True), (64, 8, 3, 128, 1, True),
    (32, 8, 3, 128, 1, True, 128), (32, 8, 4, 128, 1, True, 128),
)
_COMPACT_DW = (
    *_PAIRED_DW,
    # A stripe spans eight adjacent rows. Reduce a whole warp's MMA
    # fragments before exchanging exponent ranges across warps.
    (32, 4, 3, 128, 8), (32, 4, 4, 128, 8), (32, 8, 3, 128, 8),
    (64, 4, 3, 128, 8), (64, 8, 3, 128, 8),
    *_JOINT_DW, (32, 4, 3, 128, 8, True), (32, 4, 4, 128, 8, True),
    (32, 8, 3, 128, 8, True, 128),
)
# The four column pairs separated by 32 live in one lane for these
# MMA layouts. Only use the joint FP32 reduction for this new format.
_PAIR_STORE_DW = (
    (32, 4, 3, 128, 1, True), (32, 4, 3, 128, 8, True),
    (32, 4, 3, 128, 16, True), (32, 4, 4, 128, 8, True),
    (32, 8, 3, 128, 8, True), (32, 8, 3, 128, 8, True, 128),
)
_RAW_DW = (
    *_PAIRED_DW, (32, 4, 2), (32, 4, 5), (64, 4, 2),
    (32, 4, 3, 64), (32, 4, 4, 64), (32, 8, 3, 64), (64, 4, 3, 64),
    *_JOINT_DW, (32, 4, 3, 64, 1, True), (32, 4, 4, 64, 1, True), (64, 4, 3, 64, 1, True),
)


@triton.jit
def _route_source(i, tokens, TOP_K: tl.constexpr):
    slot = i // tokens
    token = i - slot * tokens
    return token, token * TOP_K + slot


@triton.jit(do_not_specialize=["tokens"])
def _route_counts(Selected, Counts, tokens, TOP_K: tl.constexpr):
    # One warp per 32 consecutive entries of the slot-major list.
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    valid = i < tokens * TOP_K
    _, src = _route_source(i, tokens, TOP_K)
    expert = tl.load(Selected + src, valid, 0).to(tl.int32)
    counts = tl.histogram(expert, 64, mask=valid)
    tl.store(Counts + tl.program_id(0) * 64 + tl.arange(0, 64), counts)


@triton.jit(do_not_specialize=["groups"])
def _route_prefix(Counts, Totals, groups, LIMIT: tl.constexpr):
    # Exclusive starting rank within this expert for each warp.
    i = tl.arange(0, LIMIT)
    p = Counts + i * 64 + tl.program_id(0)
    counts = tl.load(p, i < groups, 0)
    tl.store(p, tl.cumsum(counts, 0) - counts, i < groups)
    tl.store(Totals + tl.program_id(0), tl.sum(counts, 0))


@triton.jit(do_not_specialize=["tokens"])
def _route_layout(Selected, Order, Weights, Rows, Positions, Sources, SortedWeights,
                  tokens, TOP_K: tl.constexpr, BLOCK: tl.constexpr, Offsets=None, Ends=None):
    lane = tl.arange(0, BLOCK)
    i = tl.program_id(0) * BLOCK + lane
    valid = i < tokens * TOP_K
    # Order is a permutation of the slot-major list. The original top-k
    # output and its adjoint both use token-major indexing.
    if Order is not None:
        orig = tl.load(Order + i, valid, 0).to(tl.int32)
    else:
        orig = i
    token, src = _route_source(orig, tokens, TOP_K)
    expert = tl.load(Selected + src, valid, 0).to(tl.int32)
    if Order is not None:
        route = i
    else:
        tl.static_assert(BLOCK == 32)
        # Only preceding lanes count. Invalid tail lanes cannot precede a
        # valid entry, even in the group straddling two different slots.
        earlier = (lane[None, :] < lane[:, None]) & (expert[None, :] == expert[:, None])
        local = tl.sum(earlier.to(tl.int32), 1)
        start = tl.load(Ends + expert - 1, expert > 0, 0)
        route = start + tl.load(Offsets + tl.program_id(0) * 64 + expert) + local
    # Each token selects distinct experts. Counting smaller IDs gives the
    # exact position in the BF16 sum without sorting a second time.
    rank = tl.full((BLOCK,), 0, tl.int32)
    for j in tl.static_range(TOP_K):
        other = tl.load(Selected + token * TOP_K + j, valid, 0).to(tl.int32)
        rank += (other < expert).to(tl.int32)
    tl.store(Positions + token * TOP_K + rank, route, valid)
    tl.store(Rows + route, token, valid)
    tl.store(Sources + route, src, valid)
    tl.store(SortedWeights + route, tl.load(Weights + src, valid, 0.), valid)


def route_layout(selected, weights, num_experts):
    tokens, top_k = selected.shape
    selected, weights = selected.contiguous(), weights.contiguous()
    size = selected.numel()
    rows = selected.new_empty(size, dtype=torch.long)
    ends = selected.new_empty(num_experts, dtype=torch.int32)
    positions = torch.empty((tokens, top_k), device=selected.device, dtype=torch.int32)
    sources = torch.empty_like(positions)
    sorted_weights = weights.new_empty(size)
    tiles = ends.new_empty((size // _ROWS + num_experts, 3))
    limit = max(256, triton.next_power_of_2(size // _ROWS + 1))
    outputs = rows, positions, ends, sources, sorted_weights, tiles

    def launch(counting):
        if counting:
            groups = triton.cdiv(size, 32)
            counts = ends.new_empty((groups, 64))
            totals = torch.empty_like(ends)
            _route_counts[(groups,)](selected, counts, tokens, top_k, num_warps=1)
            _route_prefix[(64,)](counts, totals, groups, 512, num_warps=4)
            _tile_map[(64,)](ends, tiles, _ROWS, limit, totals, num_warps=1)
            _route_layout[(groups,)](selected, None, weights, rows, positions, sources,
                                     sorted_weights, tokens, top_k, 32, counts, ends, num_warps=1)
        else:
            key_dtype = torch.uint8 if num_experts < 256 else torch.int32
            keys = selected.T.to(dtype=key_dtype, memory_format=torch.contiguous_format)
            groups, order = keys.view(-1).sort(stable=True)
            ids = torch.arange(num_experts, device=selected.device, dtype=key_dtype)
            torch.searchsorted(groups, ids, right=True, out_int32=True, out=ends)
            _route_layout[(triton.cdiv(size, 128),)](
                selected, order, weights, rows, positions, sources, sorted_weights, tokens, top_k, 128)
            _tile_map[(num_experts,)](ends, tiles, _ROWS, limit, num_warps=1)

    if num_experts == 64 and top_k == 8 and 0 < size <= 512 * 32:
        kernel_tuning.run(('route_layout', selected.device), ((False,), (True,)), launch,
                          verify_output=outputs)
    else:
        launch(False)
    return outputs


@triton.jit
def _sum_routes(X, Pos, Weights, Out, H: tl.constexpr, TOP_K: tl.constexpr,
                REVERSE: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0) // (H // BLOCK)
    col = tl.program_id(0) % (H // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0., tl.float32)
    for j in tl.static_range(TOP_K):
        slot = TOP_K - 1 - j if REVERSE else j
        route = tl.load(Pos + token * TOP_K + slot).to(tl.int32)
        x = tl.load(X + route * H + col).to(tl.float32)
        if not REVERSE:
            w = tl.load(Weights + route).to(tl.float32)
            x = (x * w).to(tl.bfloat16).to(tl.float32)
        # Rounding after every addition is significant for BF16 expert sums.
        acc = (acc + x).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + token * H + col, acc)


def sum_routes(x, positions, weights=None):
    """Weighted expert outputs in ascending order, or dX in reverse order."""
    tokens, top_k = positions.shape
    width = x.size(1)
    block = 512 if width % 512 == 0 else 128
    out = x.new_empty((tokens, width))
    _sum_routes[(tokens * (width // block),)](
        x, positions, weights, out, width, top_k, weights is None, block,
        num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _combine_bwd(DOut, Rows, Y, Weights, Sources, DY, DWeights,
                 H: tl.constexpr, BLOCK: tl.constexpr):
    route = tl.program_id(0)
    token = tl.load(Rows + route).to(tl.int32)
    col = tl.arange(0, BLOCK)
    dout = tl.load(DOut + token * H + col, col < H, 0.).to(tl.float32)
    y = tl.load(Y + route * H + col, col < H, 0.).to(tl.float32)
    w = tl.load(Weights + route).to(tl.float32)
    tl.store(DY + route * H + col, dout * w, col < H)
    prod = (dout * y).to(tl.bfloat16).to(tl.float32)
    # The inverse permutation writes every token/slot exactly once.
    tl.store(DWeights + tl.load(Sources + route), tl.sum(prod, 0))


def combine_backward(dout, rows, y, weights, sources, dy=None):
    if dy is None:
        dy = torch.empty_like(y)
    dw = weights.new_empty(sources.shape)
    _combine_bwd[(rows.numel(),)](dout.contiguous(), rows, y, weights, sources, dy, dw,
                                 y.size(1), triton.next_power_of_2(y.size(1)), num_warps=4)
    return dy, dw


@triton.jit
def _swiglu(Gate, Up, Act, DAct, DGate, DUp, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    g = tl.load(Gate + i, valid, 0.).to(tl.float32)
    u = tl.load(Up + i, valid, 0.).to(tl.float32)
    denom = 1. + libdevice.exp(-g)
    # Preserve the BF16 values produced by silu and its incoming gradient.
    silu = tl.div_rn(g, denom).to(tl.bfloat16).to(tl.float32)
    tl.store(Act + i, silu * u, valid)
    if DAct is not None:
        da = tl.load(DAct + i, valid, 0.).to(tl.float32)
        ds = (da * u).to(tl.bfloat16).to(tl.float32)
        sig = tl.div_rn(tl.full((BLOCK,), 1., tl.float32), denom)
        tl.store(DUp + i, da * silu, valid)
        tl.store(DGate + i, ds * sig * (1. + g * (1. - sig)), valid)


def swiglu(gate, up, d_act=None):
    """In backward, regenerate the down projection's input alongside both adjoints."""
    act = torch.empty_like(gate)
    d_gate = d_up = None
    if d_act is not None:
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
    block = 1024
    _swiglu[(triton.cdiv(gate.numel(), block),)](
        gate, up, act, d_act, d_gate, d_up, gate.numel(), block)
    return act, d_gate, d_up


@triton.jit
def _tile_map(Ends, Tiles, BM: tl.constexpr, LIMIT: tl.constexpr, Totals=None):
    e = tl.program_id(0)
    if Totals is not None:
        j = tl.arange(0, 64)
        start = tl.sum(tl.load(Totals + j, j < e, 0), 0)
        end = start + tl.load(Totals + e)
        tl.store(Ends + e, end)
    else:
        start = tl.load(Ends + e - 1, mask=e > 0, other=0)
        end = tl.load(Ends + e)
    # Reserve [floor(start/BM)+e, floor(end/BM)+e] inclusively. Adjacent
    # experts never overlap and each has at most one unused tile.
    i = tl.arange(0, LIMIT)
    tile = start // BM + e + i
    valid = tile <= end // BM + e
    tl.store(Tiles + 3 * tile, e, valid)
    tl.store(Tiles + 3 * tile + 1, start + i * BM, valid)
    tl.store(Tiles + 3 * tile + 2, end, valid)


@triton.jit
def _project_tile(X, W, src, active, n, N: tl.constexpr, K: tl.constexpr,
                  TRANSPOSE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, K, BK):
        x = tl.load(X + src[:, None] * K + (base + k[None, :]), active[:, None], 0.)
        if TRANSPOSE:
            w = tl.load(W + n[None, :] * K + (base + k[:, None]))
        else:
            w = tl.load(W + (base + k[:, None]) * N + n[None, :])
        acc = tl.dot(x, w, acc)
    return acc


@triton.jit
def _project_block(X, W, Y, Rows, X2, W2, expert, start, end, col,
                   N: tl.constexpr, K: tl.constexpr, TRANSPOSE: tl.constexpr,
                   ADD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = start + tl.arange(0, BM)
    # The gate and up GEMMs can share the compact token matrix in cache.
    # Resolve each route once, outside the contraction loop.
    src = m
    if Rows is not None:
        src = tl.load(Rows + m, m < end, 0).to(tl.int32)
    n = col * BN + tl.arange(0, BN)
    offset = expert * N * K
    acc = _project_tile(X, W + offset, src, m < end, n, N, K, TRANSPOSE, BM, BN, BK)
    dst = Y + m[:, None] * N + n[None, :]
    if X2 is not None:
        # Retain only the rounded up projection while accumulating gate.
        # Both GEMMs still start from zero and round independently.
        up = acc.to(tl.bfloat16)
        gate = _project_tile(X2, W2 + offset, src, m < end, n, N, K, False, BM, BN, BK)
        acc = up.to(tl.float32) + gate.to(tl.bfloat16).to(tl.float32)
    elif ADD:
        prev = tl.load(dst, m[:, None] < end, 0.).to(tl.float32)
        acc = prev + acc.to(tl.bfloat16).to(tl.float32)
    tl.store(dst, acc, m[:, None] < end)


@triton.jit
def _project(X, W, Tiles, Y, Rows, N: tl.constexpr, K: tl.constexpr,
             TRANSPOSE: tl.constexpr, ADD: tl.constexpr,
             ROWS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             X2=None, W2=None, TAIL_N: tl.constexpr = 0, TAIL_K: tl.constexpr = 0):
    group = tl.program_id(0) // (N // BN)
    tile = group // (ROWS // BM)
    col = tl.program_id(0) % (N // BN)
    expert = tl.load(Tiles + 3 * tile)
    start = tl.load(Tiles + 3 * tile + 1) + group % (ROWS // BM) * BM
    end = tl.load(Tiles + 3 * tile + 2)
    if start >= end:
        return
    if TAIL_N:
        tl.static_assert(BM == 64 and TAIL_N >= BN and N % TAIL_N == 0)
        tl.static_assert(K % TAIL_K == 0)
        if end - start <= 32:
            if col < N // TAIL_N:
                _project_block(X, W, Y, Rows, X2, W2, expert, start, end, col,
                               N, K, TRANSPOSE, ADD, 32, TAIL_N, TAIL_K)
            return
    _project_block(X, W, Y, Rows, X2, W2, expert, start, end, col,
                   N, K, TRANSPOSE, ADD, BM, BN, BK)


def project(x, weight, tiles, transpose=True, out=None, *, rows=None, add=False):
    """Compute X @ W.T in forward or dY @ W for the input adjoint."""
    n = weight.shape[1] if transpose else weight.shape[2]
    if add and out is None:
        raise ValueError("Accumulating a projection needs an initialized output")
    count = x.shape[0] if rows is None else rows.numel()
    y = x.new_empty((count, n)) if out is None else out
    k = x.shape[1]

    def launch(bm, bn, bk, warps, stages, tail_n=0, tail_k=0):
        grid = tiles.shape[0] * (_ROWS // bm) * (n // bn)
        _project[(grid,)](x, weight, tiles, y, rows, n, k, transpose, add,
                          _ROWS, bm, bn, bk, TAIL_N=tail_n, TAIL_K=tail_k,
                          num_warps=warps, num_stages=stages)

    # The additive dX_gate shares the dX_up plan but executes exactly once.
    kernel_tuning.run(('project', x.device, n, k, transpose, rows is not None),
                      _PROJECTIONS, launch, overwrite=not add,
                      verify_output=y.view(torch.int64) if not add else None)
    return y


def expert_input_grad(d_up, w_up, d_gate, w_gate, tiles):
    """Tune the pair as a unit. Each trial completely overwrites dX."""
    n, k = w_up.size(2), d_up.size(1)
    dx = d_up.new_empty((d_up.size(0), n))

    def launch(bm, bn, bk, warps, stages, tail_n=0, tail_k=0):
        if not bm:
            project(d_up, w_up, tiles, transpose=False, out=dx)
            project(d_gate, w_gate, tiles, transpose=False, out=dx, add=True)
            return
        grid = tiles.shape[0] * (_ROWS // bm) * (n // bn)
        _project[(grid,)](d_up, w_up, tiles, dx, None, n, k, False, False,
                          _ROWS, bm, bn, bk, d_gate, w_gate, tail_n, tail_k,
                          num_warps=warps, num_stages=stages)

    kernel_tuning.run(('expert_dx', d_up.device, n, k), _EXPERT_DX, launch,
                      verify_output=dx.view(torch.int64))
    return dx


@triton.jit
def _weight_tile(DY, X, Ends, Rows, n, k, N: tl.constexpr, K: tl.constexpr,
                 BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    e = tl.program_id(1)
    start = tl.load(Ends + e - 1, mask=e > 0, other=0)
    end = tl.load(Ends + e)
    acc = tl.zeros((BN, BK), tl.float32)
    for base in range(start, end, BM):
        m = base + tl.arange(0, BM)
        dy = tl.load(DY + m[None, :] * N + n[:, None], m[None, :] < end, 0.)
        src = m
        if Rows is not None:
            src = tl.load(Rows + m, m < end, 0).to(tl.int32)
        x = tl.load(X + src[:, None] * K + k[None, :], m[:, None] < end, 0.)
        acc = tl.dot(dy, x, acc)
    return acc.to(DY.dtype.element_ty)


@triton.jit
def _weight_grad(DY, X, Ends, DW, Squares, DY2, X2, Ends2, N: tl.constexpr, K: tl.constexpr,
                 ADD: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
                 Tags=None, Rows=None, Rows2=None, STRIPE: tl.constexpr = 1,
                 JOINT: tl.constexpr = False, PAIRED_STORE: tl.constexpr = False):
    e = tl.program_id(1)
    n = tl.program_id(0) // (K // BK) * BN + tl.arange(0, BN)
    k = tl.program_id(0) % (K // BK) * BK + tl.arange(0, BK)
    dst = DW + e * N * K + n[:, None] * K + k[None, :]
    if JOINT:
        tl.static_assert(not ADD and DY2 is not None)
        start = tl.load(Ends + e - 1, e > 0, 0)
        cut = tl.load(Ends + e)
        start2 = tl.load(Ends2 + e - 1, e > 0, 0)
        end2 = tl.load(Ends2 + e)
        grad = joint_weight_tile(DY, X, DY2, X2, Rows, Rows2, start, cut, start2, end2,
                                 n, k, N, K, BN, BK, BM)
    else:
        grad = _weight_tile(DY, X, Ends, Rows, n, k, N, K, BN, BK, BM)
        if DY2 is not None:
            second = _weight_tile(DY2, X2, Ends2, Rows2, n, k, N, K, BN, BK, BM)
            grad = (grad.to(tl.float32) + second.to(tl.float32)).to(DW.dtype.element_ty)
        elif ADD:
            grad = (tl.load(dst).to(tl.float32) + grad.to(tl.float32)).to(DW.dtype.element_ty)
    if Tags is None:
        tl.store(dst, grad)
    else:
        tl.static_assert(not ADD)
        grad_codec.store_grad(DW, Tags, e * N + n, tl.program_id(0) % (K // BK) * BK,
                              grad, K, tl.num_programs(1) * N * K, BN, BK, STRIPE, PAIRED_STORE)
    if Squares is not None:
        # Compute from the rounded, fully accumulated gradient. Even an empty
        # expert in this pack may have received rows in an earlier pack.
        g = grad.to(tl.float32)
        tile = e * ((N // BN) * (K // BK)) + tl.program_id(0)
        if JOINT and BN * BK == 16384:
            # Preserve one FP32 norm partial per 8192 stored elements.
            parts = tl.reshape(g * g, (2, 8192))
            tl.store(Squares + 2 * tile + tl.arange(0, 2), tl.sum(parts, 1))
        else:
            tl.store(Squares + tile, tl.sum(g * g))


def weight_grad(dy, x, ends, buffer, add, squares=None, second=None, packing=None, routes=None):
    """ADD=False writes even empty experts, so the first pack needs no zero-fill."""
    n, k = dy.shape[1], x.shape[1]
    dst = x.new_empty((ends.numel(), n, k)) if buffer is None else buffer
    if second is not None and add:
        raise ValueError("Paired expert GEMMs must start with the first pack")
    dy2, x2, ends2 = second if second is not None else (None, None, None)
    area = dst.numel() // squares.numel() if squares is not None else 128 * 128
    rows, rows2 = routes if routes is not None else (None, None)

    def launch(bm, warps, stages, bk=128, stripe=1, joint=False, bn=None, tags=None, paired=False):
        bn = bn or area // bk
        _weight_grad[((n // bn) * (k // bk), ends.numel())](
            dy, x, ends, dst, squares, dy2, x2, ends2, n, k, add, bn, bk, bm, tags, rows, rows2,
            STRIPE=stripe, JOINT=joint, PAIRED_STORE=paired, num_warps=warps, num_stages=stages,
        )

    if packing is not None:
        if second is None or area != 8192 or squares is None or packing.active:
            raise RuntimeError("Packing requires the final paired expert gradient")
        launch(*packing.plan, tags=packing.tags, paired=packing.paired)
        packing.active = True
    elif second is not None and area == 8192:
        kernel_tuning.run(('expert_dw', x.device, n, k, routes is not None), _RAW_DW, launch)
    else:
        launch(32, 8, 3)
    return dst if buffer is None else None


def paired_input_grads(first, second, gate, up):
    """Benchmark both input projections together, including both gathers.

    Direct lookup trades a dependent load per reduction tile for reuse of
    the compact inputs in L2. Only the final, unpacked pair may be replayed.
    """
    a, b = first, second
    gate_sq, up_sq, _ = b.squares

    def launch(direct):
        if direct:
            x1, x2 = a.x, b.x
            routes = (a.rows, b.rows)
        else:
            x1 = a.x.index_select(0, a.rows)
            x2 = b.x.index_select(0, b.rows)
            routes = None
        weight_grad(a.d_up, x1, a.ends, up, False, up_sq, (b.d_up, x2, b.ends), routes=routes)
        weight_grad(a.d_gate, x1, a.ends, gate, False, gate_sq, (b.d_gate, x2, b.ends), routes=routes)

    kernel_tuning.run(('paired_input_grads', a.x.device, *gate.shape), ((False,), (True,)),
                      launch, verify_output=(gate.view(torch.int64), up.view(torch.int64)))


def tune_grad_packing(g, reference, decoded, block, warps, update, rng):
    """Time both ends of the format change before any live dW is written."""
    plans = {}
    size = g.numel()
    tags = g.new_empty(size // 128, dtype=torch.uint8)
    squares = g.new_empty(size // (64 * 128), dtype=torch.float32)
    for n, k in ((1024, 2048), (2048, 1024)):
        experts = size // (n * k)
        # Roughly 900 tokens per pack at top-8 over 64 experts. Include
        # ragged, empty and mixed-exponent segments in the round trip.
        def pack():
            counts = torch.randint(32, 193, (experts,), generator=rng, device=g.device)
            counts[0] = 0
            ends = counts.cumsum(0, dtype=torch.int32)
            dy = g.new_empty((193 * experts, n)).normal_(std=2.0**-20, generator=rng)
            x = g.new_empty((193 * experts, k)).normal_(generator=rng)
            x[:, 0] = 0
            return dy, x, ends

        first, second = pack(), pack()

        def produce(packed, paired, bm, num_warps, stages, bk=128, stripe=1, joint=False, bn=None):
            bn = bn or 8192 // bk
            _weight_grad[((n // bn) * (k // bk), experts)](
                *first, g, squares, *second, n, k, False, bn, bk, bm,
                tags if packed else None, STRIPE=stripe, JOINT=joint, PAIRED_STORE=paired,
                num_warps=num_warps, num_stages=stages)

        # Pick a finalist for each representation, then compare both
        # ends together. The cheapest encoder can have a slower decoder.
        formats = ((False, False, _RAW_DW), (True, False, _COMPACT_DW), (True, True, _PAIR_STORE_DW))
        configs = [(pack, pair, *cfg) for pack, pair, choices in formats for cfg in choices]
        costs = kernel_tuning.measure(configs, produce)
        finalists = []
        start = 0
        for packed, paired, choices in formats:
            stop = start + len(choices)
            i = min(range(start, stop), key=costs.__getitem__)
            start = stop
            if packed:
                # Compare to exactly the same reduction without encoding.
                produce(False, False, *configs[i][2:])
                reference.copy_(g)
                produce(*configs[i])
                grad_codec.unpack[(size // block,)](g, tags, decoded, size, block, paired,
                                                    num_warps=warps)
                if not torch.equal(reference.view(torch.int16), decoded.view(torch.int16)):
                    continue
            finalists.append((i,))

        def trial(i):
            produce(*configs[i])
            packed, paired = configs[i][:2]
            update(tags if packed else None, paired)

        if len(finalists) == 1:
            continue
        winner, = kernel_tuning.select(finalists, trial)
        packed, paired, *plan = configs[winner]
        if packed:
            # Compile the low-LR store variant here, too. Its first live use
            # can be well past the end of warmup.
            produce(*configs[winner])
            update(tags, paired, skip=True)
            plans[(n, k)] = (tuple(plan), paired)
    return plans
