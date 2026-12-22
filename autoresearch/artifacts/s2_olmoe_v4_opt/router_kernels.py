"""OLMoE routing adjoint and per-example reductions for the packed pipeline."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "aux_stride"])
def _route_bwd(P, Idx, DW, Aux, DX, rows, aux_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    col = tl.arange(0, 64)
    off = row[:, None] * 64 + col[None, :]
    p = tl.load(P + off, mask[:, None], 0.)
    # Top-k indices within a row are distinct. Form the sparse adjoint in
    # registers, without zeroing and scattering to a dense float32 tensor.
    dp = tl.full((BLOCK, 64), 0., tl.float32)
    for slot in tl.static_range(8):
        index = tl.load(Idx + row * 8 + slot, mask, 0).to(tl.int32)
        value = tl.load(DW + row * 8 + slot, mask, 0.).to(tl.float32)
        dp = tl.where(col[None, :] == index[:, None], value[:, None], dp)
    dx = (p * (dp - tl.sum(p * dp, 1)[:, None])).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if Aux is not None:
        # The auxiliary path passes through a separate BF16 cast before
        # the two gradients are added at the gate's output.
        aux = tl.load(Aux + row[:, None] * aux_stride + col[None, :], mask[:, None], 0.)
        dx = (dx.to(tl.float32) + aux.to(tl.float32)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(DX + off, dx, mask[:, None])


class PackedRoutes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits):
        # Keep ATen's softmax and tie-breaking, including the slot order
        # used by the stable expert dispatch.
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        weights, selected = probs.topk(8, dim=-1)
        ctx.save_for_backward(probs, selected)
        ctx.set_materialize_grads(False)
        return weights.to(logits.dtype), selected, logits

    @staticmethod
    def backward(ctx, dw, _, aux):
        if dw is None:
            return aux
        p, selected = ctx.saved_tensors
        dx = torch.empty_like(p, dtype=torch.bfloat16)
        if aux is not None and aux.stride(1) != 1:
            aux = aux.contiguous()
        block = 16
        _route_bwd[(triton.cdiv(p.size(0), block),)](
            p, selected, dw.contiguous(), aux, dx, p.size(0),
            aux.stride(0) if aux is not None else 0, block, enable_fp_fusion=False)
        return dx


@triton.jit
def _router_partials(P, Idx, Bounds, Stats, TILE: tl.constexpr):
    sample = tl.program_id(1)
    start = tl.load(Bounds + 2 * sample).to(tl.int32) * 16
    stop = tl.load(Bounds + 2 * sample + 2).to(tl.int32) * 16
    first = start + tl.program_id(0) * TILE
    if first >= stop:
        return
    r = first + tl.arange(0, TILE)
    col = tl.arange(0, 64)
    p = tl.load(P + r[:, None] * 64 + col[None, :], r[:, None] < stop, 0.)
    # Each row is one token at one layer. Include the prompt as well as
    # labelled positions and count all eight assignments.
    i = first * 8 + tl.arange(0, TILE * 8)
    expert = tl.load(Idx + i, i < stop * 8, 0).to(tl.int32)
    counts = tl.histogram(expert, 64, mask=i < stop * 8)
    dst = Stats + (sample * tl.num_programs(0) + tl.program_id(0)) * 128 + col
    tl.store(dst, tl.sum(p, 0))
    tl.store(dst + 64, counts)


@triton.jit(do_not_specialize=["tiles"])
def _sample_loss(Stats, CE, Bounds, Freq, Loss, Aux, coef, tiles, TILE: tl.constexpr):
    sample = tl.program_id(0)
    start = tl.load(Bounds + 2 * sample).to(tl.int32)
    rows = (tl.load(Bounds + 2 * sample + 2).to(tl.int32) - start) * 16
    a = tl.load(Bounds + 2 * sample + 1).to(tl.int32)
    b = tl.load(Bounds + 2 * sample + 3).to(tl.int32)
    col = tl.arange(0, 64)
    sums = tl.full((64,), 0., tl.float32)
    counts = tl.full((64,), 0., tl.float32)
    i = 0
    while i * TILE < rows:
        t = i + tl.arange(0, 64)
        src = Stats + (sample * tiles + t[:, None]) * 128 + col[None, :]
        valid = t[:, None] * TILE < rows
        sums += tl.sum(tl.load(src, valid, 0.), 0)
        counts += tl.sum(tl.load(src + 64, valid, 0.), 0)
        i += 64
    freq = tl.div_rn(counts, rows.to(tl.float32))
    aux = tl.sum(freq * tl.div_rn(sums, rows.to(tl.float32)), 0) * 64.
    j = a + tl.arange(0, 2048)
    ce = tl.div_rn(tl.sum(tl.load(CE + j, j < b, 0.), 0), (b - a).to(tl.float32))
    tl.store(Freq + sample * 64 + col, freq)
    tl.store(Loss + sample, ce + coef * aux)
    tl.store(Aux + sample, aux)


@triton.jit
def _sample_bwd(Grad, Freq, Bounds, DP, DCE, coef, TILE: tl.constexpr):
    sample = tl.program_id(1)
    start = tl.load(Bounds + 2 * sample).to(tl.int32) * 16
    stop = tl.load(Bounds + 2 * sample + 2).to(tl.int32) * 16
    first = start + tl.program_id(0) * TILE
    if first >= stop:
        return
    g = tl.load(Grad)
    if tl.program_id(0) == 0:
        a = tl.load(Bounds + 2 * sample + 1).to(tl.int32)
        b = tl.load(Bounds + 2 * sample + 3).to(tl.int32)
        j = a + tl.arange(0, 2048)
        tl.store(DCE + j, tl.div_rn(g, (b - a).to(tl.float32)), j < b)
    col = tl.arange(0, 64)
    r = first + tl.arange(0, TILE)
    f = tl.load(Freq + sample * 64 + col)
    dp = tl.div_rn((g * coef * 64.) * f, (stop - start).to(tl.float32))
    tl.store(DP + r[:, None] * 64 + col[None, :], dp[None, :], r[:, None] < stop)


class PackedObjective(torch.autograd.Function):
    """Sum sample means. The caller divides once by the global sample count."""

    @staticmethod
    def forward(ctx, ce, probs, bounds, longest, coef):
        samples = bounds.size(0) - 1
        tile = 128
        tiles = triton.cdiv(longest * 16, tile)
        stats = probs.new_empty((samples, tiles, 128))
        freq = probs.new_empty((samples, 64))
        loss, aux = probs.new_empty((2, samples)).unbind()
        selected = probs.topk(8, dim=-1, sorted=False).indices
        _router_partials[(tiles, samples)](probs, selected, bounds, stats, tile)
        _sample_loss[(samples,)](stats, ce, bounds, freq, loss, aux, coef, tiles, tile,
                                 num_warps=8, enable_fp_fusion=False)
        ctx.save_for_backward(freq, bounds)
        ctx.shapes = ce.shape, probs.shape
        ctx.grid = tiles, samples
        ctx.coef = coef
        ctx.tile = tile
        metric = aux.sum()
        ctx.mark_non_differentiable(metric)
        return loss.sum(), metric

    @staticmethod
    def backward(ctx, grad, _):
        freq, bounds = ctx.saved_tensors
        dce, dp = (freq.new_empty(shape) for shape in ctx.shapes)
        _sample_bwd[ctx.grid](grad, freq, bounds, dp, dce, ctx.coef, ctx.tile)
        return dce, dp, None, None, None
