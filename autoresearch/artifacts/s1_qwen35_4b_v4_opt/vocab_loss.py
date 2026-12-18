"""Tiled FP32 cross entropy for the supervised rows of the BF16 head."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_stats(Logits, Max, Sum, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Logits + row * V + col, col < V, -float("inf")).to(tl.float32)
    m = tl.max(x, 0)
    idx = row * tl.cdiv(V, BLOCK) + tile
    tl.store(Max + idx, m)
    tl.store(Sum + idx, tl.sum(tl.exp(x - m), 0))


@triton.jit
def _row_loss(Logits, Targets, Max, Sum, Peak, LogSum, Loss,
              V: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    idx = row * TILES + tile
    maxima = tl.load(Max + idx, tile < TILES, -float("inf"))
    sums = tl.load(Sum + idx, tile < TILES, 0.)
    peak = tl.max(maxima, 0)
    log_sum = tl.log(tl.sum(sums * tl.exp(maxima - peak), 0))
    target = tl.load(Targets + row)
    tl.device_assert((target >= 0) & (target < V), "invalid supervised label")
    x = tl.load(Logits + row * V + target, (target >= 0) & (target < V), float("nan"))
    # Keep the two shifts separate, as in FP32 log_softmax.
    tl.store(Peak + row, peak)
    tl.store(LogSum + row, log_sum)
    tl.store(Loss + row, log_sum - (x.to(tl.float32) - peak))


@triton.jit
def _logit_grad(Logits, Targets, Peak, LogSum, Scale, Grad,
                V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    idx = row * V + col
    x = tl.load(Logits + idx, col < V, 0.).to(tl.float32)
    logp = (x - tl.load(Peak + row)) - tl.load(LogSum + row)
    scale = tl.load(Scale)
    target = tl.load(Targets + row)
    dx = tl.exp(logp) * scale - tl.where(col == target, scale, 0.)
    tl.store(Grad + idx, dx, col < V)


class VocabLoss(torch.autograd.Function):
    """Sum over already filtered labels. Only the GEMM operands are BF16."""

    @staticmethod
    def forward(ctx, logits, targets):
        rows, vocab = logits.shape
        block = 4096
        tiles = triton.cdiv(vocab, block)
        maxima, sums = logits.new_empty((2, rows, tiles), dtype=torch.float32).unbind()
        peak, log_sum, losses = logits.new_empty((3, rows), dtype=torch.float32).unbind()
        _tile_stats[(rows, tiles)](logits, maxima, sums, vocab, block, num_warps=4)
        _row_loss[(rows,)](logits, targets, maxima, sums, peak, log_sum, losses,
                           vocab, tiles, triton.next_power_of_2(tiles), num_warps=1)
        ctx.save_for_backward(logits, targets, peak, log_sum)
        return losses.sum()

    @staticmethod
    def backward(ctx, scale):
        logits, targets, peak, log_sum = ctx.saved_tensors
        rows, vocab = logits.shape
        grad = torch.empty_like(logits)
        block = 2048
        _logit_grad[(rows, triton.cdiv(vocab, block))](
            logits, targets, peak, log_sum, scale, grad, vocab, block,
        )
        return grad, None
