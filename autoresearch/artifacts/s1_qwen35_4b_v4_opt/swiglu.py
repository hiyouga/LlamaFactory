"""SwiGLU directly on the two halves of a BF16 projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _swiglu(Pair, Y, DY, DPair, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # WIDTH is a multiple of BLOCK. No tile straddles two rows.
    tile = tl.program_id(0)
    col = tile % (WIDTH // BLOCK) * BLOCK + tl.arange(0, BLOCK)
    off = tile // (WIDTH // BLOCK) * (2 * WIDTH) + col
    out = tile * BLOCK + tl.arange(0, BLOCK)
    gate = tl.load(Pair + off).to(tl.float32)
    up = tl.load(Pair + off + WIDTH).to(tl.float32)
    denom = 1.0 + tl.exp(-gate)
    # Round SiLU before the product, as in the separate BF16 operations.
    activated = tl.div_rn(gate, denom).to(tl.bfloat16).to(tl.float32)
    if DY is None:
        tl.store(Y + out, activated * up)
    else:
        dy = tl.load(DY + out).to(tl.float32)
        ds = (dy * up).to(tl.bfloat16).to(tl.float32)
        sig = tl.div_rn(1.0, denom)
        tl.store(DPair + off, ds * sig * (1.0 + gate * (1.0 - sig)))
        tl.store(DPair + off + WIDTH, dy * activated)


class PackedSwiGLU(torch.autograd.Function):
    """Recompute SiLU in backward and write both gradients in GEMM order."""

    @staticmethod
    def forward(ctx, pair):
        width = pair.size(-1) // 2
        y = pair.new_empty((*pair.shape[:-1], width))
        ctx.grid = (y.numel() // 1024,)
        ctx.save_for_backward(pair)
        _swiglu[ctx.grid](pair, y, None, None, width, 1024)
        return y

    @staticmethod
    def backward(ctx, dy):
        (pair,) = ctx.saved_tensors
        dpair = torch.empty_like(pair)
        _swiglu[ctx.grid](pair, None, dy.contiguous(), dpair, dy.size(-1), 1024)
        return dpair
