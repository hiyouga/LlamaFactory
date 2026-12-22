"""Lossless storage between the last paired expert dW and clipped AdamW."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass
class GradPacking:
    # The producer and consumer share this descriptor, including for updates
    # deferred to the next prefix. A singleton or partial dW stays ordinary BF16.
    tags: torch.Tensor
    plan: tuple
    paired: bool = False
    active: bool = False


@triton.jit
def _store_pairs(G, start, bits, wide, size, BN: tl.constexpr):
    # Each MMA lane has adjacent pairs at columns j, j+32, j+64, j+96.
    # Work on both halfwords at once, without exchanging the four pairs
    # between lanes. The three low planes retain 12 bits of each BF16.
    lo, hi = tl.split(tl.reshape(bits, (BN, 64, 2)))
    pairs = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
    ab, cd = tl.split(tl.permute(tl.reshape(pairs, (BN, 2, 32)), (0, 2, 1)))
    a, b = tl.split(tl.permute(tl.reshape(ab, (BN, 2, 16)), (0, 2, 1)))
    c, d = tl.split(tl.permute(tl.reshape(cd, (BN, 2, 16)), (0, 2, 1)))
    ptr = G.to(tl.pointer_type(tl.uint32))
    i = start[:, None] // 8 + tl.arange(0, 16)[None, :]
    # Replace exponent bits 11..14 with successive nibbles from d,
    # including its sign. Keep the missing bits for every wide stripe.
    tl.store(ptr + i, (a & 0x87ff87ff) | ((d << 11) & 0x78007800))
    tl.store(ptr + size // 8 + i, (b & 0x87ff87ff) | ((d << 7) & 0x78007800))
    tail = ((d << 3) & 0x38003800) | ((d >> 1) & 0x40004000)
    tl.store(ptr + size // 4 + i, (c & 0x87ff87ff) | tail)
    extra = ((a >> 11) & 0x000f000f) | ((b >> 7) & 0x00f000f0)
    extra |= ((c >> 3) & 0x0f000f00) | ((d << 1) & 0xf000f000)
    tl.store(ptr + size // 8 * 3 + i, extra, wide[:, None])


@triton.jit
def store_grad(G, Tags, row, col, grad, K: tl.constexpr, SIZE,
               BN: tl.constexpr, BK: tl.constexpr, STRIPE: tl.constexpr = 1,
               PAIRED: tl.constexpr = False):
    # Each dW tile owns complete 128-column segments. The three byte planes
    # together occupy at most the original gradient buffer. No extra copy.
    tl.static_assert(BK == 128)
    bits = grad.to(tl.uint16, bitcast=True)
    exp = (bits >> 7) & 255
    if STRIPE == 1:
        base = tl.min(exp, 1)
        wide = (tl.max(exp, 1) - base > 15) | (base == 255)
    else:
        # Each warp covers eight rows of an MMA fragment. Reduce their
        # magnitudes locally before exchanging the extrema across warps.
        mag = tl.reshape((bits & 32767).to(tl.int32), (BN // STRIPE, STRIPE * BK))
        lo = tl.min(mag, 1) >> 7
        hi = tl.max(mag, 1) >> 7
        raw = (hi - lo > 15) | (lo == 255)
        base = tl.reshape(tl.broadcast_to(lo[:, None], BN // STRIPE, STRIPE), (BN,))
        wide = tl.reshape(tl.broadcast_to(raw[:, None], BN // STRIPE, STRIPE), (BN,))

    start = row * K + col
    tl.store(Tags + start // BK, tl.where(wide, 0, base + 1))
    if PAIRED:
        _store_pairs(G, start, bits, wide, SIZE, BN)
        return

    sign_frac = (bits & 127) | ((bits >> 8) & 128)
    ptr = G.to(tl.pointer_type(tl.uint8))
    tl.store(ptr + start[:, None] + tl.arange(0, BK)[None, :], sign_frac)

    # Emit the exponent residues independently of the reduction. An interval
    # of length <= 16 contains at most one exponent with each residue.
    # For a wider interval retain both high nibbles in the exception plane.
    a, b = tl.split(tl.reshape(bits, (BN, BK // 2, 2)))
    pair = start[:, None] // 2 + tl.arange(0, BK // 2)[None, :]
    tl.store(ptr + SIZE + pair, ((a >> 7) & 15) | ((b >> 3) & 240))
    tl.store(ptr + SIZE + SIZE // 2 + pair, ((a >> 11) & 15) | ((b >> 7) & 240), wide[:, None])


@triton.jit
def _load_pairs(G, Tags, size, BLOCK: tl.constexpr):
    ptr = G.to(tl.pointer_type(tl.uint16))
    i = tl.program_id(0) * (BLOCK // 4) + tl.arange(0, BLOCK // 4)
    tag = tl.load(Tags + i // 32).to(tl.int32)
    a = tl.load(ptr + i).to(tl.uint32)
    b = tl.load(ptr + size // 4 + i).to(tl.uint32)
    c = tl.load(ptr + size // 2 + i).to(tl.uint32)
    hi = tl.load(ptr + size // 4 * 3 + i, tl.max_constancy(tag == 0, 32), 0).to(tl.uint32)
    d = ((a >> 11) & 15) | ((b >> 7) & 240) | ((c >> 3) & 0x700) | ((c << 1) & 0x8000)
    # Recover sign and magnitude separately. For tag zero the base is
    # zero, and the exception plane supplies all four missing nibbles.
    base = (tl.maximum(tag - 1, 0) << 7).to(tl.uint32)
    a = (((a - base) & 2047) + base) | (a & 0x8000) | ((hi << 11) & 0x7800)
    b = (((b - base) & 2047) + base) | (b & 0x8000) | ((hi << 7) & 0x7800)
    c = (((c - base) & 2047) + base) | (c & 0x8000) | ((hi << 3) & 0x7800)
    d = (((d - base) & 2047) + base) | (d & 0x8000) | ((hi >> 1) & 0x7800)
    quad = tl.join(tl.join(a, c), tl.join(b, d)).to(tl.uint16)
    bits = tl.permute(tl.reshape(quad, (BLOCK // 128, 32, 4)), (0, 2, 1))
    return tl.reshape(bits, (BLOCK,)).to(tl.bfloat16, bitcast=True)


@triton.jit
def load_grad(G, Tags, size, BLOCK: tl.constexpr, PAIRED: tl.constexpr = False):
    tl.static_assert(BLOCK % 128 == 0)
    if PAIRED:
        return _load_pairs(G, Tags, size, BLOCK)
    ptr = G.to(tl.pointer_type(tl.uint8))
    start = tl.program_id(0) * BLOCK
    idx = start + tl.arange(0, BLOCK)
    pair = start // 2 + tl.arange(0, BLOCK // 2)
    sf = tl.load(ptr + idx).to(tl.uint16)
    tag = tl.load(Tags + pair // 64).to(tl.int32)
    lo = tl.load(ptr + size + pair).to(tl.int32)
    hi = tl.load(ptr + size + size // 2 + pair, tl.max_constancy(tag == 0, 64), 0).to(tl.int32)
    bias = tl.maximum(tag - 1, 0)
    # With a zero tag the bias is zero and both raw nibbles are present.
    a = bias + ((lo - bias) & 15) + ((hi & 15) << 4)
    b = bias + (((lo >> 4) - bias) & 15) + (hi & 240)
    exp = tl.reshape(tl.join(a, b), (BLOCK,)).to(tl.uint16)
    bits = (sf & 127) | ((sf & 128) << 8) | (exp << 7)
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def unpack(G, Tags, Out, size, BLOCK: tl.constexpr, PAIRED: tl.constexpr = False):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + idx, load_grad(G, Tags, size, BLOCK, PAIRED))
