"""Shape-specific QKV and output launches for the packed OLMoE attention projections."""

import torch
import triton
import triton.language as tl

if __package__:
    from . import kernel_tuning
else:
    import kernel_tuning


@triton.jit
def _tile(X, W, m, n, rows, H: tl.constexpr, TRANSPOSE: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    acc = tl.zeros((BM, BN), tl.float32)
    for base in range(0, H, BK):
        k = base + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * H + k[None, :], m[:, None] < rows, 0.)
        if TRANSPOSE:
            w = tl.load(W + n[None, :] * H + k[:, None])
        else:
            w = tl.load(W + k[:, None] * H + n[None, :])
        acc = tl.dot(x, w, acc)
    return acc.to(tl.bfloat16)


@triton.jit(do_not_specialize=["rows"])
def _output(X, W, Out, rows, H: tl.constexpr, TRANSPOSE: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) // (H // BN) * BM + tl.arange(0, BM)
    n = tl.program_id(0) % (H // BN) * BN + tl.arange(0, BN)
    y = _tile(X, W, m, n, rows, H, TRANSPOSE, BM, BN, BK)
    tl.store(Out + m[:, None] * H + n[None, :], y, m[:, None] < rows)


def output_projection(x, weight, transpose, config):
    if config is None or not x.is_contiguous():
        return torch.nn.functional.linear(x, weight) if transpose else x @ weight
    bm, bn, bk, warps, stages = config
    rows, h = x.shape[-2:]
    out = torch.empty_like(x)
    _output[(triton.cdiv(rows, bm) * (h // bn),)](
        x, weight, out, rows, h, transpose, bm, bn, bk, num_warps=warps, num_stages=stages)
    return out


@triton.jit(do_not_specialize=["rows"])
def _qkv(X, Q, K, V, Out, rows, H: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Keep the HF parameters separate. Plane-major output gives Q/K norm and
    # varlen attention contiguous tensors without a layout conversion.
    plane = tl.program_id(1)
    w = tl.where(plane == 0, Q, tl.where(plane == 1, K, V))
    m = tl.program_id(0) // (H // BN) * BM + tl.arange(0, BM)
    n = tl.program_id(0) % (H // BN) * BN + tl.arange(0, BN)
    y = _tile(X, w, m, n, rows, H, True, BM, BN, BK)
    tl.store(Out + (plane * rows + m[:, None]) * H + n[None, :], y, m[:, None] < rows)


@triton.jit(do_not_specialize=["rows"])
def _qkv_dx(DQ, DK, DV, Q, K, V, DX, rows, H: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) // (H // BN) * BM + tl.arange(0, BM)
    n = tl.program_id(0) % (H // BN) * BN + tl.arange(0, BN)
    # Match the three independent linear adjoints and autograd's V, K, Q
    # accumulation order. Only the final BF16 sum needs to leave registers.
    v = _tile(DV, V, m, n, rows, H, False, BM, BN, BK)
    k = _tile(DK, K, m, n, rows, H, False, BM, BN, BK)
    vk = (v.to(tl.float32) + k.to(tl.float32)).to(tl.bfloat16)
    q = _tile(DQ, Q, m, n, rows, H, False, BM, BN, BK)
    tl.store(DX + m[:, None] * H + n[None, :],
             vk.to(tl.float32) + q.to(tl.float32), m[:, None] < rows)


def _forward(x, weights, config):
    if config is None:
        return tuple(torch.nn.functional.linear(x, w) for w in weights)
    bm, bn, bk, warps, stages = config
    rows, h = x.shape[-2:]
    out = x.new_empty((3, *x.shape))
    _qkv[(triton.cdiv(rows, bm) * (h // bn), 3)](
        x, *weights, out, rows, h, bm, bn, bk, num_warps=warps, num_stages=stages)
    return out.unbind(0)


def _backward(grads, weights, config):
    if config is None:
        dq, dk, dv = grads
        q, k, v = weights
        return (dv @ v).add_(dk @ k).add_(dq @ q)
    bm, bn, bk, warps, stages = config
    rows, h = grads[0].shape[-2:]
    dx = torch.empty_like(grads[0])
    _qkv_dx[(triton.cdiv(rows, bm) * (h // bn),)](
        *grads, *weights, dx, rows, h, bm, bn, bk, num_warps=warps, num_stages=stages)
    return dx


class DeferredQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, k, v, pending, plan):
        ctx.save_for_backward(x, q, k, v)
        ctx.pending = pending
        ctx.buffers = (q.grad, k.grad, v.grad)
        ctx.dx_config = plan[1]
        return _forward(x, (q, k, v), plan[0])

    @staticmethod
    def backward(ctx, dq, dk, dv):
        x, q, k, v = ctx.saved_tensors
        grads = (dq.contiguous(), dk.contiguous(), dv.contiguous())
        x2d = x.detach().view(-1, x.size(-1))
        for buf, dy in zip(reversed(ctx.buffers), reversed(grads)):
            ctx.pending.setdefault(buf, []).append((dy.view_as(x2d), x2d))
        return _backward(grads, (q, k, v), ctx.dx_config), None, None, None, None, None


_CONFIGS = (
    (64, 64, 32, 4, 4),
    (64, 128, 32, 4, 3),
    (128, 64, 32, 4, 3),
    (128, 128, 32, 8, 3),
    (64, 64, 64, 4, 3),
)


@torch.no_grad()
def tune_attention(device, limit=1536):
    """Measure only private scratch, before any pipeline traffic is posted."""
    h = 2048
    # Small integers make FP32 dot products exact, so we can check every
    # kernel's BF16 rounding on a partial tile before admitting it to tuning.
    rng = torch.Generator(device=device).manual_seed(0)
    weights = torch.randint(-2, 3, (3, h, h), device=device, dtype=torch.bfloat16, generator=rng).unbind()
    scratch = torch.randint(-2, 3, (3, 1, limit, h), device=device, dtype=torch.bfloat16, generator=rng)
    probe = scratch[:, :, :143].unbind()
    ref = _forward(probe[0], weights, None)
    dx = _backward(probe, weights, None)
    forwards, backwards = [(None,)], [(None,)]
    out_fwd, out_bwd = [(None,)], [(None,)]
    out_dx = probe[0] @ weights[0]
    for config in _CONFIGS:
        if all(torch.equal(a, b) for a, b in zip(ref, _forward(probe[0], weights, config))):
            forwards.append((config,))
        if torch.equal(dx, _backward(probe, weights, config)):
            backwards.append((config,))
        if torch.equal(ref[0], output_projection(probe[0], weights[0], True, config)):
            out_fwd.append((config,))
        if torch.equal(out_dx, output_projection(probe[0], weights[0], False, config)):
            out_bwd.append((config,))
    sizes = range(16, limit + 1, 16)

    # cuBLAS occasionally switches to much slower 32x32 tiles. Also measure
    # dX since both directions use the same padded length. Bound padding to
    # one extra 64-row tile so the paired dW reduction stays short.
    def trial(rows):
        x = scratch[0, :, :rows]
        torch.nn.functional.linear(x, weights[0])
        torch.matmul(x, weights[0])

    costs = dict(zip(sizes, kernel_tuning.measure([(m,) for m in sizes], trial)))
    padded = {}
    for m in sizes:
        best = min(range(m, min(m + 64, limit) + 1, 16), key=costs.get)
        padded[m] = best if costs[best] < 0.94 * costs[m] else m

    # Benchmark the grouped forward and fused dX independently, retaining
    # the three cuBLAS calls whenever they win for this aligned pack size.
    plans = {}
    for m in sorted(set(padded.values())):
        grads = scratch[:, :, :m].unbind()
        fwd = kernel_tuning.select(forwards, lambda c: _forward(grads[0], weights, c))
        bwd = kernel_tuning.select(backwards, lambda c: _backward(grads, weights, c))
        # A single output projection has a third as many independent tiles
        # as grouped QKV. Let cuBLAS compete separately in each direction.
        of = kernel_tuning.select(out_fwd, lambda c: output_projection(grads[0], weights[0], True, c))
        ob = kernel_tuning.select(out_bwd, lambda c: output_projection(grads[0], weights[0], False, c))
        plans[m] = (fwd[0], bwd[0], of[0], ob[0])
    return {m: (n, plans[n]) for m, n in padded.items()}
