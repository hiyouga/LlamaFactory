"""Vocabulary projection plans for the supervised rows of a pack."""

import torch
import triton
import triton.language as tl

if __package__:
    from . import kernel_tuning
else:
    import kernel_tuning


@triton.jit(do_not_specialize=["rows"])
def _head_mm(X, W, Out, rows, N: tl.constexpr, K: tl.constexpr, FORWARD: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    tl.static_assert(N % BN == 0 and K % (BK * SPLIT) == 0)
    # Visit adjacent token tiles for the same weight panel. For dX the
    # output is narrow and extra independent K slices can fill an SM wave.
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for off in range(0, K // SPLIT, BK):
        k = part * (K // SPLIT) + off + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * K + k[None, :], m[:, None] < rows, 0.)
        if FORWARD:
            w = tl.load(W + n[None, :] * K + k[:, None])
        else:
            w = tl.load(W + k[:, None] * N + n[None, :])
        acc = tl.dot(x, w, acc)
    tl.store(Out + (part * rows + m[:, None]) * N + n[None, :], acc, m[:, None] < rows)


@triton.jit(do_not_specialize=["size"])
def _head_sum(Parts, DX, size, SPLIT: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Parts + idx)
    for i in tl.static_range(1, SPLIT):
        x += tl.load(Parts + i * size + idx)
    # Keep the contraction in FP32 through the reduction. Only the final
    # input adjoint rounds to BF16, just as in an unsplit projection.
    tl.store(DX + idx, x)


def head_projection(x, weight, forward, config):
    if config is None:
        return torch.nn.functional.linear(x, weight) if forward else x @ weight
    bm, bn, bk, warps, stages, split = config
    rows, k = x.shape
    n = weight.size(0 if forward else 1)
    out = x.new_empty((rows, n))
    parts = out if split == 1 else x.new_empty((split, rows, n), dtype=torch.float32)
    _head_mm[(triton.cdiv(rows, bm), n // bn, split)](
        x, weight, parts, rows, n, k, forward, bm, bn, bk, split,
        num_warps=warps, num_stages=stages)
    if split != 1:
        _head_sum[(out.numel() // 1024,)](parts, out, out.numel(), split, 1024)
    return out


_FORWARD = (
    (64, 128, 32, 4, 3, 1), (64, 128, 32, 4, 4, 1),
    (128, 128, 32, 8, 4, 1), (128, 64, 32, 4, 3, 1),
)
_DX = (
    (64, 64, 32, 4, 4, 1), (64, 128, 32, 4, 3, 1),
    (64, 128, 32, 4, 3, 3), (64, 128, 32, 4, 4, 6),
    (128, 64, 32, 4, 3, 3), (128, 128, 32, 8, 4, 6),
    (128, 128, 32, 8, 3, 12),
)


@torch.no_grad()
def tune_head(weight, limit=1536):
    """Compare complete launches including dX reduction, before the first pack."""
    v, h = weight.shape
    if (v, h) != (50304, 2048):
        return {}
    rng = torch.Generator(device=weight.device).manual_seed(0)
    w = torch.empty_like(weight).random_(-1, 2, generator=rng)
    sizes = range(16, limit + 1, 16)

    def choose(forward, configs):
        k = h if forward else v
        x = weight.new_zeros((limit, k))
        # Fewer than 256 signed unit terms give exact BF16 sums even
        # when the library reference uses a partitioned contraction.
        probe = x[:143]
        probe[:, ::k // 192].random_(-1, 2, generator=rng)
        ref = head_projection(probe, w, forward, None)
        options = [c for c in configs if torch.equal(ref, head_projection(probe, w, forward, c))]
        x.normal_(generator=rng)

        def launch(rows, config):
            head_projection(x[:rows], w, forward, config)

        # Triton grids change only at multiples of 64. cuBLAS can switch
        # algorithms at each 16-row boundary, so time it at every size.
        native = kernel_tuning.measure([(m, None) for m in sizes], launch)
        best = dict.fromkeys(sizes)
        if options:
            for top in range(64, limit + 1, 64):
                times = kernel_tuning.measure([(top, c) for c in options], launch)
                i = min(range(len(times)), key=times.__getitem__)
                for m in range(top - 48, top + 1, 16):
                    if times[i] < native[m // 16 - 1] * 0.97:
                        best[m] = options[i]
        return best

    fwd, dx = choose(True, _FORWARD), choose(False, _DX)
    return {m: (head_projection, fwd[m], dx[m]) for m in sizes if fwd[m] or dx[m]}
