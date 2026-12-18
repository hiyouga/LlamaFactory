"""Single-pass BF16 gradient clipping and AdamW for the two CUDA stages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _round_bf16(x):
    # The CUDA foreach implementation stores each operator's result in
    # BF16 memory. Keep those boundaries even when the values stay in registers.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _adamw(P, Grad, M, V, Clip, N, decay, mix, beta2, mix2, correction, eps,
           neg_step, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    scale = tl.load(Clip).to(tl.float32)
    g = tl.load(Grad + i, valid, 0.).to(tl.float32)
    p = tl.load(P + i, valid, 0.).to(tl.float32)
    m = tl.load(M + i, valid, 0.).to(tl.float32)
    v = tl.load(V + i, valid, 0.).to(tl.float32)

    g = _round_bf16(g * scale)
    p = _round_bf16(p * decay)
    # foreach_lerp_, foreach_mul_, foreach_addcmul_ with FP32 opmath.
    m = _round_bf16(tl.fma(mix, g - m, m))
    v = _round_bf16(tl.fma(mix2, g * g, _round_bf16(v * beta2)))
    tl.store(M + i, m, valid)
    tl.store(V + i, v, valid)

    denom = _round_bf16(tl.sqrt_rn(v))
    denom = _round_bf16(tl.div_rn(denom, correction))
    denom = _round_bf16(denom + eps)
    tl.store(P + i, tl.fma(neg_step, tl.div_rn(m, denom), p), valid)


class PipelineAdamW(torch.optim.Optimizer):
    """Dense BF16 AdamW with the same per-parameter states as CUDA foreach."""

    def __init__(self, params, *, lr, betas, eps, weight_decay):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, *, total_norm):
        # Same BF16 coefficient as clip_grads_with_norm_(..., 1.0, total_norm).
        clip = torch.clamp(1.0 / (total_norm + 1e-6), max=1.0)
        mutated = []
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            decay = 1.0 - lr * group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    if p.dtype != torch.bfloat16 or not p.is_contiguous():
                        raise ValueError("PipelineAdamW requires dense contiguous BF16 parameters")
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                block = 1024
                _adamw[(triton.cdiv(p.numel(), block),)](
                    p, p.grad.contiguous(), m, v, clip, p.numel(),
                    decay, 1.0 - beta1, beta2, 1.0 - beta2,
                    (1.0 - beta2 ** t) ** 0.5, group["eps"], -lr / (1.0 - beta1 ** t),
                    block,
                )
                mutated.extend((p, m, v))
        torch.autograd.graph.increment_version(mutated)
