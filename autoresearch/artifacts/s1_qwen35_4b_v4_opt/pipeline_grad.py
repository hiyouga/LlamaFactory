"""Final microbatch of the two-stage BF16 decoder reduction."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _merge_pairs(Update, Previous, Partial, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    new = tl.load(Update + i, valid, 0.).to(tl.float32)
    old = tl.load(Previous + i, valid, 0.).to(tl.float32)
    first = tl.load(Partial + i, valid, 0.).to(tl.float32)
    # The reference rounds both pair sums before the final addition.
    second = (old + new).to(tl.bfloat16).to(tl.float32)
    tl.store(Update + i, first + second, valid)


def _weight_grad(x, dy, previous, partial):
    update = dy.flatten(0, -2).t().mm(x.flatten(0, -2))
    if (update.is_cuda and update.dtype == torch.bfloat16
            and previous.is_contiguous() and partial.is_contiguous()):
        n = update.numel()
        _merge_pairs[(triton.cdiv(n, 1024),)](update, previous, partial, n, 1024)
    else:
        update.add_(previous).add_(partial)
    return update


class _FinalLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, schedule):
        ctx.save_for_backward(x, weight)
        ctx.schedule = schedule
        return F.linear(x, weight)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        previous, partial = ctx.schedule.inputs.pop(weight)
        pending = ctx.schedule.pending
        dx = dy.flatten(0, -2).mm(weight).view_as(x)
        if pending is None:
            dw = _weight_grad(x, dy, previous, partial)
        else:
            # Retain only the two GEMM operands in addition to the live
            # gradient buffers. Release the activation adjoint to rank 0.
            pending.append((weight, x.detach(), dy.detach(), previous, partial))
            dw = None
        return dx, dw, None


class FinalProjections:
    """Consume existing gradients once, including during checkpoint replay."""

    def __init__(self, projections, defer):
        self.pending = [] if defer else None
        self.projections = projections
        self.inputs = {}

    def __enter__(self):
        for layer in self.projections:
            layer.project = self

    def __exit__(self, *_):
        for layer in self.projections:
            layer.project = None

    def prepare(self, partial):
        # Rank 0 runs forward 4 before backward 3. Wait until backward 3
        # has populated .grad before taking ownership of its buffers.
        for layer in self.projections:
            w = layer.weight
            self.inputs[w] = (w.grad, partial.pop(w))
            w.grad = None

    def __call__(self, x, weight):
        return _FinalLinear.apply(x, weight, self)

    @torch.no_grad()
    def finish(self):
        if self.inputs:
            raise RuntimeError("Unconsumed pipeline projection gradients")
        if self.pending is not None:
            while self.pending:
                weight, x, dy, previous, partial = self.pending.pop()
                weight.grad = _weight_grad(x, dy, previous, partial)
