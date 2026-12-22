"""Two-rank folded pipeline with two packs in flight."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    is_distributed: bool


def init_distributed() -> DistContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size not in (1, 2):
        raise ValueError("This OLMoE pipeline uses one or two ranks")

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "cpu:gloo,cuda:nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        dist.init_process_group(backend=backend)

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_dist,
    )


def _send(tensor, src, sends):
    # Keep the storage alive through the stream wait, including the gradients
    # of boundary leaves whose graphs have already been freed.
    buf = tensor.detach()
    sends.append((buf, dist.broadcast(buf, src=src, async_op=True)))


def _receive_boundary(model, batch):
    # X is just the residual. Y adds logits for the middle experts only.
    routers = 0 if model.stage == 1 else model.model.spans[-1].start - model.model.spans[0].stop
    width = model.cfg.hidden_size + routers * model.cfg.num_experts
    x = next(model.parameters()).new_empty((sum(batch.lengths), width))
    work = dist.broadcast(x, src=1 - model.stage, async_op=True)
    return x, work


def _receive_grad(output, src):
    grad = torch.empty_like(output)
    return grad, dist.broadcast(grad, src=src, async_op=True)


def _outer(model, packs, count, metrics, first_pair, finish_update):
    # Both ranks issue the same FIFO of broadcasts: X, Y, dY, dX, in pack
    # order within each group. Only wait when the next operation needs data.
    prefix = []
    sends = []
    for batch in packs:
        out, logits = model.forward_packed(batch)
        _send(out, 0, sends)
        # Keep the local auxiliary path cut until the matching dX arrives.
        prefix.append((out, logits, logits.detach().requires_grad_()))

    boundaries = [_receive_boundary(model, batch) for batch in packs]
    if first_pair and finish_update is not None:
        # Start both prefix transfers before launching the large AdamW
        # grids. The suffix and its borrowed dW storage are still untouched.
        finish_update()

    # First-pair projections now occupy unused dW storage. Queue even long
    # pairs so the vocabulary dW runs after freeing the suffix activations.
    if first_pair or sum(sum(b.lengths) for b in packs) <= 2048:
        model.defer_weight_grads(1)
    for batch, (boundary, ready), (_, _, local) in zip(packs, boundaries, prefix):
        ready.wait()
        loss, aux = model.forward_packed(batch, boundary.requires_grad_(), local)
        (loss / count).backward()
        _send(boundary.grad, 0, sends)
        metrics += torch.stack((loss.detach(), aux)) / count

    # Suffix dW depends only on local adjoints. Start it immediately, even
    # if the middle rank is still computing its first input gradient.
    grads = [_receive_grad(out, src=1) for out, _, _ in prefix]
    model.flush_weight_grads(1, first_pair)
    for (out, logits, local), (grad, ready) in zip(prefix, grads):
        ready.wait()
        torch.autograd.backward((out, logits), (grad, local.grad))
    for _, sent in sends:
        sent.wait()


def _middle(model, packs):
    # Submit the first wait before posting X2. Receive X2 during the
    # middle forward so it doesn't hold up Y1 on the NCCL stream.
    inputs = [_receive_boundary(model, packs[0])]
    outputs = []
    sends = []
    for i, batch in enumerate(packs):
        x, ready = inputs[i]
        ready.wait()
        if i + 1 < len(packs):
            inputs.append(_receive_boundary(model, packs[i + 1]))
        y = model.forward_packed(batch, x.requires_grad_())
        _send(y, 1, sends)
        outputs.append(y)
    grads = [_receive_grad(outputs[0], src=0)]
    for i, ((x, _), y) in enumerate(zip(inputs, outputs)):
        dy, ready = grads[i]
        ready.wait()
        # dY2 can arrive before dX1 finishes, especially with only three
        # suffix MoEs. Queue its transfer after the dY1 wait and hide it
        # behind the first backward without changing broadcast order.
        if i + 1 < len(outputs):
            grads.append(_receive_grad(outputs[i + 1], src=0))
        y.backward(dy)
        _send(x.grad, 1, sends)
    for _, sent in sends:
        sent.wait()


def pipeline_backward(model, batches, dist_ctx: DistContext, finish_update=None):
    """Accumulate the global mean in pack order, with one optimizer step."""
    count = sum(len(batch.lengths) for batch in batches)
    metrics = torch.zeros(2, device=dist_ctx.device)
    if model.stage is None:
        for batch in batches:
            loss, aux = model.forward_packed(batch)
            (loss / count).backward()
            metrics += torch.stack((loss.detach(), aux)) / count
        return metrics

    start = 0
    while start < len(batches):
        # Bound the two live graphs. The outer rank has 26.42 GiB of static
        # BF16 state plus ~108 KiB/token/layer of activations and head scratch.
        packs = batches[start:start + 2]
        if sum(sum(b.lengths) for b in packs) > 2816:
            packs = packs[:1]
        model.defer_weight_grads(0)
        if model.stage == 0:
            _outer(model, packs, count, metrics, start == 0, finish_update)
        else:
            _middle(model, packs)
        model.flush_weight_grads(0, start == 0)
        start += len(packs)
    dist.broadcast(metrics, src=0)
    return metrics


@torch.no_grad()
def global_grad_norm(model, dist_ctx: DistContext) -> torch.Tensor:
    # Parameters are disjoint. Reduce squared norms once, without averaging
    # gradients again (both stages have already processed the global batch).
    partials = getattr(model, "_expert_squares", None)
    if partials is not None:
        dense = model.dense_grad_norms()
        # Match foreach_norm's per-parameter BF16 rounding before reducing
        # the global sum. The expert GEMMs already visited all 6 GiB of dW.
        expert = partials.sum(dim=1).sqrt().to(dense.dtype)
        norms = torch.cat((dense, expert))
    else:
        norms = torch.stack(torch._foreach_norm([p.grad for p in model.parameters() if p.grad is not None], 2))
    squared = norms.float().square().sum()
    if dist_ctx.is_distributed:
        dist.all_reduce(squared)
    return squared.sqrt().to(norms.dtype)


def cleanup_distributed(dist_ctx: DistContext) -> None:
    if dist_ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
