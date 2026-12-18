"""Two-stage pipeline for Qwen3.5-4B and FSDP2 fallback for other world sizes."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn

from data import collate_padded_microbatch
from model import DecoderLinear, DeltaLayout, Qwen35CausalLM, TokenLayout, run_decoder_layers, supervised_loss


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

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    is_dist = world_size > 1
    if is_dist and not dist.is_initialized():
        dist.init_process_group(backend=backend, device_id=device if device.type == "cuda" else None)

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_dist,
    )


@dataclass
class Microbatch:
    ids: torch.Tensor
    mask: torch.Tensor | None
    rows: torch.Tensor
    targets: torch.Tensor
    layout: TokenLayout | None = None
    host_ids: torch.Tensor | None = None


def make_microbatches(records: list[dict], size: int, device: torch.device) -> list[Microbatch]:
    """Keep the reference contiguous pairs and compute shifted indices before H2D."""
    batches = []
    for start in range(0, len(records), size):
        ids, mask, labels, _ = collate_padded_microbatch(records[start:start + size], device="cpu")
        layout = None
        if mask.all():
            mask = None
            shifted = labels[:, 1:].reshape(-1)
        else:
            # Shift within each original sequence. Its terminal predictor
            # stays ignored, including at the joins in the compact tensor.
            valid = mask.bool()
            indices = torch.where(valid.flatten())[0]
            # Full attention works on the same compact rows as the dense
            # projections. Compute sequence starts once, without a CUDA sync.
            offsets = torch.zeros(ids.size(0) + 1, dtype=torch.int32)
            offsets[1:] = mask.sum(1).cumsum(0)
            layout = TokenLayout(
                *ids.shape, indices.to(device, non_blocking=True),
                cu_seqlens=offsets.to(device, non_blocking=True),
            )
            if ids.size(0) == 2 and ids.size(1) > 64 and layout.indices.is_cuda:
                first, second = (len(r["input_ids"]) for r in records[start:start + size])
                if first and second:
                    layout.delta = DeltaLayout.pair(first, second, device)
            ids = ids[valid].unsqueeze(0)
            shifted = torch.nn.functional.pad(labels[:, 1:], (0, 1), value=-100)[valid]
        rows = torch.where(shifted != -100)[0]
        batches.append(Microbatch(
            ids.to(device, non_blocking=True),
            None if mask is None else mask.to(device, non_blocking=True),
            rows.to(device, non_blocking=True),
            shifted[rows].to(device, non_blocking=True),
            layout,
            ids,
        ))
    # Interleave the two original workers in accumulation order. One pair
    # corresponds to the two operands of one FSDP reduce-scatter.
    half = len(batches) // 2
    return [b for pair in zip(batches[:half], batches[half:], strict=True) for b in pair]


def _pipeline_order(batches: list[Microbatch]) -> tuple[int, ...]:
    """Schedule four microbatches without changing the decoder reduction tree.

    Swapping the two operands of a BF16 sum is exact. We can swap within
    either pair and exchange the two pairs, but never regroup their members.
    Both ranks use only CPU shape metadata to pick the same order.
    """
    forward, upper = [], []
    for batch in batches:
        b, s = batch.mask.shape if batch.mask is not None else batch.ids.shape
        padded = b * ((s + 63) // 64) * 64
        delta_tokens = batch.layout.delta.rows.numel() if batch.layout and batch.layout.delta else padded
        # Relative costs from the two-stage trace. The lower stage pays
        # launch overhead plus dense work on real tokens and chunk work on
        # active DeltaNet chunks. A backward is roughly twice a forward. The upper
        # stage has 15/17 as many layers plus the supervised projection.
        attn_tokens = batch.ids.numel() if batch.layout and batch.layout.cu_seqlens is not None else padded
        work = 200 + batch.ids.numel() + 0.4 * delta_tokens + 0.2 * attn_tokens
        forward.append(work)
        upper.append((3 * 15 / 17) * work + 0.5 * batch.targets.numel())

    def cost(order):
        a, b, c, d = order
        # The two stages rendezvous after each of the four upper backwards.
        return (forward[a] + max(upper[a], forward[b])
                + max(upper[b], 2 * forward[a] + forward[c])
                + max(upper[c], 2 * forward[b] + forward[d])
                + max(upper[d], 2 * forward[c]) + 2 * forward[d])

    orders = ((a, b, c, d)
              for i, j in ((0, 2), (2, 0))
              for a, b in ((i, i + 1), (i + 1, i))
              for c, d in ((j, j + 1), (j + 1, j)))
    return min(orders, key=cost)


class _DeferredHead(torch.autograd.Function):
    """Release the hidden gradient immediately and queue the weight product."""

    @staticmethod
    def forward(ctx, x, weight, pending, index):
        ctx.save_for_backward(x, weight)
        ctx.pending = pending
        ctx.index = index
        return torch.nn.functional.linear(x, weight)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        ctx.pending[ctx.index] = (grad.detach(), x.detach())
        return grad.mm(weight), None, None, None


@torch.no_grad()
def _finish_head_grad(weight, pending):
    # Match four separate linear backwards in the original BF16 order.
    # A single concatenated GEMM or addmm would change rounding boundaries.
    for index in range(len(pending)):
        grad, x = pending.pop(index)
        update = grad.t().mm(x)
        if weight.grad is None:
            weight.grad = update
        else:
            weight.grad.add_(update)
        del update


@torch.no_grad()
def _add_embedding_grad(weight, grad, unique, inverse):
    # Remapping IDs one-to-one preserves both the input order and the
    # grouping of repeats in PyTorch's embedding backward. Add the rounded
    # result once per touched row to the completed tied head gradient.
    update = torch.ops.aten.embedding_dense_backward(
        grad, inverse, unique.numel(), -1, False,
    )
    update.add_(weight.grad.index_select(0, unique))
    weight.grad.index_copy_(0, unique, update)


class PipelineStage(nn.Module):
    """Rank 0 runs the lower blocks. Rank 1 owns the upper blocks and both ends
    of the tied embedding. Only activations and their adjoints cross the split.
    """

    def __init__(self, model: Qwen35CausalLM, ctx: DistContext):
        super().__init__()
        self.rank = ctx.rank
        self.hidden_size = model.cfg.hidden_size
        self.vocab_size = model.cfg.vocab_size
        # A slightly longer first stage offsets the output projection on rank 1.
        split = round(len(model.model.layers) * 17 / 32)
        layers = model.model.layers
        # Both ranks must iterate the same parameter shapes during export,
        # including the CPU slots used to receive the remote half.
        if ctx.device.type == "cuda" and model.model.embed_tokens.weight.dtype == torch.bfloat16:
            for layer in layers:
                layer.mlp.pack_gate_up()
        self.layers = layers[:split] if self.rank == 0 else layers[split:]
        self.rotary_emb = model.model.rotary_emb
        if self.rank == 1:
            self.embed_tokens = model.model.embed_tokens
            self.norm = model.model.norm
            self.lm_head = model.lm_head
        self.to(ctx.device)
        self.projections = [m for m in self.layers.modules()
                            if isinstance(m, DecoderLinear) and m.bias is None]
        self.packed_weights = {layer.mlp.gate_up_proj.weight for layer in self.layers
                               if layer.mlp.gate_up_proj is not None}
        if self.rank == 1 and model.cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def optimizer_groups(self) -> list[dict]:
        # Bound foreach AdamW temporaries to four layers or the tied table.
        groups = [{"params": self.layers[i:i + 4].parameters()} for i in range(0, len(self.layers), 4)]
        if self.rank == 1:
            groups.append({"params": list(self.embed_tokens.parameters()) + list(self.norm.parameters())})
            if self.lm_head.weight is not self.embed_tokens.weight:
                groups.append({"params": self.lm_head.parameters()})
        return groups

    def _blocks(self, x: torch.Tensor, batch: Microbatch, *, activation_mib: int = 5120) -> torch.Tensor:
        # On the compact pair path, only DeltaNet rounds each stream up
        # independently to a whole number of chunks.
        # Costs in KiB include a margin over the saved tensors for each block.
        bsz, length = batch.mask.shape if batch.mask is not None else batch.ids.shape
        padded_tokens = bsz * ((length + 63) // 64) * 64
        if batch.layout and batch.layout.delta:
            padded_tokens = batch.layout.delta.rows.numel()
        real_tokens = batch.ids.numel()
        delta_kib = 128 * real_tokens + 304 * padded_tokens
        attn_tokens = real_tokens if batch.layout and batch.layout.cu_seqlens is not None else bsz * length
        full_kib = 104 * real_tokens + 112 * attn_tokens
        remaining = activation_mib * 1024
        checkpoint_layers = len(self.layers)
        for layer in reversed(self.layers):
            remaining -= delta_kib if layer.block_type == "linear_attention" else full_kib
            if remaining < 0:
                break
            checkpoint_layers -= 1
        # Both stage inputs require gradients. Run the checkpointed prefix
        # under no_grad and build its graph only once during backward.
        return run_decoder_layers(
            self.layers, self.rotary_emb, x, batch.mask,
            checkpoint_layers=checkpoint_layers,
            use_reentrant=True, layout=batch.layout,
        )

    def _backward_pairs(self, count: int, backward_one: Callable[[int], None], final) -> None:
        """Match the BF16 order (g0 + g2) + (g1 + g3) for decoder gradients.

        Keep the partial sum only for the blocks. The tied weight has a
        separate embedding contribution computed once at the end of the step.
        """
        params = list(self.layers.parameters())
        partial = None
        for i in range(0, count, 2):
            backward_one(i)
            if final is not None and i + 2 == count:
                # The upper stage sends dx inside backward_one. Its last
                # weight products can overlap the lower stage's backward.
                # Both stages merge the two pair sums in one memory pass.
                final.prepare(partial)
                with final:
                    backward_one(i + 1)
                final.finish()
            else:
                backward_one(i + 1)
            if partial is not None:
                torch._foreach_add_([p.grad for p in partial], list(partial.values()))
            if i + 2 < count:
                partial = {p: p.grad for p in params}
                self.layers.zero_grad(set_to_none=True)

    def _first(self, batches: list[Microbatch], order: tuple[int, ...], final) -> torch.Tensor:
        sizes = [b.ids.numel() for b in batches]
        embeddings = next(self.parameters()).new_empty((sum(sizes), self.hidden_size))
        dist.recv(embeddings, src=1)
        inputs = [
            part.view(*b.ids.shape, self.hidden_size).requires_grad_()
            for b, part in zip(batches, embeddings.split(sizes))
        ]

        # One forward, one backward. While the other GPU processes i, run
        # the forward for i+1. Exchange its output for the gradient of i
        # in a fixed order so neither NCCL peer waits on a pending send.
        def forward_one(i):
            index = order[i]
            if final is not None and i + 1 == len(batches):
                with final:
                    return self._blocks(inputs[index], batches[index])
            return self._blocks(inputs[index], batches[index])

        output = forward_one(0)
        dist.send(output.detach(), dst=1)

        def backward_one(i: int) -> None:
            nonlocal output
            following = forward_one(i + 1) if i + 1 < len(batches) else None
            dy = torch.empty_like(output)
            dist.recv(dy, src=1)
            if following is not None:
                dist.send(following.detach(), dst=1)
            output.backward(dy)
            output = following

        self._backward_pairs(len(batches), backward_one, final)
        dx = torch.cat([x.grad.flatten(0, 1) for x in inputs])
        dist.send(dx, dst=1)
        return embeddings.new_zeros((), dtype=torch.float32)

    def _last(self, batches: list[Microbatch], order: tuple[int, ...], defer: bool, final) -> torch.Tensor:
        # The tied head already has a dense gradient. Avoid allocating and
        # adding a second vocabulary-sized buffer for just the input IDs.
        compact = (final is not None and self.embed_tokens.weight is self.lm_head.weight
                   and all(b.host_ids is not None for b in batches))
        ids = torch.cat([b.ids.flatten() for b in batches])
        with torch.set_grad_enabled(not compact):
            embeddings = self.embed_tokens(ids)
        dist.send(embeddings.detach(), dst=0)
        if compact:
            host_ids = torch.cat([b.host_ids.flatten() for b in batches])
            unique, inverse = torch.unique(host_ids, sorted=True, return_inverse=True)
            unique = unique.to(ids.device, non_blocking=True)
            inverse = inverse.to(ids.device, non_blocking=True)
        losses = [None] * len(batches)
        norm_grads = [None] * len(batches)
        pending = {}

        def backward_one(i: int) -> None:
            index = order[i]
            batch = batches[index]
            x = embeddings.new_empty((*batch.ids.shape, self.hidden_size))
            dist.recv(x, src=0)
            # The final pair has two sets of decoder grads (3.11 GiB
            # each). Tiled CE only needs BF16 logits and adjoints, so the
            # upper stage can keep more activations through the last pass.
            budget = 5120
            if i >= 3 and i % 2:
                budget = 4608 if final is not None else 3328
            y = self._blocks(x.requires_grad_(), batch, activation_mib=budget)

            def project(x):
                return _DeferredHead.apply(x, self.lm_head.weight, pending, index)

            loss = supervised_loss(project if defer else self.lm_head, self.norm(y), batch.rows, batch.targets)
            # The original loss averages microbatch means across accumulation
            # steps and data-parallel workers, even for unequal label counts.
            (loss / len(batches)).backward()
            dist.send(x.grad.contiguous(), dst=0)
            losses[index] = loss.detach()
            if defer:
                # The final norm, like the head, accumulates sequentially
                # across microbatches outside the decoder reduction tree.
                norm_grads[index] = self.norm.weight.grad
                self.norm.weight.grad = None

        self._backward_pairs(len(batches), backward_one, final)
        # The lower stage is still running the final decoder backward.
        # Fill that interval before waiting for the embedding gradient.
        if defer:
            _finish_head_grad(self.lm_head.weight, pending)
            self.norm.weight.grad = norm_grads[0]
            for part in norm_grads[1:]:
                self.norm.weight.grad.add_(part)
        grad = torch.empty_like(embeddings)
        dist.recv(grad, src=0)
        if compact:
            _add_embedding_grad(self.embed_tokens.weight, grad, unique, inverse)
        else:
            embeddings.backward(grad)
        return torch.stack(losses).mean()

    def train_batch(self, batches: list[Microbatch]) -> tuple[torch.Tensor, torch.Tensor]:
        # Bound queued dlogits + predictors by the dense head gradient
        # they replace. Larger workloads use the original eager schedule.
        rows = sum(b.targets.numel() for b in batches)
        defer = (len(batches) == 4 and
                 rows * (self.vocab_size + self.hidden_size) <= self.vocab_size * self.hidden_size)
        order = _pipeline_order(batches) if defer else tuple(range(len(batches)))
        final = None
        if defer and batches[0].ids.is_cuda:
            from pipeline_grad import FinalProjections

            final = FinalProjections(self.projections, defer=self.rank == 1)
        loss = (self._first(batches, order, final) if self.rank == 0
                else self._last(batches, order, defer, final))
        # Each parameter (including the tied table) belongs to exactly one
        # stage. Reduce the global squared norm and the reported loss together.
        params = list(self.parameters())
        # Foreach returns one BF16 norm per original parameter. Preserve
        # both rounding points before the global FP32 sum of squares.
        grads = []
        for p in params:
            if p.grad is None:
                continue
            if p in self.packed_weights:
                grads.extend(p.grad.chunk(2, 0))
            else:
                grads.append(p.grad)
        norms = torch._foreach_norm(grads)
        stats = torch.stack((torch.stack(norms).float().square().sum(), loss))
        dist.all_reduce(stats)
        return stats[1], stats[0].sqrt().to(params[0].dtype)

    @torch.no_grad()
    def gather_for_export(self, model: Qwen35CausalLM) -> dict[str, torch.Tensor] | None:
        """Restore remote parameters into their original CPU slots, one tensor at a time."""
        local = set(self.parameters())
        device = next(self.parameters()).device
        for p in model.parameters():
            if self.rank == 1 and p in local:
                dist.send(p.detach(), dst=0)
            elif self.rank == 0 and p not in local:
                buf = torch.empty_like(p, device=device)
                dist.recv(buf, src=1)
                p.copy_(buf)
                del buf
        if self.rank == 0:
            return {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return None


def wrap_model_fsdp2(model: nn.Module, dist_ctx: DistContext) -> nn.Module:
    """Wrap each Qwen3.5 DecoderLayer + root with PyTorch native FSDP2 (`fully_shard`)."""
    model.model.use_grad_checkpoint = True
    if not dist_ctx.is_distributed:
        return model.to(dist_ctx.device)

    from torch.distributed.fsdp import fully_shard

    model = model.to(dist_ctx.device)
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    return model


def gather_full_state_dict_on_rank0(model: nn.Module, dist_ctx: DistContext) -> dict[str, torch.Tensor] | None:
    """Gather unsharded CPU state_dict cleanly from FSDP2 DTensor parameters on rank 0."""
    if not dist_ctx.is_distributed:
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    full_sd = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    if dist_ctx.rank != 0:
        return None
    return {k: v.detach().cpu() for k, v in full_sd.items()}


def cleanup_distributed(dist_ctx: DistContext) -> None:
    if dist_ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
