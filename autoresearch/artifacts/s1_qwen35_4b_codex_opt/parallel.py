"""Pure-PyTorch FSDP2 distributed wrapper + lossless full state_dict gather for Qwen3.5-4B (2x5090)."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn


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


def wrap_model_fsdp2(model: nn.Module, dist_ctx: DistContext) -> nn.Module:
    """Wrap each Qwen3.5 DecoderLayer + root with PyTorch native FSDP2 (`fully_shard`)."""
    model.model.use_grad_checkpoint = True
    if not dist_ctx.is_distributed:
        return model.to(dist_ctx.device)

    from torch.distributed.fsdp import fully_shard

    model = model.to(dist_ctx.device)
    layers = model.model.layers
    # The last layers run backward first. Keep their gathered weights briefly
    # to skip a second all-gather, budgeting roughly 2.4 GiB for 12 BF16 layers.
    keep_unsharded = 12 if dist_ctx.world_size == 2 and dist_ctx.device.type == "cuda" else 0
    for index, layer in enumerate(layers):
        fully_shard(layer, reshard_after_forward=index < len(layers) - keep_unsharded)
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
