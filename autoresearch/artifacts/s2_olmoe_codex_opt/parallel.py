"""Pure-PyTorch FSDP2 wrapper for 6.9B OLMoE-1B-7B on 2x RTX 5090 (64GB total VRAM)."""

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


def wrap_model_fsdp2(model: nn.Module, dist_ctx: DistContext) -> nn.Module:
    # Discrete top-k MoE routing must not use non-reentrant checkpointing; mbs=1 activations are tiny (<0.5GB)
    model.model.use_grad_checkpoint = False
    if not dist_ctx.is_distributed:
        return model.to(dist_ctx.device)

    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    # Keep CPU offload for sharded states. Retain gathered decoder weights
    # (~12.5 GiB total per GPU) until backward to avoid reloading each layer.
    offload = CPUOffloadPolicy(pin_memory=True)
    for layer in model.model.layers:
        fully_shard(layer, offload_policy=offload, reshard_after_forward=False)
    fully_shard(model, offload_policy=offload)
    return model


def gather_full_state_dict_on_rank0(model: nn.Module, dist_ctx: DistContext) -> dict[str, torch.Tensor] | None:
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
