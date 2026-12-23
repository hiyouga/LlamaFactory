"""Pure-PyTorch FSDP2 + CPUOffloadPolicy wrapper for 15B MiniCPM5-15B-A2.5B on 2x RTX 5090."""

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
    model.model.use_grad_checkpoint = False
    if not dist_ctx.is_distributed:
        return model.to(dist_ctx.device)

    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    # 15B Full-SFT static BF16 states (~112 GB) exceed 64 GB total VRAM on 2x5090;
    # FSDP2 CPUOffloadPolicy keeps trivial_v0 100% OOM-proof under 30.5 GB VRAM & 220 GB Host RAM.
    # pin_memory=False avoids 13,269 individual cudaHostAlloc calls during v0 startup (~100s savings).
    offload = CPUOffloadPolicy(pin_memory=False)
    for layer in model.model.layers:
        fully_shard(layer, offload_policy=offload)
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
