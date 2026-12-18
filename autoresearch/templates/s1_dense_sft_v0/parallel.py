"""Pure-PyTorch distributed initialization & DDP/FSDP2 wrapper (v0 scaffold)."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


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
        dist.init_process_group(backend=backend)

    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        is_distributed=is_dist,
    )


def wrap_model_for_training(model: nn.Module, dist_ctx: DistContext) -> nn.Module:
    model = model.to(dist_ctx.device)
    if not dist_ctx.is_distributed:
        return model
    # v0 default: simple DDP. Codex may upgrade this to FSDP2 (`fully_shard`) / TP / CP.
    device_ids = [dist_ctx.local_rank] if dist_ctx.device.type == "cuda" else None
    return DDP(model, device_ids=device_ids)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def cleanup_distributed(dist_ctx: DistContext) -> None:
    if dist_ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()
