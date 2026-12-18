"""Hardware-agnostic device abstraction (CUDA primary, Ascend NPU plugin, CPU fallback)."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    backend: str  # "cuda" | "npu" | "cpu"
    vram_gb: float
    bf16_peak_tflops: float  # Dense BF16 Tensor Core peak TFLOPS (no sparsity)


# Reference dense BF16 peak TFLOPS (without 2:4 structured sparsity) for consistent MFU reporting
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "rtx_5090": HardwareProfile("rtx_5090", "cuda", 32.0, 209.5),
    "rtx_4090": HardwareProfile("rtx_4090", "cuda", 24.0, 165.2),
    "a100_sxm": HardwareProfile("a100_sxm", "cuda", 80.0, 312.0),
    "h100_sxm": HardwareProfile("h100_sxm", "cuda", 80.0, 989.0),
    "h200_sxm": HardwareProfile("h200_sxm", "cuda", 141.0, 989.0),
    "b200_sxm": HardwareProfile("b200_sxm", "cuda", 192.0, 2250.0),
    "npu_910b": HardwareProfile("npu_910b", "npu", 64.0, 320.0),
    "npu_910c": HardwareProfile("npu_910c", "npu", 128.0, 750.0),
    "cpu_dev": HardwareProfile("cpu_dev", "cpu", 16.0, 1.0),
}


def get_hardware_profile(name: str) -> HardwareProfile:
    if name not in HARDWARE_PROFILES:
        return HardwareProfile(name=name, backend="cuda", vram_gb=32.0, bf16_peak_tflops=200.0)
    return HARDWARE_PROFILES[name]


class DeviceBackend:
    """Unified accelerator backend supporting NVIDIA CUDA (5090/H100), Ascend NPU, and CPU."""

    def __init__(self, forced_kind: str | None = None):
        import torch  # Lazy import so pure-Python modules work without torch

        self.torch = torch
        self.kind = forced_kind or self._detect_backend(torch)
        if self.kind == "cuda":
            self.mod: Any = torch.cuda
            self.dist_backend = "nccl"
        elif self.kind == "npu":
            import torch_npu  # type: ignore  # noqa: F401

            self.mod = torch.npu
            self.dist_backend = "hccl"
        else:
            self.mod = None
            self.dist_backend = "gloo"

    @staticmethod
    def _detect_backend(torch_mod: Any) -> str:
        forced = os.environ.get("AUTORESEARCH_BACKEND", "").strip().lower()
        if forced in ("cuda", "npu", "cpu"):
            return forced
        if torch_mod.cuda.is_available():
            return "cuda"
        try:
            import torch_npu  # type: ignore  # noqa: F401

            if torch_mod.npu.is_available():
                return "npu"
        except ImportError:
            pass
        return "cpu"

    def synchronize(self) -> None:
        if self.mod is not None:
            self.mod.synchronize()

    def reset_peak_memory(self) -> None:
        if self.mod is not None:
            self.mod.reset_peak_memory_stats()

    def current_device(self) -> Any:
        if self.kind == "cpu":
            return self.torch.device("cpu")
        return self.torch.device(f"{self.kind}:{self.mod.current_device()}")

    def peak_memory_gb(self) -> dict[str, float]:
        if self.mod is None:
            return {"allocated_gb": 0.0, "reserved_gb": 0.0}
        alloc = self.mod.max_memory_allocated() / (1024**3)
        resv = self.mod.max_memory_reserved() / (1024**3)
        dist = self.torch.distributed
        if dist.is_available() and dist.is_initialized():
            t = self.torch.tensor([alloc, resv], dtype=self.torch.float64, device=self.current_device())
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            alloc, resv = float(t[0].item()), float(t[1].item())
        return {
            "allocated_gb": round(alloc, 4),
            "reserved_gb": round(resv, 4),
        }

    def device_name(self) -> str:
        if self.kind == "cuda":
            return str(self.torch.cuda.get_device_name(self.torch.cuda.current_device()))
        if self.kind == "npu":
            return str(self.torch.npu.get_device_name(self.torch.npu.current_device()))
        return "cpu"

    def profiler_context(self, output_dir: str, wait: int = 1, warmup: int = 1, active: int = 2) -> Any:
        if self.kind == "cuda":
            return self.torch.profiler.profile(
                activities=[
                    self.torch.profiler.ProfilerActivity.CPU,
                    self.torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=self.torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
                on_trace_ready=self.torch.profiler.tensorboard_trace_handler(output_dir),
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
        if self.kind == "npu":
            import torch_npu  # type: ignore

            cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            )
            return torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                schedule=torch_npu.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(output_dir),
                record_shapes=True,
                profile_memory=True,
                experimental_config=cfg,
            )
        return contextlib.nullcontext()
