"""Read-only telemetry SDK imported by candidate workspace/train.py.

Frozen Judge passes AR_TELEMETRY_PATH via environment variable and validates
timestamps, monotonic steps, sample_ids coverage, and accelerator peak VRAM.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

from .device_utils import DeviceBackend


def _self_peak_rss_gb() -> float:
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports kilobytes
    if sys.platform == "darwin":
        return rss / (1024.0 ** 3)
    return rss / (1024.0 ** 2)


def _effective_cpu_cores() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0))
        except OSError:
            pass
    return int(os.cpu_count() or 1)


class BenchTelemetry:
    """Minimal lifecycle hooks required by contracts/train_contract.md."""

    def __init__(self, warmup_steps: int, total_steps: int, forced_backend: str | None = None):
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        if self.total_steps <= 0 or self.warmup_steps < 0 or self.warmup_steps >= self.total_steps:
            raise ValueError(
                f"Invalid step schedule: warmup_steps={warmup_steps}, total_steps={total_steps}"
            )
        self.backend = DeviceBackend(forced_kind=forced_backend)
        dist = self.backend.torch.distributed
        self.is_dist = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_dist else 0
        self.world_size = dist.get_world_size() if self.is_dist else 1

        out_env = os.environ.get("AR_TELEMETRY_PATH")
        if not out_env:
            raise RuntimeError("AR_TELEMETRY_PATH environment variable must be set by Frozen Judge.")
        self.out_path = Path(out_env)

        self._t0 = time.perf_counter()
        self._window_start: float | None = None
        self._window_end: float | None = None
        self._expected_next_step = 0
        self._records: list[dict[str, Any]] = []

    def _barrier_sync(self) -> None:
        self.backend.synchronize()
        if self.is_dist:
            self.backend.torch.distributed.barrier()

    def on_step_begin(self, step: int) -> None:
        if step != self._expected_next_step:
            raise RuntimeError(
                f"Non-monotonic step in BenchTelemetry.on_step_begin: got {step}, expected {self._expected_next_step}"
            )
        if step == self.warmup_steps:
            self._barrier_sync()
            self.backend.reset_peak_memory()
            self._window_start = time.perf_counter()

    def on_step_end(
        self,
        step: int,
        loss: float,
        sample_ids: list[int],
        extra: dict[str, Any] | None = None,
    ) -> None:
        if step != self._expected_next_step:
            raise RuntimeError(
                f"Mismatched step in BenchTelemetry.on_step_end: got {step}, expected {self._expected_next_step}"
            )
        self._expected_next_step += 1

        if step == self.total_steps - 1:
            self._barrier_sync()
            self._window_end = time.perf_counter()

        # In multi-GPU training, gather all ranks' sample_ids for accurate coverage verification
        gathered_ids: list[int] = [int(x) for x in sample_ids]
        if self.is_dist:
            dist = self.backend.torch.distributed
            all_lists: list[list[int] | None] = [None] * self.world_size
            dist.all_gather_object(all_lists, gathered_ids)
            if self.rank == 0:
                flat: list[int] = []
                for lst in all_lists:
                    if lst:
                        flat.extend(lst)
                gathered_ids = flat

        if self.rank == 0:
            self._records.append(
                {
                    "step": int(step),
                    "loss": float(loss),
                    "sample_ids": gathered_ids,
                    "extra": extra or {},
                }
            )

    def profiler_context(self, profile_dir: str, wait: int = 1, warmup: int = 1, active: int = 2) -> Any:
        if self.rank != 0:
            import contextlib

            return contextlib.nullcontext()
        return self.backend.profiler_context(profile_dir, wait=wait, warmup=warmup, active=active)

    def finalize(self) -> None:
        """Must be called BEFORE final checkpoint export so disk I/O is excluded from throughput."""
        self._barrier_sync()
        peak_mem = self.backend.peak_memory_gb()
        local_rss_gb = _self_peak_rss_gb()
        local_cpus = _effective_cpu_cores()
        torch_threads = int(self.backend.torch.get_num_threads()) if self.backend.torch is not None else local_cpus

        total_host_ram_gb = local_rss_gb
        max_cpu_cores = local_cpus
        if self.world_size > 1 and self.backend.torch is not None and self.backend.torch.distributed.is_initialized():
            dist = self.backend.torch.distributed
            all_host: list[dict[str, float] | None] = [None] * self.world_size
            dist.all_gather_object(
                all_host,
                {"rss_gb": local_rss_gb, "cpus": float(local_cpus), "threads": float(torch_threads)},
            )
            if self.rank == 0:
                total_host_ram_gb = sum(float(x["rss_gb"]) for x in all_host if x)
                max_cpu_cores = int(max(float(x["cpus"]) for x in all_host if x))

        if self.rank == 0:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            timed_sec = (
                round(self._window_end - self._window_start, 6)
                if (self._window_start is not None and self._window_end is not None)
                else None
            )
            startup_sec = round((self._window_start or time.perf_counter()) - self._t0, 6)
            payload = {
                "backend": self.backend.kind,
                "device_name": self.backend.device_name(),
                "world_size": self.world_size,
                "warmup_steps": self.warmup_steps,
                "total_steps": self.total_steps,
                "startup_and_warmup_sec": startup_sec,
                "timed_window_sec": timed_sec,
                "peak_memory": peak_mem,
                "host_resources": {
                    "peak_host_ram_gb": round(total_host_ram_gb, 3),
                    "effective_cpu_cores": int(max_cpu_cores),
                    "torch_num_threads_per_rank": int(torch_threads),
                },
                "steps": self._records,
            }
            self.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
