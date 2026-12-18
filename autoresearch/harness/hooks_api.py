"""Read-only telemetry SDK imported by candidate workspace/train.py.

Frozen Judge passes AR_TELEMETRY_PATH via environment variable and validates
timestamps, monotonic steps, sample_ids coverage, and accelerator peak VRAM.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from .device_utils import DeviceBackend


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
                "steps": self._records,
            }
            self.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
