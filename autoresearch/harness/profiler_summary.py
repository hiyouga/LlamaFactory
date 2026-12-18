"""Compress PyTorch / Ascend NPU profiler Chrome traces into a concise Markdown report for Codex."""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


COMM_KEYWORDS = ("nccl", "hccl", "allreduce", "all_reduce", "allgather", "all_to_all", "reduce_scatter")
DATA_KEYWORDS = ("dataloader", "collate", "pin_memory", "h2d", "memcpyhtod")


def _load_trace_events(trace_path: Path) -> list[dict[str, Any]]:
    if trace_path.suffix == ".gz":
        with gzip.open(trace_path, "rt", encoding="utf-8") as f:
            raw = json.load(f)
    else:
        raw = json.loads(trace_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "traceEvents" in raw:
        return raw["traceEvents"]
    if isinstance(raw, list):
        return raw
    return []


def summarize_profile_dir(profile_dir: Path, output_md: Path, top_k: int = 10) -> str:
    """Parse latest profiler trace in `profile_dir` and write a ~40-line bottleneck report."""
    candidates = sorted(
        list(profile_dir.glob("*.pt.trace.json"))
        + list(profile_dir.glob("*.pt.trace.json.gz"))
        + list(profile_dir.glob("*.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        summary = "# Profiler Summary\n\nNo profiler trace files were found for this run.\n"
        output_md.write_text(summary, encoding="utf-8")
        return summary

    trace_path = candidates[0]
    events = _load_trace_events(trace_path)

    kernel_dur_us: dict[str, float] = defaultdict(float)
    kernel_calls: dict[str, int] = defaultdict(int)
    cat_dur_us: dict[str, float] = defaultdict(float)

    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur", 0.0))
        if dur <= 0:
            continue
        name = str(ev.get("name", "unknown"))
        cat = str(ev.get("cat", "")).lower()
        low = name.lower()

        if any(k in low for k in COMM_KEYWORDS):
            cat_dur_us["communication"] += dur
        elif any(k in low for k in DATA_KEYWORDS):
            cat_dur_us["dataloader_h2d"] += dur
        elif "kernel" in cat or "gpu" in cat or "npu" in cat or "cuda" in cat:
            cat_dur_us["device_compute"] += dur
        else:
            cat_dur_us["cpu_ops_and_launch"] += dur

        if "kernel" in cat or "gpu" in cat or "npu" in cat or "cpu_op" in cat:
            short_name = name[:72]
            kernel_dur_us[short_name] += dur
            kernel_calls[short_name] += 1

    total_us = sum(cat_dur_us.values()) or 1.0
    top_ops = sorted(kernel_dur_us.items(), key=lambda kv: kv[1], reverse=True)[:top_k]

    lines = [
        "# Profiler Bottleneck Summary",
        f"- Trace file: `{trace_path.name}`",
        "",
        "## Time Breakdown (Approximate)",
    ]
    for bucket in ("device_compute", "communication", "dataloader_h2d", "cpu_ops_and_launch"):
        val_ms = cat_dur_us[bucket] / 1000.0
        pct = 100.0 * cat_dur_us[bucket] / total_us
        lines.append(f"- **{bucket}**: {val_ms:.2f} ms ({pct:.1f}%)")

    lines.extend(["", f"## Top {len(top_ops)} Hotspots", "| Rank | Operator / Kernel | Total (ms) | Calls | Share |", "| ---: | :--- | ---: | ---: | ---: |"])
    for idx, (op_name, dur_us) in enumerate(top_ops, 1):
        pct = 100.0 * dur_us / total_us
        lines.append(
            f"| {idx} | `{op_name.replace('|', '/')}` | {dur_us / 1000.0:.2f} | {kernel_calls[op_name]} | {pct:.1f}% |"
        )

    summary = "\n".join(lines) + "\n"
    output_md.write_text(summary, encoding="utf-8")
    return summary
