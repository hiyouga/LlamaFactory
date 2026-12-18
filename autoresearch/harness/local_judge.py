"""Local Self-Reference Bootstrap for Harbor Container Inner Loop.

When AutoResearch runs as a Harbor Custom Agent inside an isolated container,
hidden `tests/`, `eval_probe.jsonl`, and LLaMA-Factory `golden/` are NOT mounted.
This module runs the initial `workspace/train.py` (v0) once to build a local
self-reference snapshot (v0 Step-0 loss, Step-1 ckpt for ΔW checks, v0 throughput,
and a public manifest derived strictly from `train_slice.jsonl`).

Every subsequent AutoResearch iteration runs the EXACT same Stage A + Stage B
evaluation algorithm against this local v0 reference (with `skip_eval_probe=True`),
and Harbor's hidden `tests/test.sh` performs final blind grading after the agent exits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .anti_hack import sha256_file
from .evaluate import _build_train_cmd, _run_subprocess
from .metrics import compute_effective_tps
from .profiler_summary import summarize_profile_dir
from .task_spec import load_task_spec


def build_public_train_manifest(
    train_jsonl: Path,
    task_id: str,
    tier_name: str,
    global_batch_size: int,
    warmup_steps: int,
    total_steps: int,
    stage_a_steps: int,
) -> dict[str, Any]:
    """Compute sample token manifest strictly from public `train_slice.jsonl`."""
    records = [
        json.loads(line)
        for line in train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n_train = len(records)
    if n_train == 0:
        raise ValueError(f"Empty training file: {train_jsonl}")

    samples: dict[str, dict[str, int]] = {}
    for rec in records:
        sid = str(int(rec["sample_id"]))
        input_ids = rec["input_ids"]
        labels = rec["labels"]
        samples[sid] = {
            "n_input_tokens": len(input_ids),
            "n_loss_tokens": sum(1 for x in labels if int(x) != -100),
        }

    def sid_at(idx: int) -> int:
        return int(records[idx % n_train]["sample_id"])

    stage_a_ids = [sid_at(i) for i in range(global_batch_size * stage_a_steps)]
    timed_ids = [sid_at(i) for i in range(warmup_steps * global_batch_size, total_steps * global_batch_size)]
    timed_in_tokens = sum(samples[str(i)]["n_input_tokens"] for i in timed_ids)
    timed_loss_tokens = sum(samples[str(i)]["n_loss_tokens"] for i in timed_ids)
    avg_len = sum(s["n_input_tokens"] for s in samples.values()) / n_train

    return {
        "task_id": task_id,
        "tier": tier_name,
        "train_num_samples": n_train,
        "avg_seq_len": round(avg_len, 2),
        "stage_a_expected_sample_ids": stage_a_ids,
        "stage_b_timed_sample_ids": timed_ids,
        "stage_b_timed_input_tokens": timed_in_tokens,
        "stage_b_timed_loss_tokens": timed_loss_tokens,
        "samples": samples,
        "checksums": {
            train_jsonl.name: sha256_file(train_jsonl),
        },
    }


def bootstrap_local_v0_reference(
    task_path: Path,
    tier_name: str,
    workspace_dir: Path,
    init_model_dir: Path,
    train_data_jsonl: Path,
    local_ref_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    """Run initial v0 workspace once to generate local `golden_snapshot.json` and `dataset_manifest.json`.

    Returns:
      (local_data_dir, local_golden_dir, v0_initial_report)
    """
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)

    local_data_dir = local_ref_dir / "data"
    local_golden_dir = local_ref_dir / "golden"
    local_data_dir.mkdir(parents=True, exist_ok=True)
    local_golden_dir.mkdir(parents=True, exist_ok=True)

    # Symlink or copy train_slice.jsonl into local_data_dir so checksum verification works uniformly
    local_train_link = local_data_dir / "train_slice.jsonl"
    if not local_train_link.exists():
        local_train_link.symlink_to(train_data_jsonl.resolve())

    manifest = build_public_train_manifest(
        train_jsonl=local_train_link,
        task_id=spec.task_id,
        tier_name=tier_name,
        global_batch_size=tier.global_batch_size,
        warmup_steps=tier.warmup_steps,
        total_steps=tier.total_steps,
        stage_a_steps=spec.gates.stage_a.steps,
    )
    (local_data_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Stage A on v0 -> generates reference ckpt_step1 + step0_loss
    step1_dir = local_golden_dir / "ckpt_step1"
    tel_a_path = local_golden_dir / "v0_stage_a_telemetry.json"
    cmd_a = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_a",
        model_dir=init_model_dir,
        train_data=local_train_link,
        output_ckpt=step1_dir,
        max_steps=spec.gates.stage_a.steps,
        warmup_steps=0,
        spec=spec,
        tier=tier,
    )
    rc_a, _ = _run_subprocess(
        cmd=cmd_a,
        cwd=workspace_dir.parent,
        telemetry_path=tel_a_path,
        timeout_sec=tier.stage_a_timeout_sec,
        log_path=local_golden_dir / "v0_stage_a.log",
    )
    if rc_a != 0 or not tel_a_path.exists():
        raise RuntimeError(f"Local v0 Stage A bootstrap failed (rc={rc_a}). See {local_golden_dir / 'v0_stage_a.log'}")
    tel_a = json.loads(tel_a_path.read_text(encoding="utf-8"))

    # Stage B on v0 -> generates baseline throughput, tail loss, VRAM, and initial Profiler summary
    final_dir = local_golden_dir / "ckpt_final"
    tel_b_path = local_golden_dir / "v0_stage_b_telemetry.json"
    prof_dir = local_golden_dir / "profiler"
    prof_dir.mkdir(exist_ok=True)
    cmd_b = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_b",
        model_dir=init_model_dir,
        train_data=local_train_link,
        output_ckpt=final_dir,
        max_steps=tier.total_steps,
        warmup_steps=tier.warmup_steps,
        spec=spec,
        tier=tier,
        profile_dir=prof_dir,
    )
    rc_b, _ = _run_subprocess(
        cmd=cmd_b,
        cwd=workspace_dir.parent,
        telemetry_path=tel_b_path,
        timeout_sec=tier.stage_b_timeout_sec,
        log_path=local_golden_dir / "v0_stage_b.log",
    )
    if rc_b != 0 or not tel_b_path.exists():
        raise RuntimeError(f"Local v0 Stage B bootstrap failed (rc={rc_b}). See {local_golden_dir / 'v0_stage_b.log'}")
    tel_b = json.loads(tel_b_path.read_text(encoding="utf-8"))

    prof_md = local_golden_dir / "profile_summary.md"
    summarize_profile_dir(prof_dir, prof_md)

    losses = [float(s["loss"]) for s in tel_b.get("steps", [])]
    tail_k = max(1, min(5, len(losses)))
    tail_mean = sum(losses[-tail_k:]) / tail_k if losses else 0.0
    timed_sec = float(tel_b.get("timed_window_sec") or 1e-6)
    eff_tps = compute_effective_tps(
        timed_input_tokens=int(manifest["stage_b_timed_input_tokens"]),
        timed_window_sec=timed_sec,
        num_devices=tier.num_devices,
    )
    peak_mem = tel_b.get("peak_memory", {})

    snapshot = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "source": "local_v0_self_reference",
        "step0_loss": float(tel_a["steps"][0]["loss"]),
        "train_loss_tail_mean": round(tail_mean, 6),
        "eval_probe_loss": None,
        "baseline_effective_tps_per_device": round(eff_tps, 2),
        "baseline_peak_mem_allocated_gb": float(peak_mem.get("allocated_gb", 0.0)),
        "baseline_peak_mem_reserved_gb": float(peak_mem.get("reserved_gb", 0.0)),
        "init_ckpt_dir": str(init_model_dir.resolve()),
        "step1_ckpt_dir": str(step1_dir.resolve()),
        "final_ckpt_dir": str(final_dir.resolve()),
    }
    (local_golden_dir / "golden_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    v0_report = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "decision": "KEEP",
        "gates": {"local_v0_bootstrap": True},
        "metrics": {
            "effective_tps_per_device": round(eff_tps, 2),
            "baseline_effective_tps_per_device": round(eff_tps, 2),
            "speedup": 1.0,
            "peak_mem_allocated_gb": float(peak_mem.get("allocated_gb", 0.0)),
            "peak_mem_reserved_gb": float(peak_mem.get("reserved_gb", 0.0)),
            "train_loss_tail_mean": round(tail_mean, 6),
        },
        "failure_reasons": [],
        "profiler_summary_path": str(prof_md),
    }
    return local_data_dir, local_golden_dir, v0_report
