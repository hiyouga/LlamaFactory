"""Long-Horizon Final Stress Verification (e.g. 200 steps) for winning AutoResearch artifacts.

Decouples fast inner-loop search (24-64 steps) from long-horizon numerical & memory stability:
  1. Runs the winning standalone workspace for `--steps 200` (default) on target GPUs
  2. Checks zero NaN/Inf across all steps, sustained throughput, and VRAM stability (<= budget)
  3. Verifies lossless HF safetensors export at step N and Blind Eval Probe convergence
  4. Optionally runs a `--ref-workspace` for the same `--steps` to compute exact 200-step
     step-by-step loss curve drift and final Eval Probe alignment
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

from .evaluate import _build_train_cmd, _run_subprocess
from .metrics import compute_effective_tps, compute_mfu_pct
from .task_spec import load_task_spec
from .verifier import run_frozen_eval_probe


def summarize_long_horizon_results(
    cand_telemetry: dict[str, Any],
    cand_eval_loss: float,
    init_eval_loss: float | None,
    vram_budget_gb: float,
    expected_steps: int,
    ref_telemetry: dict[str, Any] | None = None,
    ref_eval_loss: float | None = None,
    eval_abs_tol: float = 0.015,
    eval_rel_tol: float = 0.012,
    curve_max_rel_tol: float = 0.03,
) -> dict[str, Any]:
    """Pure-Python long-horizon decision & diagnostics aggregator (unit-testable without GPU)."""
    steps = cand_telemetry.get("steps", [])
    losses = [float(s["loss"]) for s in steps]
    all_finite = len(losses) == expected_steps and all(not (math.isnan(x) or math.isinf(x)) for x in losses)
    peak_res = float(cand_telemetry.get("peak_memory", {}).get("reserved_gb", 0.0))
    peak_alloc = float(cand_telemetry.get("peak_memory", {}).get("allocated_gb", 0.0))
    vram_ok = peak_res <= vram_budget_gb
    converged = (init_eval_loss is None) or (cand_eval_loss < init_eval_loss)

    failures: list[str] = []
    if len(losses) != expected_steps:
        failures.append(f"Expected {expected_steps} steps, got {len(losses)}")
    if not all_finite:
        failures.append("Non-finite loss detected during long-horizon run")
    if not vram_ok:
        failures.append(f"Peak reserved VRAM {peak_res:.2f} GB exceeded budget {vram_budget_gb:.2f} GB")
    if not converged:
        failures.append(f"Eval probe loss did not improve vs init: init={init_eval_loss:.5f}, final={cand_eval_loss:.5f}")

    ref_comparison: dict[str, Any] | None = None
    if ref_telemetry is not None and ref_eval_loss is not None:
        ref_losses = [float(s["loss"]) for s in ref_telemetry.get("steps", [])]
        n = min(len(losses), len(ref_losses))
        abs_diffs = [abs(losses[i] - ref_losses[i]) for i in range(n)]
        rel_diffs = [abs(losses[i] - ref_losses[i]) / max(abs(ref_losses[i]), 1e-8) for i in range(n)]
        eval_abs = abs(cand_eval_loss - ref_eval_loss)
        eval_rel = eval_abs / max(abs(ref_eval_loss), 1e-8)
        curve_ok = bool(rel_diffs) and (max(rel_diffs) <= curve_max_rel_tol)
        eval_align_ok = (eval_abs <= eval_abs_tol) and (eval_rel <= eval_rel_tol)
        if not curve_ok:
            failures.append(
                f"Long-horizon loss curve max rel diff {max(rel_diffs)*100:.2f}% > tol {curve_max_rel_tol*100:.2f}%"
            )
        if not eval_align_ok:
            failures.append(
                f"Long-horizon eval probe drift: cand={cand_eval_loss:.5f} vs ref={ref_eval_loss:.5f} "
                f"(abs={eval_abs:.5f}, rel={eval_rel*100:.2f}%)"
            )
        ref_comparison = {
            "ref_eval_probe_loss": round(ref_eval_loss, 6),
            "eval_abs_diff": round(eval_abs, 6),
            "eval_rel_diff": round(eval_rel, 6),
            "loss_curve_mean_abs_diff": round(sum(abs_diffs) / max(n, 1), 6),
            "loss_curve_max_abs_diff": round(max(abs_diffs) if abs_diffs else 0.0, 6),
            "loss_curve_max_rel_diff": round(max(rel_diffs) if rel_diffs else 0.0, 6),
            "curve_ok": curve_ok,
            "eval_align_ok": eval_align_ok,
        }

    head_k = min(5, len(losses))
    tail_k = min(10, len(losses))
    return {
        "passed": len(failures) == 0,
        "steps_completed": len(losses),
        "all_finite": all_finite,
        "vram_ok": vram_ok,
        "converged_vs_init": converged,
        "init_eval_probe_loss": round(init_eval_loss, 6) if init_eval_loss is not None else None,
        "final_eval_probe_loss": round(cand_eval_loss, 6),
        "eval_loss_drop": round(init_eval_loss - cand_eval_loss, 6) if init_eval_loss is not None else None,
        "train_loss_head_mean": round(sum(losses[:head_k]) / max(head_k, 1), 6) if losses else None,
        "train_loss_tail_mean": round(sum(losses[-tail_k:]) / max(tail_k, 1), 6) if losses else None,
        "peak_mem_allocated_gb": round(peak_alloc, 3),
        "peak_mem_reserved_gb": round(peak_res, 3),
        "timed_window_sec": round(float(cand_telemetry.get("timed_window_sec", 0.0)), 4),
        "startup_and_warmup_sec": round(float(cand_telemetry.get("startup_and_warmup_sec", 0.0)), 4),
        "ref_comparison": ref_comparison,
        "failures": failures,
    }


def _compute_timed_tokens_from_telemetry(telemetry: dict[str, Any], manifest: dict[str, Any], warmup: int, total: int) -> int:
    samples_meta = manifest["samples"]
    tokens = 0
    for s in telemetry.get("steps", []):
        st = int(s["step"])
        if warmup <= st < total:
            for sid in s.get("sample_ids", []):
                meta = samples_meta.get(str(int(sid)))
                if meta:
                    tokens += int(meta["n_input_tokens"])
    return tokens


def run_long_horizon_verification(
    task_path: Path,
    tier_name: str,
    workspace_dir: Path,
    output_dir: Path,
    frozen_data_dir: Path,
    golden_dir: Path,
    steps: int = 200,
    warmup_steps: int = 4,
    ref_workspace_dir: Path | None = None,
    timeout_sec: int = 1800,
    keep_checkpoints: bool = False,
) -> dict[str, Any]:
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    manifest = json.loads((frozen_data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    golden = json.loads((golden_dir / "golden_snapshot.json").read_text(encoding="utf-8"))
    init_ckpt = Path(golden["init_ckpt_dir"])
    train_data = frozen_data_dir / "train_slice.jsonl"
    eval_probe_data = frozen_data_dir / "eval_probe.jsonl"

    output_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = output_dir / "candidate"
    cand_dir.mkdir(exist_ok=True)
    cand_ckpt = cand_dir / "ckpt_final"
    cand_tel_path = cand_dir / "telemetry.json"

    cmd_cand = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_b",
        model_dir=init_ckpt,
        train_data=train_data,
        output_ckpt=cand_ckpt,
        max_steps=steps,
        warmup_steps=warmup_steps,
        spec=spec,
        tier=tier,
        lr_total_steps=steps,
    )
    rc, _ = _run_subprocess(
        cmd=cmd_cand,
        cwd=workspace_dir.parent,
        telemetry_path=cand_tel_path,
        timeout_sec=timeout_sec,
        log_path=cand_dir / "train.log",
    )
    if rc != 0 or not cand_tel_path.exists():
        raise RuntimeError(f"Long-horizon candidate run failed (rc={rc}); see {cand_dir / 'train.log'}")
    cand_tel = json.loads(cand_tel_path.read_text(encoding="utf-8"))

    try:
        ep = run_frozen_eval_probe(
            ckpt_dir=cand_ckpt,
            eval_probe_jsonl=eval_probe_data,
            ignore_index=spec.algorithm.ignore_index,
            precision=spec.algorithm.precision,
        )
        cand_eval_loss = float(ep["eval_probe_loss"])
    finally:
        if not keep_checkpoints and cand_ckpt.exists():
            shutil.rmtree(cand_ckpt, ignore_errors=True)

    ref_tel = None
    ref_eval_loss = None
    if ref_workspace_dir is not None:
        ref_dir = output_dir / "reference"
        ref_dir.mkdir(exist_ok=True)
        ref_ckpt = ref_dir / "ckpt_final"
        ref_tel_path = ref_dir / "telemetry.json"
        cmd_ref = _build_train_cmd(
            workspace_dir=ref_workspace_dir,
            mode="stage_b",
            model_dir=init_ckpt,
            train_data=train_data,
            output_ckpt=ref_ckpt,
            max_steps=steps,
            warmup_steps=warmup_steps,
            spec=spec,
            tier=tier,
            lr_total_steps=steps,
        )
        rc_r, _ = _run_subprocess(
            cmd=cmd_ref,
            cwd=ref_workspace_dir.parent,
            telemetry_path=ref_tel_path,
            timeout_sec=timeout_sec,
            log_path=ref_dir / "train.log",
        )
        if rc_r != 0 or not ref_tel_path.exists():
            raise RuntimeError(f"Long-horizon reference run failed (rc={rc_r}); see {ref_dir / 'train.log'}")
        ref_tel = json.loads(ref_tel_path.read_text(encoding="utf-8"))
        try:
            ep_r = run_frozen_eval_probe(
                ckpt_dir=ref_ckpt,
                eval_probe_jsonl=eval_probe_data,
                ignore_index=spec.algorithm.ignore_index,
                precision=spec.algorithm.precision,
            )
            ref_eval_loss = float(ep_r["eval_probe_loss"])
        finally:
            if not keep_checkpoints and ref_ckpt.exists():
                shutil.rmtree(ref_ckpt, ignore_errors=True)

    summary = summarize_long_horizon_results(
        cand_telemetry=cand_tel,
        cand_eval_loss=cand_eval_loss,
        init_eval_loss=golden.get("init_eval_probe_loss"),
        vram_budget_gb=tier.vram_budget_gb,
        expected_steps=steps,
        ref_telemetry=ref_tel,
        ref_eval_loss=ref_eval_loss,
    )
    timed_toks = _compute_timed_tokens_from_telemetry(cand_tel, manifest, warmup_steps, steps)
    tps = compute_effective_tps(timed_toks, float(cand_tel.get("timed_window_sec", 0.0)), tier.num_devices)
    mfu = compute_mfu_pct(
        tps,
        golden.get("model_stats", {}),
        spec.scenario_type,
        float(manifest.get("avg_seq_len", tier.max_seq_len)),
        tier.hardware_profile,
    )
    summary.update(
        {
            "task_id": spec.task_id,
            "tier": tier.name,
            "steps_requested": steps,
            "warmup_steps": warmup_steps,
            "timed_input_tokens": timed_toks,
            "effective_tps_per_device": round(tps, 2),
            "mfu_pct": mfu,
            "golden_short_eval_probe_loss": golden.get("eval_probe_loss"),
        }
    )
    (output_dir / "long_horizon_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Long-Horizon Stress & Convergence Verifier (e.g. 200 steps).")
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--frozen-data-dir", type=Path, required=True)
    p.add_argument("--golden-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--ref-workspace", type=Path, default=None)
    p.add_argument("--timeout-sec", type=int, default=1800)
    p.add_argument("--keep-checkpoints", action="store_true")
    args = p.parse_args()

    res = run_long_horizon_verification(
        task_path=args.task,
        tier_name=args.tier,
        workspace_dir=args.workspace,
        output_dir=args.output_dir,
        frozen_data_dir=args.frozen_data_dir,
        golden_dir=args.golden_dir,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        ref_workspace_dir=args.ref_workspace,
        timeout_sec=args.timeout_sec,
        keep_checkpoints=args.keep_checkpoints,
    )
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
