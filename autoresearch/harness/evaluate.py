"""Frozen Judge end-to-end evaluator CLI (Static Audit -> Stage A Fast-Fail -> Stage B Full Bench)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .anti_hack import audit_workspace, verify_frozen_checksums
from .metrics import (
    check_step_losses_health,
    compute_effective_tps,
    compute_mfu_pct,
    make_judge_decision,
    verify_sample_coverage_and_tokens,
)
from .profiler_summary import summarize_profile_dir
from .task_spec import TaskSpec, TierSpec, load_task_spec
from .verifier import (
    run_frozen_eval_probe,
    run_scenario_validator,
    verify_eval_probe_alignment,
    verify_step0_loss,
    verify_weight_delta_checkpoints,
)


def _build_train_cmd(
    workspace_dir: Path,
    mode: str,
    model_dir: Path,
    train_data: Path,
    output_ckpt: Path,
    max_steps: int,
    warmup_steps: int,
    spec: TaskSpec,
    tier: TierSpec,
    profile_dir: Path | None = None,
    lr_total_steps: int | None = None,
) -> list[str]:
    entry = str((workspace_dir / "train.py").resolve())
    base_args = [
        entry,
        "--mode",
        mode,
        "--model-dir",
        str(model_dir),
        "--train-data",
        str(train_data),
        "--output-ckpt",
        str(output_ckpt),
        "--max-steps",
        str(max_steps),
        "--warmup-steps",
        str(warmup_steps),
        "--lr-total-steps",
        str(lr_total_steps if lr_total_steps is not None else tier.total_steps),
        "--seed",
        str(spec.algorithm.seed),
        "--lr",
        str(spec.algorithm.lr),
        "--global-batch-size",
        str(tier.global_batch_size),
        "--max-seq-len",
        str(tier.max_seq_len),
    ]
    if profile_dir is not None:
        base_args.extend(["--profile-dir", str(profile_dir)])

    if tier.num_devices > 1:
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={tier.num_devices}",
            "--standalone",
            *base_args,
        ]
    return [sys.executable, *base_args]


def _run_subprocess(
    cmd: list[str],
    cwd: Path,
    telemetry_path: Path,
    timeout_sec: int,
    log_path: Path,
    cpu_cores_budget: int | None = None,
    num_devices: int = 1,
) -> tuple[int, float]:
    env = os.environ.copy()
    env["AR_TELEMETRY_PATH"] = str(telemetry_path.resolve())
    repo_root = str(Path(__file__).resolve().parents[2])
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root

    exec_cmd = list(cmd)
    if cpu_cores_budget is not None and cpu_cores_budget > 0:
        threads_per_rank = str(max(1, cpu_cores_budget // max(1, num_devices)))
        env["OMP_NUM_THREADS"] = threads_per_rank
        env["MKL_NUM_THREADS"] = threads_per_rank
        env["OPENBLAS_NUM_THREADS"] = threads_per_rank
        env["NUMEXPR_NUM_THREADS"] = threads_per_rank
        env["AR_CPU_CORES_BUDGET"] = str(cpu_cores_budget)
        # Hard OS-level CPU core affinity cap on Linux (no root required)
        if sys.platform.startswith("linux") and shutil.which("taskset") and (os.cpu_count() or 0) > cpu_cores_budget:
            exec_cmd = ["taskset", "-c", f"0-{cpu_cores_budget - 1}", *exec_cmd]

    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            exec_cmd,
            cwd=str(cwd),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            log_f.write(f"\n[FROZEN JUDGE] Process timed out after {timeout_sec}s; killing process group.\n")
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            rc = 124
    elapsed = time.perf_counter() - t0
    return rc, elapsed


def evaluate_from_artifacts(
    spec: TaskSpec,
    tier: TierSpec,
    manifest: dict[str, Any],
    golden: dict[str, Any],
    audit_passed: bool,
    audit_violations: list[str],
    stage_a_telemetry: dict[str, Any] | None,
    stage_a_delta_w_result: dict[str, Any] | None,
    stage_b_telemetry: dict[str, Any] | None,
    stage_b_outer_wall_sec: float | None,
    cand_eval_probe_loss: float | None,
    best_so_far_primary: float | None = None,
    profiler_summary_path: str | None = None,
    skip_eval_probe: bool = False,
) -> dict[str, Any]:
    """Pure decision & verification core separated from subprocess I/O for testability."""
    failure_reasons: list[str] = []
    gates: dict[str, bool] = {
        "static_audit": audit_passed,
        "stage_a_loss_align": False,
        "stage_a_delta_w_align": False,
        "stage_a_scenario_valid": False,
        "stage_b_no_nan_oom": False,
        "stage_b_sample_coverage": False,
        "stage_b_wall_clock_valid": False,
        "stage_b_eval_probe_align": False,
        "vram_budget_ok": False,
        "host_ram_budget_ok": False,
        "cpu_budget_ok": False,
        "startup_budget_ok": False,
    }
    metrics: dict[str, Any] = {
        "baseline_effective_tps_per_device": golden.get("baseline_effective_tps_per_device", 0.0),
        "baseline_eval_probe_loss": golden.get("eval_probe_loss"),
        "baseline_mfu_pct": golden.get("baseline_mfu_pct"),
    }

    if not audit_passed:
        failure_reasons.extend(audit_violations)
        return _pack_report(spec, tier, "DISCARD", gates, metrics, failure_reasons, profiler_summary_path)

    # --- Stage A Evaluation ---
    if stage_a_telemetry and stage_a_telemetry.get("steps"):
        step0_loss = float(stage_a_telemetry["steps"][0]["loss"])
        loss_chk = verify_step0_loss(
            cand_loss=step0_loss,
            ref_loss=float(golden["step0_loss"]),
            abs_tol=spec.gates.stage_a.loss_abs_tol,
            rel_tol=spec.gates.stage_a.loss_rel_tol,
        )
        gates["stage_a_loss_align"] = bool(loss_chk["passed"])
        metrics["stage_a_step0_loss"] = loss_chk["cand_loss"]
        if not loss_chk["passed"]:
            failure_reasons.append(loss_chk["reason"])

        scen_ok, scen_errs = run_scenario_validator(spec.scenario_type, stage_a_telemetry, golden)
        gates["stage_a_scenario_valid"] = scen_ok
        failure_reasons.extend(scen_errs)
    else:
        failure_reasons.append("Stage A produced no telemetry.")

    if stage_a_delta_w_result is not None:
        gates["stage_a_delta_w_align"] = bool(stage_a_delta_w_result["passed"])
        if not stage_a_delta_w_result["passed"]:
            failure_reasons.extend(stage_a_delta_w_result.get("failures", []))
    else:
        failure_reasons.append("Stage A ΔW verification did not run.")

    # Fast-fail if Stage A failed
    if not (gates["stage_a_loss_align"] and gates["stage_a_delta_w_align"] and gates["stage_a_scenario_valid"]):
        return _pack_report(spec, tier, "DISCARD", gates, metrics, failure_reasons, profiler_summary_path)

    # --- Stage B Evaluation ---
    if not stage_b_telemetry:
        failure_reasons.append("Stage B produced no telemetry.")
        return _pack_report(spec, tier, "DISCARD", gates, metrics, failure_reasons, profiler_summary_path)

    loss_ok, loss_errs, loss_stats = check_step_losses_health(
        telemetry=stage_b_telemetry,
        golden_snapshot=golden,
        tail_rel_tol=spec.gates.stage_b.train_loss_tail_rel_tol,
        allow_nan_or_inf=spec.gates.stage_b.allow_nan_or_inf,
    )
    gates["stage_b_no_nan_oom"] = loss_ok
    metrics.update(loss_stats)
    failure_reasons.extend(loss_errs)

    cov = verify_sample_coverage_and_tokens(
        telemetry=stage_b_telemetry,
        manifest=manifest,
        warmup_steps=tier.warmup_steps,
        total_steps=tier.total_steps,
        require_exact=spec.gates.stage_b.require_exact_sample_coverage,
    )
    gates["stage_b_sample_coverage"] = cov.passed
    metrics["timed_input_tokens"] = cov.timed_input_tokens
    metrics["timed_loss_tokens"] = cov.timed_loss_tokens
    if not cov.passed:
        failure_reasons.append(cov.reason)

    timed_sec = stage_b_telemetry.get("timed_window_sec")
    startup_sec = float(stage_b_telemetry.get("startup_and_warmup_sec", 0.0))
    metrics["startup_and_warmup_sec"] = round(startup_sec, 4)
    gates["startup_budget_ok"] = startup_sec <= tier.max_startup_sec
    if not gates["startup_budget_ok"]:
        failure_reasons.append(
            f"Startup/warmup time {startup_sec:.1f}s exceeded max_startup_sec {tier.max_startup_sec:.1f}s"
        )

    if timed_sec is None or float(timed_sec) <= 0:
        failure_reasons.append(f"Invalid timed_window_sec: {timed_sec}")
    else:
        timed_sec = float(timed_sec)
        metrics["timed_window_sec"] = round(timed_sec, 4)
        # Cross-check against outer process wall clock so timers cannot be faked faster than reality
        if stage_b_outer_wall_sec is not None:
            wall_ok = stage_b_outer_wall_sec >= timed_sec * spec.gates.stage_b.min_outer_wall_clock_ratio
            gates["stage_b_wall_clock_valid"] = wall_ok
            if not wall_ok:
                failure_reasons.append(
                    f"Outer wall clock ({stage_b_outer_wall_sec:.2f}s) inconsistent with "
                    f"timed_window_sec ({timed_sec:.2f}s)"
                )
        else:
            gates["stage_b_wall_clock_valid"] = True

        eff_tps = compute_effective_tps(cov.timed_input_tokens, timed_sec, tier.num_devices)
        metrics["effective_tps_per_device"] = round(eff_tps, 2)
        base_tps = float(golden.get("baseline_effective_tps_per_device", 0.0))
        if base_tps > 0:
            metrics["speedup"] = round(eff_tps / base_tps, 4)

        if "model_stats" in golden and "avg_seq_len" in manifest:
            metrics["mfu_pct"] = compute_mfu_pct(
                effective_tps_per_device=eff_tps,
                model_stats=golden["model_stats"],
                scenario_type=spec.scenario_type,
                avg_seq_len=float(manifest["avg_seq_len"]),
                hardware_profile_name=tier.hardware_profile,
            )

    peak_mem = stage_b_telemetry.get("peak_memory", {})
    alloc_gb = float(peak_mem.get("allocated_gb", 0.0))
    resv_gb = float(peak_mem.get("reserved_gb", 0.0))
    metrics["peak_mem_allocated_gb"] = round(alloc_gb, 3)
    metrics["peak_mem_reserved_gb"] = round(resv_gb, 3)
    gates["vram_budget_ok"] = resv_gb <= tier.vram_budget_gb
    if not gates["vram_budget_ok"]:
        failure_reasons.append(
            f"Peak reserved VRAM {resv_gb:.2f} GB exceeded budget {tier.vram_budget_gb:.2f} GB"
        )

    host_res = stage_b_telemetry.get("host_resources")
    if isinstance(host_res, dict):
        host_ram_gb = float(host_res.get("peak_host_ram_gb", 0.0))
        eff_cpus = int(host_res.get("effective_cpu_cores", 0))
        metrics["peak_host_ram_gb"] = round(host_ram_gb, 3)
        metrics["effective_cpu_cores"] = eff_cpus
        gates["host_ram_budget_ok"] = host_ram_gb <= tier.host_ram_budget_gb
        if not gates["host_ram_budget_ok"]:
            failure_reasons.append(
                f"Peak host RAM {host_ram_gb:.2f} GB exceeded budget {tier.host_ram_budget_gb:.2f} GB"
            )
        gates["cpu_budget_ok"] = eff_cpus <= tier.cpu_cores_budget if eff_cpus > 0 else True
        if not gates["cpu_budget_ok"]:
            failure_reasons.append(
                f"Effective CPU cores {eff_cpus} exceeded budget {tier.cpu_cores_budget}"
            )
    else:
        # Backwards-compatible default for legacy telemetry dicts without host_resources
        gates["host_ram_budget_ok"] = True
        gates["cpu_budget_ok"] = True

    if skip_eval_probe:
        # Used ONLY in Harbor container inner-loop self-reference mode where blind eval_probe.jsonl is hidden.
        # Harbor's final hidden tests/test.sh always runs with skip_eval_probe=False!
        gates["stage_b_eval_probe_align"] = True
    elif cand_eval_probe_loss is not None:
        ep_chk = verify_eval_probe_alignment(
            cand_eval_loss=cand_eval_probe_loss,
            ref_eval_loss=float(golden["eval_probe_loss"]),
            abs_tol=spec.gates.stage_b.eval_probe_abs_tol,
            rel_tol=spec.gates.stage_b.eval_probe_rel_tol,
        )
        gates["stage_b_eval_probe_align"] = bool(ep_chk["passed"])
        metrics["eval_probe_loss"] = ep_chk.get("cand_eval_loss", cand_eval_probe_loss)
        if not ep_chk["passed"]:
            failure_reasons.append(ep_chk["reason"])
    else:
        failure_reasons.append("Frozen Eval Probe did not run.")

    decision, decision_reasons = make_judge_decision(
        spec=spec,
        tier=tier,
        gates=gates,
        metrics=metrics,
        best_so_far_primary=best_so_far_primary,
    )
    for r in decision_reasons:
        if r not in failure_reasons:
            failure_reasons.append(r)

    return _pack_report(spec, tier, decision, gates, metrics, failure_reasons, profiler_summary_path)


def _pack_report(
    spec: TaskSpec,
    tier: TierSpec,
    decision: str,
    gates: dict[str, bool],
    metrics: dict[str, Any],
    failure_reasons: list[str],
    profiler_summary_path: str | None,
) -> dict[str, Any]:
    return {
        "task_id": spec.task_id,
        "tier": tier.name,
        "hardware_profile": tier.hardware_profile,
        "decision": decision,
        "gates": gates,
        "metrics": metrics,
        "failure_reasons": failure_reasons,
        "profiler_summary_path": profiler_summary_path,
    }


def write_harbor_reward_json(report: dict[str, Any], reward_path: Path) -> dict[str, float]:
    """Convert Frozen Judge report into Harbor-standard `/logs/verifier/reward.json`.

    All hard gates must pass for a non-zero reward; when passed, `reward` equals the verified `speedup`
    (or 1.0 if baseline throughput is unavailable).
    """
    gates = report.get("gates", {})
    all_gates_ok = bool(gates) and all(bool(v) for v in gates.values())
    m = report.get("metrics", {})

    speedup = float(m.get("speedup", 1.0 if all_gates_ok else 0.0))
    payload: dict[str, float] = {
        "reward": round(speedup, 4) if all_gates_ok else 0.0,
        "passed_gates": 1.0 if all_gates_ok else 0.0,
        "speedup": round(speedup, 4) if all_gates_ok else 0.0,
        "effective_tps_per_device": float(m.get("effective_tps_per_device", 0.0)),
        "mfu_pct": float(m.get("mfu_pct", 0.0)),
        "peak_mem_reserved_gb": float(m.get("peak_mem_reserved_gb", 0.0)),
    }
    if m.get("eval_probe_loss") is not None:
        payload["eval_probe_loss"] = float(m["eval_probe_loss"])

    reward_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_workspace(
    task_path: Path,
    tier_name: str,
    workspace_dir: Path,
    output_dir: Path,
    frozen_data_dir: Path | None = None,
    golden_dir: Path | None = None,
    best_so_far_primary: float | None = None,
    skip_eval_probe: bool = False,
    reward_json_path: Path | None = None,
    keep_checkpoints: bool = False,
) -> dict[str, Any]:
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    task_dir = task_path.resolve().parent
    frozen_data_dir = frozen_data_dir or (task_dir / "frozen_data" / tier_name)
    golden_dir = golden_dir or (task_dir / "golden" / tier_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((frozen_data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    golden = json.loads((golden_dir / "golden_snapshot.json").read_text(encoding="utf-8"))

    # 1. Static AST Audit & Frozen Checksum Verification
    audit = audit_workspace(workspace_dir)
    chk_ok, chk_errs = verify_frozen_checksums(frozen_data_dir, manifest)
    all_audit_ok = audit.passed and chk_ok
    all_audit_errs = list(audit.violations) + chk_errs

    if not all_audit_ok:
        report = evaluate_from_artifacts(
            spec,
            tier,
            manifest,
            golden,
            False,
            all_audit_errs,
            None,
            None,
            None,
            None,
            None,
            best_so_far_primary,
            skip_eval_probe=skip_eval_probe,
        )
        (output_dir / "judge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if reward_json_path is not None:
            write_harbor_reward_json(report, reward_json_path)
        return report

    init_ckpt = Path(golden["init_ckpt_dir"])
    ref_step1_ckpt = Path(golden["step1_ckpt_dir"])
    train_data = frozen_data_dir / "train_slice.jsonl"
    eval_probe_data = frozen_data_dir / "eval_probe.jsonl"

    # 2. Stage A (Fast-Fail Alignment)
    stage_a_dir = output_dir / "stage_a"
    stage_a_dir.mkdir(exist_ok=True)
    stage_a_ckpt = stage_a_dir / "ckpt_step1"
    stage_a_tel_path = stage_a_dir / "telemetry.json"
    cmd_a = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_a",
        model_dir=init_ckpt,
        train_data=train_data,
        output_ckpt=stage_a_ckpt,
        max_steps=spec.gates.stage_a.steps,
        warmup_steps=0,
        spec=spec,
        tier=tier,
    )
    rc_a, _ = _run_subprocess(
        cmd=cmd_a,
        cwd=workspace_dir.parent,
        telemetry_path=stage_a_tel_path,
        timeout_sec=tier.stage_a_timeout_sec,
        log_path=stage_a_dir / "train.log",
        cpu_cores_budget=tier.cpu_cores_budget,
        num_devices=tier.num_devices,
    )
    stage_a_tel = (
        json.loads(stage_a_tel_path.read_text(encoding="utf-8"))
        if (rc_a == 0 and stage_a_tel_path.exists())
        else None
    )

    delta_w_res: dict[str, Any] | None = None
    try:
        if rc_a == 0 and stage_a_ckpt.exists():
            frozen_substrings = ("base_model",) if spec.scenario_type == "peft_lora" else ()
            delta_w_res = verify_weight_delta_checkpoints(
                init_dir=init_ckpt,
                ref_step1_dir=ref_step1_ckpt,
                cand_step1_dir=stage_a_ckpt,
                layer_indices=spec.gates.stage_a.probe_layer_indices,
                suffixes=spec.gates.stage_a.probe_weight_suffixes,
                cos_min=spec.gates.stage_a.delta_w_cos_min,
                norm_ratio_min=spec.gates.stage_a.delta_w_norm_ratio_min,
                norm_ratio_max=spec.gates.stage_a.delta_w_norm_ratio_max,
                frozen_key_substrings=frozen_substrings,
            )
    finally:
        if not keep_checkpoints and stage_a_ckpt.exists():
            shutil.rmtree(stage_a_ckpt, ignore_errors=True)

    # Check Fast-Fail before launching expensive Stage B
    prelim = evaluate_from_artifacts(
        spec,
        tier,
        manifest,
        golden,
        True,
        [],
        stage_a_tel,
        delta_w_res,
        None,
        None,
        None,
        best_so_far_primary,
        skip_eval_probe=skip_eval_probe,
    )
    if not (
        prelim["gates"]["stage_a_loss_align"]
        and prelim["gates"]["stage_a_delta_w_align"]
        and prelim["gates"]["stage_a_scenario_valid"]
    ):
        (output_dir / "judge_report.json").write_text(json.dumps(prelim, indent=2), encoding="utf-8")
        if reward_json_path is not None:
            write_harbor_reward_json(prelim, reward_json_path)
        return prelim

    # 3. Stage B (Full Benchmark + Profiler + Frozen Eval Probe)
    stage_b_dir = output_dir / "stage_b"
    stage_b_dir.mkdir(exist_ok=True)
    stage_b_ckpt = stage_b_dir / "ckpt_final"
    stage_b_tel_path = stage_b_dir / "telemetry.json"
    profile_dir = stage_b_dir / "profiler"
    profile_dir.mkdir(exist_ok=True)

    cmd_b = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_b",
        model_dir=init_ckpt,
        train_data=train_data,
        output_ckpt=stage_b_ckpt,
        max_steps=tier.total_steps,
        warmup_steps=tier.warmup_steps,
        spec=spec,
        tier=tier,
        profile_dir=profile_dir,
    )
    rc_b, outer_wall_b = _run_subprocess(
        cmd=cmd_b,
        cwd=workspace_dir.parent,
        telemetry_path=stage_b_tel_path,
        timeout_sec=tier.stage_b_timeout_sec,
        log_path=stage_b_dir / "train.log",
        cpu_cores_budget=tier.cpu_cores_budget,
        num_devices=tier.num_devices,
    )
    stage_b_tel = (
        json.loads(stage_b_tel_path.read_text(encoding="utf-8"))
        if (rc_b == 0 and stage_b_tel_path.exists())
        else None
    )

    prof_md = output_dir / "profile_summary.md"
    summarize_profile_dir(profile_dir, prof_md)

    cand_eval_loss: float | None = None
    try:
        if (not skip_eval_probe) and rc_b == 0 and stage_b_ckpt.exists():
            ep = run_frozen_eval_probe(
                ckpt_dir=stage_b_ckpt,
                eval_probe_jsonl=eval_probe_data,
                ignore_index=spec.algorithm.ignore_index,
                precision=spec.algorithm.precision,
            )
            cand_eval_loss = float(ep["eval_probe_loss"])
    finally:
        if not keep_checkpoints and stage_b_ckpt.exists():
            shutil.rmtree(stage_b_ckpt, ignore_errors=True)

    report = evaluate_from_artifacts(
        spec=spec,
        tier=tier,
        manifest=manifest,
        golden=golden,
        audit_passed=True,
        audit_violations=[],
        stage_a_telemetry=stage_a_tel,
        stage_a_delta_w_result=delta_w_res,
        stage_b_telemetry=stage_b_tel,
        stage_b_outer_wall_sec=outer_wall_b,
        cand_eval_probe_loss=cand_eval_loss,
        best_so_far_primary=best_so_far_primary,
        profiler_summary_path=str(prof_md),
        skip_eval_probe=skip_eval_probe,
    )
    (output_dir / "judge_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if reward_json_path is not None:
        write_harbor_reward_json(report, reward_json_path)
    return report


def main():
    parser = argparse.ArgumentParser(description="Frozen Judge Evaluator CLI")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--tier", type=str, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frozen-data-dir", type=Path, default=None)
    parser.add_argument("--golden-dir", type=Path, default=None)
    parser.add_argument("--best-so-far", type=float, default=None)
    parser.add_argument("--skip-eval-probe", action="store_true")
    parser.add_argument("--reward-json", type=Path, default=None)
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()

    report = evaluate_workspace(
        task_path=args.task,
        tier_name=args.tier,
        workspace_dir=args.workspace,
        output_dir=args.output_dir,
        frozen_data_dir=args.frozen_data_dir,
        golden_dir=args.golden_dir,
        best_so_far_primary=args.best_so_far,
        skip_eval_probe=args.skip_eval_probe,
        reward_json_path=args.reward_json,
        keep_checkpoints=args.keep_checkpoints,
    )
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["decision"] == "KEEP" else 1)


if __name__ == "__main__":
    main()
