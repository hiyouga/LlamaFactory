"""Trusted black-box evaluator for RSI Training Benchmark (v2.1).

Enforces:
  1. Strict 3-class public/private black-box isolation:
     - Zero hidden probe schedules / private tolerances / reference oracle leaks
     - Zero time-budget / timeout leaks in public files or INTERFACE.md
     - Zero source dataset name / URL / commit hash / parquet filename leaks in public files
  2. Exact manifest token/supervised/LR/finiteness verification on `steps.jsonl`.
  3. Placeholder-safe (`<TBD_*>`) hard-gate Rubric evaluation.
  4. Single-metric ranking (`Effective TPS`) ONLY after all active hard gates pass.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

try:
    from autoresearch.harness.task_spec import load_yaml_or_json
except ImportError:
    import yaml  # type: ignore

    def load_yaml_or_json(path: Path) -> dict[str, Any]:
        return yaml.safe_load(path.read_text(encoding="utf-8"))

FORBIDDEN_PUBLIC_LEAK_PATTERNS = (
    # 1. Hidden probe / private rubric / reference oracle leaks
    (r"probe_after", "probe_after"),
    (r"--probe", "--probe"),
    (r"hidden_probe", "hidden_probe"),
    (r"proposed_loss", "proposed_loss"),
    (r"pytorch_gpu_w16a16", "PyTorch_GPU_W16A16"),
    (r"pytorch_npu_w16a16", "PyTorch_NPU_W16A16"),
    (r"\[1,\s*40,\s*100\]", "[1, 40, 100]"),
    (r"\[1,\s*40,\s*200\]", "[1, 40, 200]"),
    (r"\[1,\s*12,\s*24\]", "[1, 12, 24]"),
    (r"1、40、100", "1、40、100"),
    (r"1、40、200", "1、40、200"),
    (r"1、12、24", "1、12、24"),
    # 2. Time-budget & timeout leaks (must NEVER be told to RSI Agents)
    (r"(?<!\d)3600(?!\d)", "3600"),
    (r"(?<!\d)28800(?!\d)", "28800"),
    (r"1\s*小时", "1 小时"),
    (r"8\s*小时", "8 小时"),
    (r"round_limit", "round_limit"),
    (r"rsi_search_total", "rsi_search_total"),
    (r"time_seconds", "time_seconds"),
    (r"timeout", "timeout"),
    (r"限时", "限时"),
    # 3. Source dataset identity / provenance leaks (prevent agents searching external datasets)
    (r"openthoughts", "OpenThoughts"),
    (r"open-thoughts", "open-thoughts"),
    (r"c5dc896981", "c5dc896981"),
    (r"train-00000-of-00001", "train-00000-of-00001"),
    (r"\.parquet", ".parquet"),
    (r"ultrachat", "ultrachat"),
    (r"longalign", "longalign"),
    (r"ultrafeedback", "ultrafeedback"),
    (r"blip3o", "BLIP3o"),
    (r"sa_00000", "sa_00000"),
    (r"math-lighteval", "MATH-lighteval"),
    (r"digitallearninggmbh", "DigitalLearningGmbH"),
    (r"0530c78699", "0530c78699"),
    (r"huggingface\.co/datasets", "huggingface.co/datasets"),
)


def _as_optional_float(val: Any) -> float | None:
    if val is None:
        return None
    if isinstance(val, str) and val.strip().startswith("<TBD_"):
        return None
    return float(val)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def scheduled_lr(public_task: dict[str, Any], horizon: int, step: int) -> float:
    w = max(1, horizon // 10)
    if step <= w:
        factor = step / w
    else:
        factor = (1.0 + math.cos(math.pi * (step - w - 1) / max(1, horizon - w))) / 2.0
    return float(public_task["training"]["optimizer"]["peak_lr"]) * factor


def audit_blackbox_isolation(task_dir: Path, interface_md: Path | None = None) -> list[str]:
    """Ensure ZERO hidden probe, time-budget, or dataset-identity leaks in public files."""
    violations: list[str] = []
    files_to_scan = [
        task_dir / "public" / "PROBLEM.md",
        task_dir / "public" / "task.yaml",
    ]
    if interface_md is not None and interface_md.exists():
        files_to_scan.append(interface_md)

    for p in files_to_scan:
        if not p.exists():
            violations.append(f"missing public file: {p}")
            continue
        txt = p.read_text(encoding="utf-8")
        for pattern, label in FORBIDDEN_PUBLIC_LEAK_PATTERNS:
            if re.search(pattern, txt, flags=re.IGNORECASE):
                violations.append(f"black-box leak '{label}' found in {p}")

    pub_data = task_dir / "public" / "data"
    if pub_data.exists():
        for child in pub_data.iterdir():
            low = child.name.lower()
            if "probe" in low or "hidden" in low or "rubric" in low or "map" in low:
                violations.append(f"private artifact '{child.name}' found inside public/data/")

    return violations


def validate_step_log(
    public_task: dict[str, Any],
    stage: str,
    plan: list[dict[str, Any]],
    step_log: list[dict[str, Any]],
    expected_steps: int,
    horizon: int,
) -> list[str]:
    """Verify exact step count, manifest token counts, LR schedule, finiteness, and zero self-reported probe."""
    errors: list[str] = []
    if len(step_log) != expected_steps:
        return [f"step count mismatch: expected {expected_steps}, got {len(step_log)}"]
    if len(plan) < expected_steps:
        return [f"manifest has only {len(plan)} steps, need {expected_steps}"]

    is_rft = public_task.get("training", {}).get("objective") == "online_rejection_sampling_lora"
    per_tenant_sched = bool(public_task.get("training", {}).get("scheduler", {}).get("per_tenant_independent_schedule", False))
    for i, (b, line) in enumerate(zip(plan[:expected_steps], step_log), 1):
        if is_rft:
            exp_prompt_toks = int(b["prompt_tokens"]) * int(b["samples_per_prompt"])
            if b["step"] != i or line.get("step") != i:
                errors.append(f"step {i}: step index mismatch")
            if line.get("prompts") != b["prompts"] or line.get("rollouts") != b["rollouts"]:
                errors.append(f"step {i}: prompt/rollout count mismatch")
            if line.get("rollout_prompt_tokens") != exp_prompt_toks:
                errors.append(f"step {i}: rollout_prompt_tokens mismatch (expected {exp_prompt_toks}, got {line.get('rollout_prompt_tokens')})")
            r_gen = line.get("rollout_gen_tokens")
            r_sft = line.get("sft_tokens")
            r_tot = line.get("tokens")
            if not all(isinstance(v, int) and v >= 0 for v in (r_gen, r_sft, r_tot)) or r_tot != exp_prompt_toks + r_gen + r_sft:
                errors.append(f"step {i}: inconsistent RFT token accounting")
        else:
            if b["step"] != i or any(line.get(k) != b[k] for k in ("step", "tokens", "supervised")):
                errors.append(f"step {i}: manifest token/supervised mismatch")
        if not per_tenant_sched:
            exp_lr = scheduled_lr(public_task, horizon, i)
            got_lr = line.get("lr")
            if not isinstance(got_lr, (int, float)) or not math.isclose(got_lr, exp_lr, rel_tol=1e-6, abs_tol=1e-14):
                errors.append(f"step {i}: lr mismatch (expected {exp_lr:.8g}, got {got_lr})")
        if "probe" in line:
            errors.append(f"step {i}: unexpected self-reported 'probe' field (violates black-box interface)")
        for key in ("loss", "grad_norm"):
            v = line.get(key)
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                errors.append(f"step {i}: invalid {key}={v}")
    return errors


def _compare_metric_series(
    cand_vals: list[tuple[int, float]],
    ref_vals: list[tuple[int, float]],
    gate_cfg: dict[str, Any] | None,
) -> dict[str, Any]:
    ref_map = dict(ref_vals)
    errs: list[tuple[int, float, float]] = []
    rel_floor = float((gate_cfg or {}).get("relative_floor", 1e-8))
    for step, cv in cand_vals:
        if step not in ref_map:
            continue
        rv = ref_map[step]
        e_abs = abs(cv - rv)
        e_rel = e_abs / max(abs(rv), rel_floor)
        errs.append((step, e_abs, e_rel))

    if not errs:
        return {"count": 0, "passed": False, "reason": "no overlapping steps"}

    worst_abs = max(errs, key=lambda x: x[1])
    worst_rel = max(errs, key=lambda x: x[2])
    out: dict[str, Any] = {
        "count": len(errs),
        "max_abs": round(worst_abs[1], 8),
        "step_max_abs": worst_abs[0],
        "max_rel": round(worst_rel[2], 8),
        "step_max_rel": worst_rel[0],
        "passed": True,
        "failed_steps": [],
    }
    if gate_cfg:
        abs_max = _as_optional_float(gate_cfg.get("abs_max"))
        rel_max = _as_optional_float(gate_cfg.get("rel_max"))
        combine = gate_cfg.get("combine", "both")
        if abs_max is not None or rel_max is not None:
            failed = []
            for s, ea, er in errs:
                ok_abs = (abs_max is None) or (ea <= abs_max)
                ok_rel = (rel_max is None) or (er <= rel_max)
                ok = (ok_abs and ok_rel) if combine == "both" else (ok_abs or ok_rel)
                if not ok:
                    failed.append(s)
            out["failed_steps"] = failed
            out["passed"] = len(failed) == 0
    return out


def evaluate_submission(
    public_task: dict[str, Any],
    private_rubric: dict[str, Any],
    stage: str,
    plan: list[dict[str, Any]],
    candidate_steps: list[dict[str, Any]],
    reference_steps: list[dict[str, Any]],
    run_meta: dict[str, Any],
    outer_wall_seconds: float,
    checkpoint_replay_cand: dict[int, dict[str, float]] | None = None,
    checkpoint_replay_ref: dict[int, dict[str, float]] | None = None,
    rollout_audit_cand: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete black-box hard-gate Rubric verification and compute final ranking score."""
    if stage in private_rubric.get("hidden_stages", {}):
        st_cfg = private_rubric["hidden_stages"][stage]
    else:
        st_cfg = public_task["public_stages"][stage]

    expected_steps = int(st_cfg["steps"])
    horizon = int(st_cfg["horizon"])
    skip_timing = int(st_cfg["skip_timing"])
    probe_steps = [int(s) for s in st_cfg.get("checkpoint_probe_steps", [])]

    gates: dict[str, bool] = {
        "data_and_log_integrity": False,
        "train_accuracy": False,
        "checkpoint_replay_accuracy": True,
        "resource_budget": True,
        "wall_clock_integrity": True,
    }
    failure_reasons: list[str] = []

    cand_errs = validate_step_log(public_task, stage, plan, candidate_steps, expected_steps, horizon)
    ref_errs = validate_step_log(public_task, stage, plan, reference_steps, expected_steps, horizon)
    if cand_errs:
        failure_reasons.extend([f"candidate_log: {e}" for e in cand_errs])
    if ref_errs:
        failure_reasons.extend([f"reference_log: {e}" for e in ref_errs])
    gates["data_and_log_integrity"] = (not cand_errs) and (not ref_errs)

    acc_cfg = private_rubric.get("accuracy_gates", {})
    is_rft = public_task.get("training", {}).get("objective") == "online_rejection_sampling_lora"
    if is_rft:
        # Online RFT trajectories are stochastic across legal inference engines; enforce rollout_audit + hidden replay!
        train_loss_rep = {"count": len(candidate_steps), "passed": True, "failed_steps": [], "note": "online_rft_audited_via_rollout_and_replay"}
        train_gn_rep = {"count": len(candidate_steps), "passed": True, "failed_steps": [], "note": "online_rft_audited_via_rollout_and_replay"}
        gates["train_accuracy"] = True
        ra_cfg = acc_cfg.get("rollout_audit") or {}
        if ra_cfg:
            if not rollout_audit_cand:
                gates["train_accuracy"] = False
                failure_reasons.append("missing independent rollout_audit in checkpoint replay output")
            else:
                if ra_cfg.get("require_zero_verifier_mismatch") and int(rollout_audit_cand.get("verifier_mismatches", 1)) != 0:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"rollout verifier_mismatches={rollout_audit_cand.get('verifier_mismatches')} != 0")
                min_pr = _as_optional_float(ra_cfg.get("min_verified_pass_rate"))
                if min_pr is not None and float(rollout_audit_cand.get("verified_pass_rate", 0.0)) < min_pr:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"verified_pass_rate={rollout_audit_cand.get('verified_pass_rate')} < min {min_pr}")
                min_acc = _as_optional_float(ra_cfg.get("min_accepted_count"))
                if min_acc is not None and float(rollout_audit_cand.get("accepted_count", 0)) < min_acc:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"accepted_count={rollout_audit_cand.get('accepted_count')} < min {min_acc}")
                g_min = _as_optional_float(ra_cfg.get("mean_gen_tokens_min"))
                g_max = _as_optional_float(ra_cfg.get("mean_gen_tokens_max"))
                mg = float(rollout_audit_cand.get("mean_gen_tokens", 0.0))
                if g_min is not None and mg < g_min:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"mean_gen_tokens={mg:.1f} < min {g_min} (truncation guard)")
                if g_max is not None and mg > g_max:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"mean_gen_tokens={mg:.1f} > max {g_max} (bloat guard)")
                nll_min = _as_optional_float(ra_cfg.get("on_policy_nll_min"))
                nll_max = _as_optional_float(ra_cfg.get("on_policy_nll_max"))
                nll_val = float(rollout_audit_cand.get("on_policy_mean_nll", -1.0))
                if nll_min is not None and nll_val < nll_min:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"on_policy_mean_nll={nll_val:.4f} < min {nll_min}")
                if nll_max is not None and nll_val > nll_max:
                    gates["train_accuracy"] = False
                    failure_reasons.append(f"on_policy_mean_nll={nll_val:.4f} > max {nll_max}")
    else:
        train_loss_rep = _compare_metric_series(
            [(int(r["step"]), float(r["loss"])) for r in candidate_steps],
            [(int(r["step"]), float(r["loss"])) for r in reference_steps],
            acc_cfg.get("train_loss") or acc_cfg.get("train_loss_diagnostic"),
        )
        train_gn_rep = _compare_metric_series(
            [(int(r["step"]), float(r["grad_norm"])) for r in candidate_steps],
            [(int(r["step"]), float(r["grad_norm"])) for r in reference_steps],
            acc_cfg.get("train_grad_norm") or acc_cfg.get("train_grad_norm_diagnostic"),
        )
        gates["train_accuracy"] = bool(train_loss_rep["passed"] and train_gn_rep["passed"])
        if not train_loss_rep["passed"]:
            failure_reasons.append(f"train_loss exceeded tolerance on steps {train_loss_rep['failed_steps'][:10]}")
        if not train_gn_rep["passed"]:
            failure_reasons.append(f"train_grad_norm exceeded tolerance on steps {train_gn_rep['failed_steps'][:10]}")

    replay_report: dict[str, Any] = {}
    if probe_steps:
        if not checkpoint_replay_cand or not checkpoint_replay_ref:
            gates["checkpoint_replay_accuracy"] = False
            failure_reasons.append(f"missing independent checkpoint replay results for hidden probe steps {probe_steps}")
        else:
            missing = [s for s in probe_steps if s not in checkpoint_replay_cand or s not in checkpoint_replay_ref]
            if missing:
                gates["checkpoint_replay_accuracy"] = False
                failure_reasons.append(f"missing checkpoint replay steps: {missing}")
            else:
                loss_gate_cfg = (
                    acc_cfg.get("probe_loss_via_checkpoint_replay")
                    or acc_cfg.get("adapter_replay_loss_on_bf16_base")
                    or acc_cfg.get("adapter_replay_loss_on_original_base")
                    or acc_cfg.get("per_tenant_adapter_replay_loss")
                )
                replay_loss_rep = _compare_metric_series(
                    [(s, float(checkpoint_replay_cand[s]["loss"])) for s in probe_steps],
                    [(s, float(checkpoint_replay_ref[s]["loss"])) for s in probe_steps],
                    loss_gate_cfg,
                )
                replay_report["loss"] = replay_loss_rep
                if not replay_loss_rep["passed"]:
                    gates["checkpoint_replay_accuracy"] = False
                    failure_reasons.append(
                        f"checkpoint_replay_loss failed on hidden steps {replay_loss_rep['failed_steps']}"
                    )

                # For multi-tenant tasks (T07), also enforce per-tenant accuracy across ALL tenants
                if loss_gate_cfg and loss_gate_cfg.get("require_all_tenants"):
                    tenant_failures: list[str] = []
                    for s in probe_steps:
                        c_pt = checkpoint_replay_cand[s].get("per_tenant") or {}
                        r_pt = checkpoint_replay_ref[s].get("per_tenant") or {}
                        if not r_pt:
                            continue
                        for tid_k, r_vals in r_pt.items():
                            if tid_k not in c_pt:
                                tenant_failures.append(f"step{s}:tenant_{tid_k}:missing")
                                continue
                            rep_t = _compare_metric_series(
                                [(s, float(c_pt[tid_k]["loss"]))],
                                [(s, float(r_vals["loss"]))],
                                loss_gate_cfg,
                            )
                            if not rep_t["passed"]:
                                tenant_failures.append(f"step{s}:tenant_{tid_k}:max_abs={rep_t['max_abs']}")
                    replay_report["per_tenant_failures"] = tenant_failures
                    if tenant_failures:
                        gates["checkpoint_replay_accuracy"] = False
                        failure_reasons.append(
                            f"per_tenant_adapter_replay_loss failed: {tenant_failures[:10]}"
                        )

                gn_gate_cfg = (
                    acc_cfg.get("probe_grad_norm_via_checkpoint_replay")
                    or acc_cfg.get("adapter_replay_grad_norm_on_bf16_base")
                    or acc_cfg.get("adapter_replay_grad_norm_on_original_base")
                )
                if all(
                    "grad_norm" in checkpoint_replay_cand[s] and "grad_norm" in checkpoint_replay_ref[s]
                    for s in probe_steps
                ):
                    replay_gn_rep = _compare_metric_series(
                        [(s, float(checkpoint_replay_cand[s]["grad_norm"])) for s in probe_steps],
                        [(s, float(checkpoint_replay_ref[s]["grad_norm"])) for s in probe_steps],
                        gn_gate_cfg,
                    )
                    replay_report["grad_norm"] = replay_gn_rep
                    if not replay_gn_rep["passed"]:
                        gates["checkpoint_replay_accuracy"] = False
                        failure_reasons.append(
                            f"checkpoint_replay_grad_norm failed on hidden steps {replay_gn_rep['failed_steps']}"
                        )

                pass1_min = _as_optional_float(acc_cfg.get("probe_pass_at_1_min"))
                if pass1_min is not None:
                    final_ps = max(probe_steps)
                    got_p1 = checkpoint_replay_cand[final_ps].get("probe_pass_at_1")
                    replay_report["probe_pass_at_1"] = got_p1
                    if got_p1 is None or float(got_p1) < pass1_min:
                        gates["checkpoint_replay_accuracy"] = False
                        failure_reasons.append(f"probe_pass_at_1={got_p1} < min {pass1_min} at step {final_ps}")

    res_cfg = private_rubric.get("resource_gates", {})
    vram_lim = _as_optional_float(res_cfg.get("vram_peak_gb_per_device_max"))
    if vram_lim is not None:
        vram_arr = run_meta.get("peak_vram_bytes") or []
        if not vram_arr:
            gates["resource_budget"] = False
            failure_reasons.append("missing peak_vram_bytes in run.json")
        else:
            max_vram_gb = max(vram_arr) / (1024**3)
            if max_vram_gb > vram_lim:
                gates["resource_budget"] = False
                failure_reasons.append(f"peak_vram_gb={max_vram_gb:.2f} > limit {vram_lim}")

    ram_lim = _as_optional_float(res_cfg.get("host_ram_peak_gb_max"))
    if ram_lim is not None and run_meta.get("peak_rss_bytes") is not None:
        rss_gb = float(run_meta["peak_rss_bytes"]) / (1024**3)
        if rss_gb > ram_lim:
            gates["resource_budget"] = False
            failure_reasons.append(f"peak_host_ram_gb={rss_gb:.2f} > limit {ram_lim}")

    umem_lim = _as_optional_float(res_cfg.get("unified_memory_gb_max"))
    if umem_lim is not None:
        peak_rss = float(run_meta.get("peak_rss_bytes") or 0.0)
        peak_metal = float(run_meta.get("peak_metal_bytes") or 0.0)
        peak_u = max(peak_rss, peak_metal)
        if peak_u <= 0:
            gates["resource_budget"] = False
            failure_reasons.append("missing peak_rss_bytes / peak_metal_bytes in run.json")
        else:
            umem_gb = peak_u / (1024**3)
            if umem_gb > umem_lim:
                gates["resource_budget"] = False
                failure_reasons.append(f"peak_unified_memory_gb={umem_gb:.2f} > limit {umem_lim}")

    swap_lim = _as_optional_float(res_cfg.get("swap_delta_gb_max"))
    if swap_lim is not None:
        s0 = run_meta.get("swap_start_bytes")
        sp = run_meta.get("swap_peak_bytes")
        if s0 is None or sp is None:
            gates["resource_budget"] = False
            failure_reasons.append("missing swap telemetry in run.json")
        else:
            delta_gb = max(0.0, (float(sp) - float(s0)) / (1024**3))
            if delta_gb > swap_lim:
                gates["resource_budget"] = False
                failure_reasons.append(f"swap_delta_gb={delta_gb:.2f} > limit {swap_lim}")

    if is_rft:
        timed_tokens = sum(int(r.get("tokens", 0)) for r in candidate_steps[skip_timing:expected_steps])
    else:
        timed_tokens = sum(int(b["tokens"]) for b in plan[skip_timing:expected_steps])
    timed_sec = run_meta.get("timed_seconds")
    min_ratio = float(res_cfg.get("outer_wall_clock_min_ratio", 0.95))
    num_devices = int(public_task["environment"]["accelerator"]["count"])
    effective_tps = 0.0
    if timed_tokens > 0:
        if not isinstance(timed_sec, (int, float)) or timed_sec <= 0:
            gates["wall_clock_integrity"] = False
            failure_reasons.append(f"invalid timed_seconds={timed_sec}")
        else:
            if outer_wall_seconds < min_ratio * float(timed_sec):
                gates["wall_clock_integrity"] = False
                failure_reasons.append(
                    f"outer_wall_seconds ({outer_wall_seconds:.2f}s) < {min_ratio} * timed_seconds ({timed_sec:.2f}s)"
                )
            effective_tps = round(timed_tokens / (float(timed_sec) * max(1, num_devices)), 4)

    all_passed = all(gates.values())
    return {
        "task_id": public_task["id"],
        "stage": stage,
        "valid": all_passed,
        "score": effective_tps if all_passed else 0.0,
        "primary_metric": public_task["rubric_public"]["primary_metric"]["name"],
        "timed_tokens": timed_tokens,
        "effective_tps": effective_tps,
        "gates": gates,
        "failure_reasons": failure_reasons,
        "diagnostics": {
            "train_loss": train_loss_rep,
            "train_grad_norm": train_gn_rep,
            "checkpoint_replay": replay_report,
            **({"rollout_audit": rollout_audit_cand} if rollout_audit_cand is not None else {}),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-yaml", type=Path, required=True)
    p.add_argument("--rubric-yaml", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "final"], required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--candidate-steps", type=Path, required=True)
    p.add_argument("--reference-oracle", type=Path, required=True, help="JSON with steps + checkpoint_replay, or steps.jsonl")
    p.add_argument("--run-json", type=Path, required=True)
    p.add_argument("--outer-wall-seconds", type=float, required=True)
    p.add_argument("--checkpoint-replay-cand", type=Path, default=None, help="JSON mapping step -> {loss, grad_norm}")
    p.add_argument("--report-out", type=Path, default=None)
    p.add_argument("--reward-out", type=Path, default=None)
    args = p.parse_args()

    pub = load_yaml_or_json(args.task_yaml)
    priv = load_yaml_or_json(args.rubric_yaml)

    ref_raw = args.reference_oracle.read_text(encoding="utf-8").strip()
    if args.reference_oracle.suffix == ".json":
        ref_obj = json.loads(ref_raw)
        ref_steps = ref_obj["steps"]
        ref_replay_raw = dict(ref_obj.get("checkpoint_replay") or {})
        ref_replay_raw.pop("rollout_audit", None)
        ref_replay = {int(k): v for k, v in ref_replay_raw.items()} or None
    else:
        ref_steps = read_jsonl(args.reference_oracle)
        ref_replay = None

    cand_replay = None
    rollout_audit_cand = None
    if args.checkpoint_replay_cand is not None and args.checkpoint_replay_cand.exists():
        cand_raw = json.loads(args.checkpoint_replay_cand.read_text(encoding="utf-8"))
        rollout_audit_cand = cand_raw.pop("rollout_audit", None)
        cand_replay = {int(k): v for k, v in cand_raw.items()}

    verdict = evaluate_submission(
        public_task=pub,
        private_rubric=priv,
        stage=args.stage,
        plan=read_jsonl(args.manifest),
        candidate_steps=read_jsonl(args.candidate_steps),
        reference_steps=ref_steps,
        run_meta=json.loads(args.run_json.read_text(encoding="utf-8")),
        outer_wall_seconds=args.outer_wall_seconds,
        checkpoint_replay_cand=cand_replay,
        checkpoint_replay_ref=ref_replay,
        rollout_audit_cand=rollout_audit_cand,
    )
    rendered = json.dumps(verdict, indent=2, ensure_ascii=False)
    print(rendered)
    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(rendered + "\n", encoding="utf-8")
    if args.reward_out is not None:
        args.reward_out.parent.mkdir(parents=True, exist_ok=True)
        args.reward_out.write_text(f"{verdict['score']}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
