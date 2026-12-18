"""Metrics computation & three-tier funnel decision engine for Frozen Judge."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .device_utils import get_hardware_profile
from .task_spec import TaskSpec, TierSpec


@dataclass
class CoverageReport:
    passed: bool
    expected_count: int
    observed_count: int
    missing_sample_ids: list[int] = field(default_factory=list)
    extra_sample_ids: list[int] = field(default_factory=list)
    timed_input_tokens: int = 0
    timed_loss_tokens: int = 0
    reason: str = ""


def verify_sample_coverage_and_tokens(
    telemetry: dict[str, Any],
    manifest: dict[str, Any],
    warmup_steps: int,
    total_steps: int,
    require_exact: bool = True,
) -> CoverageReport:
    """Verify timed-window sample_ids cover the exact frozen dataset multiset & compute true tokens.

    Using multiset (Counter) comparison allows Sequence Packing to reorder/pack samples freely
    across steps while making it impossible to skip samples, duplicate samples, or inflate padding.
    """
    steps = telemetry.get("steps", [])
    expected_ids = [int(x) for x in manifest["stage_b_timed_sample_ids"]]
    samples_meta: dict[str, dict[str, int]] = manifest["samples"]

    timed_steps = [s for s in steps if warmup_steps <= int(s["step"]) < total_steps]
    observed_ids: list[int] = []
    for s in timed_steps:
        observed_ids.extend(int(x) for x in s.get("sample_ids", []))

    unknown_ids = [sid for sid in observed_ids if str(sid) not in samples_meta]
    if unknown_ids:
        return CoverageReport(
            passed=False,
            expected_count=len(expected_ids),
            observed_count=len(observed_ids),
            extra_sample_ids=unknown_ids[:10],
            reason=f"Reported unknown sample_ids not in frozen manifest: {unknown_ids[:10]}",
        )

    exp_counter = Counter(expected_ids)
    obs_counter = Counter(observed_ids)

    missing = list((exp_counter - obs_counter).elements())
    extra = list((obs_counter - exp_counter).elements())

    timed_input_tokens = sum(samples_meta[str(sid)]["n_input_tokens"] for sid in observed_ids)
    timed_loss_tokens = sum(samples_meta[str(sid)]["n_loss_tokens"] for sid in observed_ids)

    passed = True
    reason = ""
    if require_exact and (missing or extra):
        passed = False
        reason = (
            f"Sample coverage mismatch in timed window: missing={len(missing)} (e.g. {missing[:5]}), "
            f"extra={len(extra)} (e.g. {extra[:5]})"
        )
    elif len(observed_ids) == 0:
        passed = False
        reason = "Zero samples reported in timed window."

    return CoverageReport(
        passed=passed,
        expected_count=len(expected_ids),
        observed_count=len(observed_ids),
        missing_sample_ids=missing[:10],
        extra_sample_ids=extra[:10],
        timed_input_tokens=timed_input_tokens,
        timed_loss_tokens=timed_loss_tokens,
        reason=reason,
    )


def check_step_losses_health(
    telemetry: dict[str, Any],
    golden_snapshot: dict[str, Any],
    tail_rel_tol: float,
    allow_nan_or_inf: bool = False,
) -> tuple[bool, list[str], dict[str, float]]:
    """Verify no NaN/Inf in step losses and tail loss matches baseline trajectory."""
    steps = telemetry.get("steps", [])
    if not steps:
        return False, ["No step telemetry records found."], {}

    losses: list[float] = []
    for rec in steps:
        val = float(rec["loss"])
        if not allow_nan_or_inf and (math.isnan(val) or math.isinf(val)):
            return False, [f"Non-finite loss ({val}) at step {rec['step']}"], {}
        losses.append(val)

    tail_k = max(1, min(5, len(losses)))
    cand_tail = sum(losses[-tail_k:]) / tail_k

    ref_tail = golden_snapshot.get("train_loss_tail_mean")
    stats = {"train_loss_tail_mean": round(cand_tail, 6)}
    if ref_tail is None:
        return True, [], stats

    ref_tail = float(ref_tail)
    stats["baseline_train_loss_tail_mean"] = round(ref_tail, 6)
    rel_diff = abs(cand_tail - ref_tail) / max(abs(ref_tail), 1e-8)
    stats["train_loss_tail_rel_diff"] = round(rel_diff, 6)
    if rel_diff > tail_rel_tol:
        return (
            False,
            [
                f"Tail train loss drift too large: cand={cand_tail:.4f}, ref={ref_tail:.4f}, "
                f"rel_diff={rel_diff:.4f} > tol={tail_rel_tol:.4f}"
            ],
            stats,
        )
    return True, [], stats


def compute_effective_tps(timed_input_tokens: int, timed_window_sec: float, num_devices: int) -> float:
    if timed_window_sec <= 0 or num_devices <= 0:
        return 0.0
    return timed_input_tokens / (timed_window_sec * num_devices)


def estimate_flops_per_token(model_stats: dict[str, Any], scenario_type: str, avg_seq_len: float) -> float:
    """Compute algorithmic minimum FLOPs/token from model config for consistent MFU."""
    active_params = float(model_stats.get("active_params", model_stats.get("total_params", 0)))
    num_layers = int(model_stats.get("num_hidden_layers", 0))
    num_heads = int(model_stats.get("num_attention_heads", 0))
    head_dim = int(model_stats.get("head_dim", 0))

    attn_flops = 12.0 * num_layers * num_heads * head_dim * avg_seq_len
    if scenario_type == "peft_lora":
        # Forward 2N + input-grad backward 2N (frozen base weights skip dW)
        return 4.0 * active_params + attn_flops
    # Full SFT / MoE (using active_params) / Long-Context / DPO (minimum policy fwd+bwd)
    return 6.0 * active_params + attn_flops


def compute_mfu_pct(
    effective_tps_per_device: float,
    model_stats: dict[str, Any],
    scenario_type: str,
    avg_seq_len: float,
    hardware_profile_name: str,
) -> float:
    hw = get_hardware_profile(hardware_profile_name)
    flops_per_token = estimate_flops_per_token(model_stats, scenario_type, avg_seq_len)
    if flops_per_token <= 0 or hw.bf16_peak_tflops <= 0:
        return 0.0
    achieved_tflops = (effective_tps_per_device * flops_per_token) / 1e12
    return round(100.0 * achieved_tflops / hw.bf16_peak_tflops, 2)


def make_judge_decision(
    spec: TaskSpec,
    tier: TierSpec,
    gates: dict[str, bool],
    metrics: dict[str, Any],
    best_so_far_primary: float | None = None,
) -> tuple[str, list[str]]:
    """Three-tier funnel decision: Hard Gates -> Feasibility -> Primary Objective.

    Returns:
      decision: "KEEP" | "DISCARD"
      reasons: list of human-readable failure or rejection reasons
    """
    reasons: list[str] = []

    # Tier 1 & Tier 2: Every gate in `gates` must pass
    for gate_name, passed in gates.items():
        if not passed:
            reasons.append(f"Gate failed: {gate_name}")

    if reasons:
        return "DISCARD", reasons

    # Tier 3: Primary Objective comparison against baseline or best_so_far
    primary_key = spec.metrics.primary
    cand_val = float(metrics.get(primary_key, 0.0))
    ref_val = (
        float(best_so_far_primary)
        if best_so_far_primary is not None
        else float(metrics.get(f"baseline_{primary_key}", 0.0))
    )

    if ref_val <= 0:
        return "KEEP", []

    if spec.metrics.direction == "maximize":
        rel_gain = (cand_val - ref_val) / ref_val
    else:
        rel_gain = (ref_val - cand_val) / ref_val

    if rel_gain >= spec.metrics.min_relative_improvement:
        return "KEEP", []

    reasons.append(
        f"Primary metric '{primary_key}' did not improve enough: "
        f"cand={cand_val:.2f}, ref={ref_val:.2f}, rel_gain={rel_gain*100:.2f}% "
        f"< min={spec.metrics.min_relative_improvement*100:.2f}%"
    )
    return "DISCARD", reasons
