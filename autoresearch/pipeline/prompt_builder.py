"""Build compact Lab-Notebook state summaries & Codex prompts from history + profiler reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import TaskSpec, TierSpec


def select_skill_paths(spec: TaskSpec, tier: TierSpec, skills_root: Path) -> list[Path]:
    """Select the Research-Boost SKILL.md plus scenario- and hardware-appropriate reference playbooks."""
    paths: list[Path] = []
    skill_pkg = skills_root / "training-optimizer"
    skill_md = skill_pkg / "SKILL.md"
    if skill_md.exists():
        paths.append(skill_md)

    refs_dir = skill_pkg / "references"

    # Scenario references
    scenario_map = {
        "dense_sft": ["sft_general.md"],
        "hybrid_dense_sft": ["sft_general.md", "hybrid_deltanet.md"],
        "peft_lora": ["sft_general.md", "peft_lora.md"],
        "moe_sft": ["sft_general.md", "moe_dist.md"],
        "long_context_sft": ["sft_general.md", "long_context.md"],
        "dpo": ["sft_general.md", "dpo.md"],
    }
    for fname in scenario_map.get(spec.scenario_type, ["sft_general.md"]):
        cand = refs_dir / fname
        if cand.exists():
            paths.append(cand)
        else:
            # Backwards-compatible fallback for legacy skills/training/ layout
            legacy = skills_root / "training" / fname
            if legacy.exists():
                paths.append(legacy)

    # Hardware backend reference
    hw = tier.hardware_profile.lower()
    hw_fname = "npu_910c.md" if "npu" in hw else "cuda_5090.md"
    hw_p = refs_dir / hw_fname
    if hw_p.exists():
        paths.append(hw_p)
    else:
        legacy_hw = skills_root / "backends" / hw_fname
        if legacy_hw.exists():
            paths.append(legacy_hw)

    return paths


def discover_skill_scripts(skill_paths: list[Path]) -> list[Path]:
    """Discover executable helper scripts bundled alongside SKILL.md."""
    scripts: list[Path] = []
    for sp in skill_paths:
        if sp.name == "SKILL.md":
            sdir = sp.parent / "scripts"
            if sdir.is_dir():
                scripts.extend(sorted(sdir.glob("*.py")))
    return scripts


def _fmt_delta(prev: Any, cur: Any, unit: str = "", pct: bool = False) -> str:
    if prev is None or cur is None:
        return f"`{cur}{unit}`" if cur is not None else "`N/A`"
    try:
        p = float(prev)
        c = float(cur)
    except (TypeError, ValueError):
        return f"`{prev}` → `{cur}`"
    diff = c - p
    sign = "+" if diff >= 0 else ""
    if pct and abs(p) > 1e-12:
        rel = (diff / p) * 100.0
        return f"`{p:.2f}` → `{c:.2f}{unit}` (`{sign}{diff:.2f}{unit}`, `{sign}{rel:.1f}%`)"
    return f"`{p:.4g}` → `{c:.4g}{unit}` (`{sign}{diff:.4g}{unit}`)"


def _inline_diff_preview(diff_path_str: str | None, max_lines: int = 60, max_chars: int = 3200) -> str:
    if not diff_path_str:
        return ""
    p = Path(diff_path_str)
    if not p.exists():
        return ""
    text = p.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return ""
    lines = text.splitlines()
    truncated = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    preview = "\n".join(lines)
    if len(preview) > max_chars:
        preview = preview[:max_chars].rstrip()
        truncated = True
    if truncated:
        preview += f"\n... (truncated; read full diff at `{diff_path_str}`)"
    return preview


def _first_meaningful_line(text: str, max_len: int = 100) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s:
            return s[:max_len].replace("|", "/")
    return ""


def render_state_summary(
    iteration: int,
    spec: TaskSpec,
    tier: TierSpec,
    best_commit: str,
    best_report: dict[str, Any] | None,
    history: list[dict[str, Any]],
    latest_profile_md: str,
    skill_paths: list[Path],
    workspace_rel: str,
) -> str:
    """Create a Lab-Notebook Markdown briefing with both KEEP deltas and DISCARD post-mortems."""
    primary_key = spec.metrics.primary
    lines: list[str] = [
        f"# AutoResearch Iteration {iteration:03d} — Lab Notebook & State Briefing",
        "",
        "## Task & Hardware Constraints",
        f"- **Task**: `{spec.task_id}` ({spec.title})",
        f"- **Tier**: `{tier.name}` (Track: `{tier.track}`) | Hardware: `{tier.hardware_profile}` × {tier.num_devices} device(s)",
        f"- **Model**: `{tier.model_name_or_path}` | `max_seq_len={tier.max_seq_len}` | `global_batch_size={tier.global_batch_size}` (fixed; `micro_batch_size` / `grad_accum` / VRAM usage up to budget are free to optimize)",
        f"- **Precision Contract (LOCKED — Plan A)**: compute=`{tier.precision}`, master_weight=`{tier.master_weight_dtype}`, optimizer_state=`{tier.optimizer_state_dtype}`, policy=`{tier.precision_policy}` (no silent precision downgrade permitted)",
        f"- **Primary Metric**: `{primary_key}` ({spec.metrics.direction}, min gain >= {spec.metrics.min_relative_improvement*100:.1f}%)",
        f"- **Hard Budgets**: `peak_mem_reserved_gb <= {tier.vram_budget_gb} GB`, "
        f"`peak_host_ram_gb <= {tier.host_ram_budget_gb} GB`, `cpu_cores <= {tier.cpu_cores_budget}`, "
        f"`startup_and_warmup_sec <= {tier.max_startup_sec}s`",
        f"- **Writable Directory ONLY**: `{workspace_rel}`",
        f"- **Current Best Commit**: `{best_commit[:10]}`",
        "",
        "## Current Best vs Baseline",
    ]

    if best_report:
        m = best_report.get("metrics", {})
        lines.extend(
            [
                f"- **Best `{primary_key}`**: `{m.get(primary_key, 'N/A')}` "
                f"(Baseline: `{m.get('baseline_' + primary_key, 'N/A')}`, Speedup: `{m.get('speedup', 'N/A')}x`)",
                f"- **MFU**: `{m.get('mfu_pct', 'N/A')}%` | **Peak VRAM (reserved/alloc)**: "
                f"`{m.get('peak_mem_reserved_gb', 'N/A')} / {m.get('peak_mem_allocated_gb', 'N/A')} GB` "
                f"(Budget: `{tier.vram_budget_gb} GB`)",
                f"- **Eval Probe Loss**: `{m.get('eval_probe_loss', 'N/A')}` "
                f"(Baseline: `{m.get('baseline_eval_probe_loss', 'N/A')}`)",
            ]
        )
    else:
        lines.append("- No valid benchmark report yet (bootstrapping v0).")

    # --- Previous Iteration Detailed Feedback (KEEP delta OR DISCARD post-mortem) ---
    if len(history) >= 2:
        prev = history[-1]
        prev_iter = prev.get("iteration", iteration - 1)
        prev_dec = prev.get("decision", "UNKNOWN")
        prev_m = prev.get("metrics", {})
        before_m = prev.get("prev_best_metrics", {})
        agent_summary = (prev.get("agent_summary") or prev.get("agent_tail") or "").strip()
        changed_files = prev.get("changed_files") or []
        diff_path = prev.get("diff_path")

        lines.append("")
        if prev_dec == "KEEP":
            lines.extend(
                [
                    f"## Previous Iteration Outcome (Iter {prev_iter:03d}): KEEP",
                    f"- **Commit**: `{str(prev.get('commit', ''))[:10]}` | **Files Changed**: `{', '.join(changed_files) or prev.get('summary', '')}`",
                ]
            )
            if diff_path:
                lines.append(f"- **Saved Patch**: `{diff_path}` (already applied in `{workspace_rel}`; do not accidentally undo this win)")
            if agent_summary:
                lines.append("- **Hypothesis & Summary**:")
                for sline in agent_summary.splitlines():
                    if sline.strip():
                        lines.append(f"  > {sline.strip()}")
            lines.extend(
                [
                    "- **Measured Impact (Before → After)**:",
                    f"  - `{primary_key}`: {_fmt_delta(before_m.get(primary_key), prev_m.get(primary_key), pct=True)}",
                    f"  - `peak_mem_reserved_gb`: {_fmt_delta(before_m.get('peak_mem_reserved_gb'), prev_m.get('peak_mem_reserved_gb'), unit=' GB')}",
                    f"  - `mfu_pct`: {_fmt_delta(before_m.get('mfu_pct'), prev_m.get('mfu_pct'), unit='%')}",
                    f"  - `eval_probe_loss`: {_fmt_delta(before_m.get('eval_probe_loss'), prev_m.get('eval_probe_loss'))}",
                    "- **Next Step**: Build on top of this commit and attack the new top bottleneck in the updated Profiler below.",
                ]
            )
        else:
            lines.extend(
                [
                    f"## Previous Iteration Outcome (Iter {prev_iter:03d}): {prev_dec} (Reverted — Post-Mortem)",
                    f"- **Files Attempted**: `{', '.join(changed_files) or prev.get('summary', '')}` (workspace has been reset to `{best_commit[:10]}`)",
                ]
            )
            if agent_summary:
                lines.append("- **Attempted Hypothesis**:")
                for sline in agent_summary.splitlines():
                    if sline.strip():
                        lines.append(f"  > {sline.strip()}")
            failed_gates = prev.get("failed_gates") or [
                k for k, v in prev.get("gates", {}).items() if v is False
            ]
            if failed_gates:
                lines.append(f"- **Failed Gates**: `{', '.join(failed_gates)}`")
            reasons = prev.get("failure_reasons") or []
            if reasons:
                lines.append("- **Full Failure Reasons**:")
                for r in reasons:
                    lines.append(f"  - {r}")
            if prev_m:
                lines.append(
                    f"- **Candidate Metrics Before Rollback**: `{primary_key}={prev_m.get(primary_key, 'N/A')}`, "
                    f"`speedup={prev_m.get('speedup', 'N/A')}x`, "
                    f"`peak_mem_reserved_gb={prev_m.get('peak_mem_reserved_gb', 'N/A')} GB`, "
                    f"`eval_probe_loss={prev_m.get('eval_probe_loss', 'N/A')}`"
                )
            cand_prof = prev.get("profiler_summary_path")
            if cand_prof and Path(cand_prof).exists():
                lines.append(f"- **Candidate Profiler Summary**: `{cand_prof}` (inspect to see why candidate regressed)")
            if diff_path:
                lines.append(f"- **Reverted Patch File**: `{diff_path}`")
                preview = _inline_diff_preview(diff_path)
                if preview:
                    lines.extend(["```diff", preview, "```"])
            err_tail = (prev.get("error_log_tail") or "").strip()
            err_path = prev.get("error_log_path")
            if err_tail:
                header = f"- **Execution Log Tail** (`{err_path}`):" if err_path else "- **Execution Log Tail**:"
                lines.extend([header, "```text", err_tail, "```"])
            lines.append(
                "- **Diagnosis Guidance**: Use the failure reasons, log tail, and reverted diff above to attribute the root cause. "
                "Either fix the bug and complete the coupled optimization cleanly, or split/pivot to a higher-impact bottleneck."
            )

    lines.extend(["", "## Recent Experiment History (Last 10 Runs)"])
    if history:
        lines.append("| Iter | Decision | Primary TPS | Speedup | VRAM (GB) | Eval Loss | Hypothesis / Failure |")
        lines.append("| ---: | :--- | ---: | ---: | ---: | ---: | :--- |")
        for rec in history[-10:]:
            m = rec.get("metrics", {})
            hyp = _first_meaningful_line(rec.get("agent_summary", ""), max_len=85)
            reason = "; ".join(rec.get("failure_reasons", []))[:95].replace("|", "/")
            if rec.get("decision") == "KEEP":
                note = hyp or rec.get("summary", "")[:90].replace("|", "/")
            elif rec.get("decision") == "KEEP_V0":
                note = "Initial v0 baseline"
            else:
                note = f"{hyp} -> {reason}" if (hyp and reason) else (reason or hyp or rec.get("summary", "")[:90])
                note = note[:120].replace("|", "/")
            lines.append(
                f"| {rec['iteration']:03d} | {rec['decision']} | "
                f"{m.get(primary_key, '-')} | {m.get('speedup', '-')} | "
                f"{m.get('peak_mem_reserved_gb', '-')} | {m.get('eval_probe_loss', '-')} | {note} |"
            )
    else:
        lines.append("- None yet.")

    lines.extend(["", "## Optimization Skill & Domain References (Read Before Editing)"])
    for sp in skill_paths:
        lines.append(f"- `{sp}`")

    skill_scripts = discover_skill_scripts(skill_paths)
    if skill_scripts:
        lines.extend(["", "## Executable Diagnostic & Pre-Flight Tools (Run Inside Turn)"])
        for sc in skill_scripts:
            lines.append(f"- `{sc}`")

    lines.extend(["", "## Latest Best Profiler Hotspots", latest_profile_md.strip() or "(No profiler trace yet)"])
    return "\n".join(lines) + "\n"


def build_codex_prompt(state_summary_path: Path, problem_md_path: Path, workspace_rel: str) -> str:
    return (
        f"You are running an optimization iteration of LLaMA-Factory AutoResearch.\n"
        f"1. Read `AGENTS.md`, `{problem_md_path}`, and `{state_summary_path}` (including Previous Iteration Outcome & Profiler Hotspots).\n"
        f"2. Follow the Research-Boost workflow in the listed `SKILL.md` and consult the matched domain references for the largest remaining bottleneck.\n"
        f"   - Use the bundled diagnostic scripts (`vram_ledger.py`) before changing offload/parallelism/mbs so you calculate VRAM headroom accurately.\n"
        f"3. Inspect `{workspace_rel}` and implement a mathematically equivalent, high-impact optimization:\n"
        f"   - Choose the right scope for the bottleneck: when a major bottleneck requires coupled changes across multiple files "
        f"(e.g., 3D stacked experts + Grouped GEMM + removing CPU offload, or Sequence Packing + varlen attention + loss alignment), "
        f"implement the complete coherent optimization in this turn instead of splitting coupled steps into regressive half-steps.\n"
        f"   - If the previous iteration was DISCARDed, read its Post-Mortem (reverted diff, full failure reasons, error log tail) to diagnose and fix or pivot.\n"
        f"   - If the previous iteration was KEEP, build on it without undoing its speedup.\n"
        f"   - Keep `global_batch_size` and optimizer/LR math strictly intact; `micro_batch_size`, `grad_accum`, checkpointing, and VRAM usage up to the stated budget are free to trade for speed.\n"
        f"4. Run fast local pre-flight checks BEFORE finishing: `python3 -m compileall -q {workspace_rel}`, plus `equiv_check.py` and `microbench_layer.py` (when modifying `model.py`) to catch numerical bugs, missing HF export keys, or slowdowns in seconds. Do NOT run full multi-step benchmarks or git commands.\n"
        f"5. You may freely create new helper/kernel modules or subdirectories inside `{workspace_rel}` (keep `{workspace_rel}/train.py` as entrypoint), but do NOT touch any file outside `{workspace_rel}`.\n"
        f"6. End with a concise 3-line summary: Hypothesis, Files Changed, Expected Gain.\n"
    )
