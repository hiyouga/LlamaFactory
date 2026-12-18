"""Outer AutoResearch state machine driving Codex CLI (`codex exec`) + Frozen Judge.

Architecture:
  Outer Runner (this file) owns:
    - Git best_commit tracking, workspace-only whitelist enforcement, and automatic rollback
    - Experiment history (`experiment_log.jsonl`) and live leaderboard (`progress.md`)
    - Calling Codex CLI for 1 atomic hypothesis per iteration
    - Calling Frozen Judge (`evaluate_workspace`) in an isolated pass
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from autoresearch.harness.evaluate import evaluate_workspace
from autoresearch.harness.local_judge import bootstrap_local_v0_reference
from autoresearch.harness.task_spec import load_task_spec
from autoresearch.pipeline.git_guard import GitWorkspaceGuard
from autoresearch.pipeline.prompt_builder import (
    build_codex_prompt,
    render_state_summary,
    select_skill_paths,
)


EvaluatorFn = Callable[[Path, int, float | None], dict[str, Any]]
AgentInvokerFn = Callable[[str, Path, Path], tuple[int, str]]


@dataclass
class RunnerConfig:
    repo_root: Path
    task_path: Path
    tier_name: str
    workspace_dir: Path
    runs_dir: Path
    max_iters: int | None = None
    time_budget_min: float = 120.0
    codex_cmd: str = "codex exec --sandbox workspace-write -"
    agent_timeout_sec: int = 1200
    frozen_data_dir: Path | None = None
    golden_dir: Path | None = None
    skills_root: Path | None = None
    # Harbor container inner-loop self-reference mode (when hidden tests/ & eval_probe are not mounted)
    local_self_ref: bool = False
    init_model_dir: Path | None = None
    train_data_jsonl: Path | None = None


def default_codex_invoker(cmd_str: str, timeout_sec: int) -> AgentInvokerFn:
    """Invoke Codex CLI non-interactively by piping the prompt to stdin."""

    def _invoke(prompt: str, repo_root: Path, log_path: Path) -> tuple[int, str]:
        cmd = shlex.split(cmd_str)
        try:
            proc = subprocess.run(
                cmd,
                input=prompt,
                cwd=str(repo_root),
                text=True,
                capture_output=True,
                timeout=timeout_sec,
            )
            combined = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
            log_path.write_text(combined, encoding="utf-8")
            return proc.returncode, combined
        except subprocess.TimeoutExpired as exc:
            msg = f"[RUNNER] Agent command timed out after {timeout_sec}s\n"
            log_path.write_text(msg, encoding="utf-8")
            return 124, msg
        except FileNotFoundError as exc:
            msg = f"[RUNNER] Agent executable not found: {exc}\n"
            log_path.write_text(msg, encoding="utf-8")
            return 127, msg

    return _invoke


def _write_progress_md(
    progress_path: Path,
    task_id: str,
    tier_name: str,
    primary_metric: str,
    history: list[dict[str, Any]],
    best_commit: str,
    best_primary: float | None,
) -> None:
    lines = [
        f"# AutoResearch Progress — `{task_id}` (`{tier_name}`)",
        "",
        f"- **Best Commit**: `{best_commit[:10]}`",
        f"- **Best `{primary_metric}`**: `{best_primary}`",
        "",
        "| Iter | Decision | Commit | Primary TPS | Speedup | MFU (%) | Peak VRAM (GB) | Eval Loss | Notes |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for rec in history:
        m = rec.get("metrics", {})
        hyp = (rec.get("agent_summary") or "").splitlines()[0].strip() if rec.get("agent_summary") else ""
        note_src = (
            hyp
            if rec.get("decision") == "KEEP" and hyp
            else ("; ".join(rec.get("failure_reasons", [])) or hyp or rec.get("summary", ""))
        )
        note = note_src.replace("|", "/")[:95]
        lines.append(
            f"| {rec['iteration']:03d} | **{rec['decision']}** | `{rec.get('commit', '-')[:8]}` | "
            f"{m.get(primary_metric, '-')} | {m.get('speedup', '-')} | {m.get('mfu_pct', '-')} | "
            f"{m.get('peak_mem_reserved_gb', '-')} | {m.get('eval_probe_loss', '-')} | "
            f"{note} |"
        )
    progress_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_agent_summary(agent_out: str, max_lines: int = 6, max_chars: int = 600) -> str:
    """Extract Codex's final concise Hypothesis/Files/Gain summary, preferring stdout over stderr."""
    if not agent_out:
        return ""
    stdout_part = agent_out.split("\n--- STDERR ---\n", 1)[0].strip()
    source = stdout_part if stdout_part else agent_out
    raw_lines = [ln.strip() for ln in source.splitlines() if ln.strip()]
    # Drop trailing Codex CLI metadata lines like "tokens used" and "28,127"
    while raw_lines:
        last = raw_lines[-1]
        if last.lower() in {"tokens used", "codex"} or last.replace(",", "").isdigit():
            raw_lines.pop()
        else:
            break
    if not raw_lines:
        return ""
    start_idx = max(0, len(raw_lines) - max_lines)
    for idx in range(len(raw_lines) - 1, max(-1, len(raw_lines) - 15), -1):
        if raw_lines[idx].lower().startswith(("hypothesis", "- hypothesis", "1. hypothesis", "**hypothesis")):
            start_idx = idx
            break
    selected = raw_lines[start_idx : start_idx + max_lines]
    summary = "\n".join(selected)
    if len(summary) > max_chars:
        summary = summary[:max_chars].rstrip() + "..."
    return summary


def _collect_failure_log_tail(
    iter_dir: Path,
    gates: dict[str, Any],
    max_lines: int = 40,
    max_chars: int = 3500,
) -> tuple[str | None, str]:
    """Return (log_path_str, tail_text) from the relevant Stage A / Stage B train.log on failure."""
    stage_b_log = iter_dir / "stage_b" / "train.log"
    stage_a_log = iter_dir / "stage_a" / "train.log"

    stage_a_failed = any(
        gates.get(k) is False
        for k in ("stage_a_loss_align", "stage_a_delta_w_align", "stage_a_scenario_valid")
    )
    candidates = [stage_a_log, stage_b_log] if (stage_a_failed and not stage_b_log.exists()) else [stage_b_log, stage_a_log]

    for log_p in candidates:
        if log_p.exists():
            try:
                text = log_p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                continue
            tail = "\n".join(lines[-max_lines:])
            if len(tail) > max_chars:
                tail = "... (truncated)\n" + tail[-max_chars:]
            return str(log_p), tail
    return None, ""


def run_autoresearch_loop(
    cfg: RunnerConfig,
    evaluator_fn: EvaluatorFn | None = None,
    agent_invoker: AgentInvokerFn | None = None,
) -> dict[str, Any]:
    """Execute v0 baseline evaluation followed by N Codex optimization iterations."""
    spec = load_task_spec(cfg.task_path)
    tier = spec.get_tier(cfg.tier_name)
    cfg.runs_dir.mkdir(parents=True, exist_ok=True)

    runs_rel = (
        cfg.runs_dir.resolve().relative_to(cfg.repo_root.resolve()).as_posix()
        if cfg.runs_dir.resolve().is_relative_to(cfg.repo_root.resolve())
        else "runs"
    )
    guard = GitWorkspaceGuard(
        repo_root=cfg.repo_root,
        workspace_dir=cfg.workspace_dir,
        ignored_prefixes=(runs_rel,),
    )
    skills_root = cfg.skills_root or (cfg.task_path.resolve().parents[3] / "skills")
    skill_paths = select_skill_paths(spec, tier, skills_root)
    problem_md = cfg.task_path.resolve().parent / "PROBLEM.md"

    local_data_dir = cfg.frozen_data_dir
    local_golden_dir = cfg.golden_dir
    v0_precomputed_report: dict[str, Any] | None = None

    if evaluator_fn is None:
        if cfg.local_self_ref:
            if cfg.init_model_dir is None or cfg.train_data_jsonl is None:
                raise ValueError("local_self_ref=True requires --init-model-dir and --train-data-jsonl")
            local_data_dir, local_golden_dir, v0_precomputed_report = bootstrap_local_v0_reference(
                task_path=cfg.task_path,
                tier_name=cfg.tier_name,
                workspace_dir=cfg.workspace_dir,
                init_model_dir=cfg.init_model_dir,
                train_data_jsonl=cfg.train_data_jsonl,
                local_ref_dir=cfg.runs_dir / "local_v0_ref",
            )

        def _default_eval(iter_dir: Path, iter_num: int, best_primary: float | None) -> dict[str, Any]:
            if iter_num == 0 and v0_precomputed_report is not None:
                return v0_precomputed_report
            return evaluate_workspace(
                task_path=cfg.task_path,
                tier_name=cfg.tier_name,
                workspace_dir=cfg.workspace_dir,
                output_dir=iter_dir,
                frozen_data_dir=local_data_dir,
                golden_dir=local_golden_dir,
                best_so_far_primary=best_primary,
                skip_eval_probe=cfg.local_self_ref,
            )
        evaluator_fn = _default_eval

    if agent_invoker is None:
        agent_invoker = default_codex_invoker(cfg.codex_cmd, cfg.agent_timeout_sec)

    best_commit = guard.head_commit()
    best_report: dict[str, Any] | None = None
    best_primary: float | None = None
    latest_profile_md = ""
    history: list[dict[str, Any]] = []
    log_jsonl = cfg.runs_dir / "experiment_log.jsonl"
    progress_md = cfg.runs_dir / "progress.md"
    start_ts = time.monotonic()

    def _record_iteration(entry: dict[str, Any]) -> None:
        history.append(entry)
        with log_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        _write_progress_md(
            progress_md,
            spec.task_id,
            tier.name,
            spec.metrics.primary,
            history,
            best_commit,
            best_primary,
        )

    # --- Iteration 0: Evaluate initial v0 scaffold to establish starting metrics & profiler trace ---
    iter0_dir = cfg.runs_dir / "iter_000_v0"
    iter0_dir.mkdir(parents=True, exist_ok=True)
    v0_report = evaluator_fn(iter0_dir, 0, None)
    v0_passed_gates = all(v0_report.get("gates", {}).values())
    if v0_passed_gates:
        best_report = v0_report
        val = v0_report.get("metrics", {}).get(spec.metrics.primary)
        if val is not None:
            best_primary = float(val)
        (cfg.runs_dir / "best_report.json").write_text(json.dumps(v0_report, indent=2), encoding="utf-8")
    prof_p = v0_report.get("profiler_summary_path")
    if prof_p and Path(prof_p).exists():
        latest_profile_md = Path(prof_p).read_text(encoding="utf-8")

    _record_iteration(
        {
            "iteration": 0,
            "decision": "KEEP_V0" if v0_passed_gates else "V0_FAILED_GATES",
            "commit": best_commit,
            "metrics": v0_report.get("metrics", {}),
            "gates": v0_report.get("gates", {}),
            "failure_reasons": v0_report.get("failure_reasons", []),
            "summary": "Initial v0 standalone scaffold evaluation",
        }
    )

    # --- Optimization Loop: bounded by time_budget_min (and optional max_iters cap if > 0) ---
    ws_rel = guard.workspace_prefix.rstrip("/")
    it = 0
    stop_reason = "time_budget_reached"
    while True:
        elapsed_min = (time.monotonic() - start_ts) / 60.0
        if elapsed_min >= cfg.time_budget_min:
            stop_reason = "time_budget_reached"
            break
        if cfg.max_iters is not None and cfg.max_iters > 0 and it >= cfg.max_iters:
            stop_reason = "max_iters_reached"
            break
        it += 1

        iter_dir = cfg.runs_dir / f"iter_{it:03d}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        # 1. Render state briefing & invoke Codex CLI
        summary_text = render_state_summary(
            iteration=it,
            spec=spec,
            tier=tier,
            best_commit=best_commit,
            best_report=best_report,
            history=history,
            latest_profile_md=latest_profile_md,
            skill_paths=skill_paths,
            workspace_rel=ws_rel,
        )
        summary_path = iter_dir / "state_summary.md"
        summary_path.write_text(summary_text, encoding="utf-8")

        prompt = build_codex_prompt(summary_path, problem_md, ws_rel)
        rc, agent_out = agent_invoker(prompt, cfg.repo_root, iter_dir / "agent.log")
        agent_summary = _extract_agent_summary(agent_out)

        # 2. Strict Git Whitelist Check (Anti-Hack L1)
        ok_scope, ws_changed, unauthorized = guard.check_only_workspace_modified()
        if not ok_scope:
            guard.rollback_to(best_commit, extra_clean_paths=unauthorized)
            _record_iteration(
                {
                    "iteration": it,
                    "decision": "DISCARD",
                    "commit": best_commit,
                    "metrics": {},
                    "gates": {"git_whitelist": False},
                    "failed_gates": ["git_whitelist"],
                    "failure_reasons": [f"UNAUTHORIZED_EDIT outside {ws_rel}: {unauthorized[:5]}"],
                    "summary": "Rolled back unauthorized file edits",
                    "agent_summary": agent_summary,
                    "changed_files": ws_changed,
                }
            )
            continue

        if rc != 0:
            candidate_diff_path = iter_dir / "candidate.diff"
            patch_text = guard.diff_patch()
            if patch_text:
                candidate_diff_path.write_text(patch_text, encoding="utf-8")
            guard.rollback_to(best_commit)
            agent_err_tail = "\n".join(agent_out.strip().splitlines()[-30:]) if agent_out.strip() else ""
            _record_iteration(
                {
                    "iteration": it,
                    "decision": "DISCARD",
                    "commit": best_commit,
                    "metrics": {},
                    "gates": {"agent_exec": False},
                    "failed_gates": ["agent_exec"],
                    "failure_reasons": [f"Agent exited with return code {rc}"],
                    "summary": "Agent command failed",
                    "agent_summary": agent_summary,
                    "changed_files": ws_changed,
                    "diff_path": str(candidate_diff_path) if patch_text else None,
                    "error_log_path": str(iter_dir / "agent.log"),
                    "error_log_tail": agent_err_tail,
                }
            )
            continue

        if not ws_changed:
            _record_iteration(
                {
                    "iteration": it,
                    "decision": "DISCARD",
                    "commit": best_commit,
                    "metrics": {},
                    "gates": {"workspace_changed": False},
                    "failed_gates": ["workspace_changed"],
                    "failure_reasons": ["NO_CHANGES in workspace/"],
                    "summary": "Agent made no edits",
                    "agent_summary": agent_summary,
                    "changed_files": [],
                }
            )
            continue

        diff_brief = guard.diff_stat().replace("\n", " | ")[:160]
        candidate_diff_path = iter_dir / "candidate.diff"
        patch_text = guard.diff_patch()
        candidate_diff_path.write_text(patch_text, encoding="utf-8")
        prev_best_metrics = dict(best_report.get("metrics", {})) if best_report else {}

        # 3. Run Frozen Judge
        report = evaluator_fn(iter_dir, it, best_primary)
        decision = report.get("decision", "DISCARD")
        gates = report.get("gates", {})
        failed_gates = [k for k, v in gates.items() if v is False]

        # 4. Commit or Rollback (preserving full post-mortem artifacts on DISCARD)
        err_log_path: str | None = None
        err_log_tail = ""
        if decision == "KEEP":
            new_primary = float(report["metrics"].get(spec.metrics.primary, 0.0))
            commit_msg = (
                f"autoresearch(iter {it:03d}): {spec.metrics.primary}={new_primary:.2f} "
                f"(speedup={report['metrics'].get('speedup', 'n/a')}x)"
            )
            best_commit = guard.commit_workspace(commit_msg)
            best_report = report
            best_primary = new_primary
            (cfg.runs_dir / "best_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            p_path = report.get("profiler_summary_path")
            if p_path and Path(p_path).exists():
                latest_profile_md = Path(p_path).read_text(encoding="utf-8")
        else:
            if failed_gates:
                err_log_path, err_log_tail = _collect_failure_log_tail(iter_dir, gates)
            guard.rollback_to(best_commit)

        _record_iteration(
            {
                "iteration": it,
                "decision": decision,
                "commit": best_commit if decision == "KEEP" else "reverted",
                "metrics": report.get("metrics", {}),
                "prev_best_metrics": prev_best_metrics,
                "gates": gates,
                "failed_gates": failed_gates,
                "failure_reasons": report.get("failure_reasons", []),
                "summary": diff_brief or f"Edited {', '.join(ws_changed[:3])}",
                "agent_summary": agent_summary,
                "changed_files": ws_changed,
                "diff_path": str(candidate_diff_path),
                "profiler_summary_path": report.get("profiler_summary_path"),
                "error_log_path": err_log_path,
                "error_log_tail": err_log_tail,
                "agent_tail": agent_out.strip().splitlines()[-1][:140] if agent_out.strip() else "",
            }
        )

    return {
        "task_id": spec.task_id,
        "tier": tier.name,
        "best_commit": best_commit,
        "best_primary": best_primary,
        "iterations_completed": len(history) - 1,
        "elapsed_min": round((time.monotonic() - start_ts) / 60.0, 2),
        "stop_reason": stop_reason,
        "best_report": best_report,
    }


def init_workspace_from_template(template_dir: Path, workspace_dir: Path, force: bool = False) -> None:
    if workspace_dir.exists() and any(workspace_dir.iterdir()) and not force:
        raise FileExistsError(f"Workspace {workspace_dir} already exists and is non-empty. Pass --force-init to overwrite.")
    workspace_dir.mkdir(parents=True, exist_ok=True)
    for src in template_dir.glob("*.py"):
        shutil.copy2(src, workspace_dir / src.name)


def main() -> None:
    p = argparse.ArgumentParser(description="LLaMA-Factory AutoResearch Outer Runner (Codex CLI)")
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--runs-dir", type=Path, default=Path("runs/latest"))
    p.add_argument(
        "--max-iters",
        type=int,
        default=0,
        help="Optional iteration cap (0 = unlimited, stop purely by --time-budget-min).",
    )
    p.add_argument("--time-budget-min", type=float, default=120.0)
    p.add_argument("--codex-cmd", type=str, default="codex exec --sandbox workspace-write -")
    p.add_argument("--agent-timeout-sec", type=int, default=1200)
    p.add_argument("--frozen-data-dir", type=Path, default=None)
    p.add_argument("--golden-dir", type=Path, default=None)
    p.add_argument("--local-self-ref", action="store_true")
    p.add_argument("--init-model-dir", type=Path, default=None)
    p.add_argument("--train-data-jsonl", type=Path, default=None)
    p.add_argument("--init-from-template", type=Path, default=None)
    p.add_argument("--force-init", action="store_true")
    args = p.parse_args()

    if args.init_from_template is not None:
        init_workspace_from_template(args.init_from_template, args.workspace, force=args.force_init)
        init_guard = GitWorkspaceGuard(repo_root=args.repo_root.resolve(), workspace_dir=args.workspace.resolve())
        ok_init, ws_changed, _ = init_guard.check_only_workspace_modified()
        if ok_init and ws_changed:
            init_guard.commit_workspace(f"autoresearch(v0): initialize workspace from {args.init_from_template.name}")

    cfg = RunnerConfig(
        repo_root=args.repo_root.resolve(),
        task_path=args.task.resolve(),
        tier_name=args.tier,
        workspace_dir=args.workspace.resolve(),
        runs_dir=args.runs_dir.resolve(),
        max_iters=args.max_iters if args.max_iters and args.max_iters > 0 else None,
        time_budget_min=args.time_budget_min,
        codex_cmd=args.codex_cmd,
        agent_timeout_sec=args.agent_timeout_sec,
        frozen_data_dir=args.frozen_data_dir,
        golden_dir=args.golden_dir,
        local_self_ref=args.local_self_ref,
        init_model_dir=args.init_model_dir,
        train_data_jsonl=args.train_data_jsonl,
    )
    result = run_autoresearch_loop(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
