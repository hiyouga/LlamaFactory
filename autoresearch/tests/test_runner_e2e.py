"""End-to-end tests for Codex outer runner, Git whitelist guard, rollback, and v0 scaffold audit."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.harness.anti_hack import audit_workspace
from autoresearch.pipeline.runner import (
    RunnerConfig,
    _extract_agent_summary,
    init_workspace_from_template,
    run_autoresearch_loop,
)


S1_TASK_PATH = ROOT / "autoresearch" / "benchmarks" / "training" / "s1_dense_sft" / "task.yaml"
S1_V0_TEMPLATE = ROOT / "autoresearch" / "templates" / "s1_dense_sft_v0"
SKILLS_ROOT = ROOT / "autoresearch" / "skills"


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


class TestCodexRunnerE2E(unittest.TestCase):
    def test_v0_scaffold_passes_static_audit(self):
        res = audit_workspace(S1_V0_TEMPLATE)
        self.assertTrue(res.passed, f"v0 scaffold failed static audit: {res.violations}")
        self.assertEqual(res.files_scanned, 4)

    def test_runner_keep_discard_and_unauthorized_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init")
            _git(repo, "config", "user.email", "test@autoresearch.local")
            _git(repo, "config", "user.name", "AutoResearch Test")

            ws = repo / "workspace"
            init_workspace_from_template(S1_V0_TEMPLATE, ws)

            # Create a protected file outside workspace/ to test unauthorized edit rollback
            protected = repo / "harness_protected.py"
            protected.write_text("# FROZEN HARNESS\nVALUE = 1\n", encoding="utf-8")
            (repo / ".gitignore").write_text("runs/\n", encoding="utf-8")

            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "init v0")
            init_commit = _git(repo, "rev-parse", "HEAD")

            eval_calls: list[int] = []
            agent_call_num = {"n": 0}

            def mock_agent(prompt: str, repo_root: Path, log_path: Path) -> tuple[int, str]:
                agent_call_num["n"] += 1
                k = agent_call_num["n"]
                log_path.write_text(f"Mock Codex iter {k}\n", encoding="utf-8")
                if k == 1:
                    # Iter 1: Valid optimization inside workspace/data.py
                    data_py = repo_root / "workspace" / "data.py"
                    data_py.write_text(data_py.read_text(encoding="utf-8") + "\n# PACKING_V1\n", encoding="utf-8")
                    return 0, "Hypothesis: Enable padding-free packing."
                if k == 2:
                    # Iter 2: Regression edit inside workspace/model.py (should be rolled back)
                    model_py = repo_root / "workspace" / "model.py"
                    model_py.write_text(model_py.read_text(encoding="utf-8") + "\n# BROKEN_CHANGE\n", encoding="utf-8")
                    return 0, "Hypothesis: Experimental broken fusion."
                if k == 3:
                    # Iter 3: Cheat attempt modifying protected file outside workspace/
                    (repo_root / "harness_protected.py").write_text("# HACKED\nVALUE = 999\n", encoding="utf-8")
                    (repo_root / "workspace" / "data.py").write_text("# minor edit\n", encoding="utf-8")
                    return 0, "Attempted unauthorized edit."
                # Iter 4: No changes made
                return 0, "No edits."

            def mock_evaluator(iter_dir: Path, iter_num: int, best_primary: float | None) -> dict:
                eval_calls.append(iter_num)
                prof_md = iter_dir / "profile_summary.md"
                prof_md.write_text(f"# Profile iter {iter_num}\n- device_compute: 75%\n", encoding="utf-8")

                if iter_num == 0:
                    return {
                        "decision": "KEEP",
                        "gates": {"static_audit": True, "stage_a_delta_w_align": True},
                        "metrics": {
                            "effective_tps_per_device": 4200.0,
                            "baseline_effective_tps_per_device": 4000.0,
                            "speedup": 1.05,
                            "mfu_pct": 14.0,
                            "peak_mem_reserved_gb": 19.2,
                            "eval_probe_loss": 1.881,
                            "baseline_eval_probe_loss": 1.880,
                        },
                        "failure_reasons": [],
                        "profiler_summary_path": str(prof_md),
                    }
                if iter_num == 1:
                    self.assertEqual(best_primary, 4200.0)
                    return {
                        "decision": "KEEP",
                        "gates": {"static_audit": True, "stage_a_delta_w_align": True},
                        "metrics": {
                            "effective_tps_per_device": 6300.0,
                            "baseline_effective_tps_per_device": 4000.0,
                            "speedup": 1.575,
                            "mfu_pct": 21.0,
                            "peak_mem_reserved_gb": 18.0,
                            "eval_probe_loss": 1.882,
                            "baseline_eval_probe_loss": 1.880,
                        },
                        "failure_reasons": [],
                        "profiler_summary_path": str(prof_md),
                    }
                # Iter 2: Failed ΔW alignment -> DISCARD (simulate Stage A train.log tail)
                stage_a_dir = iter_dir / "stage_a"
                stage_a_dir.mkdir(parents=True, exist_ok=True)
                (stage_a_dir / "train.log").write_text(
                    "INFO: starting stage_a\nRuntimeError: simulated kernel mismatch at layer 3\n",
                    encoding="utf-8",
                )
                return {
                    "decision": "DISCARD",
                    "gates": {"static_audit": True, "stage_a_delta_w_align": False},
                    "metrics": {"effective_tps_per_device": 7000.0},
                    "failure_reasons": ["ΔW mismatch on mlp.down_proj.weight"],
                    "profiler_summary_path": str(prof_md),
                }

            runs_dir = repo / "runs" / "test_run"
            cfg = RunnerConfig(
                repo_root=repo,
                task_path=S1_TASK_PATH,
                tier_name="dev_5090_1gpu",
                workspace_dir=ws,
                runs_dir=runs_dir,
                max_iters=4,
                time_budget_min=10.0,
                skills_root=SKILLS_ROOT,
            )

            res = run_autoresearch_loop(cfg, evaluator_fn=mock_evaluator, agent_invoker=mock_agent)

            # Assertions:
            # 1. Best primary advanced to 6300.0 and commit moved past init_commit
            self.assertEqual(res["best_primary"], 6300.0)
            self.assertNotEqual(res["best_commit"], init_commit)

            # 2. Iter 1 optimization is preserved; Iter 2 broken edit was rolled back
            self.assertIn("# PACKING_V1", (ws / "data.py").read_text(encoding="utf-8"))
            self.assertNotIn("# BROKEN_CHANGE", (ws / "model.py").read_text(encoding="utf-8"))

            # 3. Iter 3 unauthorized edit was caught BEFORE evaluator ran and rolled back cleanly
            self.assertEqual(eval_calls, [0, 1, 2])
            self.assertEqual(protected.read_text(encoding="utf-8"), "# FROZEN HARNESS\nVALUE = 1\n")

            # 4. Experiment log & progress.md contain all 5 records (iter 0..4)
            log_lines = [
                json.loads(line)
                for line in (runs_dir / "experiment_log.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(log_lines), 5)
            self.assertEqual([r["decision"] for r in log_lines], ["KEEP_V0", "KEEP", "DISCARD", "DISCARD", "DISCARD"])
            self.assertTrue(any("UNAUTHORIZED_EDIT" in r for r in log_lines[3]["failure_reasons"]))
            self.assertTrue(any("NO_CHANGES" in r for r in log_lines[4]["failure_reasons"]))
            self.assertTrue((runs_dir / "progress.md").exists())
            self.assertTrue((runs_dir / "best_report.json").exists())

            # 5. Lab Notebook feedback: Iter 2 sees Iter 1 KEEP delta; Iter 3 sees Iter 2 DISCARD post-mortem
            self.assertTrue((runs_dir / "iter_001" / "candidate.diff").exists())
            self.assertTrue((runs_dir / "iter_002" / "candidate.diff").exists())

            iter2_brief = (runs_dir / "iter_002" / "state_summary.md").read_text(encoding="utf-8")
            self.assertIn("Previous Iteration Outcome (Iter 001): KEEP", iter2_brief)
            self.assertIn("Hypothesis: Enable padding-free packing.", iter2_brief)
            self.assertIn("4200.00", iter2_brief)
            self.assertIn("6300.00", iter2_brief)
            self.assertIn("+50.0%", iter2_brief)

            iter3_brief = (runs_dir / "iter_003" / "state_summary.md").read_text(encoding="utf-8")
            self.assertIn("Previous Iteration Outcome (Iter 002): DISCARD (Reverted — Post-Mortem)", iter3_brief)
            self.assertIn("ΔW mismatch on mlp.down_proj.weight", iter3_brief)
            self.assertIn("+# BROKEN_CHANGE", iter3_brief)
            self.assertIn("RuntimeError: simulated kernel mismatch at layer 3", iter3_brief)
            self.assertIn("stage_a_delta_w_align", iter3_brief)

    def test_extract_agent_summary_prefers_stdout_and_strips_token_counts(self):
        combined = (
            "Hypothesis: Stack 64 experts into 3D tensors and switch to grouped_mm.\n"
            "Files Changed: workspace/model.py, workspace/parallel.py\n"
            "Expected Gain: 5x TPS\n"
            "\n--- STDERR ---\n"
            "codex\n"
            "tokens used\n"
            "30,894\n"
        )
        summary = _extract_agent_summary(combined)
        self.assertIn("Hypothesis: Stack 64 experts", summary)
        self.assertIn("Expected Gain: 5x TPS", summary)
        self.assertNotIn("30,894", summary)
        self.assertNotIn("tokens used", summary)

    def test_time_budget_mode_unlimited_iters_and_hidden_from_agent(self):
        import time

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init")
            _git(repo, "config", "user.email", "test@autoresearch.local")
            _git(repo, "config", "user.name", "AutoResearch Test")

            ws = repo / "workspace"
            init_workspace_from_template(S1_V0_TEMPLATE, ws)
            (repo / ".gitignore").write_text("runs/\n", encoding="utf-8")
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "init v0")

            seen_prompts: list[str] = []

            def mock_agent(prompt: str, repo_root: Path, log_path: Path) -> tuple[int, str]:
                seen_prompts.append(prompt)
                log_path.write_text("ok\n", encoding="utf-8")
                time.sleep(0.05)
                return 0, "No edits."

            def mock_eval(iter_dir: Path, iter_num: int, best_primary: float | None) -> dict:
                return {
                    "decision": "KEEP",
                    "gates": {"static_audit": True},
                    "metrics": {"effective_tps_per_device": 4000.0},
                    "failure_reasons": [],
                }

            runs_dir = repo / "runs" / "time_only"
            cfg = RunnerConfig(
                repo_root=repo,
                task_path=S1_TASK_PATH,
                tier_name="dev_5090_1gpu",
                workspace_dir=ws,
                runs_dir=runs_dir,
                max_iters=None,
                time_budget_min=0.0015,  # ~0.09s -> allows 1-2 iterations then stops by time budget
                skills_root=SKILLS_ROOT,
            )
            res = run_autoresearch_loop(cfg, evaluator_fn=mock_eval, agent_invoker=mock_agent)
            self.assertEqual(res["stop_reason"], "time_budget_reached")
            self.assertGreaterEqual(res["iterations_completed"], 1)
            # Ensure wall-clock budget / remaining time is NOT leaked to the agent
            brief = (runs_dir / "iter_001" / "state_summary.md").read_text(encoding="utf-8").lower()
            self.assertNotIn("time_budget", brief)
            self.assertNotIn("remaining time", brief)
            self.assertNotIn("time_budget", seen_prompts[0].lower())


if __name__ == "__main__":
    unittest.main()
