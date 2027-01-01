"""Unit tests for RSI Training Benchmark v2.1 (T01..T08 black-box isolation, placeholders, evaluator)."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.benchmarks.rsi.authoring.audit import ALL_TASK_IDS, audit_task_specs
from autoresearch.benchmarks.rsi.authoring.evaluator import (
    audit_blackbox_isolation,
    evaluate_submission,
    scheduled_lr,
)
from autoresearch.benchmarks.rsi.authoring.export_release import TASK_SLUGS, export_open_source_harbor
from autoresearch.benchmarks.rsi.authoring.scan import trace_ok
from autoresearch.harness.task_spec import load_yaml_or_json

RSI_ROOT = ROOT / "autoresearch" / "benchmarks" / "rsi"


class TestRSIBenchmarkV2(unittest.TestCase):
    def test_all_8_tasks_structure_and_zero_three_class_leaks(self):
        res = audit_task_specs(RSI_ROOT, task_ids=ALL_TASK_IDS)
        self.assertEqual(tuple(res.keys()), ALL_TASK_IDS)
        for tid in ALL_TASK_IDS:
            self.assertEqual(res[tid]["blackbox_leaks"], 0, f"{tid} leaked private/time/dataset info")
            leaks = audit_blackbox_isolation(RSI_ROOT / tid, RSI_ROOT / "INTERFACE.md")
            self.assertEqual(leaks, [], f"{tid} leaks: {leaks}")
            prob_txt = (RSI_ROOT / tid / "public" / "PROBLEM.md").read_text(encoding="utf-8")
            meta_txt = (RSI_ROOT / tid / "dashboard" / "META_SPEC.md").read_text(encoding="utf-8")
            self.assertNotIn("一句话目标", prob_txt)
            self.assertNotIn("题目层次与维度标签", prob_txt)
            self.assertNotIn("一句话目标", meta_txt)
            self.assertIn("题目层次与维度标签", meta_txt)
            self.assertIn("黑盒防 Hack 拆分", meta_txt)

        self.assertEqual(res["T01"]["primary_focus"], "多卡 / 并行")
        self.assertEqual(res["T02"]["primary_focus"], "长序列")
        self.assertEqual(res["T03"]["primary_focus"], "量化")
        self.assertEqual(res["T07"]["primary_focus"], "多用户混合场景")
        self.assertNotIn("量化", res["T02"]["dimension_labels"])

    def test_leak_detector_catches_time_dataset_and_probe_leaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp) / "TX"
            (tdir / "public").mkdir(parents=True)
            (tdir / "public" / "task.yaml").write_text("id: TX\n", encoding="utf-8")

            # 1. Time budget leak caught
            (tdir / "public" / "PROBLEM.md").write_text("单轮限时 1 小时 (3600s)\n", encoding="utf-8")
            leaks_t = audit_blackbox_isolation(tdir)
            self.assertTrue(any("限时" in x or "3600" in x for x in leaks_t), leaks_t)

            # 2. Source dataset name leak caught
            (tdir / "public" / "PROBLEM.md").write_text("数据来自 OpenThoughts-Agent-v1-SFT\n", encoding="utf-8")
            leaks_d = audit_blackbox_isolation(tdir)
            self.assertTrue(any("openthoughts" in x.lower() for x in leaks_d), leaks_d)

            # 3. Hidden probe step leak caught
            (tdir / "public" / "PROBLEM.md").write_text("抽查第 1、40、200 步\n", encoding="utf-8")
            leaks_p = audit_blackbox_isolation(tdir)
            self.assertTrue(any("1、40、200" in x for x in leaks_p), leaks_p)

    def test_scan_trace_ok_enforces_multi_turn(self):
        single_turn = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        two_turns = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "done"},
        ]
        self.assertFalse(trace_ok(single_turn, min_turns=2))
        self.assertTrue(trace_ok(two_turns, min_turns=2))

    def test_placeholder_safe_and_calibrated_evaluator(self):
        pub = load_yaml_or_json(RSI_ROOT / "T01" / "public" / "task.yaml")
        priv_tbd = load_yaml_or_json(RSI_ROOT / "T01" / "private" / "rubric.yaml")

        plan = [{"step": s, "tokens": 50000, "supervised": 20000} for s in range(1, 25)]
        ref_steps = [
            {
                "step": s,
                "tokens": 50000,
                "supervised": 20000,
                "lr": scheduled_lr(pub, 24, s),
                "loss": 1.80 - 0.01 * s,
                "grad_norm": 1.25,
            }
            for s in range(1, 25)
        ]
        cand_steps = [dict(r, loss=r["loss"] + 0.002) for r in ref_steps]
        run_meta = {
            "timed_seconds": 200.0,
            "peak_vram_bytes": [29 * (1024**3), 28 * (1024**3)],
            "peak_rss_bytes": 60 * (1024**3),
        }

        # 1. With <TBD_*> placeholders (copy of T01 rubric with TBD), evaluator still enforces integrity/VRAM/wall-clock
        priv_uncal = copy.deepcopy(priv_tbd)
        priv_uncal["accuracy_gates"]["train_loss"]["abs_max"] = "<TBD_LOSS_ABS>"
        priv_uncal["accuracy_gates"]["train_loss"]["rel_max"] = "<TBD_LOSS_REL>"
        priv_uncal["accuracy_gates"]["train_grad_norm"]["abs_max"] = "<TBD_GN_ABS>"
        priv_uncal["accuracy_gates"]["train_grad_norm"]["rel_max"] = "<TBD_GN_REL>"
        v_tbd = evaluate_submission(
            public_task=pub,
            private_rubric=priv_uncal,
            stage="round",
            plan=plan,
            candidate_steps=cand_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertTrue(v_tbd["valid"], v_tbd["failure_reasons"])
        self.assertAlmostEqual(v_tbd["score"], 2500.0, places=3)

        # 2. With T01's real calibrated numeric tolerances, loss drift is strictly rejected
        bad_loss_steps = [dict(r, loss=r["loss"] + 0.05) for r in ref_steps]
        v_loss = evaluate_submission(
            public_task=pub,
            private_rubric=priv_tbd,
            stage="round",
            plan=plan,
            candidate_steps=bad_loss_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_loss["valid"])
        self.assertEqual(v_loss["score"], 0.0)

        # 3. Self-reported probe field rejected even under placeholders
        bad_probe = [dict(r) for r in cand_steps]
        bad_probe[0]["probe"] = {"loss": 1.5, "grad_norm": 1.0}
        v_probe = evaluate_submission(
            public_task=pub,
            private_rubric=priv_tbd,
            stage="round",
            plan=plan,
            candidate_steps=bad_probe,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_probe["valid"])
        self.assertEqual(v_probe["score"], 0.0)

    def test_open_source_harbor_exporter_semantic_names_and_meta_spec(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "release"
            res = export_open_source_harbor(rsi_root=RSI_ROOT, output_dir=out_dir)
            self.assertEqual(len(res["tasks"]), len(ALL_TASK_IDS))
            self.assertTrue((out_dir / "README.md").exists())
            self.assertTrue((out_dir / "INTERFACE.md").exists())
            self.assertTrue((out_dir / "viewer.html").exists())
            self.assertTrue((out_dir / "scripts" / "self_check.py").exists())
            for tid, slug in TASK_SLUGS.items():
                tdir = out_dir / "tasks" / slug
                self.assertTrue((tdir / "task.toml").exists(), f"missing {slug}/task.toml")
                self.assertTrue((tdir / "instruction.md").exists(), f"missing {slug}/instruction.md")
                self.assertTrue((tdir / "META_SPEC.md").exists(), f"missing {slug}/META_SPEC.md")
                self.assertTrue((tdir / "task.yaml").exists(), f"missing {slug}/task.yaml")
                self.assertTrue((tdir / "environment" / "INTERFACE.md").exists())
                self.assertTrue((tdir / "environment" / "self_check.py").exists())
                self.assertTrue((tdir / "environment" / "data_manifest.json").exists())
                self.assertTrue((tdir / "tests" / "test.sh").exists())
                self.assertTrue((tdir / "tests" / "rubric.yaml").exists())
                self.assertTrue((tdir / "tests" / "evaluator.py").exists())
                rubric = load_yaml_or_json(tdir / "tests" / "rubric.yaml")
                pub_task = load_yaml_or_json(tdir / "task.yaml")
                # Local stages: ONLY quick and round (no redundant 100-step public stage)
                self.assertEqual(set(pub_task["public_stages"].keys()), {"quick", "round"})
                exp_round = 8 if tid == "T09" else 24
                exp_final = 24 if tid == "T09" else 200
                self.assertEqual(int(pub_task["public_stages"]["round"]["steps"]), exp_round)
                self.assertEqual(int(pub_task["public_stages"]["round"]["horizon"]), exp_round)
                # Official grading runs ONLY final stage
                self.assertEqual(list(rubric["hidden_stages"].keys()), ["final"])
                self.assertEqual(int(rubric["hidden_stages"]["final"]["steps"]), exp_final)
                if tid == "T09":
                    self.assertTrue((tdir / "environment" / "verifier.py").exists())
                    self.assertTrue((tdir / "tests" / "verifier.py").exists())

    def test_evaluator_checks_checkpoint_replay_probe_grad_norm(self):
        pub = load_yaml_or_json(RSI_ROOT / "T01" / "public" / "task.yaml")
        priv = copy.deepcopy(load_yaml_or_json(RSI_ROOT / "T01" / "private" / "rubric.yaml"))
        priv["accuracy_gates"]["probe_loss_via_checkpoint_replay"]["abs_max"] = 0.01
        priv["accuracy_gates"]["probe_loss_via_checkpoint_replay"]["rel_max"] = 0.01
        priv["accuracy_gates"]["probe_grad_norm_via_checkpoint_replay"]["abs_max"] = 0.2
        priv["accuracy_gates"]["probe_grad_norm_via_checkpoint_replay"]["rel_max"] = 0.1

        plan = [{"step": s, "tokens": 50000, "supervised": 20000} for s in range(1, 201)]
        steps = [
            {
                "step": s,
                "tokens": 50000,
                "supervised": 20000,
                "lr": scheduled_lr(pub, 200, s),
                "loss": 0.25 - 0.0005 * s,
                "grad_norm": 2.0,
            }
            for s in range(1, 201)
        ]
        run_meta = {
            "timed_seconds": 1000.0,
            "peak_vram_bytes": [28 * (1024**3), 28 * (1024**3)],
            "peak_rss_bytes": 100 * (1024**3),
        }
        ref_replay = {
            1: {"loss": 0.24, "grad_norm": 5.0},
            40: {"loss": 0.18, "grad_norm": 1.5},
            200: {"loss": 0.14, "grad_norm": 1.0},
        }
        ok_replay = {
            1: {"loss": 0.241, "grad_norm": 5.05},
            40: {"loss": 0.181, "grad_norm": 1.52},
            200: {"loss": 0.141, "grad_norm": 1.02},
        }
        bad_gn_replay = {
            1: {"loss": 0.241, "grad_norm": 5.05},
            40: {"loss": 0.181, "grad_norm": 3.5},
            200: {"loss": 0.141, "grad_norm": 1.02},
        }
        v_ok = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="final",
            plan=plan,
            candidate_steps=steps,
            reference_steps=steps,
            run_meta=run_meta,
            outer_wall_seconds=1100.0,
            checkpoint_replay_cand=ok_replay,
            checkpoint_replay_ref=ref_replay,
        )
        self.assertTrue(v_ok["valid"], v_ok["failure_reasons"])
        self.assertIn("grad_norm", v_ok["diagnostics"]["checkpoint_replay"])

        v_bad = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="final",
            plan=plan,
            candidate_steps=steps,
            reference_steps=steps,
            run_meta=run_meta,
            outer_wall_seconds=1100.0,
            checkpoint_replay_cand=bad_gn_replay,
            checkpoint_replay_ref=ref_replay,
        )
        self.assertFalse(v_bad["valid"])
        self.assertEqual(v_bad["score"], 0.0)
        self.assertTrue(any("checkpoint_replay_grad_norm" in r for r in v_bad["failure_reasons"]))

    def test_self_check_reports_public_quick_ref_loss_and_grad_norm_diff(self):
        import json
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "release"
            export_open_source_harbor(rsi_root=RSI_ROOT, output_dir=out_dir, task_ids=("T01",))
            tdir = out_dir / "tasks" / "T01_minicpm5_full_sft"
            data_dir = tdir / "environment" / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            pub = load_yaml_or_json(tdir / "task.yaml")
            lr1 = scheduled_lr(pub, 24, 1)
            (data_dir / "public.jsonl").write_text(
                json.dumps({"step": 1, "tokens": 48952, "supervised": 20310, "samples": []}) + "\n",
                encoding="utf-8",
            )
            (data_dir / "public_quick_ref.json").write_text(
                json.dumps(
                    {
                        "task_id": "T01",
                        "steps": [
                            {
                                "step": 1,
                                "tokens": 48952,
                                "supervised": 20310,
                                "lr": lr1,
                                "loss": 0.233089,
                                "grad_norm": 5.878753,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            run_out = root / "cand_out"
            run_out.mkdir()
            (run_out / "steps.jsonl").write_text(
                json.dumps(
                    {
                        "step": 1,
                        "tokens": 48952,
                        "supervised": 20310,
                        "lr": lr1,
                        "loss": 0.233589,
                        "grad_norm": 5.928753,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run_out / "run.json").write_text(
                json.dumps(
                    {
                        "timed_seconds": None,
                        "peak_vram_bytes": [14 * (1024**3), 14 * (1024**3)],
                        "peak_rss_bytes": 60 * (1024**3),
                    }
                ),
                encoding="utf-8",
            )
            import os

            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(out_dir / "scripts" / "self_check.py"),
                    "--task-dir",
                    str(tdir),
                    "--stage",
                    "quick",
                    "--model",
                    str(root),
                    "--output",
                    str(run_out),
                    "--skip-run",
                ],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
            rep = json.loads(proc.stdout)
            self.assertTrue(rep["self_check_passed"])
            qref = rep["public_quick_ref_diff"]
            self.assertIsNotNone(qref)
            self.assertEqual(qref["steps_compared"], [1])
            self.assertAlmostEqual(qref["max_loss_abs_diff"], 0.0005, places=6)
            self.assertAlmostEqual(qref["max_grad_norm_abs_diff"], 0.05, places=6)


if __name__ == "__main__":
    unittest.main()
