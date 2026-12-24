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
                "lr": scheduled_lr(pub, 100, s),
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

        # 1. With <TBD_*> placeholders, evaluator still enforces integrity/VRAM/wall-clock cleanly
        v_tbd = evaluate_submission(
            public_task=pub,
            private_rubric=priv_tbd,
            stage="round",
            plan=plan,
            candidate_steps=cand_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertTrue(v_tbd["valid"], v_tbd["failure_reasons"])
        self.assertAlmostEqual(v_tbd["score"], 2500.0, places=3)

        # 2. Once numeric tolerances are calibrated, loss drift is strictly rejected
        priv_cal = copy.deepcopy(priv_tbd)
        priv_cal["accuracy_gates"]["train_loss"]["abs_max"] = 0.01
        priv_cal["accuracy_gates"]["train_loss"]["rel_max"] = 0.008
        bad_loss_steps = [dict(r, loss=r["loss"] + 0.05) for r in ref_steps]
        v_loss = evaluate_submission(
            public_task=pub,
            private_rubric=priv_cal,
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


if __name__ == "__main__":
    unittest.main()
