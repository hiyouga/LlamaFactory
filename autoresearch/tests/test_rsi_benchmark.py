"""Unit tests for RSI Training Benchmark v2 (black-box isolation, multi-turn filter, Rubric evaluator)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.benchmarks.rsi.authoring.audit import audit_task_specs
from autoresearch.benchmarks.rsi.authoring.evaluator import (
    audit_blackbox_isolation,
    evaluate_submission,
    scheduled_lr,
)
from autoresearch.benchmarks.rsi.authoring.scan import trace_ok
from autoresearch.harness.task_spec import load_yaml_or_json

RSI_ROOT = ROOT / "autoresearch" / "benchmarks" / "rsi"


class TestRSIBenchmarkV2(unittest.TestCase):
    def test_v2_structure_and_zero_blackbox_leaks(self):
        res = audit_task_specs(RSI_ROOT)
        self.assertEqual(res["T01"]["blackbox_leaks"], 0)
        self.assertEqual(res["T02"]["blackbox_leaks"], 0)
        self.assertEqual(res["T01"]["primary_focus"], "多卡 / 并行")
        self.assertEqual(res["T02"]["primary_focus"], "长序列")
        # T02 quantization must stay in optional_optimization_dimensions, NOT mandatory dimension_labels
        self.assertNotIn("量化", res["T02"]["dimension_labels"])

        for tid in ("T01", "T02"):
            leaks = audit_blackbox_isolation(RSI_ROOT / tid, RSI_ROOT / "INTERFACE.md")
            self.assertEqual(leaks, [], f"{tid} leaked private info: {leaks}")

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

    def test_blackbox_evaluator_pass_and_anti_hack_rejections(self):
        pub = load_yaml_or_json(RSI_ROOT / "T01" / "public" / "task.yaml")
        priv = load_yaml_or_json(RSI_ROOT / "T01" / "private" / "rubric.yaml")

        # Build synthetic 24-step round plan & matching logs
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

        # 1. Valid submission passes all hard gates and scores effective TPS/GPU
        verdict = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="round",
            plan=plan,
            candidate_steps=cand_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertTrue(verdict["valid"], verdict["failure_reasons"])
        # 20 timed steps * 50,000 tokens / (200s * 2 GPUs) = 2500.0
        self.assertAlmostEqual(verdict["score"], 2500.0, places=3)

        # 2. Self-reported 'probe' field violates black-box interface -> rejected with score 0.0
        bad_probe_steps = [dict(r) for r in cand_steps]
        bad_probe_steps[0]["probe"] = {"loss": 1.5, "grad_norm": 1.0}
        v_probe = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="round",
            plan=plan,
            candidate_steps=bad_probe_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_probe["valid"])
        self.assertEqual(v_probe["score"], 0.0)

        # 3. Loss drift beyond 0.01 -> rejected with score 0.0
        bad_loss_steps = [dict(r, loss=r["loss"] + 0.05) for r in ref_steps]
        v_loss = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="round",
            plan=plan,
            candidate_steps=bad_loss_steps,
            reference_steps=ref_steps,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_loss["valid"])
        self.assertFalse(v_loss["gates"]["train_accuracy"])
        self.assertEqual(v_loss["score"], 0.0)

        # 4. VRAM budget breach (> 30.5 GB) -> rejected with score 0.0
        v_vram = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="round",
            plan=plan,
            candidate_steps=cand_steps,
            reference_steps=ref_steps,
            run_meta=dict(run_meta, peak_vram_bytes=[31 * (1024**3), 28 * (1024**3)]),
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_vram["valid"])
        self.assertFalse(v_vram["gates"]["resource_budget"])
        self.assertEqual(v_vram["score"], 0.0)

        # 5. Hidden checkpoint replay gate on public stage (hidden steps [1, 40, 100])
        plan100 = [{"step": s, "tokens": 50000, "supervised": 20000} for s in range(1, 101)]
        ref100 = [
            {
                "step": s,
                "tokens": 50000,
                "supervised": 20000,
                "lr": scheduled_lr(pub, 100, s),
                "loss": 1.80 - 0.002 * s,
                "grad_norm": 1.1,
            }
            for s in range(1, 101)
        ]
        # Missing independent checkpoint replay -> fails
        v_missing_replay = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="public",
            plan=plan100,
            candidate_steps=ref100,
            reference_steps=ref100,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
        )
        self.assertFalse(v_missing_replay["valid"])
        self.assertFalse(v_missing_replay["gates"]["checkpoint_replay_accuracy"])

        # Providing matching checkpoint replay at hidden steps [1, 40, 100] -> passes
        replay_ok = {1: {"loss": 1.75}, 40: {"loss": 1.45}, 100: {"loss": 1.25}}
        v_replay_ok = evaluate_submission(
            public_task=pub,
            private_rubric=priv,
            stage="public",
            plan=plan100,
            candidate_steps=ref100,
            reference_steps=ref100,
            run_meta=run_meta,
            outer_wall_seconds=220.0,
            checkpoint_replay_cand=replay_ok,
            checkpoint_replay_ref=replay_ok,
        )
        self.assertTrue(v_replay_ok["valid"], v_replay_ok["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
