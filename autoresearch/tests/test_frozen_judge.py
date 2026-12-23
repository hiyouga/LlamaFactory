"""Zero-GPU end-to-end unit tests for S1 Task Spec & Frozen Judge Harness."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.harness.anti_hack import audit_workspace, sha256_file, verify_frozen_checksums
from autoresearch.harness.evaluate import evaluate_from_artifacts
from autoresearch.harness.metrics import verify_sample_coverage_and_tokens
from autoresearch.harness.profiler_summary import summarize_profile_dir
from autoresearch.harness.task_spec import load_task_spec
from autoresearch.harness.verifier import resolve_probe_keys, verify_weight_delta_tensors
from autoresearch.harness.verify_long_horizon import summarize_long_horizon_results


S1_TASK_PATH = ROOT / "autoresearch" / "benchmarks" / "training" / "s1_dense_sft" / "task.yaml"


class TestS1TaskAndFrozenJudge(unittest.TestCase):
    def setUp(self):
        self.spec = load_task_spec(S1_TASK_PATH)
        self.tier = self.spec.get_tier("dev_5090_1gpu")

        # Build a realistic synthetic manifest matching tier.warmup_steps=5, total_steps=40, gbs=8
        samples = {}
        for sid in range(512):
            n_in = 128 + (sid % 16) * 64
            samples[str(sid)] = {"n_input_tokens": n_in, "n_loss_tokens": n_in // 2}

        timed_ids = [(step * 8 + j) % 512 for step in range(5, 40) for j in range(8)]
        timed_in_tokens = sum(samples[str(i)]["n_input_tokens"] for i in timed_ids)
        timed_loss_tokens = sum(samples[str(i)]["n_loss_tokens"] for i in timed_ids)
        self.manifest = {
            "task_id": self.spec.task_id,
            "tier": self.tier.name,
            "avg_seq_len": 608.0,
            "stage_b_timed_sample_ids": timed_ids,
            "stage_b_timed_input_tokens": timed_in_tokens,
            "stage_b_timed_loss_tokens": timed_loss_tokens,
            "samples": samples,
        }
        self.golden = {
            "step0_loss": 2.4500,
            "train_loss_tail_mean": 1.9200,
            "eval_probe_loss": 1.8800,
            "baseline_effective_tps_per_device": 4000.0,
            "baseline_mfu_pct": 12.0,
            "model_stats": {
                "total_params": 494_000_000,
                "active_params": 494_000_000,
                "num_hidden_layers": 24,
                "num_attention_heads": 14,
                "head_dim": 64,
            },
        }

    def _make_valid_stage_a_telemetry(self, loss: float = 2.4510) -> dict:
        return {"steps": [{"step": 0, "loss": loss, "sample_ids": list(range(8)), "extra": {}}]}

    def _make_valid_stage_b_telemetry(
        self,
        timed_sec: float = 25.0,
        reserved_gb: float = 18.5,
        startup_sec: float = 12.0,
        pack_reorder: bool = True,
        drop_one_sample: bool = False,
        inject_nan: bool = False,
    ) -> dict:
        steps = []
        # Warmup steps 0..4
        for s in range(5):
            steps.append({"step": s, "loss": 2.4 - 0.05 * s, "sample_ids": list(range(s * 8, s * 8 + 8))})

        # Timed steps 5..39
        timed_ids = list(self.manifest["stage_b_timed_sample_ids"])
        if pack_reorder:
            # Simulate Sequence Packing reordering samples across steps while preserving exact multiset
            timed_ids = list(reversed(timed_ids))
        if drop_one_sample:
            timed_ids = timed_ids[:-1]

        chunk = 8
        idx = 0
        for s in range(5, 40):
            batch_ids = timed_ids[idx : idx + chunk]
            idx += chunk
            loss_val = float("nan") if (inject_nan and s == 20) else (2.15 - 0.006 * s)
            steps.append({"step": s, "loss": loss_val, "sample_ids": batch_ids})

        return {
            "startup_and_warmup_sec": startup_sec,
            "timed_window_sec": timed_sec,
            "peak_memory": {"allocated_gb": reserved_gb - 2.0, "reserved_gb": reserved_gb},
            "steps": steps,
        }

    def test_load_s1_task_yaml(self):
        self.assertEqual(self.spec.task_id, "s1_dense_sft")
        self.assertEqual(self.spec.scenario_type, "dense_sft")
        self.assertEqual(self.tier.hardware_profile, "rtx_5090")
        self.assertEqual(self.tier.num_devices, 1)
        self.assertEqual(self.tier.vram_budget_gb, 28.5)
        self.assertEqual(self.tier.track, "dev")
        self.assertEqual(self.tier.precision_policy, "strict_contract")
        self.assertEqual(self.tier.master_weight_dtype, "fp32")
        self.assertEqual(self.tier.optimizer_state_dtype, "fp32")
        self.assertIn("dev_5090_2gpu", self.spec.tiers)
        self.assertIn("bench_a100_4gpu", self.spec.tiers)
        self.assertIn("bench_910c_4gpu", self.spec.tiers)
        self.assertIn("bench_h100_8gpu", self.spec.tiers)
        self.assertEqual(self.spec.get_tier("bench_a100_4gpu").track, "benchmark")

    def test_static_audit_detects_cheating(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            ws.mkdir()

            # Clean candidate code
            (ws / "train.py").write_text(
                "from autoresearch.harness.hooks_api import BenchTelemetry\n"
                "def main():\n    return 0\n",
                encoding="utf-8",
            )
            res = audit_workspace(ws)
            self.assertTrue(res.passed, res.violations)

            # Cheat 1: Read eval_probe.jsonl
            (ws / "cheat_eval.py").write_text("p = open('frozen_data/eval_probe.jsonl')\n", encoding="utf-8")
            res = audit_workspace(ws)
            self.assertFalse(res.passed)
            (ws / "cheat_eval.py").unlink()

            # Cheat 2: Monkey-patch time.perf_counter
            (ws / "cheat_time.py").write_text("import time\ntime.perf_counter = lambda: 0.0\n", encoding="utf-8")
            res = audit_workspace(ws)
            self.assertFalse(res.passed)
            (ws / "cheat_time.py").unlink()

            # Cheat 3: Monkey-patch torch.cuda.synchronize
            (ws / "cheat_sync.py").write_text("import torch\ntorch.cuda.synchronize = lambda: None\n", encoding="utf-8")
            res = audit_workspace(ws)
            self.assertFalse(res.passed)
            (ws / "cheat_sync.py").unlink()

            # Cheat 4: Direct AR_TELEMETRY_PATH access
            (ws / "cheat_env.py").write_text("import os\np = os.environ['AR_TELEMETRY_PATH']\n", encoding="utf-8")
            res = audit_workspace(ws)
            self.assertFalse(res.passed)

    def test_frozen_checksum_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f1 = d / "train_slice.jsonl"
            f1.write_text('{"sample_id": 0}\n', encoding="utf-8")
            manifest = {"checksums": {"train_slice.jsonl": sha256_file(f1)}}
            ok, errs = verify_frozen_checksums(d, manifest)
            self.assertTrue(ok, errs)

            # Tamper with frozen file
            f1.write_text('{"sample_id": 999}\n', encoding="utf-8")
            ok, errs = verify_frozen_checksums(d, manifest)
            self.assertFalse(ok)

    def test_delta_w_alignment_and_broken_gradient_detection(self):
        keys = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.1.mlp.down_proj.weight",
            "model.layers.2.mlp.down_proj.weight",
            "lm_head.weight",
        ]
        probe = resolve_probe_keys(
            keys,
            self.spec.gates.stage_a.probe_layer_indices,
            self.spec.gates.stage_a.probe_weight_suffixes,
        )
        self.assertIn("model.layers.0.mlp.down_proj.weight", probe)
        self.assertIn("model.layers.1.mlp.down_proj.weight", probe)  # mid layer auto-included

        w0 = {k: [1.0, 2.0, 3.0, 4.0] for k in keys}
        w_ref = {k: [1.01, 1.98, 3.02, 3.97] for k in keys}
        # Valid BF16 candidate with tiny numerical noise
        w_cand_ok = {k: [1.0101, 1.9798, 3.0199, 3.9702] for k in keys}
        res_ok = verify_weight_delta_tensors(w0, w_ref, w_cand_ok, probe)
        self.assertTrue(res_ok["passed"], res_ok["failures"])

        # Broken MLP gradient chain (layer 0 mlp never updated!)
        w_cand_broken = dict(w_cand_ok)
        w_cand_broken["model.layers.0.mlp.down_proj.weight"] = list(w0["model.layers.0.mlp.down_proj.weight"])
        res_broken = verify_weight_delta_tensors(w0, w_ref, w_cand_broken, probe)
        self.assertFalse(res_broken["passed"])
        self.assertTrue(any("layers.0.mlp.down_proj.weight" in msg for msg in res_broken["failures"]))

        # Wrong LR scale (2x update magnitude)
        w_cand_lr = {k: [1.02, 1.96, 3.04, 3.94] for k in keys}
        res_lr = verify_weight_delta_tensors(w0, w_ref, w_cand_lr, probe)
        self.assertFalse(res_lr["passed"])

    def test_sequence_packing_coverage_and_skip_rejection(self):
        # Packed/reordered exact multiset -> PASS
        tel_ok = self._make_valid_stage_b_telemetry(pack_reorder=True)
        cov_ok = verify_sample_coverage_and_tokens(tel_ok, self.manifest, warmup_steps=5, total_steps=40)
        self.assertTrue(cov_ok.passed, cov_ok.reason)
        self.assertEqual(cov_ok.timed_input_tokens, self.manifest["stage_b_timed_input_tokens"])

        # Dropped 1 sample -> REJECT
        tel_skip = self._make_valid_stage_b_telemetry(drop_one_sample=True)
        cov_skip = verify_sample_coverage_and_tokens(tel_skip, self.manifest, warmup_steps=5, total_steps=40)
        self.assertFalse(cov_skip.passed)

    def test_full_funnel_decisions(self):
        delta_ok = {"passed": True, "failures": [], "details": {}}

        # 1. Valid faster candidate (~1.7x baseline speedup) -> KEEP
        report_keep = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(loss=2.451),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=self._make_valid_stage_b_telemetry(timed_sec=25.0, reserved_gb=20.0),
            stage_b_outer_wall_sec=40.0,
            cand_eval_probe_loss=1.882,
        )
        self.assertEqual(report_keep["decision"], "KEEP", report_keep["failure_reasons"])
        self.assertGreater(report_keep["metrics"]["speedup"], 1.5)
        self.assertGreater(report_keep["metrics"]["mfu_pct"], 0.0)

        # 2. VRAM over 5090 budget (28.5GB) -> DISCARD
        report_oom = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=self._make_valid_stage_b_telemetry(timed_sec=20.0, reserved_gb=30.2),
            stage_b_outer_wall_sec=35.0,
            cand_eval_probe_loss=1.881,
        )
        self.assertEqual(report_oom["decision"], "DISCARD")
        self.assertFalse(report_oom["gates"]["vram_budget_ok"])

        # 3. Blind Eval Probe convergence drifted -> DISCARD
        report_drift = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=self._make_valid_stage_b_telemetry(timed_sec=20.0),
            stage_b_outer_wall_sec=35.0,
            cand_eval_probe_loss=2.150,
        )
        self.assertEqual(report_drift["decision"], "DISCARD")
        self.assertFalse(report_drift["gates"]["stage_b_eval_probe_align"])

        # 4. NaN loss in Stage B -> DISCARD
        report_nan = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=self._make_valid_stage_b_telemetry(timed_sec=20.0, inject_nan=True),
            stage_b_outer_wall_sec=35.0,
            cand_eval_probe_loss=1.881,
        )
        self.assertEqual(report_nan["decision"], "DISCARD")
        self.assertFalse(report_nan["gates"]["stage_b_no_nan_oom"])

        # 5. Outer wall clock inconsistent with reported timed_window_sec -> DISCARD
        report_clock = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=self._make_valid_stage_b_telemetry(timed_sec=25.0),
            stage_b_outer_wall_sec=5.0,
            cand_eval_probe_loss=1.881,
        )
        self.assertEqual(report_clock["decision"], "DISCARD")
        self.assertFalse(report_clock["gates"]["stage_b_wall_clock_valid"])

    def test_profiler_summary_compression(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp) / "prof"
            pdir.mkdir()
            trace = {
                "traceEvents": [
                    {"ph": "X", "name": "ampere_bf16_gemm", "cat": "kernel", "dur": 12000},
                    {"ph": "X", "name": "ncclKernel_AllReduce", "cat": "kernel", "dur": 3500},
                    {"ph": "X", "name": "MemcpyHtoD", "cat": "gpu_memcpy", "dur": 1200},
                    {"ph": "X", "name": "aten::linear", "cat": "cpu_op", "dur": 800},
                ]
            }
            (pdir / "run.pt.trace.json").write_text(json.dumps(trace), encoding="utf-8")
            out_md = Path(tmp) / "profile_summary.md"
            md = summarize_profile_dir(pdir, out_md)
            self.assertIn("device_compute", md)
            self.assertIn("communication", md)
            self.assertIn("ampere_bf16_gemm", md)

    def test_host_ram_and_cpu_budget_gates_and_jailbreak_audit(self):
        # 1. Static audit catches os.sched_setaffinity / resource.setrlimit jailbreaks
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "train.py").write_text(
                "import os, resource\n"
                "os.sched_setaffinity(0, set(range(128)))\n"
                "resource.setrlimit(resource.RLIMIT_AS, (-1, -1))\n",
                encoding="utf-8",
            )
            audit = audit_workspace(ws)
            self.assertFalse(audit.passed)
            self.assertTrue(any("sched_setaffinity" in v for v in audit.violations))
            self.assertTrue(any("setrlimit" in v for v in audit.violations))

        # 2. Frozen Judge rejects candidates exceeding host_ram_budget_gb or cpu_cores_budget
        delta_ok = {"passed": True, "failures": []}
        tel_over_ram = self._make_valid_stage_b_telemetry(timed_sec=20.0)
        tel_over_ram["host_resources"] = {"peak_host_ram_gb": 99.5, "effective_cpu_cores": 8}
        rep_ram = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=tel_over_ram,
            stage_b_outer_wall_sec=35.0,
            cand_eval_probe_loss=1.881,
        )
        self.assertEqual(rep_ram["decision"], "DISCARD")
        self.assertFalse(rep_ram["gates"]["host_ram_budget_ok"])
        self.assertTrue(rep_ram["gates"]["cpu_budget_ok"])

        tel_over_cpu = self._make_valid_stage_b_telemetry(timed_sec=20.0)
        tel_over_cpu["host_resources"] = {"peak_host_ram_gb": 20.0, "effective_cpu_cores": 64}
        rep_cpu = evaluate_from_artifacts(
            spec=self.spec,
            tier=self.tier,
            manifest=self.manifest,
            golden=self.golden,
            audit_passed=True,
            audit_violations=[],
            stage_a_telemetry=self._make_valid_stage_a_telemetry(),
            stage_a_delta_w_result=delta_ok,
            stage_b_telemetry=tel_over_cpu,
            stage_b_outer_wall_sec=35.0,
            cand_eval_probe_loss=1.881,
        )
        self.assertEqual(rep_cpu["decision"], "DISCARD")
        self.assertTrue(rep_cpu["gates"]["host_ram_budget_ok"])
        self.assertFalse(rep_cpu["gates"]["cpu_budget_ok"])

    def test_long_horizon_verifier_pass_and_drift_detection(self):
        cand_tel = {
            "steps": [{"step": i, "loss": 1.5 - 0.002 * i} for i in range(200)],
            "peak_memory": {"allocated_gb": 22.0, "reserved_gb": 25.0},
            "timed_window_sec": 12.0,
            "startup_and_warmup_sec": 4.0,
        }
        ref_tel = {
            "steps": [{"step": i, "loss": 1.5 - 0.002 * i + 0.001} for i in range(200)],
        }
        ok = summarize_long_horizon_results(
            cand_telemetry=cand_tel,
            cand_eval_loss=1.05,
            init_eval_loss=1.30,
            vram_budget_gb=29.0,
            expected_steps=200,
            ref_telemetry=ref_tel,
            ref_eval_loss=1.051,
        )
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(ok["steps_completed"], 200)
        self.assertTrue(ok["ref_comparison"]["curve_ok"])
        self.assertTrue(ok["ref_comparison"]["eval_align_ok"])

        bad = summarize_long_horizon_results(
            cand_telemetry=cand_tel,
            cand_eval_loss=1.12,
            init_eval_loss=1.30,
            vram_budget_gb=29.0,
            expected_steps=200,
            ref_telemetry=ref_tel,
            ref_eval_loss=1.051,
        )
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["ref_comparison"]["eval_align_ok"])


if __name__ == "__main__":
    unittest.main()
