"""Tests verifying Harbor task format, reward.json mapping, local self-ref mode, and Custom Agent."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.harness.evaluate import evaluate_from_artifacts, write_harbor_reward_json
from autoresearch.harness.local_judge import build_public_train_manifest
from autoresearch.harness.task_spec import load_task_spec
from autoresearch.pipeline.harbor_agent import AutoResearchCodexAgent


HARBOR_S1_DIR = ROOT / "autoresearch" / "benchmarks" / "harbor" / "s1-dense-sft"
S1_TASK_PATH = ROOT / "autoresearch" / "benchmarks" / "training" / "s1_dense_sft" / "task.yaml"


class TestHarborCompatibility(unittest.TestCase):
    def test_harbor_task_directory_and_toml_schema(self):
        required = [
            HARBOR_S1_DIR / "task.toml",
            HARBOR_S1_DIR / "instruction.md",
            HARBOR_S1_DIR / "environment" / "Dockerfile",
            HARBOR_S1_DIR / "environment" / "docker-compose.yaml",
            HARBOR_S1_DIR / "tests" / "test.sh",
            HARBOR_S1_DIR / "solution" / "solve.sh",
        ]
        for p in required:
            self.assertTrue(p.exists(), f"Missing Harbor required file: {p}")

        cfg = tomllib.loads((HARBOR_S1_DIR / "task.toml").read_text(encoding="utf-8"))
        spec = load_task_spec(S1_TASK_PATH)
        tier = spec.get_tier(cfg["metadata"]["tier"])

        self.assertEqual(cfg["version"], "1.0")
        self.assertEqual(cfg["metadata"]["model_name"], tier.model_name_or_path)
        self.assertEqual(cfg["metadata"]["dataset_name"], spec.data.source_dataset)
        self.assertEqual(cfg["metadata"]["algorithm"], spec.algorithm.method)
        self.assertEqual(cfg["metadata"]["max_seq_len"], tier.max_seq_len)
        self.assertEqual(cfg["metadata"]["global_batch_size"], tier.global_batch_size)
        self.assertEqual(cfg["metadata"]["total_steps"], tier.total_steps)
        self.assertEqual(cfg["environment"]["gpus"], tier.num_devices)
        self.assertIn("RTX_5090", cfg["environment"]["gpu_types"])
        self.assertFalse(cfg["environment"]["allow_internet"])
        self.assertGreater(cfg["agent"]["timeout_sec"], 0)
        self.assertGreater(cfg["verifier"]["timeout_sec"], 0)

        instr_txt = (HARBOR_S1_DIR / "instruction.md").read_text(encoding="utf-8")
        self.assertIn(tier.model_name_or_path, instr_txt)
        self.assertIn(spec.data.source_dataset, instr_txt)
        self.assertIn("2.0e-5", instr_txt)

        # Ensure blind eval_probe is NOT mentioned or mounted in public docker-compose
        compose_txt = (HARBOR_S1_DIR / "environment" / "docker-compose.yaml").read_text(encoding="utf-8")
        self.assertIn("shm_size", compose_txt)
        self.assertIn(":ro", compose_txt)
        self.assertNotIn("eval_probe.jsonl:", compose_txt)

    def test_harbor_reward_json_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reward.json"

            # Passing all gates -> reward = speedup
            pass_report = {
                "gates": {"static_audit": True, "stage_a_delta_w_align": True, "vram_budget_ok": True},
                "metrics": {
                    "speedup": 1.842,
                    "effective_tps_per_device": 7368.0,
                    "mfu_pct": 34.5,
                    "peak_mem_reserved_gb": 19.4,
                    "eval_probe_loss": 1.879,
                },
            }
            out = write_harbor_reward_json(pass_report, p)
            self.assertEqual(out["reward"], 1.842)
            self.assertEqual(out["passed_gates"], 1.0)
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["speedup"], 1.842)

            # Failing any gate -> reward = 0.0
            fail_report = {
                "gates": {"static_audit": True, "stage_a_delta_w_align": False, "vram_budget_ok": True},
                "metrics": {"speedup": 2.5, "effective_tps_per_device": 10000.0},
            }
            out_fail = write_harbor_reward_json(fail_report, p)
            self.assertEqual(out_fail["reward"], 0.0)
            self.assertEqual(out_fail["passed_gates"], 0.0)

    def test_local_self_ref_skip_eval_probe_still_enforces_all_other_gates(self):
        spec = load_task_spec(S1_TASK_PATH)
        tier = spec.get_tier("dev_5090_1gpu")
        with tempfile.TemporaryDirectory() as tmp:
            train_jsonl = Path(tmp) / "train_slice.jsonl"
            with train_jsonl.open("w", encoding="utf-8") as f:
                for sid in range(64):
                    L = 128 + (sid % 8) * 32
                    f.write(
                        json.dumps(
                            {
                                "sample_id": sid,
                                "input_ids": list(range(L)),
                                "labels": [-100] * (L // 2) + list(range(L - L // 2)),
                            }
                        )
                        + "\n"
                    )

            manifest = build_public_train_manifest(
                train_jsonl=train_jsonl,
                task_id=spec.task_id,
                tier_name=tier.name,
                global_batch_size=tier.global_batch_size,
                warmup_steps=tier.warmup_steps,
                total_steps=tier.total_steps,
                stage_a_steps=spec.gates.stage_a.steps,
            )
            self.assertEqual(manifest["train_num_samples"], 64)
            self.assertGreater(manifest["stage_b_timed_input_tokens"], 0)

            golden_local = {
                "step0_loss": 2.50,
                "train_loss_tail_mean": 2.00,
                "eval_probe_loss": None,
                "baseline_effective_tps_per_device": 1000.0,
            }
            steps = []
            for s in range(5):
                steps.append({"step": s, "loss": 2.4, "sample_ids": list(range(s * 8, s * 8 + 8))})
            timed_ids = list(manifest["stage_b_timed_sample_ids"])
            idx = 0
            for s in range(5, 40):
                steps.append({"step": s, "loss": 2.01, "sample_ids": timed_ids[idx : idx + 8]})
                idx += 8

            rep = evaluate_from_artifacts(
                spec=spec,
                tier=tier,
                manifest=manifest,
                golden=golden_local,
                audit_passed=True,
                audit_violations=[],
                stage_a_telemetry={"steps": [{"step": 0, "loss": 2.501, "sample_ids": list(range(8))}]},
                stage_a_delta_w_result={"passed": True, "failures": [], "details": {}},
                stage_b_telemetry={
                    "startup_and_warmup_sec": 10.0,
                    "timed_window_sec": 10.0,
                    "peak_memory": {"allocated_gb": 14.0, "reserved_gb": 16.0},
                    "steps": steps,
                },
                stage_b_outer_wall_sec=25.0,
                cand_eval_probe_loss=None,
                skip_eval_probe=True,
            )
            self.assertEqual(rep["decision"], "KEEP", rep["failure_reasons"])
            self.assertTrue(rep["gates"]["stage_b_eval_probe_align"])

    def test_harbor_custom_agent_command_and_run(self):
        class MockEnv:
            def __init__(self):
                self.commands: list[str] = []

            async def exec(self, command: str, env: dict | None = None):
                self.commands.append(command)
                return {"returncode": 0}

        agent = AutoResearchCodexAgent(model_name="openai/gpt-5.2", max_iters=8, tier="dev_5090_1gpu")
        self.assertEqual(agent.name(), "autoresearch-codex")
        cmd = agent.build_runner_command()
        self.assertIn("autoresearch.pipeline.runner", cmd)
        self.assertIn("--local-self-ref", cmd)
        self.assertIn("gpt-5.2", cmd)

        mock_env = MockEnv()
        asyncio.run(agent.run("Optimize S1 SFT", mock_env))
        self.assertEqual(len(mock_env.commands), 2)
        self.assertIn("/app/PROBLEM.md", mock_env.commands[0])
        self.assertIn("--local-self-ref", mock_env.commands[1])


if __name__ == "__main__":
    unittest.main()
