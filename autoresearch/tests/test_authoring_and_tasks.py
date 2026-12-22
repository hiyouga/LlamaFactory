"""Unit tests for Stage 1 Authoring/Freeze pipeline, S1 (Qwen3.5-4B), and S2 (MoE)."""

from __future__ import annotations

import json
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.authoring.freeze_harbor_task import assemble_harbor_bundle
from autoresearch.authoring.verify_oracle import (
    check_logits_alignment_arrays,
    verify_convergence_sanity,
)
from autoresearch.harness.task_spec import load_task_spec
from autoresearch.harness.verifier import run_scenario_validator
from autoresearch.pipeline.prompt_builder import discover_skill_scripts, select_skill_paths

S1_Q35_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s1_qwen35_4b_sft" / "task.yaml"
S2_1_MOE_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s2_1_olmoe_sft" / "task.yaml"
S2_2_MOE_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s2_2_minicpm5_moe_sft" / "task.yaml"
SKILLS_ROOT = ROOT / "autoresearch" / "skills"


class TestAuthoringAndNewTasks(unittest.TestCase):
    def test_load_s1_qwen35_and_s2_moe_specs(self):
        s1 = load_task_spec(S1_Q35_TASK)
        t1 = s1.get_tier("dev_5090_2gpu")
        self.assertEqual(s1.scenario_type, "hybrid_dense_sft")
        self.assertEqual(s1.complexity_level, "L2_hybrid_dense")
        self.assertEqual(t1.model_name_or_path, "Qwen/Qwen3.5-4B")
        self.assertEqual(t1.num_devices, 2)
        self.assertEqual(t1.cpu_cores_budget, 16)
        self.assertEqual(t1.host_ram_budget_gb, 64.0)

        s2_1 = load_task_spec(S2_1_MOE_TASK)
        t2_1 = s2_1.get_tier("dev_5090_2gpu")
        self.assertEqual(s2_1.scenario_type, "moe_sft")
        self.assertEqual(s2_1.complexity_level, "L3_moe_64e")
        self.assertEqual(t2_1.model_name_or_path, "allenai/OLMoE-1B-7B-0924")
        self.assertEqual(t2_1.cpu_cores_budget, 16)
        self.assertEqual(t2_1.host_ram_budget_gb, 96.0)

        s2_2 = load_task_spec(S2_2_MOE_TASK)
        t2_2 = s2_2.get_tier("dev_5090_2gpu")
        self.assertEqual(s2_2.scenario_type, "moe_sft")
        self.assertEqual(s2_2.complexity_level, "L4_moe_160e")
        self.assertEqual(t2_2.model_name_or_path, "openbmb/MiniCPM5-15B-A2.5B")
        self.assertEqual(t2_2.cpu_cores_budget, 24)
        self.assertEqual(t2_2.host_ram_budget_gb, 192.0)
        self.assertEqual(s2_2.data.source_dataset, "yahma/alpaca-cleaned")
        self.assertEqual(s2_2.data.prompt_template, "alpaca_instruction_v1")

        # Skill routing selects Research-Boost SKILL.md + scenario-specific references + executable scripts
        s1_paths = select_skill_paths(s1, t1, SKILLS_ROOT)
        s1_skills = [p.name for p in s1_paths]
        self.assertIn("SKILL.md", s1_skills)
        self.assertIn("hybrid_deltanet.md", s1_skills)
        self.assertIn("cuda_5090.md", s1_skills)
        s1_scripts = [p.name for p in discover_skill_scripts(s1_paths)]
        self.assertEqual(s1_scripts, ["equiv_check.py", "microbench_layer.py", "vram_ledger.py"])

        s2_skills = [p.name for p in select_skill_paths(s2_2, t2_2, SKILLS_ROOT)]
        self.assertIn("SKILL.md", s2_skills)
        self.assertIn("moe_dist.md", s2_skills)

    def test_vram_ledger_script_cli_dense_and_moe(self):
        import subprocess

        ledger_py = SKILLS_ROOT / "training-optimizer" / "scripts" / "vram_ledger.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(ledger_py),
                "--num-layers",
                "16",
                "--hidden-size",
                "2048",
                "--vocab-size",
                "50304",
                "--num-experts",
                "64",
                "--top-k",
                "8",
                "--num-gpus",
                "2",
                "--vram-budget-gb",
                "30.5",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("VRAM & Roofline Ledger", proc.stdout)
        self.assertIn("EP=2", proc.stdout)
        self.assertIn("MoE-Specific Memory Insight", proc.stdout)

    def test_oracle_logits_and_convergence_sanity(self):
        ok = check_logits_alignment_arrays([1.0, -2.0, 0.5], [1.01, -1.99, 0.49])
        self.assertTrue(ok["passed"], ok)

        bad = check_logits_alignment_arrays([1.0, -2.0, 0.5], [2.0, -1.0, 0.5])
        self.assertFalse(bad["passed"])

        conv_ok = verify_convergence_sanity(2.50, 2.10, [2.5, 2.3, 2.1])
        self.assertTrue(conv_ok["passed"])

        conv_bad = verify_convergence_sanity(2.10, 2.25, [2.1, 2.2, 2.25])
        self.assertFalse(conv_bad["passed"])

    def test_moe_aux_loss_validator(self):
        golden = {"step0_extra": {"aux_loss": 0.025}}
        ok, errs = run_scenario_validator("moe_sft", {"steps": [{"step": 0, "extra": {"aux_loss": 0.0255}}]}, golden)
        self.assertTrue(ok, errs)

        bad, _ = run_scenario_validator("moe_sft", {"steps": [{"step": 0, "extra": {"aux_loss": 0.15}}]}, golden)
        self.assertFalse(bad)

        missing, _ = run_scenario_validator("moe_sft", {"steps": [{"step": 0, "extra": {}}]}, golden)
        self.assertFalse(missing)

        # Aux-loss-free MoE (S2.2 MiniCPM5-15B-A2.5B) validates router_entropy
        golden_free = {"step0_extra": {"router_entropy": 3.42}}
        ok_ent, errs_ent = run_scenario_validator(
            "moe_sft", {"steps": [{"step": 0, "extra": {"router_entropy": 3.45}}]}, golden_free
        )
        self.assertTrue(ok_ent, errs_ent)
        bad_ent, errs_bad = run_scenario_validator(
            "moe_sft", {"steps": [{"step": 0, "extra": {"router_entropy": 1.10}}]}, golden_free
        )
        self.assertFalse(bad_ent)
        self.assertTrue(any("router_entropy" in e for e in errs_bad))

    def test_assemble_harbor_bundle_isolates_public_and_hidden(self):
        s1 = load_task_spec(S1_Q35_TASK)
        t1 = s1.get_tier("dev_5090_2gpu")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            triv = tmp_p / "trivial_v0"
            triv.mkdir()
            (triv / "train.py").write_text("# trivial\n", encoding="utf-8")

            fdata = tmp_p / "frozen_data"
            fdata.mkdir()
            (fdata / "train_slice.jsonl").write_text('{"sample_id": 0}\n', encoding="utf-8")
            (fdata / "eval_probe.jsonl").write_text('{"sample_id": 99}\n', encoding="utf-8")

            gdir = tmp_p / "golden"
            gdir.mkdir()
            (gdir / "golden_snapshot.json").write_text(json.dumps({"step0_loss": 2.1}), encoding="utf-8")

            out_harbor = tmp_p / "harbor_s1"
            assemble_harbor_bundle(
                spec=s1,
                tier=t1,
                trivial_dir=triv,
                frozen_data_dir=fdata,
                golden_dir=gdir,
                harbor_out_dir=out_harbor,
                problem_md_path=S1_Q35_TASK.parent / "PROBLEM.md",
            )

            # Verify public_train has ONLY train_slice.jsonl and NEVER eval_probe.jsonl
            self.assertTrue((out_harbor / "public_train" / t1.name / "train_slice.jsonl").exists())
            self.assertFalse((out_harbor / "public_train" / t1.name / "eval_probe.jsonl").exists())
            # Verify hidden tests/ contains both frozen_data & golden
            self.assertTrue((out_harbor / "tests" / "frozen_data" / t1.name / "eval_probe.jsonl").exists())
            self.assertTrue((out_harbor / "tests" / "golden" / t1.name / "golden_snapshot.json").exists())
            # Verify task.toml parses cleanly with exact GPU, CPU, and RAM budgets
            toml_cfg = tomllib.loads((out_harbor / "task.toml").read_text(encoding="utf-8"))
            self.assertEqual(toml_cfg["environment"]["gpus"], 2)
            self.assertEqual(toml_cfg["environment"]["cpus"], 16)
            self.assertEqual(toml_cfg["environment"]["memory_mb"], 65536)
            self.assertEqual(toml_cfg["metadata"]["model_name"], "Qwen/Qwen3.5-4B")
            self.assertEqual(toml_cfg["metadata"]["oracle_source"], "trivial_pure_pytorch_v0")


if __name__ == "__main__":
    unittest.main()
