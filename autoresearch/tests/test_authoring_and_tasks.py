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

from autoresearch.authoring.freeze_harbor_task import assemble_harbor_bundle, estimate_active_params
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
S3_LORA_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s3_peft_lora_sft" / "task.yaml"
S4_LONG_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s4_long_context_sft" / "task.yaml"
S5_DPO_TASK = ROOT / "autoresearch" / "benchmarks" / "training" / "s5_dpo_alignment" / "task.yaml"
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
        t2_2_a100 = s2_2.get_tier("bench_a100_4gpu")
        self.assertEqual(s2_2.scenario_type, "moe_sft")
        self.assertEqual(s2_2.complexity_level, "L4_moe_160e")
        self.assertEqual(t2_2.model_name_or_path, "openbmb/MiniCPM5-15B-A2.5B")
        self.assertEqual(t2_2.track, "dev")
        self.assertEqual(t2_2_a100.track, "benchmark")
        self.assertEqual(t2_2.cpu_cores_budget, 24)
        self.assertEqual(t2_2.host_ram_budget_gb, 220.0)
        self.assertEqual(s2_2.data.source_dataset, "HuggingFaceH4/ultrachat_200k")
        self.assertEqual(s2_2.data.prompt_template, "ultrachat_messages_v1")
        self.assertEqual(s2_2.data.min_seq_len, 512)
        self.assertEqual(s2_2.data.max_sample_seq_len, 2048)
        # Plan A dual-track precision contract: dev_5090_2gpu locks bf16 states, benchmark tiers strictly lock fp32
        self.assertEqual(s2_2.algorithm.precision_policy, "strict_contract")
        self.assertEqual(s2_2.algorithm.master_weight_dtype, "fp32")
        self.assertEqual(s2_2.algorithm.optimizer_state_dtype, "fp32")
        self.assertEqual(t2_2.master_weight_dtype, "bf16")
        self.assertEqual(t2_2.optimizer_state_dtype, "bf16")
        self.assertEqual(t2_2_a100.master_weight_dtype, "fp32")
        self.assertEqual(t2_2_a100.optimizer_state_dtype, "fp32")
        self.assertEqual(t2_1.master_weight_dtype, "bf16")
        self.assertEqual(s2_1.get_tier("bench_a100_4gpu").master_weight_dtype, "fp32")
        # S1 length floor is [512, 2048] and strictly FP32 master/optimizer states on all tracks
        self.assertEqual(s1.data.min_seq_len, 512)
        self.assertEqual(s1.data.max_sample_seq_len, 2048)
        self.assertEqual(t1.master_weight_dtype, "fp32")
        self.assertEqual(t1.optimizer_state_dtype, "fp32")
        self.assertEqual(t1.track, "dev")
        self.assertGreaterEqual(len(s1.list_tiers("benchmark")), 2)
        self.assertEqual(t1.stage_a_timeout_sec, 600)
        self.assertEqual(t1.stage_b_timeout_sec, 1800)
        self.assertEqual(t2_2.stage_a_timeout_sec, 900)
        self.assertEqual(t2_2.stage_b_timeout_sec, 3000)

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

    def test_estimate_active_params_sparse_moe_and_dense(self):
        # OLMoE-1B-7B: 6.919B total, 16 layers, 64 experts top-8, hidden=2048, inter=1024 -> 1.282B active
        moe_cfg = {
            "num_hidden_layers": 16,
            "hidden_size": 2048,
            "intermediate_size": 1024,
            "num_experts": 64,
            "num_experts_per_tok": 8,
        }
        active = estimate_active_params(6_919_161_856, moe_cfg)
        self.assertEqual(active, 1_282_017_280)

        # MiniCPM5-15B-A2.5B: 15.0B total, 28 layers (1 dense + 27 MoE), 160 experts top-16, moe_inter=512
        mc5_cfg = {
            "num_hidden_layers": 28,
            "first_k_dense_replace": 1,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "moe_intermediate_size": 512,
            "n_routed_experts": 160,
            "num_experts_per_tok": 16,
        }
        mc5_active = estimate_active_params(15_002_560_960, mc5_cfg)
        self.assertGreater(mc5_active, 2_500_000_000)
        self.assertLess(mc5_active, 2_900_000_000)

        # Dense model returns total_params unchanged
        dense_cfg = {"num_hidden_layers": 32, "hidden_size": 2560, "intermediate_size": 9216}
        self.assertEqual(estimate_active_params(4_206_000_000, dense_cfg), 4_206_000_000)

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

    def test_s3_s4_s5_specs_validators_skills_and_s4_hint_free(self):
        # S3 PEFT LoRA
        s3 = load_task_spec(S3_LORA_TASK)
        t3 = s3.get_tier("dev_5090_2gpu")
        self.assertEqual(s3.scenario_type, "peft_lora")
        self.assertEqual(s3.complexity_level, "L2_peft_lora")
        self.assertEqual(s3.algorithm.lora_rank, 16)
        self.assertEqual(s3.algorithm.lora_alpha, 32.0)
        self.assertEqual(s3.gates.stage_a.steps, 2)
        self.assertEqual(t3.cpu_cores_budget, 16)
        self.assertIn("peft_lora.md", [p.name for p in select_skill_paths(s3, t3, SKILLS_ROOT)])

        ok_l, errs_l = run_scenario_validator(
            "peft_lora",
            {"steps": [{"step": 0, "extra": {"trainable_params": 42000000}}]},
            {"step0_extra": {"trainable_params": 42000000}},
        )
        self.assertTrue(ok_l, errs_l)
        bad_l, _ = run_scenario_validator(
            "peft_lora",
            {"steps": [{"step": 0, "extra": {"trainable_params": 999}}]},
            {"step0_extra": {"trainable_params": 42000000}},
        )
        self.assertFalse(bad_l)

        # S4 Long-Context (strictly hint-free: must NOT prescribe CP / Ring / Ulysses in PROBLEM.md!)
        s4 = load_task_spec(S4_LONG_TASK)
        t4 = s4.get_tier("dev_5090_2gpu")
        t4_a100 = s4.get_tier("bench_a100_4gpu")
        t4_910c = s4.get_tier("bench_910c_4gpu")
        self.assertEqual(s4.scenario_type, "long_context_sft")
        self.assertEqual(t4.max_seq_len, 16384)
        self.assertEqual(t4.min_seq_len, 4096)
        self.assertEqual(t4_a100.min_seq_len, 8192)
        self.assertEqual(t4_910c.hardware_profile, "npu_910c")
        self.assertEqual(s4.data.source_dataset, "THUDM/LongAlign-10k")
        self.assertIn("long_context.md", [p.name for p in select_skill_paths(s4, t4, SKILLS_ROOT)])
        s4_prob = (S4_LONG_TASK.parent / "PROBLEM.md").read_text(encoding="utf-8").lower()
        for forbidden_hint in ("ring attention", "ulysses", "context parallel", "flashattention"):
            self.assertNotIn(forbidden_hint, s4_prob)

        # S5 DPO Preference Alignment
        s5 = load_task_spec(S5_DPO_TASK)
        t5 = s5.get_tier("dev_5090_2gpu")
        self.assertEqual(s5.scenario_type, "dpo")
        self.assertEqual(s5.algorithm.dpo_beta, 0.1)
        self.assertEqual(s5.data.format, "preference_pairs_dpo")
        self.assertEqual(s5.data.min_seq_len, 512)
        self.assertEqual(s5.data.max_sample_seq_len, 2048)
        self.assertIn("dpo.md", [p.name for p in select_skill_paths(s5, t5, SKILLS_ROOT)])

        ok_d, errs_d = run_scenario_validator(
            "dpo",
            {"steps": [{"step": 0, "extra": {"chosen_logps": -120.5, "rejected_logps": -135.2, "reward_margin": 0.42}}]},
            {"step0_extra": {"chosen_logps": -120.0, "rejected_logps": -135.0, "reward_margin": 0.40}},
        )
        self.assertTrue(ok_d, errs_d)
        bad_d, _ = run_scenario_validator(
            "dpo",
            {"steps": [{"step": 0, "extra": {"chosen_logps": -120.5}}]},
            {"step0_extra": {"chosen_logps": -120.0, "rejected_logps": -135.0, "reward_margin": 0.40}},
        )
        self.assertFalse(bad_d)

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
            self.assertEqual(toml_cfg["metadata"]["track"], "dev")
            self.assertEqual(toml_cfg["metadata"]["precision_policy"], "strict_contract")
            self.assertEqual(toml_cfg["metadata"]["master_weight_dtype"], "fp32")
            self.assertEqual(toml_cfg["metadata"]["oracle_source"], "trivial_pure_pytorch_v0")


if __name__ == "__main__":
    unittest.main()
