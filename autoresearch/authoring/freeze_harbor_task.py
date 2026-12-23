"""Stage 1 Benchmark Freeze Pipeline: run verified Trivial v0 on real GPUs & freeze into Harbor Task.

Decouples Correctness Oracle from LLaMA-Factory:
  1. Verifies `trivial_v0/` forward logits against official HF model (structure sanity check)
  2. Executes `trivial_v0/` on target GPUs for Stage A (ckpt_step1) & Stage B (ckpt_final, TPS, VRAM)
  3. Runs Blind Frozen Eval Probe on `ckpt_init` and `ckpt_final` to confirm real convergence
  4. Saves Trivial-anchored `golden_snapshot.json` (plus optional external `llamafactory_ref_tps`)
  5. Assembles a frozen Harbor Task directory separating public `environment/` from hidden `tests/`
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from autoresearch.harness.evaluate import _build_train_cmd, _run_subprocess
from autoresearch.harness.metrics import compute_effective_tps, compute_mfu_pct
from autoresearch.harness.task_spec import TaskSpec, TierSpec, load_task_spec
from autoresearch.harness.verifier import run_frozen_eval_probe

from .verify_oracle import verify_convergence_sanity, verify_forward_logits_vs_hf


def estimate_active_params(
    total_params: int,
    text_cfg: dict[str, Any],
    key_param_counts: dict[str, int] | None = None,
) -> int:
    """Compute per-token active parameter count (accounts for Sparse MoE top-k routing)."""
    num_experts = int(
        text_cfg.get("num_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_local_experts")
        or 0
    )
    top_k = int(text_cfg.get("num_experts_per_tok") or 0)
    if num_experts <= 0 or top_k <= 0 or top_k >= num_experts:
        return int(total_params)

    routed_expert_params = 0
    if key_param_counts:
        routed_expert_params = sum(
            cnt
            for k, cnt in key_param_counts.items()
            if ".experts." in k and "shared" not in k.lower()
        )
    if routed_expert_params <= 0:
        n_layers = int(text_cfg.get("num_hidden_layers", 0))
        n_dense = int(text_cfg.get("first_k_dense_replace", 0))
        n_moe_layers = max(1, n_layers - n_dense)
        hidden = int(text_cfg.get("hidden_size", 0))
        moe_inter = int(text_cfg.get("moe_intermediate_size") or text_cfg.get("intermediate_size", 0))
        routed_expert_params = min(total_params, n_moe_layers * num_experts * 3 * hidden * moe_inter)

    non_routed = max(0, total_params - routed_expert_params)
    active_experts = int(round(routed_expert_params * (float(top_k) / float(num_experts))))
    return non_routed + active_experts


def assemble_harbor_bundle(
    spec: TaskSpec,
    tier: TierSpec,
    trivial_dir: Path,
    frozen_data_dir: Path,
    golden_dir: Path,
    harbor_out_dir: Path,
    problem_md_path: Path | None = None,
) -> Path:
    """Assemble a clean, isolated Harbor Task directory from frozen Stage 1 artifacts.

    Strict isolation:
      - `public_train/` receives ONLY `train_slice.jsonl` (NEVER `eval_probe.jsonl` or `golden/`)
      - `tests/frozen_data/<tier>/` and `tests/golden/<tier>/` hold the hidden ground truth
    """
    harbor_out_dir.mkdir(parents=True, exist_ok=True)
    env_dir = harbor_out_dir / "environment"
    tests_dir = harbor_out_dir / "tests"
    sol_dir = harbor_out_dir / "solution"
    pub_train_dir = harbor_out_dir / "public_train" / tier.name
    v0_bundle_dir = env_dir / "v0_scaffold"

    for d in (env_dir, tests_dir, sol_dir, pub_train_dir, v0_bundle_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy trivial_v0 Python code into environment/v0_scaffold
    for py_f in sorted(trivial_dir.glob("*.py")):
        shutil.copy2(py_f, v0_bundle_dir / py_f.name)

    # 2. Copy ONLY public train_slice.jsonl to public_train/
    train_src = frozen_data_dir / "train_slice.jsonl"
    if train_src.exists():
        shutil.copy2(train_src, pub_train_dir / "train_slice.jsonl")

    # 3. Copy full frozen_data (incl. eval_probe & manifest) + golden snapshot into hidden tests/
    hidden_data_dst = tests_dir / "frozen_data" / tier.name
    hidden_golden_dst = tests_dir / "golden" / tier.name
    if hidden_data_dst.exists():
        shutil.rmtree(hidden_data_dst)
    if hidden_golden_dst.exists():
        shutil.rmtree(hidden_golden_dst)
    if frozen_data_dir.exists():
        shutil.copytree(frozen_data_dir, hidden_data_dst)
    if golden_dir.exists():
        shutil.copytree(golden_dir, hidden_golden_dst)

    # 4. Write task.toml
    hw_low = tier.hardware_profile.lower()
    if "5090" in hw_low:
        gpu_types = '["RTX_5090", "H100", "A100"]'
    elif "a100" in hw_low:
        gpu_types = '["A100", "H100", "H200"]'
    elif "910" in hw_low or "npu" in hw_low:
        gpu_types = '["ASCEND_910C"]'
    else:
        gpu_types = '["H100", "H200", "B200"]'
    task_toml = (
        f'version = "1.0"\n\n'
        f'[metadata]\n'
        f'author_name = "LLaMA-Factory AutoResearch Stage-1 Freezer"\n'
        f'difficulty = "hard"\n'
        f'category = "ml-systems"\n'
        f'task_id = "{spec.task_id}"\n'
        f'tier = "{tier.name}"\n'
        f'track = "{tier.track}"\n'
        f'scenario_type = "{spec.scenario_type}"\n'
        f'model_name = "{tier.model_name_or_path}"\n'
        f'dataset_name = "{spec.data.source_dataset}"\n'
        f'algorithm = "{spec.algorithm.method}"\n'
        f'precision = "{tier.precision}"\n'
        f'master_weight_dtype = "{tier.master_weight_dtype}"\n'
        f'optimizer_state_dtype = "{tier.optimizer_state_dtype}"\n'
        f'precision_policy = "{tier.precision_policy}"\n'
        f'learning_rate = {spec.algorithm.lr}\n'
        f'global_batch_size = {tier.global_batch_size}\n'
        f'max_seq_len = {tier.max_seq_len}\n'
        f'min_seq_len = {tier.min_seq_len}\n'
        f'total_steps = {tier.total_steps}\n'
        f'warmup_steps = {tier.warmup_steps}\n'
        f'vram_budget_gb = {tier.vram_budget_gb}\n'
        f'cpu_cores_budget = {tier.cpu_cores_budget}\n'
        f'host_ram_budget_gb = {tier.host_ram_budget_gb}\n'
        f'complexity_level = "{spec.complexity_level or "unspecified"}"\n'
        f'oracle_source = "trivial_pure_pytorch_v0"\n\n'
        f'[verifier]\n'
        f'timeout_sec = 900.0\n\n'
        f'[agent]\n'
        f'timeout_sec = 3600.0\n\n'
        f'[environment]\n'
        f'build_timeout_sec = 600.0\n'
        f'cpus = {tier.cpu_cores_budget}\n'
        f'memory_mb = {int(tier.host_ram_budget_gb * 1024)}\n'
        f'storage_mb = 65536\n'
        f'gpus = {tier.num_devices}\n'
        f'gpu_types = {gpu_types}\n'
        f'allow_internet = false\n'
    )
    (harbor_out_dir / "task.toml").write_text(task_toml, encoding="utf-8")

    # 5. Copy instruction.md from PROBLEM.md if not already present
    instr_path = harbor_out_dir / "instruction.md"
    if not instr_path.exists() and problem_md_path and problem_md_path.exists():
        shutil.copy2(problem_md_path, instr_path)

    # 6. Write Harbor Dockerfile, docker-compose.yaml, and hidden tests/test.sh
    dockerfile = (
        f"FROM nvcr.io/nvidia/pytorch:25.02-py3\n"
        f"ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 "
        f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=/opt/autoresearch:/app\n"
        f"RUN apt-get update && apt-get install -y --no-install-recommends git curl nodejs npm && rm -rf /var/lib/apt/lists/*\n"
        f"RUN pip install --no-cache-dir safetensors pyyaml transformers einops\n"
        f"WORKDIR /opt/autoresearch\n"
        f"COPY autoresearch /opt/autoresearch/autoresearch\n"
        f"RUN chmod -R a-w /opt/autoresearch/autoresearch/harness /opt/autoresearch/autoresearch/skills\n"
        f"WORKDIR /app\n"
        f"COPY environment/v0_scaffold /app/workspace\n"
        f"RUN mkdir -p /app/runs /mnt/models /mnt/frozen_train /logs/verifier && "
        f"ln -s /opt/autoresearch/autoresearch/skills /app/skills && "
        f"printf 'runs/\\n__pycache__/\\n*.pyc\\n' > /app/.gitignore && "
        f"git init && git config user.email 'autoresearch@local' && git config user.name 'AutoResearch' && "
        f"git add workspace .gitignore && git commit -m 'autoresearch(v0): frozen Stage-1 trivial baseline'\n"
        f'CMD ["sleep", "infinity"]\n'
    )
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")

    compose = (
        f"services:\n"
        f"  main:\n"
        f"    cpus: {tier.cpu_cores_budget}\n"
        f"    mem_limit: \"{int(tier.host_ram_budget_gb)}g\"\n"
        f"    shm_size: \"32gb\"\n"
        f"    ipc: host\n"
        f"    environment:\n"
        f"      - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
        f"      - OMP_NUM_THREADS={max(1, tier.cpu_cores_budget // max(1, tier.num_devices))}\n"
        f"    volumes:\n"
        f"      - ${{HOST_MODEL_DIR:-/mnt/models}}:/mnt/models:ro\n"
        f"      - ./public_train/{tier.name}:/mnt/frozen_train:ro\n"
        f"    deploy:\n"
        f"      resources:\n"
        f"        reservations:\n"
        f"          devices:\n"
        f"            - driver: nvidia\n"
        f"              count: {tier.num_devices}\n"
        f"              capabilities: [gpu]\n"
    )
    (env_dir / "docker-compose.yaml").write_text(compose, encoding="utf-8")

    test_sh = (
        f"#!/usr/bin/env bash\n"
        f"set -u\n"
        f"REWARD_PATH=\"/logs/verifier/reward.json\"\n"
        f"OUT_DIR=\"/logs/verifier/judge_run\"\n"
        f"mkdir -p \"$(dirname \"${{REWARD_PATH}}\")\" \"${{OUT_DIR}}\"\n"
        f"trap '[ -f \"${{REWARD_PATH}}\" ] || echo \"{{\\\"reward\\\":0.0,\\\"passed_gates\\\":0.0}}\" > \"${{REWARD_PATH}}\"' EXIT\n"
        f"export PYTHONPATH=\"/opt/autoresearch:/app:${{PYTHONPATH:-}}\"\n"
        f"python3 -m autoresearch.harness.evaluate \\\n"
        f"  --task \"/opt/autoresearch/autoresearch/benchmarks/training/{spec.task_id}/task.yaml\" \\\n"
        f"  --tier \"{tier.name}\" \\\n"
        f"  --workspace \"/app/workspace\" \\\n"
        f"  --output-dir \"${{OUT_DIR}}\" \\\n"
        f"  --frozen-data-dir \"/tests/frozen_data/{tier.name}\" \\\n"
        f"  --golden-dir \"/tests/golden/{tier.name}\" \\\n"
        f"  --reward-json \"${{REWARD_PATH}}\"\n"
        f"exit 0\n"
    )
    test_sh_path = tests_dir / "test.sh"
    test_sh_path.write_text(test_sh, encoding="utf-8")
    test_sh_path.chmod(0o755)

    return harbor_out_dir


def freeze_benchmark_on_gpu(
    task_path: Path,
    tier_name: str,
    trivial_dir: Path,
    init_model_dir: Path,
    frozen_data_dir: Path,
    golden_out_dir: Path,
    harbor_out_dir: Path | None = None,
    llamafactory_ref_tps: float | None = None,
    skip_logits_check: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 on the target GPU machine to verify trivial_v0 & freeze Golden Artifacts."""
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    manifest = json.loads((frozen_data_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    train_data = frozen_data_dir / "train_slice.jsonl"
    eval_probe_data = frozen_data_dir / "eval_probe.jsonl"

    golden_out_dir.mkdir(parents=True, exist_ok=True)
    step1_dir = golden_out_dir / "ckpt_step1"
    final_dir = golden_out_dir / "ckpt_final"

    # 1. Gate 1: Forward logits sanity check against official HF model
    logits_chk: dict[str, Any] = {"passed": True, "skipped": True}
    if not skip_logits_check:
        first_rec = json.loads(train_data.read_text(encoding="utf-8").splitlines()[0])
        logits_chk = verify_forward_logits_vs_hf(
            trivial_workspace_dir=trivial_dir,
            model_dir=init_model_dir,
            sample_input_ids=list(first_rec["input_ids"]),
            precision=spec.algorithm.precision,
        )
        if not logits_chk["passed"]:
            raise RuntimeError(f"Stage 1 Oracle Gate 1 (forward logits) failed: {logits_chk}")

    # 2. Measure initial Eval Probe loss before training
    init_eval = run_frozen_eval_probe(
        ckpt_dir=init_model_dir,
        eval_probe_jsonl=eval_probe_data,
        ignore_index=spec.algorithm.ignore_index,
        precision=spec.algorithm.precision,
    )

    # 3. Execute trivial_v0 Stage A -> ckpt_step1
    tel_a_path = golden_out_dir / "trivial_stage_a_tel.json"
    cmd_a = _build_train_cmd(
        workspace_dir=trivial_dir,
        mode="stage_a",
        model_dir=init_model_dir,
        train_data=train_data,
        output_ckpt=step1_dir,
        max_steps=spec.gates.stage_a.steps,
        warmup_steps=0,
        spec=spec,
        tier=tier,
    )
    rc_a, _ = _run_subprocess(
        cmd=cmd_a,
        cwd=trivial_dir.parent,
        telemetry_path=tel_a_path,
        timeout_sec=tier.stage_a_timeout_sec,
        log_path=golden_out_dir / "trivial_stage_a.log",
    )
    if rc_a != 0 or not tel_a_path.exists():
        raise RuntimeError(f"Stage 1 trivial_v0 Stage A failed (rc={rc_a}).")
    tel_a = json.loads(tel_a_path.read_text(encoding="utf-8"))

    # 4. Execute trivial_v0 Stage B -> ckpt_final + baseline TPS + VRAM
    tel_b_path = golden_out_dir / "trivial_stage_b_tel.json"
    cmd_b = _build_train_cmd(
        workspace_dir=trivial_dir,
        mode="stage_b",
        model_dir=init_model_dir,
        train_data=train_data,
        output_ckpt=final_dir,
        max_steps=tier.total_steps,
        warmup_steps=tier.warmup_steps,
        spec=spec,
        tier=tier,
    )
    rc_b, _ = _run_subprocess(
        cmd=cmd_b,
        cwd=trivial_dir.parent,
        telemetry_path=tel_b_path,
        timeout_sec=tier.stage_b_timeout_sec,
        log_path=golden_out_dir / "trivial_stage_b.log",
    )
    if rc_b != 0 or not tel_b_path.exists():
        raise RuntimeError(f"Stage 1 trivial_v0 Stage B failed (rc={rc_b}).")
    tel_b = json.loads(tel_b_path.read_text(encoding="utf-8"))

    # 5. Gate 2 & 3: Blind Eval Probe on ckpt_final (proves HF roundtrip + convergence)
    final_eval = run_frozen_eval_probe(
        ckpt_dir=final_dir,
        eval_probe_jsonl=eval_probe_data,
        ignore_index=spec.algorithm.ignore_index,
        precision=spec.algorithm.precision,
    )
    step_losses = [float(s["loss"]) for s in tel_b.get("steps", [])]
    conv_chk = verify_convergence_sanity(
        init_eval_loss=float(init_eval["eval_probe_loss"]),
        final_eval_loss=float(final_eval["eval_probe_loss"]),
        step_losses=step_losses,
    )
    if not conv_chk["passed"]:
        raise RuntimeError(f"Stage 1 Oracle Gate 2 (convergence) failed: {conv_chk}")

    # 6. Extract model stats from config.json + safetensors headers for accurate MFU reporting
    cfg_raw = json.loads((init_model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg_raw.get("text_config", cfg_raw)
    hidden = int(text_cfg.get("hidden_size", 0))
    n_layers = int(text_cfg.get("num_hidden_layers", 0))
    n_heads = int(text_cfg.get("num_attention_heads", 1))
    head_dim = int(text_cfg.get("head_dim", hidden // max(n_heads, 1)))
    total_params = int(manifest.get("model_total_params", 0))
    key_param_counts: dict[str, int] = {}
    sf_files = sorted(init_model_dir.glob("*.safetensors"))
    if sf_files and (total_params <= 0 or int(manifest.get("model_active_params", 0)) <= 0):
        from safetensors import safe_open  # type: ignore

        counted_total = 0
        for sf_path in sf_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    shape = sf.get_slice(k).get_shape()
                    p_cnt = 1
                    for d in shape:
                        p_cnt *= int(d)
                    key_param_counts[k] = p_cnt
                    counted_total += p_cnt
        if total_params <= 0:
            total_params = counted_total
    manifest_active = int(manifest.get("model_active_params", 0))
    active_params = (
        manifest_active
        if manifest_active > 0
        else estimate_active_params(total_params, text_cfg, key_param_counts or None)
    )
    model_stats = {
        "total_params": total_params,
        "active_params": active_params,
        "num_hidden_layers": n_layers,
        "num_attention_heads": n_heads,
        "head_dim": head_dim,
        "vocab_size": int(text_cfg.get("vocab_size", 0)),
    }

    timed_sec = max(float(tel_b.get("timed_window_sec") or 1e-6), 1e-6)
    eff_tps = compute_effective_tps(
        timed_input_tokens=int(manifest["stage_b_timed_input_tokens"]),
        timed_window_sec=timed_sec,
        num_devices=tier.num_devices,
    )
    mfu = compute_mfu_pct(
        effective_tps_per_device=eff_tps,
        model_stats=model_stats,
        scenario_type=spec.scenario_type,
        avg_seq_len=float(manifest["avg_seq_len"]),
        hardware_profile_name=tier.hardware_profile,
    )
    tail_k = max(1, min(5, len(step_losses)))
    peak_mem = tel_b.get("peak_memory", {})

    snapshot: dict[str, Any] = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "oracle_source": "trivial_pure_pytorch_v0",
        "oracle_logits_check": logits_chk,
        "oracle_convergence_check": conv_chk,
        "model_name_or_path": tier.model_name_or_path,
        "model_stats": model_stats,
        "step0_loss": float(tel_a["steps"][0]["loss"]),
        "step0_extra": tel_a["steps"][0].get("extra", {}),
        "step_losses": [round(x, 6) for x in step_losses],
        "train_loss_tail_mean": round(sum(step_losses[-tail_k:]) / tail_k, 6),
        "init_eval_probe_loss": init_eval["eval_probe_loss"],
        "eval_probe_loss": final_eval["eval_probe_loss"],
        "eval_probe_ppl": final_eval["eval_probe_ppl"],
        "baseline_effective_tps_per_device": round(eff_tps, 2),
        "baseline_mfu_pct": mfu,
        "baseline_peak_mem_allocated_gb": float(peak_mem.get("allocated_gb", 0.0)),
        "baseline_peak_mem_reserved_gb": float(peak_mem.get("reserved_gb", 0.0)),
        "baseline_timed_window_sec": round(timed_sec, 4),
        "llamafactory_ref_tps_per_device": llamafactory_ref_tps,
        "init_ckpt_dir": str(init_model_dir.resolve()),
        "step1_ckpt_dir": str(step1_dir.resolve()),
        "final_ckpt_dir": str(final_dir.resolve()),
    }
    (golden_out_dir / "golden_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    if harbor_out_dir is not None:
        assemble_harbor_bundle(
            spec=spec,
            tier=tier,
            trivial_dir=trivial_dir,
            frozen_data_dir=frozen_data_dir,
            golden_dir=golden_out_dir,
            harbor_out_dir=harbor_out_dir,
            problem_md_path=task_path.resolve().parent / "PROBLEM.md",
        )

    return snapshot


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1: Verify trivial_v0 on GPU & freeze Harbor Benchmark.")
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--trivial-dir", type=Path, required=True)
    p.add_argument("--init-model-dir", type=Path, required=True)
    p.add_argument("--frozen-data-dir", type=Path, required=True)
    p.add_argument("--golden-dir", type=Path, required=True)
    p.add_argument("--harbor-out-dir", type=Path, default=None)
    p.add_argument("--llamafactory-ref-tps", type=float, default=None)
    p.add_argument("--skip-logits-check", action="store_true")
    args = p.parse_args()

    snap = freeze_benchmark_on_gpu(
        task_path=args.task,
        tier_name=args.tier,
        trivial_dir=args.trivial_dir,
        init_model_dir=args.init_model_dir,
        frozen_data_dir=args.frozen_data_dir,
        golden_out_dir=args.golden_dir,
        harbor_out_dir=args.harbor_out_dir,
        llamafactory_ref_tps=args.llamafactory_ref_tps,
        skip_logits_check=args.skip_logits_check,
    )
    print(json.dumps(snap, indent=2))


if __name__ == "__main__":
    main()
