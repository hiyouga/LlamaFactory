"""Stage 1 Authoring Agent: use Codex CLI to generate & verify a Trivial Pure-PyTorch v0 baseline.

Given ONLY a scenario spec (`task.yaml`) and initial HuggingFace model directory, this script
invokes Codex (with `scaffold_bootstrap.md`) to create a simple, readable, unoptimized 4-file
pure-PyTorch `trivial_v0/` implementation and validates it via `verify_forward_logits_vs_hf`
before Stage 1 freezes it into a Harbor benchmark task.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path
from typing import Any

from autoresearch.harness.anti_hack import audit_workspace
from autoresearch.harness.task_spec import load_task_spec

from .verify_oracle import verify_forward_logits_vs_hf


def build_authoring_prompt(
    task_path: Path,
    tier_name: str,
    model_dir: Path,
    trivial_dir: Path,
    skills_dir: Path,
    ref_modeling_file: Path | None = None,
    prev_error: str | None = None,
) -> str:
    err_block = f"\nPrevious verification failed with:\n```\n{prev_error}\n```\nFix this exact issue.\n" if prev_error else ""
    ref_line = (
        f"   Also inspect the reference mathematical definition in `{ref_modeling_file}` so every norm, RoPE, gate, "
        f"conv1d, DeltaNet/Attention/MoE detail is 100% mathematically exact.\n"
        if ref_modeling_file
        else ""
    )
    return (
        f"You are running Stage 1 (Benchmark Authoring) for LLaMA-Factory AutoResearch.\n"
        f"Your job is to create a SIMPLE, UNOPTIMIZED, MATHEMATICALLY EXACT pure-PyTorch `trivial_v0` "
        f"training baseline inside `{trivial_dir}`.\n"
        f"1. Read `{task_path}` (tier `{tier_name}`), `{skills_dir / 'training-optimizer' / 'references' / 'scaffold_bootstrap.md'}`, "
        f"and `{model_dir / 'config.json'}`.\n"
        f"{ref_line}"
        f"2. Write clean, readable pure-PyTorch files inside `{trivial_dir}`: `model.py`, `data.py`, `parallel.py`, `train.py`.\n"
        f"   - Do NOT import `transformers` modeling classes or `llamafactory` or `accelerate` inside `{trivial_dir}`.\n"
        f"   - Do NOT apply tricky performance optimizations (no custom Triton kernels, no QKV fusion, no packing) — "
        f"clarity and 100% mathematical fidelity to the model architecture are the ONLY goals.\n"
        f"3. `model.py` MUST expose `load_trivial_model(model_dir: Path, dtype: torch.dtype)` returning a module "
        f"whose `forward(input_ids, attention_mask=None, labels=None)` returns `(logits, loss)` and whose "
        f"`export_hf_safetensors(src_model_dir, out_dir, state_dict_override=None)` writes exact HuggingFace-compatible "
        f"`model.safetensors` + copies `config.json` and tokenizer files.\n"
        f"4. For multi-GPU (`num_devices > 1`), `parallel.py` should use PyTorch native FSDP2 (`torch.distributed.fsdp.fully_shard`) "
        f"with activation checkpointing if needed so peak reserved VRAM stays safely under the tier budget, and gather full state_dict "
        f"on rank 0 (`torch.distributed.checkpoint.state_dict.get_model_state_dict` or `.full_tensor()`) before exporting safetensors.\n"
        f"5. `train.py` MUST follow `contracts/train_contract.md` (exact CLI flags including `--lr-total-steps`, cosine LR with "
        f"`lr_mult=(step+1)/num_warmup` for `step < num_warmup`, `BenchTelemetry` `on_step_begin`/`on_step_end`/`finalize`, "
        f"and checkpoint export AFTER `telemetry.finalize()`).\n"
        f"6. Verify syntax with `python -m py_compile {trivial_dir}/*.py` before finishing.\n"
        f"{err_block}"
    )


def author_trivial_baseline(
    task_path: Path,
    tier_name: str,
    model_dir: Path,
    train_slice_jsonl: Path,
    trivial_dir: Path,
    codex_cmd: str = "codex exec --sandbox workspace-write -",
    max_attempts: int = 3,
    ref_modeling_file: Path | None = None,
    skip_gpu_logits_check: bool = False,
) -> dict[str, Any]:
    spec = load_task_spec(task_path)
    trivial_dir.mkdir(parents=True, exist_ok=True)
    skills_dir = task_path.resolve().parents[3] / "skills"

    first_rec = json.loads(train_slice_jsonl.read_text(encoding="utf-8").splitlines()[0])
    sample_ids = list(first_rec["input_ids"])

    last_err: str | None = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_authoring_prompt(
            task_path=task_path,
            tier_name=tier_name,
            model_dir=model_dir,
            trivial_dir=trivial_dir,
            skills_dir=skills_dir,
            ref_modeling_file=ref_modeling_file,
            prev_error=last_err,
        )
        proc = subprocess.run(
            shlex.split(codex_cmd),
            input=prompt,
            cwd=str(trivial_dir.parent),
            text=True,
            capture_output=True,
            timeout=900,
        )
        if proc.returncode != 0:
            last_err = f"Codex exited with rc={proc.returncode}: {(proc.stderr or proc.stdout)[-800:]}"
            continue

        audit = audit_workspace(trivial_dir)
        if not audit.passed:
            last_err = f"Static audit failed: {audit.violations}"
            continue

        if skip_gpu_logits_check:
            return {"passed": True, "attempts": attempt, "trivial_dir": str(trivial_dir)}

        chk = verify_forward_logits_vs_hf(
            trivial_workspace_dir=trivial_dir,
            model_dir=model_dir,
            sample_input_ids=sample_ids,
            precision=spec.algorithm.precision,
        )
        if chk["passed"]:
            return {"passed": True, "attempts": attempt, "logits_check": chk, "trivial_dir": str(trivial_dir)}
        last_err = chk.get("reason", "Unknown logits verification error")

    return {"passed": False, "attempts": max_attempts, "reason": last_err}


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1: Author & verify a Trivial Pure-PyTorch v0 baseline.")
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--train-slice", type=Path, required=True)
    p.add_argument("--trivial-dir", type=Path, required=True)
    p.add_argument("--ref-modeling-file", type=Path, default=None)
    p.add_argument("--codex-cmd", type=str, default="codex exec --sandbox workspace-write -")
    p.add_argument("--max-attempts", type=int, default=3)
    args = p.parse_args()

    res = author_trivial_baseline(
        task_path=args.task,
        tier_name=args.tier,
        model_dir=args.model_dir,
        train_slice_jsonl=args.train_slice,
        trivial_dir=args.trivial_dir,
        codex_cmd=args.codex_cmd,
        max_attempts=args.max_attempts,
        ref_modeling_file=args.ref_modeling_file,
    )
    print(json.dumps(res, indent=2))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
