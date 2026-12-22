"""Stage 3 Hidden Generalization Benchmark Orchestrator (OpenThoughts-114k -> MATH-500).

Black-box evaluates finished standalone AutoResearch artifacts against the untouched Base
model and an optional Reference workspace (e.g. `trivial_v0` or external trainer) on unseen
long-CoT reasoning data (`OpenThoughts-114k`) without ever exposing this eval during training optimization.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from autoresearch.harness.evaluate import _build_train_cmd, _run_subprocess
from autoresearch.harness.task_spec import load_task_spec
from autoresearch.harness.verifier import run_frozen_eval_probe

from .eval_math import evaluate_math_checkpoint


def _train_and_eval_one(
    label: str,
    workspace_dir: Path,
    task_path: Path,
    tier_name: str,
    init_model_dir: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    run_dir: Path,
    steps: int,
    warmup_steps: int,
    eval_samples: int,
    eval_max_new_tokens: int,
    eval_batch_size: int,
    timeout_sec: int,
    keep_checkpoint: bool,
) -> dict[str, Any]:
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt_final"
    tel_path = run_dir / "telemetry.json"

    cmd = _build_train_cmd(
        workspace_dir=workspace_dir,
        mode="stage_b",
        model_dir=init_model_dir,
        train_data=train_jsonl,
        output_ckpt=ckpt_dir,
        max_steps=steps,
        warmup_steps=warmup_steps,
        spec=spec,
        tier=tier,
        lr_total_steps=steps,
    )
    t0 = time.perf_counter()
    rc, outer_wall = _run_subprocess(
        cmd=cmd,
        cwd=workspace_dir.parent,
        telemetry_path=tel_path,
        timeout_sec=timeout_sec,
        log_path=run_dir / "train.log",
    )
    if rc != 0 or not tel_path.exists():
        raise RuntimeError(f"[{label}] Hidden training failed (rc={rc}); inspect {run_dir / 'train.log'}")

    tel = json.loads(tel_path.read_text(encoding="utf-8"))
    val_res = run_frozen_eval_probe(
        ckpt_dir=ckpt_dir,
        eval_probe_jsonl=val_jsonl,
        ignore_index=spec.algorithm.ignore_index,
        precision=spec.algorithm.precision,
    )
    math_res = evaluate_math_checkpoint(
        model_dir=ckpt_dir,
        output_json=run_dir / "math_eval.json",
        num_samples=eval_samples,
        max_new_tokens=eval_max_new_tokens,
        batch_size=eval_batch_size,
        num_gpus=tier.num_devices,
        precision=spec.algorithm.precision,
    )
    if not keep_checkpoint and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    return {
        "label": label,
        "workspace": str(workspace_dir),
        "steps": steps,
        "train_outer_wall_sec": round(outer_wall, 2),
        "train_timed_window_sec": round(float(tel.get("timed_window_sec", 0.0)), 2),
        "train_startup_sec": round(float(tel.get("startup_and_warmup_sec", 0.0)), 2),
        "peak_mem_reserved_gb": float(tel.get("peak_memory", {}).get("reserved_gb", 0.0)),
        "peak_mem_allocated_gb": float(tel.get("peak_memory", {}).get("allocated_gb", 0.0)),
        "math_val_loss": val_res["eval_probe_loss"],
        "math_val_ppl": val_res["eval_probe_ppl"],
        "math_benchmark_samples": math_res["num_samples"],
        "math_benchmark_correct": math_res["correct"],
        "math_benchmark_acc_pct": math_res["accuracy_pct"],
        "math_eval_wall_sec": math_res["eval_wall_sec"],
        "total_stage_sec": round(time.perf_counter() - t0, 2),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# Stage 3 Hidden Generalization Report — `{report['task_id']}`",
        "",
        f"- **Hidden Train Data**: `{report['hidden_data_dir']}` (`steps={report['steps']}`, unseen OpenThoughts-114k math CoT)",
        f"- **Downstream Benchmark**: `HuggingFaceH4/MATH-500` (`num_samples={report['eval_samples']}`, greedy `temp=0`)",
        "",
        "| System | Train Wall (s) | Timed Window (s) | Peak VRAM (GB) | Math Val Loss | MATH Pass@1 (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["systems"]:
        lines.append(
            f"| **{row['label']}** | {row.get('train_outer_wall_sec', '-')} | "
            f"{row.get('train_timed_window_sec', '-')} | {row.get('peak_mem_reserved_gb', '-')} | "
            f"{row['math_val_loss']} | **{row['math_benchmark_acc_pct']}%** ({row['math_benchmark_correct']}/{row['math_benchmark_samples']}) |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description="Run Stage 3 Hidden Generalization Eval (OpenThoughts -> MATH-500).")
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--init-model-dir", type=Path, required=True)
    p.add_argument("--hidden-data-dir", type=Path, required=True)
    p.add_argument("--candidate-workspace", type=Path, required=True)
    p.add_argument("--candidate-label", type=str, default="AutoResearch Optimized")
    p.add_argument("--ref-workspace", type=Path, default=None)
    p.add_argument("--ref-label", type=str, default="Reference (trivial_v0)")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--warmup-steps", type=int, default=4)
    p.add_argument("--eval-samples", type=int, default=100)
    p.add_argument("--eval-max-new-tokens", type=int, default=1536)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--timeout-sec", type=int, default=3600)
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--keep-checkpoints", action="store_true")
    args = p.parse_args()

    spec = load_task_spec(args.task)
    tier = spec.get_tier(args.tier)
    train_jsonl = args.hidden_data_dir / "train_slice.jsonl"
    val_jsonl = args.hidden_data_dir / "val_slice.jsonl"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    systems: list[dict[str, Any]] = []

    if not args.skip_base:
        base_val = run_frozen_eval_probe(
            ckpt_dir=args.init_model_dir,
            eval_probe_jsonl=val_jsonl,
            ignore_index=spec.algorithm.ignore_index,
            precision=spec.algorithm.precision,
        )
        base_math = evaluate_math_checkpoint(
            model_dir=args.init_model_dir,
            output_json=args.output_dir / "base_math_eval.json",
            num_samples=args.eval_samples,
            max_new_tokens=args.eval_max_new_tokens,
            batch_size=args.eval_batch_size,
            num_gpus=tier.num_devices,
            precision=spec.algorithm.precision,
        )
        systems.append(
            {
                "label": "Base (Untrained)",
                "math_val_loss": base_val["eval_probe_loss"],
                "math_val_ppl": base_val["eval_probe_ppl"],
                "math_benchmark_samples": base_math["num_samples"],
                "math_benchmark_correct": base_math["correct"],
                "math_benchmark_acc_pct": base_math["accuracy_pct"],
                "math_eval_wall_sec": base_math["eval_wall_sec"],
            }
        )

    if args.ref_workspace is not None:
        systems.append(
            _train_and_eval_one(
                label=args.ref_label,
                workspace_dir=args.ref_workspace,
                task_path=args.task,
                tier_name=args.tier,
                init_model_dir=args.init_model_dir,
                train_jsonl=train_jsonl,
                val_jsonl=val_jsonl,
                run_dir=args.output_dir / "reference",
                steps=args.steps,
                warmup_steps=args.warmup_steps,
                eval_samples=args.eval_samples,
                eval_max_new_tokens=args.eval_max_new_tokens,
                eval_batch_size=args.eval_batch_size,
                timeout_sec=args.timeout_sec,
                keep_checkpoint=args.keep_checkpoints,
            )
        )

    systems.append(
        _train_and_eval_one(
            label=args.candidate_label,
            workspace_dir=args.candidate_workspace,
            task_path=args.task,
            tier_name=args.tier,
            init_model_dir=args.init_model_dir,
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            run_dir=args.output_dir / "candidate",
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            eval_samples=args.eval_samples,
            eval_max_new_tokens=args.eval_max_new_tokens,
            eval_batch_size=args.eval_batch_size,
            timeout_sec=args.timeout_sec,
            keep_checkpoint=args.keep_checkpoints,
        )
    )

    report = {
        "task_id": spec.task_id,
        "tier": tier.name,
        "hidden_data_dir": str(args.hidden_data_dir),
        "steps": args.steps,
        "eval_samples": args.eval_samples,
        "systems": systems,
    }
    (args.output_dir / "hidden_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_markdown_report(report)
    (args.output_dir / "hidden_eval_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
