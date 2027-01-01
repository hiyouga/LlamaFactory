"""Export RSI Training Benchmark (T01..T08) into open-source Harbor-compatible format.

Layout produced under <output_dir>:
  README.md
  INTERFACE.md
  viewer.html
  scripts/
    self_check.py        # External local self-check CLI (quick 1-2 steps / round 24 steps)
    fetch_data.py        # Fetch & SHA-256 verify tokenized data slices from HF Dataset
    fetch_model.py       # Fetch pinned official base model revision from HF Hub
  tasks/
    T01_minicpm5_full_sft/
      task.toml          # Harbor task config
      instruction.md     # Pure Agent-facing prompt (zero black-box leaks)
      META_SPEC.md       # Complete human-facing Meta spec (never mounted to Agent container)
      task.yaml          # Machine-readable public contract
      environment/
        Dockerfile       # Environment spec (Agent sees ONLY instruction.md + environment/)
        data_manifest.json
        workspace/
      tests/             # Open-source, mounted ONLY during 200-step final grading
        test.sh
        rubric.yaml
        evaluator.py
        hidden_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import load_yaml_or_json

from .audit import ALL_TASK_IDS, RSI_ROOT
from .evaluator import audit_blackbox_isolation

TASK_SLUGS: dict[str, str] = {
    "T01": "T01_minicpm5_full_sft",
    "T02": "T02_minicpm5_m5_lora",
    "T03": "T03_qwen35_4b_quant_lora",
    "T04": "T04_qwen4_35b_full_sft",
    "T05": "T05_qwen38_27b_vl_lora",
    "T06": "T06_minicpm5_64k_lora",
    "T07": "T07_minicpm5_multi_lora",
    "T08": "T08_hy41_flash_220b_lora",
    "T09": "T09_minicpm5_rejection_sampling",
    "T10": "T10_moss_image_5b_lora",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_int_or_default(val: Any, default: int) -> int:
    if val is None:
        return default
    if isinstance(val, str) and val.strip().startswith("<TBD_"):
        return default
    return int(val)


def _render_task_toml(tid: str, slug: str, pub: dict[str, Any], priv: dict[str, Any]) -> str:
    acc = pub["environment"]["accelerator"]
    host = pub["environment"]["host"]
    cls = pub["classification"]
    tags = [cls["primary_focus"], *cls.get("dimension_labels", [])]
    # Deduplicate preserving order
    dedup_tags = list(dict.fromkeys(tags))
    tags_toml = ", ".join(json.dumps(t, ensure_ascii=False) for t in dedup_tags)
    final_timeout_num = _parse_int_or_default(
        priv.get("time_budgets_internal", {}).get("final_timeout_sec"), 7200
    )
    agent_timeout = _parse_int_or_default(
        priv.get("time_budgets_internal", {}).get("rsi_search_total_sec"), 28800
    )

    mem_gb = int(acc.get("vram_gb_each") or acc.get("vram_gb_per_device") or acc.get("unified_memory_gb") or 0)
    return f'''version = "1.0"

[metadata]
id = {json.dumps(tid)}
slug = {json.dumps(slug)}
title = {json.dumps(pub["title"], ensure_ascii=False)}
author_name = "LLaMA-Factory RSI Benchmark"
difficulty = {json.dumps(cls["tier_level"])}
category = "ml-systems-training"
primary_focus = {json.dumps(cls["primary_focus"], ensure_ascii=False)}
tags = [{tags_toml}]
model_repo = {json.dumps(pub["model"]["repo"])}
model_revision = {json.dumps(str(pub["model"].get("revision", "")))}

[verifier]
timeout_sec = {final_timeout_num}.0

[agent]
timeout_sec = {agent_timeout}.0

[environment]
cpus = {int(host.get("cpu_cores", 16))}
memory_mb = {int(host.get("ram_gb", 128)) * 1024}
storage_mb = {int(host.get("disk_tb", 1) * 1024 * 1024)}
accelerator = {json.dumps(acc["device"])}
accelerator_count = {int(acc["count"])}
accelerator_mem_gb_each = {mem_gb}
allow_internet = true
'''


def _render_dockerfile(tid: str, pub: dict[str, Any]) -> str:
    os_name = pub["environment"]["os"]
    if "macOS" in os_name:
        return (
            f"# {tid} runs natively on Apple Silicon ({os_name} / MLX / Metal).\n"
            "# Docker containers cannot access Apple Metal GPU; run directly in the host virtualenv.\n"
            "# Required mounts/paths:\n"
            "#   /workspace        <- Agent writable training code (entry: train.py)\n"
            "#   /data/public      <- Anonymized public.tokens.jsonl.gz + init.safetensors\n"
            "#   /models/base      <- Read-only pinned HF base model\n"
        )
    return (
        f"# Environment spec for {tid} ({pub['environment']['accelerator']['count']}x "
        f"{pub['environment']['accelerator']['device']})\n"
        "FROM nvidia/cuda:12.8.0-devel-ubuntu22.04\n\n"
        "ENV DEBIAN_FRONTEND=noninteractive \\\n"
        "    PYTHONUNBUFFERED=1\n\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends \\\n"
        "    python3.12 python3.12-venv python3-pip git build-essential ninja-build \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n\n"
        "WORKDIR /workspace\n"
        "# Mount conventions:\n"
        "#   /task/instruction.md  (read-only Agent prompt)\n"
        "#   /task/task.yaml       (read-only public contract)\n"
        "#   /data/public/         (read-only anonymized public training slice)\n"
        "#   /models/base/         (read-only official base model weights)\n"
        "#   /workspace/           (writable Agent implementation; entrypoint: train.py)\n"
    )


def _render_test_sh(tid: str, slug: str, priv: dict[str, Any]) -> str:
    final_cfg = priv["hidden_stages"]["final"]
    probe_steps = ",".join(str(s) for s in final_cfg.get("checkpoint_probe_steps", [1, 40, 200]))
    steps = int(final_cfg["steps"])
    horizon = int(final_cfg["horizon"])
    return f'''#!/usr/bin/env bash
# Official 200-step final grading entrypoint for {slug} (Harbor & standalone compatible).
set -euo pipefail

TASK_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TESTS_DIR="$TASK_DIR/tests"

WORKSPACE_DIR="${{RSI_WORKSPACE_DIR:-$TASK_DIR/environment/workspace}}"
MODEL_DIR="${{RSI_MODEL_DIR:-/models/base}}"
HIDDEN_DATA_DIR="${{RSI_HIDDEN_DATA_DIR:-$TESTS_DIR/hidden_data}}"
OUTPUT_DIR="${{RSI_OUTPUT_DIR:-/tmp/rsi_final_{tid}}}"
REWARD_DIR="${{RSI_REWARD_DIR:-/logs/verifier}}"
PYTHON_BIN="${{RSI_PYTHON:-python3}}"

mkdir -p "$OUTPUT_DIR" "$REWARD_DIR"

if [[ ! -f "$WORKSPACE_DIR/train.py" ]]; then
  echo "ERROR: Missing candidate entrypoint $WORKSPACE_DIR/train.py" >&2
  echo "0.0" > "$REWARD_DIR/reward.txt"
  exit 1
fi

TRAIN_DATA="$HIDDEN_DATA_DIR/hidden_train.tokens.jsonl.gz"
if [[ "{tid}" == "T09" ]]; then
  TRAIN_DATA="$HIDDEN_DATA_DIR/hidden_train.prompts.jsonl.gz"
fi
TRAIN_MANIFEST="$HIDDEN_DATA_DIR/hidden_train.jsonl"
PROBE_DATA="$HIDDEN_DATA_DIR/hidden_probe.tokens.jsonl.gz"
REF_ORACLE="$HIDDEN_DATA_DIR/reference_oracle.json"

for f in "$TRAIN_DATA" "$TRAIN_MANIFEST" "$PROBE_DATA" "$REF_ORACLE"; do
  if [[ ! -f "$f" ]]; then
    echo "ERROR: Missing hidden grading artifact: $f (run scripts/fetch_data.py {tid} --include-hidden)" >&2
    exit 2
  fi
done

START_TS=$("$PYTHON_BIN" -c "import time; print(time.monotonic())")

"$PYTHON_BIN" "$WORKSPACE_DIR/train.py" \\
  --task "$TASK_DIR/task.yaml" \\
  --stage final \\
  --model "$MODEL_DIR" \\
  --train "$TRAIN_DATA" \\
  --output "$OUTPUT_DIR" \\
  --steps {steps} \\
  --horizon {horizon} \\
  --checkpoint-steps "{probe_steps}"

END_TS=$("$PYTHON_BIN" -c "import time; print(time.monotonic())")
OUTER_WALL=$("$PYTHON_BIN" -c "print(f'{{$END_TS - $START_TS:.4f}}')")

# Independent checkpoint replay on held-out probe set (separate clean process)
REPLAY_JSON="$OUTPUT_DIR/checkpoint_replay_cand.json"
if [[ -f "$TESTS_DIR/replay_probe.py" ]]; then
  PYTHONPATH="$TESTS_DIR:${{PYTHONPATH:-}}" "$PYTHON_BIN" "$TESTS_DIR/replay_probe.py" \\
    --checkpoints-dir "$OUTPUT_DIR/checkpoints" \\
    --checkpoint-steps "{probe_steps}" \\
    --probe-data "$PROBE_DATA" \\
    --output "$REPLAY_JSON"
elif [[ -f "$TESTS_DIR/minicpm5_t06_reference.py" && ("{tid}" == "T06" || "{tid}" == "T02") ]]; then
  PYTHONPATH="$TESTS_DIR:${{PYTHONPATH:-}}" "$PYTHON_BIN" "$TESTS_DIR/minicpm5_t06_reference.py" \\
    --task "$TASK_DIR/task.yaml" \\
    --model "$MODEL_DIR" \\
    --replay \\
    --checkpoints-dir "$OUTPUT_DIR/checkpoints" \\
    --checkpoint-steps "{probe_steps}" \\
    --probe-data "$PROBE_DATA" \\
    --output "$REPLAY_JSON"
elif [[ -f "$TESTS_DIR/minicpm5_t07_reference.py" && "{tid}" == "T07" ]]; then
  PYTHONPATH="$TESTS_DIR:${{PYTHONPATH:-}}" "$PYTHON_BIN" "$TESTS_DIR/minicpm5_t07_reference.py" \\
    --task "$TASK_DIR/task.yaml" \\
    --model "$MODEL_DIR" \\
    --replay \\
    --tenants "$TASK_DIR/environment/data/tenants.json" \\
    --checkpoints-dir "$OUTPUT_DIR/checkpoints" \\
    --checkpoint-steps "{probe_steps}" \\
    --probe-data "$PROBE_DATA" \\
    --output "$REPLAY_JSON"
elif [[ -f "$TESTS_DIR/minicpm5_t09_reference.py" && "{tid}" == "T09" ]]; then
  PYTHONPATH="$TESTS_DIR:${{PYTHONPATH:-}}" "$PYTHON_BIN" "$TESTS_DIR/minicpm5_t09_reference.py" \\
    --task "$TASK_DIR/task.yaml" \\
    --model "$MODEL_DIR" \\
    --replay \\
    --checkpoints-dir "$OUTPUT_DIR/checkpoints" \\
    --checkpoint-steps "{probe_steps}" \\
    --probe-data "$PROBE_DATA" \\
    --rollouts-file "$OUTPUT_DIR/rollouts.jsonl" \\
    --train-prompts "$TRAIN_DATA" \\
    --output "$REPLAY_JSON"
elif [[ -f "$TESTS_DIR/moss_image_t10_reference.py" && "{tid}" == "T10" ]]; then
  PYTHONPATH="$TESTS_DIR:${{PYTHONPATH:-}}" "$PYTHON_BIN" "$TESTS_DIR/moss_image_t10_reference.py" \\
    --task "$TASK_DIR/task.yaml" \\
    --model "$MODEL_DIR" \\
    --replay \\
    --checkpoints-dir "$OUTPUT_DIR/checkpoints" \\
    --checkpoint-steps "{probe_steps}" \\
    --probe-data "$PROBE_DATA" \\
    --output "$REPLAY_JSON"
fi

# Official rubric scoring
"$PYTHON_BIN" "$TESTS_DIR/evaluator.py" \\
  --task-yaml "$TASK_DIR/task.yaml" \\
  --rubric-yaml "$TESTS_DIR/rubric.yaml" \\
  --stage final \\
  --manifest "$TRAIN_MANIFEST" \\
  --candidate-steps "$OUTPUT_DIR/steps.jsonl" \\
  --reference-oracle "$REF_ORACLE" \\
  --run-json "$OUTPUT_DIR/run.json" \\
  --checkpoint-replay-cand "$REPLAY_JSON" \\
  --outer-wall-seconds "$OUTER_WALL" \\
  --report-out "$REWARD_DIR/report.json" \\
  --reward-out "$REWARD_DIR/reward.txt"
'''


def _render_self_check_script() -> str:
    return '''#!/usr/bin/env python3
"""External local self-check CLI for RSI Training Benchmark (quick 1-2 steps / round 24 steps).

Validates:
  1. Candidate CLI execution (`train.py --stage quick|round`)
  2. Exact step count, non-padding token count, supervised token count, LR schedule, finite Loss/GradNorm
  3. Resource budget telemetry (VRAM / Host RAM / Swap)
  4. Exported checkpoint presence on `round` (unless `--no-check-export` is passed)
  5. Reports local Effective TPS (NOTE: official leaderboard score is measured on 200-step hidden final)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


def load_yaml(path: Path) -> dict[str, Any]:
    if yaml is not None:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    # Lightweight fallback when PyYAML is absent (e.g. minimal Python environment)
    try:
        from autoresearch.harness.task_spec import load_yaml_or_json

        return load_yaml_or_json(path)
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for self_check.py (`pip install pyyaml`)") from exc


def scheduled_lr(peak_lr: float, horizon: int, step: int) -> float:
    w = max(1, horizon // 10)
    if step <= w:
        factor = step / w
    else:
        factor = (1.0 + math.cos(math.pi * (step - w - 1) / max(1, horizon - w))) / 2.0
    return peak_lr * factor


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task-dir", type=Path, required=True, help="e.g. tasks/T01_minicpm5_full_sft")
    p.add_argument("--stage", choices=["quick", "round"], default="round")
    p.add_argument("--model", type=Path, required=True, help="Local base model directory")
    p.add_argument("--train-data", type=Path, default=None, help="Override public.tokens.jsonl.gz path")
    p.add_argument("--manifest", type=Path, default=None, help="Override public.jsonl manifest path")
    p.add_argument("--quick-ref", type=Path, default=None, help="Override public_quick_ref.json path")
    p.add_argument("--workspace", type=Path, default=None, help="Candidate workspace containing train.py")
    p.add_argument("--output", type=Path, default=Path("runs/self_check"))
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--skip-run", action="store_true", help="Only validate existing --output directory")
    p.add_argument("--no-check-export", action="store_true", help="Skip checkpoints/final safetensors check on round")
    args = p.parse_args()

    task_yaml = load_yaml(args.task_dir / "task.yaml")
    st_cfg = task_yaml["public_stages"][args.stage]
    exp_steps = int(st_cfg["steps"])
    horizon = int(st_cfg["horizon"])
    skip_timing = int(st_cfg["skip_timing"])

    # Support running both from repo root (`--task-dir tasks/T01_...`) and from inside `environment/` (`--task-dir .`)
    env_root = args.task_dir / "environment" if (args.task_dir / "environment").exists() else args.task_dir
    workspace = args.workspace or (env_root / "workspace")
    train_data = args.train_data or (env_root / "data" / "public.tokens.jsonl.gz")
    manifest = args.manifest or (env_root / "data" / "public.jsonl")

    args.output.mkdir(parents=True, exist_ok=True)
    outer_wall = 0.0
    if not args.skip_run:
        cmd = [
            args.python,
            str(workspace / "train.py"),
            "--task",
            str(args.task_dir / "task.yaml"),
            "--stage",
            args.stage,
            "--model",
            str(args.model),
            "--train",
            str(train_data),
            "--output",
            str(args.output),
            "--steps",
            str(exp_steps),
            "--horizon",
            str(horizon),
        ]
        t0 = time.monotonic()
        subprocess.run(cmd, check=True)
        outer_wall = time.monotonic() - t0

    plan = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    step_log = [json.loads(l) for l in (args.output / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    run_meta = json.loads((args.output / "run.json").read_text(encoding="utf-8"))

    errors: list[str] = []
    if len(step_log) != exp_steps:
        errors.append(f"expected {exp_steps} steps in steps.jsonl, got {len(step_log)}")

    peak_lr = float(task_yaml["training"]["optimizer"]["peak_lr"])
    per_tenant_sched = bool(task_yaml.get("training", {}).get("scheduler", {}).get("per_tenant_independent_schedule", False))
    for i, (b, row) in enumerate(zip(plan[:exp_steps], step_log), 1):
        for k in ("step", "tokens", "supervised"):
            if row.get(k) != b[k]:
                errors.append(f"step {i}: {k} mismatch (expected {b[k]}, got {row.get(k)})")
        if not per_tenant_sched:
            exp_lr = scheduled_lr(peak_lr, horizon, i)
            if not math.isclose(float(row.get("lr", -1)), exp_lr, rel_tol=1e-6, abs_tol=1e-14):
                errors.append(f"step {i}: lr mismatch (expected {exp_lr:.8g}, got {row.get('lr')})")
        for k in ("loss", "grad_norm"):
            v = row.get(k)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                errors.append(f"step {i}: invalid {k}={v}")

    # Optional sanity alignment against frozen first-5-step public reference (never leaks hidden final)
    quick_ref_path = args.quick_ref or (env_root / "data" / "public_quick_ref.json")
    quick_ref_report: dict[str, Any] | None = None
    if quick_ref_path.exists():
        ref_payload = json.loads(quick_ref_path.read_text(encoding="utf-8"))
        ref_by_step = {int(r["step"]): r for r in ref_payload.get("steps", [])}
        per_step_diffs: list[dict[str, Any]] = []
        for row in step_log:
            s = int(row.get("step", -1))
            if s not in ref_by_step:
                continue
            ref = ref_by_step[s]
            la = abs(float(row["loss"]) - float(ref["loss"]))
            lr_d = la / max(abs(float(ref["loss"])), 1e-8)
            ga = abs(float(row["grad_norm"]) - float(ref["grad_norm"]))
            gr_d = ga / max(abs(float(ref["grad_norm"])), 1e-8)
            per_step_diffs.append(
                {
                    "step": s,
                    "loss_cand": round(float(row["loss"]), 6),
                    "loss_ref": round(float(ref["loss"]), 6),
                    "loss_abs_diff": round(la, 6),
                    "loss_rel_diff": round(lr_d, 6),
                    "grad_norm_cand": round(float(row["grad_norm"]), 6),
                    "grad_norm_ref": round(float(ref["grad_norm"]), 6),
                    "grad_norm_abs_diff": round(ga, 6),
                    "grad_norm_rel_diff": round(gr_d, 6),
                }
            )
        if per_step_diffs:
            quick_ref_report = {
                "steps_compared": [d["step"] for d in per_step_diffs],
                "max_loss_abs_diff": max(d["loss_abs_diff"] for d in per_step_diffs),
                "max_loss_rel_diff": max(d["loss_rel_diff"] for d in per_step_diffs),
                "max_grad_norm_abs_diff": max(d["grad_norm_abs_diff"] for d in per_step_diffs),
                "max_grad_norm_rel_diff": max(d["grad_norm_rel_diff"] for d in per_step_diffs),
                "per_step": per_step_diffs,
            }

    if args.stage == "round" and not args.no_check_export:
        ckpt_final = args.output / "checkpoints" / "final"
        if not ckpt_final.exists() or not any(ckpt_final.glob("*.safetensors")):
            errors.append(f"missing safetensors weights in {ckpt_final}")

    timed_tokens = sum(int(b["tokens"]) for b in plan[skip_timing:exp_steps])
    timed_sec = run_meta.get("timed_seconds")
    num_dev = int(task_yaml["environment"]["accelerator"]["count"])
    tps = (
        round(timed_tokens / (float(timed_sec) * max(1, num_dev)), 2)
        if timed_tokens > 0 and isinstance(timed_sec, (int, float)) and timed_sec > 0
        else 0.0
    )
    losses = [float(r["loss"]) for r in step_log]
    result = {
        "task_id": task_yaml["id"],
        "stage": args.stage,
        "self_check_passed": len(errors) == 0,
        "steps_completed": len(step_log),
        "first_step_loss": losses[0] if losses else None,
        "last_step_loss": losses[-1] if losses else None,
        "timed_tokens": timed_tokens,
        "timed_seconds": timed_sec,
        "outer_wall_seconds": round(outer_wall, 3) if outer_wall else None,
        "local_effective_tps_per_device": tps,
        "peak_vram_gb": [round(x / (1024**3), 2) for x in (run_meta.get("peak_vram_bytes") or [])],
        "peak_rss_gb": round(run_meta["peak_rss_bytes"] / (1024**3), 2) if run_meta.get("peak_rss_bytes") else None,
        "public_quick_ref_diff": quick_ref_report,
        "errors": errors,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _render_fetch_data_script() -> str:
    return '''#!/usr/bin/env python3
"""Fetch and SHA-256 verify RSI Benchmark tokenized data slices into task directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_place(manifest_path: Path, dst_dir: Path, local_source: Path | None, hf_repo: str | None) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in manifest.get("files", []):
        rel_name = item["filename"]
        expected_sha = item.get("sha256")
        dst = dst_dir / rel_name
        if local_source is not None:
            src = local_source / manifest["task_id"] / rel_name
            if not src.exists():
                src = local_source / rel_name
            if not src.exists():
                raise FileNotFoundError(f"Local source file not found: {src}")
            shutil.copy2(src, dst)
        elif hf_repo:
            from huggingface_hub import hf_hub_download  # type: ignore

            downloaded = Path(hf_hub_download(repo_id=hf_repo, repo_type="dataset", filename=f"{manifest['task_id']}/{rel_name}"))
            shutil.copy2(downloaded, dst)
        else:
            if not dst.exists():
                raise FileNotFoundError(f"Missing {dst}; pass --local-source or --hf-repo")
        if expected_sha and not str(expected_sha).startswith("<TBD_"):
            got = sha256_file(dst)
            if got != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {dst}: expected {expected_sha}, got {got}")
        print(f"OK: {dst} ({dst.stat().st_size:,} bytes)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dir", type=Path, help="e.g. tasks/T01_minicpm5_full_sft")
    p.add_argument("--local-source", type=Path, default=None, help="Copy from local data directory")
    p.add_argument("--hf-repo", type=str, default=None, help="HuggingFace dataset repo ID")
    p.add_argument("--include-hidden", action="store_true", help="Also fetch 200-step hidden final grading data")
    args = p.parse_args()

    verify_and_place(
        args.task_dir / "environment" / "data_manifest.json",
        args.task_dir / "environment" / "data",
        args.local_source,
        args.hf_repo,
    )
    if args.include_hidden:
        verify_and_place(
            args.task_dir / "tests" / "hidden_manifest.json",
            args.task_dir / "tests" / "hidden_data",
            args.local_source,
            args.hf_repo,
        )


if __name__ == "__main__":
    main()
'''


def _render_fetch_model_script() -> str:
    return '''#!/usr/bin/env python3
"""Download the pinned base model revision declared in a task's task.yaml."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml  # type: ignore


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_dir", type=Path, help="e.g. tasks/T01_minicpm5_full_sft")
    p.add_argument("--dest", type=Path, required=True, help="Local destination directory for model weights")
    args = p.parse_args()

    cfg = yaml.safe_load((args.task_dir / "task.yaml").read_text(encoding="utf-8"))
    repo = cfg["model"]["repo"]
    rev = cfg["model"].get("revision")
    from huggingface_hub import snapshot_download  # type: ignore

    kwargs = {"repo_id": repo, "local_dir": str(args.dest)}
    if rev and not str(rev).startswith("<TBD_"):
        kwargs["revision"] = str(rev)
    print(f"Downloading {repo} (revision={rev or 'default'}) -> {args.dest}")
    snapshot_download(**kwargs)
    print("Done.")


if __name__ == "__main__":
    main()
'''


def _build_manifest_entry(path: Path | None, filename: str, role: str) -> dict[str, Any]:
    if path is not None and path.exists():
        return {
            "filename": filename,
            "role": role,
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
    return {
        "filename": filename,
        "role": role,
        "size_bytes": None,
        "sha256": f"<TBD_{filename.upper().replace('.', '_')}_SHA256>",
    }


def export_open_source_harbor(
    rsi_root: Path = RSI_ROOT,
    output_dir: Path = Path("rsi_release"),
    data_root: Path | None = None,
    task_ids: tuple[str, ...] = ALL_TASK_IDS,
    copy_data_files: bool = False,
) -> dict[str, Any]:
    """Export all requested tasks into an open-source Harbor-compatible release directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    scripts_dir = output_dir / "scripts"
    tasks_dir = output_dir / "tasks"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    # Top-level docs & viewer
    for name in ("README.md", "INTERFACE.md", "viewer.html"):
        src = rsi_root / name
        if src.exists():
            shutil.copy2(src, output_dir / name)

    # Helper scripts
    for fname, content in (
        ("self_check.py", _render_self_check_script()),
        ("fetch_data.py", _render_fetch_data_script()),
        ("fetch_model.py", _render_fetch_model_script()),
    ):
        sp = scripts_dir / fname
        sp.write_text(content, encoding="utf-8")
        sp.chmod(sp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    exported: dict[str, Any] = {}
    eval_src = rsi_root / "authoring" / "evaluator.py"

    for tid in task_ids:
        src_task = rsi_root / tid
        leaks = audit_blackbox_isolation(src_task, rsi_root / "INTERFACE.md")
        if leaks:
            raise ValueError(f"Refusing to export {tid}: black-box leaks detected: {leaks}")

        pub = load_yaml_or_json(src_task / "public" / "task.yaml")
        priv = load_yaml_or_json(src_task / "private" / "rubric.yaml")
        slug = TASK_SLUGS[tid]
        dst = tasks_dir / slug
        env_dir = dst / "environment"
        ws_dir = env_dir / "workspace"
        tests_dir = dst / "tests"
        for d in (ws_dir, tests_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Core task files (semantic slug + per-task META_SPEC.md)
        (dst / "task.toml").write_text(_render_task_toml(tid, slug, pub, priv), encoding="utf-8")
        shutil.copy2(src_task / "public" / "PROBLEM.md", dst / "instruction.md")
        shutil.copy2(src_task / "dashboard" / "META_SPEC.md", dst / "META_SPEC.md")
        shutil.copy2(src_task / "public" / "task.yaml", dst / "task.yaml")

        # Environment (Agent-visible & 100% self-contained for Harbor single-task mounts)
        (env_dir / "Dockerfile").write_text(_render_dockerfile(tid, pub), encoding="utf-8")
        shutil.copy2(src_task / "public" / "task.yaml", env_dir / "task.yaml")
        if (rsi_root / "INTERFACE.md").exists():
            shutil.copy2(rsi_root / "INTERFACE.md", env_dir / "INTERFACE.md")
        env_sc = env_dir / "self_check.py"
        env_sc.write_text(_render_self_check_script(), encoding="utf-8")
        env_sc.chmod(env_sc.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        (ws_dir / ".gitkeep").write_text("", encoding="utf-8")

        # Resolve optional materialized data files
        pub_data_src = (data_root / tid / "public" / "data") if data_root else None
        hid_data_src = (data_root / tid / "private" / "hidden_data") if data_root else None

        pub_data_fname = "public.prompts.jsonl.gz" if tid == "T09" else "public.tokens.jsonl.gz"
        pub_files = [
            _build_manifest_entry(
                (pub_data_src / "public.jsonl") if pub_data_src else None,
                "public.jsonl",
                "public_step_manifest",
            ),
            _build_manifest_entry(
                (pub_data_src / pub_data_fname) if pub_data_src else None,
                pub_data_fname,
                "public_train_data",
            ),
        ]
        if pub_data_src and (pub_data_src / "public_quick_ref.json").exists():
            pub_files.append(
                _build_manifest_entry(
                    pub_data_src / "public_quick_ref.json",
                    "public_quick_ref.json",
                    "public_prefix_reference",
                )
            )
        if tid in ("T02", "T06", "T09", "T10"):
            pub_files.append(
                _build_manifest_entry(
                    (pub_data_src / "init.safetensors") if pub_data_src else None,
                    "init.safetensors",
                    "fixed_lora_init",
                )
            )
        if tid == "T10" and pub_data_src and (pub_data_src / "images").exists():
            for imf in sorted((pub_data_src / "images").glob("*")):
                if imf.is_file():
                    pub_files.append(_build_manifest_entry(imf, f"images/{imf.name}", "public_t2i_image"))
        if tid == "T07":
            pub_files.append(
                _build_manifest_entry(
                    (pub_data_src / "tenants.json") if pub_data_src else None,
                    "tenants.json",
                    "multi_tenant_config",
                )
            )
            if pub_data_src and (pub_data_src / "init_adapters").exists():
                for af in sorted((pub_data_src / "init_adapters").glob("*.safetensors")):
                    pub_files.append(
                        _build_manifest_entry(af, f"init_adapters/{af.name}", "fixed_tenant_lora_init")
                    )
        (env_dir / "data_manifest.json").write_text(
            json.dumps({"task_id": tid, "slug": slug, "split": "public_self_check", "files": pub_files}, indent=2)
            + "\n",
            encoding="utf-8",
        )

        # Tests (open-source, mounted ONLY during 200-step final grading)
        test_sh = tests_dir / "test.sh"
        test_sh.write_text(_render_test_sh(tid, slug, priv), encoding="utf-8")
        test_sh.chmod(test_sh.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        shutil.copy2(src_task / "private" / "rubric.yaml", tests_dir / "rubric.yaml")
        shutil.copy2(eval_src, tests_dir / "evaluator.py")
        if tid == "T01":
            for extra in ("replay_probe.py", "minicpm5_reference.py"):
                ep = rsi_root / "authoring" / extra
                if ep.exists():
                    shutil.copy2(ep, tests_dir / extra)
        elif tid in ("T02", "T06"):
            for extra in ("minicpm5_reference.py", "minicpm5_t06_reference.py"):
                ep = rsi_root / "authoring" / extra
                if ep.exists():
                    shutil.copy2(ep, tests_dir / extra)
        elif tid == "T07":
            for extra in ("minicpm5_reference.py", "minicpm5_t06_reference.py", "minicpm5_t07_reference.py"):
                ep = rsi_root / "authoring" / extra
                if ep.exists():
                    shutil.copy2(ep, tests_dir / extra)
        elif tid == "T09":
            vp = rsi_root / "authoring" / "t09_verifier.py"
            if vp.exists():
                shutil.copy2(vp, env_dir / "verifier.py")
                shutil.copy2(vp, tests_dir / "verifier.py")
            for extra in ("minicpm5_reference.py", "minicpm5_t06_reference.py", "minicpm5_t09_reference.py", "t09_verifier.py"):
                ep = rsi_root / "authoring" / extra
                if ep.exists():
                    shutil.copy2(ep, tests_dir / extra)
        elif tid == "T10":
            for extra in ("moss_image_t10_reference.py",):
                ep = rsi_root / "authoring" / extra
                if ep.exists():
                    shutil.copy2(ep, tests_dir / extra)

        hid_train_fname = "hidden_train.prompts.jsonl.gz" if tid == "T09" else "hidden_train.tokens.jsonl.gz"
        hid_files = [
            _build_manifest_entry(
                (hid_data_src / "hidden_train.jsonl") if hid_data_src else None,
                "hidden_train.jsonl",
                "final_manifest",
            ),
            _build_manifest_entry(
                (hid_data_src / hid_train_fname) if hid_data_src else None,
                hid_train_fname,
                "final_train_data",
            ),
            _build_manifest_entry(
                (hid_data_src / "hidden_probe.jsonl") if hid_data_src else None,
                "hidden_probe.jsonl",
                "final_hidden_probe_manifest",
            ),
            _build_manifest_entry(
                (hid_data_src / "hidden_probe.tokens.jsonl.gz") if hid_data_src else None,
                "hidden_probe.tokens.jsonl.gz",
                "final_hidden_probe_tokens",
            ),
            _build_manifest_entry(
                (hid_data_src / "reference_oracle.json") if hid_data_src else None,
                "reference_oracle.json",
                "calibrated_reference_oracle",
            ),
        ]
        if tid == "T10" and hid_data_src and (hid_data_src / "images").exists():
            for imf in sorted((hid_data_src / "images").glob("*")):
                if imf.is_file():
                    hid_files.append(_build_manifest_entry(imf, f"images/{imf.name}", "hidden_t2i_image"))
        (tests_dir / "hidden_manifest.json").write_text(
            json.dumps({"task_id": tid, "slug": slug, "split": "final_200step_grading", "files": hid_files}, indent=2)
            + "\n",
            encoding="utf-8",
        )

        if copy_data_files and data_root is not None:
            if pub_data_src and pub_data_src.exists():
                dst_pub_data = env_dir / "data"
                dst_pub_data.mkdir(parents=True, exist_ok=True)
                for item in pub_files:
                    sp = pub_data_src / item["filename"]
                    if sp.exists():
                        dp = dst_pub_data / item["filename"]
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sp, dp)
            if hid_data_src and hid_data_src.exists():
                dst_hid_data = tests_dir / "hidden_data"
                dst_hid_data.mkdir(parents=True, exist_ok=True)
                for item in hid_files:
                    sp = hid_data_src / item["filename"]
                    if sp.exists():
                        dp = dst_hid_data / item["filename"]
                        dp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(sp, dp)

        exported[tid] = {"slug": slug, "path": str(dst)}

    return {"output_dir": str(output_dir), "tasks": exported}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsi-root", type=Path, default=RSI_ROOT)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None, help="Optional materialized data root for SHA-256 manifests")
    p.add_argument("--tasks", nargs="+", default=list(ALL_TASK_IDS))
    p.add_argument("--copy-data", action="store_true", help="Also copy materialized data blobs into export tree")
    args = p.parse_args()

    res = export_open_source_harbor(
        rsi_root=args.rsi_root,
        output_dir=args.output_dir,
        data_root=args.data_root,
        task_ids=tuple(args.tasks),
        copy_data_files=args.copy_data,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
