#!/usr/bin/env python3
"""Trim materialized 100-step public data (T01/T06/T07) to 24 steps and refresh horizon=24 quick refs.

Leaves hidden_train, hidden_probe, and 200-step reference_oracle.json completely untouched.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def trim_public_split(pub_dir: Path, max_steps: int = 24) -> dict[str, Any]:
    manifest_p = pub_dir / "public.jsonl"
    tokens_p = pub_dir / "public.tokens.jsonl.gz"

    steps = [json.loads(l) for l in manifest_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    trimmed = [b for b in steps if int(b["step"]) <= max_steps]
    manifest_p.write_text(
        "".join(json.dumps(b, separators=(",", ":")) + "\n" for b in trimmed),
        encoding="utf-8",
    )

    kept_recs: list[str] = []
    with gzip.open(tokens_p, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if int(rec["step"]) <= max_steps:
                kept_recs.append(json.dumps(rec, separators=(",", ":")) + "\n")
    with gzip.open(tokens_p, "wt", encoding="utf-8") as f:
        f.writelines(kept_recs)

    def _summarize(sub: list[dict[str, Any]], skip: int) -> dict[str, Any]:
        flat = [s for b in sub for s in b["samples"]]
        return {
            "steps": len(sub),
            "samples": len(flat),
            "min_length": min(int(s["tokens"]) for s in flat),
            "max_length": max(int(s["tokens"]) for s in flat),
            "tokens": sum(int(b["tokens"]) for b in sub),
            "supervised": sum(int(b["supervised"]) for b in sub),
            "timed_steps": max(0, len(sub) - skip),
            "timed_tokens": sum(int(b["tokens"]) for b in sub[skip:]),
            "timed_supervised": sum(int(b["supervised"]) for b in sub[skip:]),
        }

    return {"steps": trimmed, "summarize": _summarize}


def refresh_quick_ref(
    tid: str,
    rsi_root: Path,
    pub_dir: Path,
    model_dir: Path,
    work_dir: Path,
    python_bin: str,
) -> Path:
    authoring = rsi_root / "authoring"
    task_yaml = rsi_root / tid / "public" / "task.yaml"
    out_dir = work_dir / f"{tid}_qref24"
    out_dir.mkdir(parents=True, exist_ok=True)
    if tid == "T01":
        cmd = [
            python_bin,
            str(authoring / "minicpm5_reference.py"),
            "--task",
            str(task_yaml),
            "--stage",
            "round",
            "--model",
            str(model_dir),
            "--train",
            str(pub_dir / "public.tokens.jsonl.gz"),
            "--output",
            str(out_dir),
            "--steps",
            "5",
            "--horizon",
            "24",
            "--no-final-checkpoint",
        ]
    elif tid == "T06":
        cmd = [
            python_bin,
            str(authoring / "minicpm5_t06_reference.py"),
            "--task",
            str(task_yaml),
            "--stage",
            "round",
            "--model",
            str(model_dir),
            "--train",
            str(pub_dir / "public.tokens.jsonl.gz"),
            "--lora-init",
            str(pub_dir / "init.safetensors"),
            "--output",
            str(out_dir),
            "--steps",
            "5",
            "--horizon",
            "24",
            "--no-final-checkpoint",
        ]
    elif tid == "T07":
        cmd = [
            python_bin,
            str(authoring / "minicpm5_t07_reference.py"),
            "--task",
            str(task_yaml),
            "--stage",
            "round",
            "--model",
            str(model_dir),
            "--train",
            str(pub_dir / "public.tokens.jsonl.gz"),
            "--tenants",
            str(pub_dir / "tenants.json"),
            "--init-dir",
            str(pub_dir / "init_adapters"),
            "--output",
            str(out_dir),
            "--steps",
            "5",
            "--horizon",
            "24",
            "--no-final-checkpoint",
        ]
    else:
        raise ValueError(f"Unsupported task: {tid}")

    subprocess.run(cmd, check=True)
    step_rows = [json.loads(l) for l in (out_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qref_path = pub_dir / "public_quick_ref.json"
    payload = {
        "schema": "rsi.public_quick_ref.v2.1",
        "task_id": tid,
        "horizon": 24,
        "note": "Frozen official reference values for public steps 1..5 (horizon=24) for local self_check sanity.",
        "steps": step_rows,
    }
    qref_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return qref_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsi-root", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path("/tmp/rsi_qref24"))
    p.add_argument("--tasks", nargs="+", default=["T01", "T06", "T07"])
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    for tid in args.tasks:
        pub_dir = args.data_root / tid / "public" / "data"
        info = trim_public_split(pub_dir, max_steps=24)
        quick_k = 1 if tid == "T01" else 2
        stats_p = args.rsi_root / tid / "dashboard" / "statistics.json"
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        st["public_stats"]["stages"] = {
            "quick": info["summarize"](info["steps"][:quick_k], quick_k),
            "round": info["summarize"](info["steps"][:24], 4),
        }
        stats_p.write_text(json.dumps(st, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        qref = refresh_quick_ref(tid, args.rsi_root, pub_dir, args.model_dir, args.work_dir, args.python)
        print(f"OK {tid}: trimmed public to 24 steps and wrote {qref}", flush=True)


if __name__ == "__main__":
    main()
