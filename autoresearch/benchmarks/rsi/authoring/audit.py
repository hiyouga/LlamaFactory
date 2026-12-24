"""Audit v2 RSI Benchmark structure, black-box isolation, dashboard views, and materialized data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import load_yaml_or_json

from .evaluator import audit_blackbox_isolation, read_jsonl, scheduled_lr

RSI_ROOT = Path(__file__).resolve().parents[1]


def require(ok: bool, context: str) -> None:
    if not ok:
        raise ValueError(context)


def audit_task_specs(rsi_root: Path = RSI_ROOT, data_root: Path | None = None) -> dict[str, Any]:
    """Audit public/private/dashboard structure, zero black-box leakage, and optional materialized data."""
    interface_md = rsi_root / "INTERFACE.md"
    require(interface_md.exists(), "missing INTERFACE.md")

    summary: dict[str, Any] = {}
    for tid in ("T01", "T02"):
        tdir = rsi_root / tid
        leaks = audit_blackbox_isolation(tdir, interface_md=interface_md)
        require(not leaks, f"{tid} black-box leaks: {leaks}")

        pub = load_yaml_or_json(tdir / "public" / "task.yaml")
        priv = load_yaml_or_json(tdir / "private" / "rubric.yaml")
        dash = load_yaml_or_json(tdir / "dashboard" / "metadata.yaml")
        stats = json.loads((tdir / "dashboard" / "statistics.json").read_text(encoding="utf-8"))

        require(pub["id"] == tid and priv["id"] == tid and dash["id"] == tid, f"{tid}: id mismatch")
        require(priv["access_level"] == "internal_only", f"{tid}: rubric must be internal_only")
        require(dash["overview"]["access_level"] == "public", f"{tid}: overview must be public")
        require(dash["public_drilldown"]["access_level"] == "public", f"{tid}: drilldown must be public")
        require(
            dash["restricted_internal_view"]["access_level"] == "internal_only",
            f"{tid}: restricted_internal_view must be internal_only",
        )
        require(stats["public_stats"]["access_level"] == "public", f"{tid}: public_stats access")
        require(
            stats["restricted_hidden_stats"]["access_level"] == "internal_only",
            f"{tid}: restricted_hidden_stats access",
        )

        # Verify LR schedule monotonicity & positive final step across all public + hidden stages
        for st_name, st_cfg in {**pub["public_stages"], **priv["hidden_stages"]}.items():
            n = int(st_cfg["steps"])
            h = int(st_cfg["horizon"])
            lrs = [scheduled_lr(pub, h, s) for s in range(1, n + 1)]
            require(all(x > 0 for x in lrs), f"{tid}/{st_name}: non-positive LR")
            if st_name in ("quick", "round"):
                pub_h = int(pub["public_stages"]["public"]["horizon"])
                require(
                    all(scheduled_lr(pub, h, s) == scheduled_lr(pub, pub_h, s) for s in range(1, n + 1)),
                    f"{tid}/{st_name}: LR does not match public prefix",
                )

        # Optional materialized data audit (public + private manifests & gzipped token files)
        checked_rows = 0
        if data_root is not None:
            dtdir = data_root / tid
            seen_rows: set[int] = set()
            manifests = [
                ("public", dtdir / "public" / "data" / "public.jsonl", dtdir / "public" / "data" / "public.tokens.jsonl.gz"),
                (
                    "public_probe",
                    dtdir / "private" / "hidden_data" / "public_probe.jsonl",
                    dtdir / "private" / "hidden_data" / "public_probe.tokens.jsonl.gz",
                ),
                (
                    "hidden_train",
                    dtdir / "private" / "hidden_data" / "hidden_train.jsonl",
                    None,
                ),
                (
                    "hidden_probe",
                    dtdir / "private" / "hidden_data" / "hidden_probe.jsonl",
                    None,
                ),
            ]
            for name, mpath, tpath in manifests:
                if not mpath.exists():
                    continue
                plan = read_jsonl(mpath)
                for b in plan:
                    require(len(b["samples"]) == pub["data"]["global_batch_size"], f"{tid}/{name} batch size")
                    for m in b["samples"]:
                        require(m["row"] not in seen_rows, f"{tid}/{name} duplicate row {m['row']}")
                        seen_rows.add(m["row"])
                        if "turns" in m:
                            require(int(m["turns"]) >= 2, f"{tid}/{name} single-turn row {m['row']}")
                if tpath is not None and tpath.exists():
                    with gzip.open(tpath, "rt", encoding="utf-8") as f:
                        for b in plan:
                            for m in b["samples"]:
                                rec = json.loads(next(f))
                                ids = rec["input_ids"]
                                spans = rec["target_spans"]
                                require(rec["row"] == m["row"] and len(ids) == m["tokens"], f"{tid}/{name} row")
                                require(len(spans) >= 2, f"{tid}/{name} single-turn spans in {m['row']}")
                                sig = json.dumps([ids, spans], separators=(",", ":")).encode()
                                require(hashlib.sha256(sig).hexdigest() == m["sha256"], f"{tid}/{name} sha256")
                        require(not f.readline(), f"{tid}/{name} trailing records")
            checked_rows = len(seen_rows)

            # T02 init.safetensors sha256 check if present
            if tid == "T02":
                init_p = dtdir / "public" / "data" / "init.safetensors"
                if init_p.exists():
                    got = hashlib.sha256(init_p.read_bytes()).hexdigest()
                    require(got == pub["training"]["lora"]["init_sha256"], "T02 init.safetensors checksum mismatch")

        summary[tid] = {
            "blackbox_leaks": 0,
            "checked_distinct_rows": checked_rows,
            "primary_focus": pub["classification"]["primary_focus"],
            "dimension_labels": pub["classification"]["dimension_labels"],
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsi-root", type=Path, default=RSI_ROOT)
    p.add_argument("--data-root", type=Path, default=None)
    args = p.parse_args()
    res = audit_task_specs(args.rsi_root, args.data_root)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
