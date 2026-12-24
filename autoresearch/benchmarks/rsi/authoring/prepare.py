"""Build strictly separated public/data and private/hidden_data manifests & tokenized files (v2).

Public outputs (safe for RSI Agent):
  - <out>/<task>/public/data/public.jsonl
  - <out>/<task>/public/data/public.tokens.jsonl.gz

Private outputs (NEVER mounted to RSI Agent or public frontend):
  - <out>/<task>/private/hidden_data/public_probe.jsonl (+ .tokens.jsonl.gz)
  - <out>/<task>/private/hidden_data/hidden_train.jsonl (+ .tokens.jsonl.gz)
  - <out>/<task>/private/hidden_data/hidden_probe.jsonl (+ .tokens.jsonl.gz)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
from typing import Any

from scan import digest, encode

HERE = Path(__file__).resolve().parent


def checked_files(folder: Path) -> None:
    import pyarrow.parquet as pq

    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = line.split()
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("source mismatch: " + name)
    if pq.ParquetFile(folder / "train.parquet").metadata.num_rows != 15209:
        raise ValueError("wrong parquet row count")


def partition(rows: list[dict[str, Any]]) -> dict[str, list[list[dict[str, Any]]]]:
    seen: set[str] = set()
    short, mid, long = [], [], []
    for x in sorted(rows, key=lambda r: (r["tokens"], r["row"])):
        if x["group"] in seen:
            continue
        seen.add(x["group"])
        (short if x["tokens"] <= 4000 else mid if x["tokens"] <= 6000 else long).append(x)
    # Keep deterministic 16 length buckets for T01 and filter turns >= 2 inside each bucket
    # so existing multi-turn public splits stay bit-for-bit stable while reserve excludes single-turn rows.
    t01_buckets = [
        [m for m in short[len(short) * i // 16 : len(short) * (i + 1) // 16] if int(m.get("turns", 0)) >= 2]
        for i in range(16)
    ]
    t02_buckets = [
        [m for m in mid if int(m.get("turns", 0)) >= 2],
        [m for m in long if int(m.get("turns", 0)) >= 2],
    ]
    return {"T01": t01_buckets, "T02": t02_buckets}


def summary(steps: list[dict[str, Any]], skip: int) -> dict[str, Any]:
    flat = [x for b in steps for x in b["samples"]]
    turns = [int(x["turns"]) for x in flat if "turns" in x]
    out: dict[str, Any] = {
        "steps": len(steps),
        "samples": len(flat),
        "min_length": min(x["tokens"] for x in flat),
        "max_length": max(x["tokens"] for x in flat),
        "tokens": sum(b["tokens"] for b in steps),
        "supervised": sum(b["supervised"] for b in steps),
        "timed_steps": max(0, len(steps) - skip),
        "timed_tokens": sum(b["tokens"] for b in steps[skip:]),
        "timed_supervised": sum(b["supervised"] for b in steps[skip:]),
    }
    if turns:
        turns_sorted = sorted(turns)
        out["min_turns"] = turns_sorted[0]
        out["max_turns"] = turns_sorted[-1]
        out["median_turns"] = turns_sorted[len(turns_sorted) // 2]
    return out


def batches(streams: list[list[dict[str, Any]]]):
    for step, samples in enumerate(zip(*streams, strict=True), 1):
        yield dict(
            step=step,
            tokens=sum(s["tokens"] for s in samples),
            supervised=sum(s["supervised"] for s in samples),
            samples=[
                {k: s[k] for k in ("row", "tokens", "supervised", "turns", "sha256") if k in s}
                for s in samples
            ],
        )


def build_plans(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    """Generate separated public and private JSONL manifests + dashboard statistics."""
    key = os.environ.get("RSI_SPLIT_KEY") or "development-only"
    multi_turn_rows = [r for r in rows if int(r.get("turns", 0)) >= 2]
    global_meta = {
        "pilot": key == "development-only",
        "source_rows": 15209,
        "accepted_multi_turn": len(multi_turn_rows),
        "unique_prompts": len({m["group"] for m in multi_turn_rows}),
        "min_turns_enforced": 2,
    }
    allocated: set[str] = set()
    all_stats: dict[str, Any] = {"global": global_meta}

    for task, streams in partition(rows).items():
        pub_data = out_root / task / "public" / "data"
        priv_data = out_root / task / "private" / "hidden_data"
        dash_dir = out_root / task / "dashboard"
        for d in (pub_data, priv_data, dash_dir):
            d.mkdir(parents=True, exist_ok=True)

        probe_steps = 4 if task == "T01" else 16
        shards = []
        for bucket in streams:
            bucket = sorted(bucket, key=lambda m: digest("public-v1/" + task + "/" + m["group"]))
            public_slice = bucket[: 100 + probe_steps]
            reserve_slice = sorted(
                bucket[100 + probe_steps :],
                key=lambda m: digest(key + "/" + task + "/" + m["group"]),
            )
            shards.append(iter(public_slice + reserve_slice))

        pub_stats: dict[str, Any] = {}
        priv_stats: dict[str, Any] = {}

        split_specs = [
            ("public", 100, pub_data / "public.jsonl", False),
            ("public_probe", probe_steps, priv_data / "public_probe.jsonl", True),
            ("hidden_train", 200, priv_data / "hidden_train.jsonl", True),
            ("hidden_probe", probe_steps, priv_data / "hidden_probe.jsonl", True),
        ]
        for name, k, dest_path, is_private in split_specs:
            parts = [list(islice(shard, k)) for shard in shards]
            if any(len(s) != k for s in parts):
                raise ValueError(f"{task}/{name}: insufficient multi-turn samples")
            for s in parts:
                for m in s:
                    if m["group"] in allocated:
                        raise ValueError(f"{task}/{name}: group overlap")
                    if int(m.get("turns", 0)) < 2:
                        raise ValueError(f"{task}/{name}: single-turn sample detected")
                    allocated.add(m["group"])
            steps = list(batches(parts))
            with dest_path.open("w", encoding="utf-8") as f:
                for b in steps:
                    # Keep public manifest compact and consistent (strip internal-only turns if needed, keep turns for audit)
                    f.write(json.dumps(b, separators=(",", ":")) + "\n")

            if name == "public":
                quick_k = 1 if task == "T01" else 2
                pub_stats["quick"] = summary(steps[:quick_k], quick_k)
                pub_stats["round"] = summary(steps[:24], 4)
                pub_stats["public"] = summary(steps, 4)
            else:
                skip = k if "probe" in name else 4
                priv_stats[name] = summary(steps, skip)

        task_stats = {
            "schema": "rsi.dashboard.statistics.v2",
            "id": task,
            "public_stats": {
                "access_level": "public",
                "source_rows": global_meta["source_rows"],
                "min_turns_enforced": 2,
                "stages": pub_stats,
            },
            "restricted_hidden_stats": {
                "access_level": "internal_only",
                "pilot_split": global_meta["pilot"],
                "stages": priv_stats,
            },
        }
        (dash_dir / "statistics.json").write_text(json.dumps(task_stats, indent=2) + "\n", encoding="utf-8")
        all_stats[task] = task_stats

    all_stats["global"]["assigned_prompts"] = len(allocated)
    return all_stats


def materialize(files: Path, manifest: Path, dest: Path) -> None:
    steps = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    expected = {m["row"]: m for b in steps for m in b["samples"]}
    if len(expected) != sum(len(b["samples"]) for b in steps):
        raise ValueError("duplicate rows")
    data: dict[int, dict[str, Any]] = {}
    for m, ids, spans in encode(files, expected, min_turns=2):
        for k in ("row", "tokens", "supervised", "sha256"):
            if m[k] != expected[m["row"]][k]:
                raise ValueError(f"bad record {m['row']} field {k}")
        data[m["row"]] = dict(row=m["row"], input_ids=ids, target_spans=spans)
    if data.keys() != expected.keys():
        raise ValueError("missing rows")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", encoding="utf-8") as f:
        for i, b in enumerate(steps, 1):
            if b["step"] != i or any(b[k] != sum(m[k] for m in b["samples"]) for k in ("tokens", "supervised")):
                raise ValueError("step mismatch")
            for m in b["samples"]:
                f.write(json.dumps(dict(step=i, **data[m["row"]]), separators=(",", ":")) + "\n")
    print(manifest, len(data), "verified")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, help="Folder with pinned parquet + tokenizer files (or --rows-jsonl)")
    p.add_argument("dest", type=Path, help="Root output dir (or .jsonl.gz dest when --manifest is passed)")
    p.add_argument("--manifest", type=Path, help="Materialize one manifest to gzipped tokens")
    p.add_argument("--rows-jsonl", type=Path, help="Build plans directly from pre-scanned rows.jsonl (stdlib only)")
    args = p.parse_args()
    if args.rows_jsonl:
        rows = [json.loads(line) for line in args.rows_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats = build_plans(rows, args.dest)
        print(json.dumps(stats["global"], indent=2))
        return
    checked_files(args.files)
    if args.manifest:
        materialize(args.files, args.manifest, args.dest)
    else:
        build_plans([m for m, _, _ in encode(args.files, min_turns=2)], args.dest)


if __name__ == "__main__":
    main()
