"""Build strictly separated & anonymized public/data and private/hidden_data manifests (v2.1).

Anti-leak guarantee:
  - Public manifests & tokenized .jsonl.gz use ONLY opaque `sample_id` (`t01_pub_000001`, etc.)
    and NEVER contain original source Parquet `row` indices!
  - The mapping `sample_id -> original_row` is saved strictly in `private/hidden_data/sample_id_map.json`.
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


def batches(
    streams: list[list[dict[str, Any]]],
    id_prefix: str,
    include_raw_row: bool,
    id_map: dict[str, int],
):
    seq = 0
    for step, samples in enumerate(zip(*streams, strict=True), 1):
        out_samples = []
        for s in samples:
            seq += 1
            sid = f"{id_prefix}_{seq:06d}"
            id_map[sid] = int(s["row"])
            rec: dict[str, Any] = {
                "sample_id": sid,
                "tokens": s["tokens"],
                "supervised": s["supervised"],
                "turns": s["turns"],
                "sha256": s["sha256"],
            }
            if include_raw_row:
                rec["row"] = int(s["row"])
            out_samples.append(rec)
        yield dict(
            step=step,
            tokens=sum(s["tokens"] for s in samples),
            supervised=sum(s["supervised"] for s in samples),
            samples=out_samples,
        )


def build_plans(rows: list[dict[str, Any]], out_root: Path) -> dict[str, Any]:
    """Generate anonymized public manifests and private manifests + provenance map."""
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
        sample_id_map: dict[str, int] = {}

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
            prefix = f"{task.lower()}_{name}"
            steps = list(batches(parts, id_prefix=prefix, include_raw_row=is_private, id_map=sample_id_map))
            if name == "public":
                # Keep 24-step public prefix (quick + round); preserve original 100-step slice offset so hidden splits remain unchanged
                steps = steps[:24]
            with dest_path.open("w", encoding="utf-8") as f:
                for b in steps:
                    f.write(json.dumps(b, separators=(",", ":")) + "\n")

            if name == "public":
                quick_k = 1 if task == "T01" else 2
                pub_stats["quick"] = summary(steps[:quick_k], quick_k)
                pub_stats["round"] = summary(steps[:24], 4)
            else:
                skip = k if "probe" in name else 4
                priv_stats[name] = summary(steps, skip)

        # Save provenance sample_id -> original_row strictly in private/
        (priv_data / "sample_id_map.json").write_text(
            json.dumps(sample_id_map, indent=2) + "\n", encoding="utf-8"
        )

        task_stats = {
            "schema": "rsi.dashboard.statistics.v2.1",
            "id": task,
            "public_stats": {
                "access_level": "public_dashboard",
                "min_turns_enforced": 2,
                "stages": pub_stats,
            },
            "restricted_hidden_stats": {
                "access_level": "internal_only",
                "pilot_split": global_meta["pilot"],
                "source_rows": global_meta["source_rows"],
                "stages": priv_stats,
            },
        }
        (dash_dir / "statistics.json").write_text(json.dumps(task_stats, indent=2) + "\n", encoding="utf-8")
        all_stats[task] = task_stats

    all_stats["global"]["assigned_prompts"] = len(allocated)
    return all_stats


def anonymize_tokenized_jsonl_gz(
    src_tokens_gz: Path,
    manifest_jsonl: Path,
    sample_id_map_json: Path,
    dst_tokens_gz: Path,
    strip_row: bool = True,
) -> int:
    """Convert existing tokenized .jsonl.gz to anonymized `sample_id` (stripping raw Parquet `row`)."""
    steps = [json.loads(l) for l in manifest_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    id_map = json.loads(sample_id_map_json.read_text(encoding="utf-8"))
    by_row: dict[int, dict[str, Any]] = {}
    with gzip.open(src_tokens_gz, "rt", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            by_row[int(rec["row"])] = rec

    dst_tokens_gz.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with gzip.open(dst_tokens_gz, "wt", encoding="utf-8") as out:
        for b in steps:
            step_no = int(b["step"])
            for m in b["samples"]:
                sid = str(m["sample_id"])
                orig_row = int(id_map[sid])
                src = by_row[orig_row]
                new_rec: dict[str, Any] = {
                    "step": step_no,
                    "sample_id": sid,
                    "input_ids": src["input_ids"],
                    "target_spans": src["target_spans"],
                }
                if not strip_row:
                    new_rec["row"] = orig_row
                out.write(json.dumps(new_rec, separators=(",", ":")) + "\n")
                written += 1
    return written


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--rows-jsonl", type=Path, help="Build plans directly from pre-scanned rows.jsonl (stdlib only)")
    args = p.parse_args()
    if args.rows_jsonl:
        rows = [json.loads(line) for line in args.rows_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats = build_plans(rows, args.dest)
        print(json.dumps(stats["global"], indent=2))
        return
    checked_files(args.files)
    build_plans([m for m, _, _ in encode(args.files, min_turns=2)], args.dest)


if __name__ == "__main__":
    main()
