#!/usr/bin/env python3
"""Materialize anonymized public + hidden data and deterministic LoRA inits for T06 & T07.

- T06 (`T06_minicpm5_64k_lora`):
    Source: THUDM/LongAlign-10k@12f17c4baff1 (`longalign_10k.jsonl`), genuine untruncated 16K..64K docs.
    Splits (zero overlap, first-user-prompt deduplicated):
      * public:       100 steps x GBS 2 = 200 samples (`public/data/public.tokens.jsonl.gz`)
      * hidden_train: 200 steps x GBS 2 = 400 samples (`private/hidden_data/hidden_train.tokens.jsonl.gz`)
      * hidden_probe:   8 steps x GBS 2 =  16 samples (`private/hidden_data/hidden_probe.tokens.jsonl.gz`)
    LoRA init: `public/data/init.safetensors` (seed=42, rank=16, alpha=32, all 28 layers q/k/v/o_proj, FP32)

- T07 (`T07_minicpm5_multi_lora`):
    Source: open-thoughts/OpenThoughts-Agent-v1-SFT@c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6 (`train.parquet`),
            strictly multi-turn (`turns >= 2`), `<= 8000` tokens, zero overlap across splits.
    Tenants: 20 heterogeneous adapters (`adapter_00 .. adapter_19`), ranks 5x{8,16,32,64}, alpha=2*rank,
             staggered 5-wave arrivals (`arrival_step in {1, 6, 11, 16, 21}`, 4 tenants/wave — 1 per rank).
    Splits:
      * public:       100 global steps -> 1,800 samples (avg 18 concurrent tenants/step)
      * hidden_train: 200 global steps -> 3,800 samples (avg 19 concurrent tenants/step)
      * hidden_probe:  20 tenants x 4  ->    80 samples
    LoRA inits: `public/data/init_adapters/adapter_{00..19}.safetensors` + `tenants.json`
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file

from scan import digest, load_tokenizer, target_spans, trace_ok


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_lora_init_tensors(model_cfg: dict[str, Any], rank: int, seed: int) -> dict[str, np.ndarray]:
    d = int(model_cfg["hidden_size"])
    q_out = int(model_cfg["num_attention_heads"]) * int(model_cfg["head_dim"]) * (2 if model_cfg.get("use_gated_attention") else 1)
    kv_out = int(model_cfg["num_key_value_heads"]) * int(model_cfg["head_dim"])
    o_in = int(model_cfg["num_attention_heads"]) * int(model_cfg["head_dim"])
    proj_dims = {
        "q_proj": (d, q_out),
        "k_proj": (d, kv_out),
        "v_proj": (d, kv_out),
        "o_proj": (o_in, d),
    }
    rng = np.random.Generator(np.random.PCG64(seed))
    tensors: dict[str, np.ndarray] = {}
    for layer in range(int(model_cfg["num_hidden_layers"])):
        for proj, (in_f, out_f) in proj_dims.items():
            pfx = f"model.layers.{layer}.self_attn.{proj}"
            tensors[f"{pfx}.lora_A.weight"] = rng.uniform(-(in_f**-0.5), in_f**-0.5, (rank, in_f)).astype("<f4")
            tensors[f"{pfx}.lora_B.weight"] = np.zeros((out_f, rank), dtype="<f4")
    return tensors


def write_split(
    steps_samples: list[list[dict[str, Any]]],
    id_prefix: str,
    manifest_path: Path,
    tokens_gz_path: Path,
    include_raw_row: bool,
    id_map: dict[str, Any],
) -> dict[str, Any]:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tokens_gz_path.parent.mkdir(parents=True, exist_ok=True)
    seq = 0
    step_rows: list[dict[str, Any]] = []
    with manifest_path.open("w", encoding="utf-8") as mf, gzip.open(tokens_gz_path, "wt", encoding="utf-8") as tf:
        for step_idx, samples in enumerate(steps_samples, 1):
            man_samples = []
            for s in samples:
                seq += 1
                sid = f"{id_prefix}_{seq:06d}"
                id_map[sid] = s["raw_id"]
                m_entry: dict[str, Any] = {
                    "sample_id": sid,
                    "tokens": s["tokens"],
                    "supervised": s["supervised"],
                    "turns": s["turns"],
                    "sha256": s["sha256"],
                }
                if "adapter_id" in s:
                    m_entry["adapter_id"] = s["adapter_id"]
                    m_entry["tenant_step"] = s["tenant_step"]
                    m_entry["arrival_step"] = s["arrival_step"]
                if include_raw_row:
                    m_entry["raw_id"] = s["raw_id"]
                man_samples.append(m_entry)

                tok_rec: dict[str, Any] = {
                    "step": step_idx,
                    "sample_id": sid,
                    "input_ids": s["input_ids"],
                    "target_spans": s["target_spans"],
                }
                if "adapter_id" in s:
                    tok_rec["adapter_id"] = s["adapter_id"]
                    tok_rec["tenant_step"] = s["tenant_step"]
                    tok_rec["arrival_step"] = s["arrival_step"]
                tf.write(json.dumps(tok_rec, separators=(",", ":")) + "\n")

            step_obj = {
                "step": step_idx,
                "tokens": sum(x["tokens"] for x in samples),
                "supervised": sum(x["supervised"] for x in samples),
                "samples": man_samples,
            }
            mf.write(json.dumps(step_obj, separators=(",", ":")) + "\n")
            step_rows.append(step_obj)

    flat = [x for b in step_rows for x in b["samples"]]
    return {
        "steps": len(step_rows),
        "samples": len(flat),
        "min_length": min(x["tokens"] for x in flat),
        "max_length": max(x["tokens"] for x in flat),
        "tokens": sum(b["tokens"] for b in step_rows),
        "supervised": sum(b["supervised"] for b in step_rows),
        "timed_steps": max(0, len(step_rows) - 4),
        "timed_tokens": sum(b["tokens"] for b in step_rows[4:]),
        "timed_supervised": sum(b["supervised"] for b in step_rows[4:]),
    }


def materialize_t06(raw_dir: Path, model_dir: Path, out_root: Path) -> dict[str, Any]:
    print("=== Materializing T06 (64K Long-Context LoRA) ===", flush=True)
    model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pub_data = out_root / "T06" / "public" / "data"
    priv_data = out_root / "T06" / "private" / "hidden_data"
    pub_data.mkdir(parents=True, exist_ok=True)
    priv_data.mkdir(parents=True, exist_ok=True)

    # 1. Deterministic LoRA init (rank=16, alpha=32, seed=42)
    init_tensors = build_lora_init_tensors(model_cfg, rank=16, seed=42)
    init_path = pub_data / "init.safetensors"
    save_file(init_tensors, str(init_path))
    init_sha = sha256_bytes(init_path.read_bytes())
    init_params = sum(a.size for a in init_tensors.values())
    print(f"T06 init.safetensors: {len(init_tensors)} tensors, {init_params:,} params, sha256={init_sha}", flush=True)

    # 2. Scan THUDM/LongAlign-10k for untruncated 16K..64K docs
    tok, render = load_tokenizer(raw_dir)
    pool_32_64: list[dict[str, Any]] = []
    pool_16_32: list[dict[str, Any]] = []
    seen_groups: set[str] = set()

    texts_b, meta_b = [], []

    def _flush():
        if not texts_b:
            return
        for (raw_id, g, turns), enc in zip(meta_b, tok.encode_batch_fast(texts_b, add_special_tokens=False)):
            ids = enc.ids
            L = len(ids)
            if not (16000 <= L <= 64000):
                continue
            try:
                spans = target_spans(ids, turns)
            except ValueError:
                continue
            sup = sum(b - a for a, b in spans)
            if sup < 16:
                continue
            rec = {
                "raw_id": raw_id,
                "group": g,
                "tokens": L,
                "supervised": sup,
                "turns": turns,
                "sha256": digest(json.dumps([ids, spans], separators=(",", ":"))),
                "input_ids": ids,
                "target_spans": [list(s) for s in spans],
            }
            if L >= 32000:
                pool_32_64.append(rec)
            else:
                pool_16_32.append(rec)
        texts_b.clear()
        meta_b.clear()

    with (raw_dir / "longalign_10k.jsonl").open("r", encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            obj = json.loads(line)
            ms = obj.get("messages", [])
            if not trace_ok(ms, min_turns=1):
                continue
            g = digest(" ".join(ms[0]["content"].split()[:200]))
            if g in seen_groups:
                continue
            seen_groups.add(g)
            texts_b.append(render(ms))
            meta_b.append((obj.get("id", f"row_{row_idx}"), g, len(ms) // 2))
            if len(texts_b) >= 64:
                _flush()
    _flush()

    pool_32_64.sort(key=lambda m: digest("t06-v1/32k-64k/" + m["group"]))
    pool_16_32.sort(key=lambda m: digest("t06-v1/16k-32k/" + m["group"]))
    print(f"T06 pools: 32k-64k={len(pool_32_64)}, 16k-32k={len(pool_16_32)}", flush=True)
    # Pair 1 sample from 16K..32K + 1 sample from 32K..64K in every step (total ~65K-90K tokens/step, max <= 64K!)
    assert len(pool_32_64) >= 308 and len(pool_16_32) >= 308, "Insufficient LongAlign-10k samples"

    pairs = [[pool_16_32[i], pool_32_64[i]] for i in range(308)]
    # Keep 24-step public prefix (quick + round); preserve pairs[100:300] hidden split alignment
    pub_steps = pairs[:24]
    hid_train_steps = pairs[100:300]
    hid_probe_steps = pairs[300:308]

    id_map: dict[str, Any] = {}
    st_pub = write_split(pub_steps, "t06_public", pub_data / "public.jsonl", pub_data / "public.tokens.jsonl.gz", False, id_map)
    st_ht = write_split(hid_train_steps, "t06_hidden_train", priv_data / "hidden_train.jsonl", priv_data / "hidden_train.tokens.jsonl.gz", True, id_map)
    st_hp = write_split(hid_probe_steps, "t06_hidden_probe", priv_data / "hidden_probe.jsonl", priv_data / "hidden_probe.tokens.jsonl.gz", True, id_map)
    (priv_data / "sample_id_map.json").write_text(json.dumps(id_map, indent=2) + "\n", encoding="utf-8")

    summary = {
        "task_id": "T06",
        "init_sha256": init_sha,
        "init_params": init_params,
        "public": st_pub,
        "hidden_train": st_ht,
        "hidden_probe": st_hp,
    }
    print("T06 summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def materialize_t07(raw_dir: Path, model_dir: Path, out_root: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    print("=== Materializing T07 (20-Tenant Multi-LoRA) ===", flush=True)
    model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    pub_data = out_root / "T07" / "public" / "data"
    init_dir = pub_data / "init_adapters"
    priv_data = out_root / "T07" / "private" / "hidden_data"
    for d in (init_dir, priv_data):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Build 20 heterogeneous LoRA adapters: 5x{8, 16, 32, 64}, staggered 5 waves {1, 6, 11, 16, 21}
    ranks_list = [8] * 5 + [16] * 5 + [32] * 5 + [64] * 5
    waves = [1, 6, 11, 16, 21]
    tenants_meta = []
    init_hashes: dict[str, str] = {}
    for aid in range(20):
        r = ranks_list[aid]
        alpha = 2 * r
        arrival = waves[aid % 5]
        fname = f"adapter_{aid:02d}.safetensors"
        tensors = build_lora_init_tensors(model_cfg, rank=r, seed=42 + aid)
        out_p = init_dir / fname
        save_file(tensors, str(out_p))
        h = sha256_bytes(out_p.read_bytes())
        init_hashes[fname] = h
        tenants_meta.append(
            {
                "adapter_id": aid,
                "name": f"tenant_{aid:02d}",
                "rank": r,
                "alpha": alpha,
                "arrival_step": arrival,
                "init_file": fname,
                "init_sha256": h,
                "num_params": int(sum(a.size for a in tensors.values())),
            }
        )

    manifest_bytes = json.dumps(init_hashes, sort_keys=True, indent=2).encode("utf-8")
    init_manifest_sha = sha256_bytes(manifest_bytes)
    tenants_payload = {
        "schema": "rsi.t07.tenants.v2.1",
        "num_tenants": 20,
        "init_manifest_sha256": init_manifest_sha,
        "tenants": tenants_meta,
    }
    (pub_data / "tenants.json").write_text(json.dumps(tenants_payload, indent=2) + "\n", encoding="utf-8")
    print(f"T07 init_adapters: 20 files, init_manifest_sha256={init_manifest_sha}", flush=True)

    # 2. Scan OpenThoughts-Agent-v1-SFT for deduplicated multi-turn (turns >= 2, <= 8000 tokens)
    tok, render = load_tokenizer(raw_dir)
    pf = pq.ParquetFile(raw_dir / "train.parquet")
    pool: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    start = 0
    for batch in pf.iter_batches(batch_size=128, columns=["conversations"]):
        texts, meta = [], []
        for i, x in enumerate(batch.to_pylist(), start):
            ms = x["conversations"]
            if not trace_ok(ms, min_turns=2):
                continue
            g = digest(" ".join(ms[0]["content"].split()))
            if g in seen_groups:
                continue
            seen_groups.add(g)
            texts.append(render(ms))
            meta.append((i, g, len(ms) // 2))
        start += batch.num_rows
        if not texts:
            continue
        for (row_idx, g, turns), enc in zip(meta, tok.encode_batch_fast(texts, add_special_tokens=False)):
            ids = enc.ids
            L = len(ids)
            if not (512 <= L <= 8000):
                continue
            try:
                spans = target_spans(ids, turns)
            except ValueError:
                continue
            sup = sum(b - a for a, b in spans)
            if sup < 16:
                continue
            pool.append(
                {
                    "raw_id": row_idx,
                    "group": g,
                    "tokens": L,
                    "supervised": sup,
                    "turns": turns,
                    "sha256": digest(json.dumps([ids, spans], separators=(",", ":"))),
                    "input_ids": ids,
                    "target_spans": [list(s) for s in spans],
                }
            )

    pool.sort(key=lambda m: digest("t07-v1/" + m["group"]))
    print(f"T07 multi-turn <=8K pool: {len(pool)} unique samples", flush=True)
    # Public: 100 steps -> 1,800 samples; Hidden train: 200 steps -> 3,800 samples; Hidden probe: 20*4 = 80 samples (total 5,680)
    assert len(pool) >= 5680, f"Need 5680 samples, got {len(pool)}"

    cursor = 0

    def _build_schedule(total_steps: int) -> list[list[dict[str, Any]]]:
        nonlocal cursor
        t_step_counter = {aid: 0 for aid in range(20)}
        steps_out: list[list[dict[str, Any]]] = []
        for step in range(1, total_steps + 1):
            step_samples = []
            for t in tenants_meta:
                aid = t["adapter_id"]
                if step < t["arrival_step"]:
                    continue
                t_step_counter[aid] += 1
                rec = dict(pool[cursor])
                cursor += 1
                rec["adapter_id"] = aid
                rec["tenant_step"] = t_step_counter[aid]
                rec["arrival_step"] = t["arrival_step"]
                step_samples.append(rec)
            steps_out.append(step_samples)
        return steps_out

    # Public: 24 steps (sliced from original 100-step prefix to preserve exact hidden_train/probe alignment)
    pub_steps_full = _build_schedule(100)
    pub_steps = pub_steps_full[:24]
    hid_train_steps = _build_schedule(200)
    # Hidden probe: 4 samples per tenant (80 total), stored as 4 probe steps of 20 tenants each
    hid_probe_steps: list[list[dict[str, Any]]] = []
    for p_step in range(1, 5):
        s_list = []
        for t in tenants_meta:
            rec = dict(pool[cursor])
            cursor += 1
            rec["adapter_id"] = t["adapter_id"]
            rec["tenant_step"] = p_step
            rec["arrival_step"] = t["arrival_step"]
            s_list.append(rec)
        hid_probe_steps.append(s_list)

    id_map: dict[str, Any] = {}
    st_pub = write_split(pub_steps, "t07_public", pub_data / "public.jsonl", pub_data / "public.tokens.jsonl.gz", False, id_map)
    st_ht = write_split(hid_train_steps, "t07_hidden_train", priv_data / "hidden_train.jsonl", priv_data / "hidden_train.tokens.jsonl.gz", True, id_map)
    st_hp = write_split(hid_probe_steps, "t07_hidden_probe", priv_data / "hidden_probe.jsonl", priv_data / "hidden_probe.tokens.jsonl.gz", True, id_map)
    (priv_data / "sample_id_map.json").write_text(json.dumps(id_map, indent=2) + "\n", encoding="utf-8")

    summary = {
        "task_id": "T07",
        "init_manifest_sha256": init_manifest_sha,
        "public": st_pub,
        "hidden_train": st_ht,
        "hidden_probe": st_hp,
    }
    print("T07 summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=["T06", "T07"])
    args = p.parse_args()

    out: dict[str, Any] = {}
    if "T06" in args.tasks:
        out["T06"] = materialize_t06(args.raw_dir, args.model_dir, args.out_root)
    if "T07" in args.tasks:
        out["T07"] = materialize_t07(args.raw_dir, args.model_dir, args.out_root)
    (args.out_root / "t06_t07_materialized_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
