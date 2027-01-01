#!/usr/bin/env python3
"""Materialize anonymized prompt slices, hidden gold probe trajectories, and locked LoRA init for RSI T09.

Creates:
  - <data_root>/T09/public/data/public.jsonl                (per-round manifest: 8 rounds x 8 prompts)
  - <data_root>/T09/public/data/public.prompts.jsonl.gz     (64 anonymized pre-tokenized prompts + ground-truth answers)
  - <data_root>/T09/public/data/init.safetensors            (deterministic FP32 LoRA r=16, alpha=32 on q/k/v/o_proj)
  - <data_root>/T09/private/hidden_data/hidden_train.jsonl
  - <data_root>/T09/private/hidden_data/hidden_train.prompts.jsonl.gz (192 unseen prompts: 24 rounds x 8 prompts)
  - <data_root>/T09/private/hidden_data/hidden_probe.jsonl
  - <data_root>/T09/private/hidden_data/hidden_probe.tokens.jsonl.gz  (32 unseen prompts + gold solution token spans)
  - <data_root>/T09/private/hidden_data/sample_id_map.json  (private provenance map only)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from autoresearch.benchmarks.rsi.authoring.t09_verifier import extract_boxed


SYSTEM_PROMPT = "Solve the problem step by step and put your final answer inside \\boxed{}."


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dedup_key(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def generate_t09_lora_init(model_dir: Path, out_path: Path, rank: int = 16, seed: int = 42) -> tuple[int, int, str]:
    """Deterministically generate FP32 LoRA init.safetensors for MiniCPM5 q/k/v/o_proj (r=16, alpha=32)."""
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden // n_heads))

    dims = {
        "q_proj": (hidden, 2 * n_heads * head_dim),  # gated attention joint Q+gate projection
        "k_proj": (hidden, n_kv_heads * head_dim),
        "v_proj": (hidden, n_kv_heads * head_dim),
        "o_proj": (n_heads * head_dim, hidden),
    }

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    total_params = 0
    for li in range(n_layers):
        for proj, (in_f, out_f) in dims.items():
            # Kaiming uniform equivalent for LoRA A, exact zeros for LoRA B
            bound = (3.0 / float(in_f)) ** 0.5
            a = torch.empty((rank, in_f), dtype=torch.float32).uniform_(-bound, bound, generator=g)
            b = torch.zeros((out_f, rank), dtype=torch.float32)
            tensors[f"model.layers.{li}.self_attn.{proj}.lora_A.weight"] = a
            tensors[f"model.layers.{li}.self_attn.{proj}.lora_B.weight"] = b
            total_params += a.numel() + b.numel()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    return len(tensors), total_params, _sha256_file(out_path)


def build_prompt_record(
    tok: Any,
    sample_id: str,
    step: int,
    slot: int,
    problem: str,
    gold_answer: str,
    solution: str | None = None,
) -> dict[str, Any]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": problem},
    ]
    prompt_text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    rec: dict[str, Any] = {
        "sample_id": sample_id,
        "step": step,
        "slot": slot,
        "prompt_ids": prompt_ids,
        "prompt_tokens": len(prompt_ids),
        "answer": gold_answer,
    }
    if solution is not None:
        full_msgs = msgs + [{"role": "assistant", "content": solution}]
        full_text = tok.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        full_ids = tok.encode(full_text, add_special_tokens=False)
        # Ensure prefix matches prompt_ids cleanly
        if full_ids[: len(prompt_ids)] != prompt_ids:
            # Fallback: append solution + <|im_end|>
            resp_ids = tok.encode(solution.strip() + "<|im_end|>\n", add_special_tokens=False)
            full_ids = prompt_ids + resp_ids
        rec["input_ids"] = full_ids
        rec["target_spans"] = [[len(prompt_ids), len(full_ids)]]
        rec["tokens"] = len(full_ids)
        rec["supervised"] = len(full_ids) - len(prompt_ids)
    return rec


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=202609)
    p.add_argument("--prompts-per-round", type=int, default=8)
    p.add_argument("--samples-per-prompt", type=int, default=4)
    p.add_argument("--public-rounds", type=int, default=8)
    p.add_argument("--hidden-rounds", type=int, default=24)
    p.add_argument("--probe-samples", type=int, default=32)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True, local_files_only=True)
    train_pq = pq.read_table(args.raw_dir / "data/train-00000-of-00001.parquet").to_pylist()
    test_pq = pq.read_table(args.raw_dir / "data/test-00000-of-00001.parquet").to_pylist()

    # Keep clean Level 4 & Level 5 problems with valid extracted boxed answers and reasonable prompt length (<= 1024)
    seen: set[str] = set()
    pool_train: list[dict[str, Any]] = []
    for idx, row in enumerate(train_pq):
        if row["level"] not in ("Level 4", "Level 5"):
            continue
        ans = extract_boxed(row["solution"])
        if not ans or len(ans) > 64:
            continue
        dk = _dedup_key(row["problem"])
        if dk in seen:
            continue
        # Verify prompt length <= 1024 tokens so prompt + 1536 completion fits well within 8000
        tmp = build_prompt_record(tok, "tmp", 1, 0, row["problem"], ans, row["solution"])
        if tmp["prompt_tokens"] > 1024 or tmp["tokens"] > 4096:
            continue
        seen.add(dk)
        pool_train.append({"split": "train", "row": idx, "problem": row["problem"], "solution": row["solution"], "answer": ans, "level": row["level"], "type": row["type"]})

    pool_test: list[dict[str, Any]] = []
    for idx, row in enumerate(test_pq):
        if row["level"] not in ("Level 4", "Level 5"):
            continue
        ans = extract_boxed(row["solution"])
        if not ans or len(ans) > 64:
            continue
        dk = _dedup_key(row["problem"])
        if dk in seen:
            continue
        tmp = build_prompt_record(tok, "tmp", 1, 0, row["problem"], ans, row["solution"])
        if tmp["prompt_tokens"] > 1024 or tmp["tokens"] > 4096:
            continue
        seen.add(dk)
        pool_test.append({"split": "test", "row": idx, "problem": row["problem"], "solution": row["solution"], "answer": ans, "level": row["level"], "type": row["type"]})

    rng = random.Random(args.seed)
    rng.shuffle(pool_train)
    rng.shuffle(pool_test)

    n_pub = args.public_rounds * args.prompts_per_round
    n_hid = args.hidden_rounds * args.prompts_per_round
    n_prb = args.probe_samples
    assert len(pool_train) >= n_pub + n_hid, f"Insufficient train pool: {len(pool_train)}"
    assert len(pool_test) >= n_prb, f"Insufficient test pool: {len(pool_test)}"

    pub_raw = pool_train[:n_pub]
    hid_raw = pool_train[n_pub : n_pub + n_hid]
    prb_raw = pool_test[:n_prb]

    t09_root = args.data_root / "T09"
    pub_dir = t09_root / "public" / "data"
    priv_dir = t09_root / "private" / "hidden_data"
    pub_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)

    id_map: dict[str, dict[str, Any]] = {}

    def _materialize_rounds(raw_list: list[dict[str, Any]], prefix: str, n_rounds: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        prompts_out: list[dict[str, Any]] = []
        manifest_out: list[dict[str, Any]] = []
        k = 0
        for step in range(1, n_rounds + 1):
            round_sids = []
            round_prompt_toks = 0
            for slot in range(args.prompts_per_round):
                item = raw_list[k]
                k += 1
                sid = f"T09_{prefix}_{k:04d}"
                rec = build_prompt_record(tok, sid, step, slot, item["problem"], item["answer"])
                prompts_out.append(rec)
                round_sids.append(sid)
                round_prompt_toks += rec["prompt_tokens"]
                id_map[sid] = {
                    "source_split": item["split"],
                    "source_row": item["row"],
                    "level": item["level"],
                    "type": item["type"],
                }
            manifest_out.append(
                {
                    "step": step,
                    "prompts": args.prompts_per_round,
                    "samples_per_prompt": args.samples_per_prompt,
                    "rollouts": args.prompts_per_round * args.samples_per_prompt,
                    "prompt_tokens": round_prompt_toks,
                    "sample_ids": round_sids,
                }
            )
        return prompts_out, manifest_out

    pub_prompts, pub_manifest = _materialize_rounds(pub_raw, "pub", args.public_rounds)
    hid_prompts, hid_manifest = _materialize_rounds(hid_raw, "hid", args.hidden_rounds)

    prb_records: list[dict[str, Any]] = []
    for i, item in enumerate(prb_raw, 1):
        sid = f"T09_prb_{i:04d}"
        rec = build_prompt_record(tok, sid, 1, i - 1, item["problem"], item["answer"], item["solution"])
        prb_records.append(rec)
        id_map[sid] = {
            "source_split": item["split"],
            "source_row": item["row"],
            "level": item["level"],
            "type": item["type"],
        }

    _write_jsonl(pub_dir / "public.jsonl", pub_manifest)
    _write_jsonl_gz(pub_dir / "public.prompts.jsonl.gz", pub_prompts)
    _write_jsonl(priv_dir / "hidden_train.jsonl", hid_manifest)
    _write_jsonl_gz(priv_dir / "hidden_train.prompts.jsonl.gz", hid_prompts)
    _write_jsonl(
        priv_dir / "hidden_probe.jsonl",
        [
            {
                "sample_id": r["sample_id"],
                "prompt_tokens": r["prompt_tokens"],
                "tokens": r["tokens"],
                "supervised": r["supervised"],
            }
            for r in prb_records
        ],
    )
    _write_jsonl_gz(priv_dir / "hidden_probe.tokens.jsonl.gz", prb_records)
    (priv_dir / "sample_id_map.json").write_text(json.dumps(id_map, indent=2) + "\n", encoding="utf-8")

    n_tensors, n_params, init_sha = generate_t09_lora_init(args.model_dir, pub_dir / "init.safetensors", rank=16, seed=42)

    summary = {
        "task": "T09",
        "public_rounds": args.public_rounds,
        "public_prompts": len(pub_prompts),
        "hidden_rounds": args.hidden_rounds,
        "hidden_prompts": len(hid_prompts),
        "probe_samples": len(prb_records),
        "probe_total_tokens": sum(r["tokens"] for r in prb_records),
        "probe_supervised_tokens": sum(r["supervised"] for r in prb_records),
        "lora_tensors": n_tensors,
        "lora_params": n_params,
        "lora_init_sha256": init_sha,
        "public_prompt_len_range": [min(r["prompt_tokens"] for r in pub_prompts), max(r["prompt_tokens"] for r in pub_prompts)],
        "hidden_prompt_len_range": [min(r["prompt_tokens"] for r in hid_prompts), max(r["prompt_tokens"] for r in hid_prompts)],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
