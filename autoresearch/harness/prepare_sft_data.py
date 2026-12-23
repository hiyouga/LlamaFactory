"""Unified frozen tokenized SFT dataset & manifest builder for S1 ~ S4 benchmarks.

Supports both multi-turn `messages` datasets (e.g. `HuggingFaceH4/ultrachat_200k`, `THUDM/LongAlign-10k`)
and single-turn `instruction/input/output` datasets (e.g. `yahma/alpaca-cleaned`).

Produces:
  - <output_dir>/train_slice.jsonl      : Pre-tokenized training samples with fixed sample_id
  - <output_dir>/eval_probe.jsonl       : Blind validation samples (ONLY for Frozen Judge)
  - <output_dir>/dataset_manifest.json  : Authoritative non-padding token counts & SHA-256
  - <public_train_dir>/train_slice.jsonl: Optional public-only copy for Harbor environment mount
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path
from typing import Any

from .task_spec import load_task_spec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_instruction_prompt(sample: dict[str, Any]) -> tuple[str, str]:
    instruction = (sample.get("instruction") or "").strip()
    inp = (sample.get("input") or "").strip()
    output = (sample.get("output") or "").strip()
    if inp:
        prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n"
    else:
        prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    return prompt, output


def tokenize_sft_example(
    tokenizer: Any,
    prompt: str,
    response: str,
    max_seq_len: int,
    ignore_index: int = -100,
) -> dict[str, Any] | None:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
    eos_id = tokenizer.eos_token_id
    resp_ids = tokenizer.encode(response, add_special_tokens=False)
    if eos_id is not None:
        resp_ids = resp_ids + [eos_id]

    input_ids = (prompt_ids + resp_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [ignore_index] * prompt_len + input_ids[prompt_len:]

    n_loss_tokens = sum(1 for x in labels if x != ignore_index)
    if n_loss_tokens == 0:
        return None
    return {
        "input_ids": input_ids,
        "labels": labels,
        "n_input_tokens": len(input_ids),
        "n_loss_tokens": n_loss_tokens,
    }


def tokenize_messages_example(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    max_seq_len: int,
    ignore_index: int = -100,
) -> dict[str, Any] | None:
    """Tokenize multi-turn chat `messages` with `labels = ignore_index` on all non-assistant turns."""
    input_ids: list[int] = []
    labels: list[int] = []
    eos_id = tokenizer.eos_token_id
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is not None:
        input_ids.append(int(bos_id))
        labels.append(ignore_index)

    for msg in messages:
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        if role == "assistant":
            header_ids = tokenizer.encode("### Assistant:\n", add_special_tokens=False)
            body_ids = tokenizer.encode(content + "\n\n", add_special_tokens=False)
            if eos_id is not None:
                body_ids = body_ids + [int(eos_id)]
            input_ids.extend(header_ids + body_ids)
            labels.extend([ignore_index] * len(header_ids) + body_ids)
        else:
            tag = "System" if role == "system" else "User"
            turn_ids = tokenizer.encode(f"### {tag}:\n{content}\n\n", add_special_tokens=False)
            input_ids.extend(turn_ids)
            labels.extend([ignore_index] * len(turn_ids))
        if len(input_ids) >= max_seq_len:
            break

    input_ids = input_ids[:max_seq_len]
    labels = labels[:max_seq_len]
    n_loss_tokens = sum(1 for x in labels if x != ignore_index)
    if n_loss_tokens == 0:
        return None
    return {
        "input_ids": input_ids,
        "labels": labels,
        "n_input_tokens": len(input_ids),
        "n_loss_tokens": n_loss_tokens,
    }


def prepare_frozen_sft_dataset(
    task_path: Path,
    tier_name: str,
    output_dir: Path,
    model_dir_override: Path | None = None,
    public_train_dir: Path | None = None,
) -> dict[str, Any]:
    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_train = spec.data.train_num_samples
    n_eval = spec.data.eval_probe_num_samples
    total_needed = n_train + n_eval
    min_len_floor = tier.min_seq_len
    max_sample_cap = tier.max_sample_seq_len
    max_len_cap = min(tier.max_seq_len, max_sample_cap or tier.max_seq_len)

    # Use streaming shuffle for large datasets (e.g. ultrachat_200k) to avoid loading 200k rows into RAM
    try:
        ds = load_dataset(spec.data.source_dataset, split=spec.data.split, streaming=True)
        raw_iter = ds.shuffle(seed=spec.algorithm.seed, buffer_size=10000)
    except Exception:
        ds = load_dataset(spec.data.source_dataset, split=spec.data.split)
        raw_list = list(ds)
        random.Random(spec.algorithm.seed).shuffle(raw_list)
        raw_iter = raw_list

    tok_src = str(model_dir_override) if model_dir_override else tier.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)

    tokenized_records: list[dict[str, Any]] = []
    for raw in raw_iter:
        if isinstance(raw.get("messages"), list):
            tok = tokenize_messages_example(
                tokenizer=tokenizer,
                messages=raw["messages"],
                max_seq_len=max_len_cap,
                ignore_index=spec.algorithm.ignore_index,
            )
        else:
            prompt, resp = format_instruction_prompt(raw)
            tok = tokenize_sft_example(
                tokenizer=tokenizer,
                prompt=prompt,
                response=resp,
                max_seq_len=max_len_cap,
                ignore_index=spec.algorithm.ignore_index,
            )
        if tok is None or tok["n_input_tokens"] < min_len_floor:
            continue
        if max_sample_cap is not None and tok["n_input_tokens"] > max_sample_cap:
            continue
        tokenized_records.append(
            {
                "sample_id": len(tokenized_records),
                "input_ids": tok["input_ids"],
                "labels": tok["labels"],
                "n_input_tokens": tok["n_input_tokens"],
                "n_loss_tokens": tok["n_loss_tokens"],
            }
        )
        if len(tokenized_records) >= total_needed:
            break

    if len(tokenized_records) < total_needed:
        raise RuntimeError(f"Only collected {len(tokenized_records)} valid samples, need {total_needed}.")

    train_records = tokenized_records[:n_train]
    eval_records = tokenized_records[n_train : n_train + n_eval]

    train_path = output_dir / "train_slice.jsonl"
    eval_path = output_dir / "eval_probe.jsonl"

    with train_path.open("w", encoding="utf-8") as f:
        for rec in train_records:
            f.write(
                json.dumps(
                    {
                        "sample_id": rec["sample_id"],
                        "input_ids": rec["input_ids"],
                        "labels": rec["labels"],
                    }
                )
                + "\n"
            )

    with eval_path.open("w", encoding="utf-8") as f:
        for rec in eval_records:
            f.write(
                json.dumps(
                    {
                        "sample_id": rec["sample_id"],
                        "input_ids": rec["input_ids"],
                        "labels": rec["labels"],
                    }
                )
                + "\n"
            )

    if public_train_dir is not None:
        public_train_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_path, public_train_dir / "train_slice.jsonl")

    gbs = tier.global_batch_size
    stage_a_ids = [train_records[i % n_train]["sample_id"] for i in range(gbs * spec.gates.stage_a.steps)]
    timed_ids = [
        train_records[i % n_train]["sample_id"]
        for i in range(tier.warmup_steps * gbs, tier.total_steps * gbs)
    ]

    sample_meta = {
        str(r["sample_id"]): {
            "n_input_tokens": r["n_input_tokens"],
            "n_loss_tokens": r["n_loss_tokens"],
        }
        for r in train_records
    }
    timed_in_tokens = sum(sample_meta[str(i)]["n_input_tokens"] for i in timed_ids)
    timed_loss_tokens = sum(sample_meta[str(i)]["n_loss_tokens"] for i in timed_ids)

    manifest = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "track": tier.track,
        "model_name_or_path": tier.model_name_or_path,
        "source_dataset": spec.data.source_dataset,
        "max_seq_len": tier.max_seq_len,
        "min_seq_len": min_len_floor,
        "max_sample_seq_len": max_sample_cap,
        "train_num_samples": len(train_records),
        "eval_probe_num_samples": len(eval_records),
        "stage_a_expected_sample_ids": stage_a_ids,
        "stage_b_timed_sample_ids": timed_ids,
        "stage_b_timed_input_tokens": timed_in_tokens,
        "stage_b_timed_loss_tokens": timed_loss_tokens,
        "avg_seq_len": round(sum(r["n_input_tokens"] for r in train_records) / len(train_records), 2),
        "min_observed_seq_len": min(r["n_input_tokens"] for r in train_records),
        "max_observed_seq_len": max(r["n_input_tokens"] for r in train_records),
        "samples": sample_meta,
        "checksums": {
            "train_slice.jsonl": sha256_file(train_path),
            "eval_probe.jsonl": sha256_file(eval_path),
        },
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare frozen SFT dataset & manifest for any benchmark task.")
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--tier", type=str, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--public-train-dir", type=Path, default=None)
    args = p.parse_args()

    m = prepare_frozen_sft_dataset(
        task_path=args.task,
        tier_name=args.tier,
        output_dir=args.output_dir,
        model_dir_override=args.model_dir,
        public_train_dir=args.public_train_dir,
    )
    print(
        f"Prepared {m['task_id']} ({m['tier']}): train={m['train_num_samples']}, "
        f"eval={m['eval_probe_num_samples']}, avg_seq_len={m['avg_seq_len']} "
        f"[{m['min_observed_seq_len']}..{m['max_observed_seq_len']}], "
        f"timed_tokens={m['stage_b_timed_input_tokens']}"
    )


if __name__ == "__main__":
    main()
