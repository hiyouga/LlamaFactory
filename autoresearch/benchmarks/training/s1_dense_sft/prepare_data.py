"""Prepare frozen tokenized SFT dataset slices & manifest for S1 Dense Full SFT.

Produces a read-only frozen data directory:
  - train_slice.jsonl       : Pre-tokenized training samples with fixed sample_id
  - eval_probe.jsonl        : Blind validation samples (ONLY readable by Frozen Judge)
  - dataset_manifest.json   : Authoritative token counts & SHA-256 checksums
  - dataset_info.json       : LLaMA-Factory compatible dataset registry entry

Usage (on GPU machine with transformers & datasets installed):
  python -m autoresearch.benchmarks.training.s1_dense_sft.prepare_data \
    --task autoresearch/benchmarks/training/s1_dense_sft/task.yaml \
    --tier dev_5090_1gpu \
    --output-dir autoresearch/benchmarks/training/s1_dense_sft/frozen_data/dev_5090_1gpu
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from autoresearch.harness.task_spec import load_task_spec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def format_alpaca_prompt(sample: dict[str, Any]) -> tuple[str, str]:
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


def build_synthetic_raw_samples(total_needed: int, seed: int) -> list[dict[str, str]]:
    """Fallback synthetic instruction samples for offline / smoke testing."""
    rng = random.Random(seed)
    topics = [
        "matrix multiplication",
        "FlashAttention tiling",
        "FSDP parameter sharding",
        "cosine learning rate schedule",
        "sequence packing without cross-contamination",
        "mixed precision BF16 training",
    ]
    samples = []
    for i in range(total_needed):
        topic = topics[i % len(topics)]
        repeats = rng.randint(4, 36)
        body = " ".join(
            f"Step {j}: analyze {topic} bandwidth, compute intensity, and numerical stability."
            for j in range(repeats)
        )
        samples.append(
            {
                "instruction": f"Explain optimization concept #{i} regarding {topic} in detail.",
                "input": f"Target hardware profile index {i % 4}.",
                "output": body,
            }
        )
    return samples


def prepare_frozen_dataset(
    task_path: Path,
    tier_name: str,
    output_dir: Path,
    synthetic_fallback: bool = False,
) -> dict[str, Any]:
    spec = load_task_spec(task_path)
    tier = spec.get_tier(tier_name)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_train = spec.data.train_num_samples
    n_eval = spec.data.eval_probe_num_samples
    total_needed = n_train + n_eval

    # Load raw samples
    raw_samples: list[dict[str, Any]]
    if synthetic_fallback:
        raw_samples = build_synthetic_raw_samples(total_needed * 2, spec.algorithm.seed)
    else:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(spec.data.source_dataset, split="train")
        raw_samples = list(ds)
        rng = random.Random(spec.algorithm.seed)
        rng.shuffle(raw_samples)

    from transformers import AutoTokenizer  # type: ignore

    tokenizer = AutoTokenizer.from_pretrained(tier.model_name_or_path, trust_remote_code=True)

    tokenized_records: list[dict[str, Any]] = []
    lf_raw_train: list[dict[str, str]] = []
    for raw in raw_samples:
        prompt, resp = format_alpaca_prompt(raw)
        tok = tokenize_sft_example(
            tokenizer=tokenizer,
            prompt=prompt,
            response=resp,
            max_seq_len=tier.max_seq_len,
            ignore_index=spec.algorithm.ignore_index,
        )
        if tok is None or tok["n_input_tokens"] < spec.data.min_seq_len:
            continue
        tokenized_records.append(
            {
                "sample_id": len(tokenized_records),
                "input_ids": tok["input_ids"],
                "labels": tok["labels"],
                "n_input_tokens": tok["n_input_tokens"],
                "n_loss_tokens": tok["n_loss_tokens"],
                "raw_instruction": raw.get("instruction", ""),
                "raw_input": raw.get("input", ""),
                "raw_output": raw.get("output", ""),
            }
        )
        if len(tokenized_records) >= total_needed:
            break

    if len(tokenized_records) < total_needed:
        raise RuntimeError(
            f"Only collected {len(tokenized_records)} valid samples, need {total_needed}."
        )

    train_records = tokenized_records[:n_train]
    eval_records = tokenized_records[n_train : n_train + n_eval]

    train_path = output_dir / "train_slice.jsonl"
    eval_path = output_dir / "eval_probe.jsonl"
    lf_train_path = output_dir / "llamafactory_train.json"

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
            lf_raw_train.append(
                {
                    "instruction": rec["raw_instruction"],
                    "input": rec["raw_input"],
                    "output": rec["raw_output"],
                }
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

    with lf_train_path.open("w", encoding="utf-8") as f:
        json.dump(lf_raw_train, f, ensure_ascii=False, indent=2)

    dataset_info_path = output_dir / "dataset_info.json"
    with dataset_info_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "s1_dense_sft_frozen_train": {
                    "file_name": lf_train_path.name,
                    "columns": {
                        "prompt": "instruction",
                        "query": "input",
                        "response": "output",
                    },
                }
            },
            f,
            indent=2,
        )

    # Determine exact expected sample IDs for Stage A (step 0) and Stage B (timed window)
    gbs = tier.global_batch_size
    stage_a_ids = [r["sample_id"] for r in train_records[: gbs * spec.gates.stage_a.steps]]

    # Stage B cycles deterministically over train_records if total_steps * gbs > n_train
    def sample_id_at(idx: int) -> int:
        return train_records[idx % n_train]["sample_id"]

    warmup_end = tier.warmup_steps * gbs
    total_end = tier.total_steps * gbs
    timed_sample_occurrences = [sample_id_at(i) for i in range(warmup_end, total_end)]

    sample_meta = {
        str(r["sample_id"]): {
            "n_input_tokens": r["n_input_tokens"],
            "n_loss_tokens": r["n_loss_tokens"],
        }
        for r in train_records
    }
    timed_total_input_tokens = sum(
        sample_meta[str(sid)]["n_input_tokens"] for sid in timed_sample_occurrences
    )
    timed_total_loss_tokens = sum(
        sample_meta[str(sid)]["n_loss_tokens"] for sid in timed_sample_occurrences
    )

    manifest = {
        "task_id": spec.task_id,
        "tier": tier_name,
        "model_name_or_path": tier.model_name_or_path,
        "max_seq_len": tier.max_seq_len,
        "train_num_samples": len(train_records),
        "eval_probe_num_samples": len(eval_records),
        "stage_a_expected_sample_ids": stage_a_ids,
        "stage_b_timed_sample_ids": timed_sample_occurrences,
        "stage_b_timed_input_tokens": timed_total_input_tokens,
        "stage_b_timed_loss_tokens": timed_total_loss_tokens,
        "avg_seq_len": round(
            sum(r["n_input_tokens"] for r in train_records) / len(train_records), 2
        ),
        "samples": sample_meta,
        "checksums": {
            "train_slice.jsonl": sha256_file(train_path),
            "eval_probe.jsonl": sha256_file(eval_path),
        },
    }

    manifest_path = output_dir / "dataset_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare frozen S1 dataset & manifest.")
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--tier", type=str, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    manifest = prepare_frozen_dataset(
        task_path=args.task,
        tier_name=args.tier,
        output_dir=args.output_dir,
        synthetic_fallback=args.synthetic,
    )
    print(
        f"Prepared frozen dataset for {manifest['task_id']} ({manifest['tier']}): "
        f"train={manifest['train_num_samples']}, eval={manifest['eval_probe_num_samples']}, "
        f"avg_seq_len={manifest['avg_seq_len']}, timed_tokens={manifest['stage_b_timed_input_tokens']}"
    )


if __name__ == "__main__":
    main()
