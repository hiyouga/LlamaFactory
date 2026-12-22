"""Prepare a frozen, complete (un-truncated) Math CoT SFT slice from OpenThoughts-114k.

Filters for `domain == "math"` AND full tokenized sequence length <= `max_seq_len`
so reasoning traces (`<think>...</think>` + final answer) are NEVER truncated mid-thought.
Outputs standard `{"sample_id", "input_ids", "labels"}` JSONL compatible with any
AutoResearch `workspace/train.py` CLI contract without modifying a single line of candidate code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_prompt_and_response(row: dict[str, Any]) -> tuple[str, str] | None:
    """Support both OpenThoughts-114k `metadata` and `default` conversation schemas."""
    # Schema A: metadata config (`problem`, `deepseek_reasoning`, `deepseek_solution`)
    if "problem" in row and "deepseek_solution" in row:
        problem = str(row.get("problem") or "").strip()
        reasoning = str(row.get("deepseek_reasoning") or "").strip()
        solution = str(row.get("deepseek_solution") or "").strip()
        if not problem or not solution:
            return None
        prompt = (
            "Solve the following math problem step by step, and put your final answer inside \\boxed{}.\n\n"
            f"Problem:\n{problem}\n\nSolution:\n"
        )
        response = f"<think>\n{reasoning}\n</think>\n\n{solution}" if reasoning else solution
        return prompt, response

    # Schema B: default chat config (`conversations` or `messages`)
    conv = row.get("conversations") or row.get("messages")
    if isinstance(conv, list) and len(conv) >= 2:
        user_msg = ""
        asst_msg = ""
        for turn in conv:
            role = str(turn.get("from") or turn.get("role") or "").lower()
            text = str(turn.get("value") or turn.get("content") or "").strip()
            if role in {"user", "human"} and not user_msg:
                user_msg = text
            elif role in {"assistant", "gpt"} and user_msg and not asst_msg:
                asst_msg = text
                break
        if user_msg and asst_msg:
            prompt = (
                "Solve the following math problem step by step, and put your final answer inside \\boxed{}.\n\n"
                f"Problem:\n{user_msg}\n\nSolution:\n"
            )
            return prompt, asst_msg
    return None


def prepare_openthoughts_math_slice(
    model_dir: Path,
    output_dir: Path,
    dataset_name: str = "open-thoughts/OpenThoughts-114k",
    dataset_config: str = "metadata",
    domain_filter: str = "math",
    num_train: int = 2000,
    num_val: int = 128,
    min_seq_len: int = 128,
    max_seq_len: int = 2048,
    ignore_index: int = -100,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    eos_id = tokenizer.eos_token_id

    try:
        ds = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
    except Exception:
        ds = load_dataset(dataset_name, split="train", streaming=True)

    ds = ds.shuffle(seed=seed, buffer_size=10000)

    total_needed = num_train + num_val
    records: list[dict[str, Any]] = []
    scanned = 0
    skipped_too_long = 0
    skipped_domain = 0

    for row in ds:
        scanned += 1
        if domain_filter:
            dom = str(row.get("domain", "")).lower()
            if dom and dom != domain_filter.lower():
                skipped_domain += 1
                continue

        pair = extract_prompt_and_response(row)
        if pair is None:
            continue
        prompt, response = pair

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        resp_ids = tokenizer.encode(response, add_special_tokens=False)
        if eos_id is not None and (not resp_ids or resp_ids[-1] != eos_id):
            resp_ids = resp_ids + [eos_id]

        full_ids = prompt_ids + resp_ids
        # Strictly filter complete un-truncated traces <= max_seq_len
        if len(full_ids) < min_seq_len:
            continue
        if len(full_ids) > max_seq_len:
            skipped_too_long += 1
            continue

        labels = [ignore_index] * len(prompt_ids) + list(resp_ids)
        records.append(
            {
                "sample_id": len(records),
                "input_ids": full_ids,
                "labels": labels,
            }
        )
        if len(records) >= total_needed:
            break

    if len(records) < total_needed:
        raise RuntimeError(
            f"Only collected {len(records)} complete math samples <= {max_seq_len} tokens "
            f"(scanned={scanned}, skipped_too_long={skipped_too_long})."
        )

    train_recs = records[:num_train]
    val_recs = records[num_train : num_train + num_val]

    train_path = output_dir / "train_slice.jsonl"
    val_path = output_dir / "val_slice.jsonl"
    for path, subset in ((train_path, train_recs), (val_path, val_recs)):
        with path.open("w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r) + "\n")

    lengths = [len(r["input_ids"]) for r in train_recs]
    loss_lens = [sum(1 for x in r["labels"] if x != ignore_index) for r in train_recs]
    meta = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "domain_filter": domain_filter,
        "model_dir": str(model_dir),
        "num_train": len(train_recs),
        "num_val": len(val_recs),
        "min_seq_len": min(lengths),
        "max_seq_len_observed": max(lengths),
        "avg_seq_len": round(sum(lengths) / len(lengths), 2),
        "total_train_input_tokens": sum(lengths),
        "total_train_loss_tokens": sum(loss_lens),
        "scanned_rows": scanned,
        "skipped_too_long": skipped_too_long,
        "skipped_domain": skipped_domain,
        "train_sha256": _sha256(train_path),
        "val_sha256": _sha256(val_path),
    }
    (output_dir / "hidden_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare complete un-truncated OpenThoughts-114k math slice.")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dataset", type=str, default="open-thoughts/OpenThoughts-114k")
    p.add_argument("--config", type=str, default="metadata")
    p.add_argument("--domain", type=str, default="math")
    p.add_argument("--num-train", type=int, default=2000)
    p.add_argument("--num-val", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    meta = prepare_openthoughts_math_slice(
        model_dir=args.model_dir,
        output_dir=args.output_dir,
        dataset_name=args.dataset,
        dataset_config=args.config,
        domain_filter=args.domain,
        num_train=args.num_train,
        num_val=args.num_val,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
