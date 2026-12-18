"""Optimized pinned-memory collator tracking host-side `has_padding` (zero GPU->CPU sync)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def load_frozen_sft_records(train_jsonl: Path, max_seq_len: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids = rec["input_ids"][:max_seq_len]
            labs = rec["labels"][:max_seq_len]
            records.append(
                {
                    "sample_id": int(rec["sample_id"]),
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "labels": torch.tensor(labs, dtype=torch.long),
                    "length": len(ids),
                }
            )
    if not records:
        raise ValueError(f"Empty training data: {train_jsonl}")
    return records


def collate_padded_microbatch(
    batch: list[dict[str, Any]],
    pad_token_id: int = 0,
    ignore_index: int = -100,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], bool]:
    lengths = [item["length"] for item in batch]
    max_len = max(lengths)
    min_len = min(lengths)
    has_padding = max_len != min_len
    bsz = len(batch)

    pin = isinstance(device, torch.device) and device.type == "cuda"
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, pin_memory=pin)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, pin_memory=pin)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long, pin_memory=pin)
    sample_ids: list[int] = []

    for i, item in enumerate(batch):
        L = item["length"]
        input_ids[i, :L] = item["input_ids"]
        attention_mask[i, :L] = 1
        labels[i, :L] = item["labels"]
        sample_ids.append(item["sample_id"])

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        sample_ids,
        has_padding,
    )
