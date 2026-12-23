"""Minimal pure-PyTorch frozen SFT dataset loader for S2.2 MiniCPM5-15B-A2.5B (v0 padded baseline)."""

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
            records.append(
                {
                    "sample_id": int(rec["sample_id"]),
                    "input_ids": rec["input_ids"][:max_seq_len],
                    "labels": rec["labels"][:max_seq_len],
                }
            )
    if not records:
        raise ValueError(f"Empty training data: {train_jsonl}")
    return records


def collate_padded_microbatch(
    batch: list[dict[str, Any]],
    pad_token_id: int = 1,
    ignore_index: int = -100,
    device: torch.device | str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), ignore_index, dtype=torch.long)
    sample_ids: list[int] = []

    for i, item in enumerate(batch):
        seq = item["input_ids"]
        lab = item["labels"]
        L = len(seq)
        input_ids[i, :L] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lab, dtype=torch.long)
        sample_ids.append(item["sample_id"])

    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        sample_ids,
    )
