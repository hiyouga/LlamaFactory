"""Frozen SFT records and sample-preserving packed pipeline batches."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import accumulate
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


@dataclass
class PackedBatch:
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    targets: torch.Tensor
    lengths: tuple[int, ...]
    loss_rows: torch.Tensor | None = None
    loss_lengths: tuple[int, ...] | None = None
    embedding_layout: tuple[torch.Tensor, torch.Tensor] | None = None
    bounds: torch.Tensor | None = None


def pack_step(samples, device, max_samples=4, token_budget=1536, balance=False,
              compact_embedding=False) -> list[PackedBatch]:
    """Group whole records within one optimizer step. A long singleton is never truncated."""
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    # Two similar-size packs let both stages overlap, without an extra pass
    # over every expert for a short tail. Split only between whole records.
    split = None
    if balance and len(samples) > 1:
        prefix = list(accumulate((len(item["input_ids"]) for item in samples), initial=0))
        cuts = (i for i in range(1, len(samples))
                if max(i, len(samples) - i) <= max_samples
                and max(prefix[i], prefix[-1] - prefix[i]) <= token_budget)
        split = min(cuts, key=lambda i: abs(2 * prefix[i] - prefix[-1]), default=None)
    batches = []
    start = 0
    while start < len(samples):
        ids, positions, targets, lengths = [], [], [], []
        loss_rows, loss_lengths = [], []
        stop = split if start == 0 and split is not None else start + max_samples
        for item in samples[start:stop]:
            n = len(item["input_ids"])
            if ids and len(ids) + n > token_budget:
                break
            ids.extend(item["input_ids"])
            positions.extend(range(n))
            # Shift before concatenation. No last token predicts the next record.
            shifted = item["labels"][1:]
            offset = len(targets)
            before = len(loss_rows)
            loss_rows.extend(offset + i for i, target in enumerate(shifted) if target != -100)
            loss_lengths.append(len(loss_rows) - before)
            targets.extend(shifted)
            targets.append(-100)
            lengths.append(n)
        data = torch.tensor([ids, positions, targets], dtype=torch.long).to(device, non_blocking=True)
        # Compute the compact LM-head layout on the host. GPU nonzero()
        # would have to synchronize just to find the number of valid labels.
        layout = None
        # Each boundary carries both the token offset and the supervised
        # row offset. Transfer them alongside the existing gather indices.
        offsets = [v for pair in zip(accumulate(lengths, initial=0),
                                     accumulate(loss_lengths, initial=0)) for v in pair]
        if compact_embedding:
            # Renumber only the embedding lookup. Keeping the original token
            # positions lets ATen reduce repeated IDs in the usual order.
            vocab = {}
            local = [vocab.setdefault(token, len(vocab)) for token in ids]
            indices = torch.tensor([*offsets, *loss_rows, *vocab, *local], dtype=torch.long).to(
                device, non_blocking=True)
            bounds, rows, unique, inverse = indices.split((len(offsets), len(loss_rows), len(vocab), len(ids)))
            layout = unique, inverse.unsqueeze(0)
        else:
            indices = torch.tensor([*offsets, *loss_rows], dtype=torch.long).to(device, non_blocking=True)
            bounds, rows = indices.split((len(offsets), len(loss_rows)))
        batches.append(PackedBatch(data[0:1], data[1:2], data[2], tuple(lengths),
                                   rows, tuple(loss_lengths), layout, bounds.view(-1, 2)))
        start += len(lengths)
    return batches
