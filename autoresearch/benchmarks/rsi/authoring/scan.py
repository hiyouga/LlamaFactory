"""Scan the pinned OpenThoughts-Agent-v1-SFT Parquet with MiniCPM5's chat template.

v2 fix: enforces strictly multi-turn conversations (`len(ms) >= 4`, i.e. >= 2 user/assistant turns)
so single-turn records never slip into hidden splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def digest(x: str) -> str:
    return hashlib.sha256(x.encode("utf-8")).hexdigest()


def load_tokenizer(files: Path):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(files / "tokenizer.json"))
    cfg = json.loads((files / "tokenizer_config.json").read_text(encoding="utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    template = env.from_string((files / "chat_template.jinja").read_text(encoding="utf-8"))

    def render(messages: list[dict[str, Any]]) -> str:
        return template.render(
            messages=messages,
            bos_token=cfg["bos_token"],
            eos_token=cfg["eos_token"],
            add_generation_prompt=False,
            tools=None,
        )

    return t, render


def trace_ok(ms: list[dict[str, Any]], min_turns: int = 2) -> bool:
    """Validate strictly alternating, non-empty, multi-turn (turns >= min_turns) trajectories."""
    if not ms or len(ms) % 2 != 0 or (len(ms) // 2) < min_turns:
        return False
    for j, m in enumerate(ms):
        s = m.get("content", "")
        if m.get("role") != ("user", "assistant")[j % 2] or not str(s).strip():
            return False
        if any(
            x in s
            for x in (
                "<s>",
                "</s>",
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
            )
        ):
            return False
    return True


def target_spans(ids: list[int], turns: int) -> list[tuple[int, int]]:
    # Zero-based half-open token spans, including assistant's end-of-turn.
    spans: list[tuple[int, int]] = []
    pos = 0
    for n in range(2 * turns):
        role = (8448, 130071)[n % 2]
        a = ids.index(130072, pos)
        b = ids.index(130073, a + 1)
        if ids[a + 1 : a + 3] != [role, 220]:
            raise ValueError("role header changed")
        if n % 2:
            spans.append((a + 3, b + 1))
        pos = b + 1
    if len(spans) != turns or 130072 in ids[pos:]:
        raise ValueError("turn alignment")
    return spans


def encode(files: Path, lookup: dict[int, Any] | None = None, min_turns: int = 2):
    import pyarrow.parquet as pq

    t, render = load_tokenizer(files)
    f = pq.ParquetFile(files / "train.parquet")
    start = 0
    for batch in f.iter_batches(batch_size=64, columns=["conversations"]):
        texts = []
        meta = []
        for i, x in enumerate(batch.to_pylist(), start):
            if lookup is not None and i not in lookup:
                continue
            ms = x["conversations"]
            if not trace_ok(ms, min_turns=min_turns):
                continue
            meta.append((i, digest(" ".join(ms[0]["content"].split())), len(ms) // 2))
            texts.append(render(ms))
        start += batch.num_rows
        if not texts:
            continue
        for m, enc in zip(meta, t.encode_batch_fast(texts, add_special_tokens=False)):
            i, g, turns = m
            ids = enc.ids
            if not 512 <= len(ids) <= 8000:
                continue
            try:
                spans = target_spans(ids, turns)
            except ValueError:
                continue
            cnt = sum(b - a for a, b in spans)
            if cnt < 1:
                continue
            yield (
                dict(
                    row=i,
                    group=g,
                    tokens=len(ids),
                    supervised=cnt,
                    turns=turns,
                    sha256=digest(json.dumps([ids, spans], separators=(",", ":"))),
                ),
                ids,
                spans,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-turns", type=int, default=2)
    args = ap.parse_args()
    with args.out.open("w", encoding="utf-8") as out:
        for m, _ids, _spans in encode(args.files, min_turns=args.min_turns):
            out.write(json.dumps(m) + "\n")
