"""python build.py PATH_TO_TOKENIZER_JSON [seed]   (tokenizers==0.21.4)."""

import hashlib
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer


root = Path(__file__).parent
tok = Tokenizer.from_file(sys.argv[1])
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1218
rng = random.Random(seed)
revision = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def encode(text):
    return tok.encode(text, add_special_tokens=False).ids


def pack(title, lines, query, size):
    prefix = encode("<|im_start|>system\nYou are a reliable assistant.<|im_end|>\n<|im_start|>user\n" + title + "\n")
    suffix = encode("\n" + query + "<|im_end|>\n<|im_start|>assistant\n")
    body = encode(lines)
    assert len(prefix) + len(body) + len(suffix) <= size
    # Visible inert separator tokens, included in attention and billing.
    n = size - len(prefix) - len(body) - len(suffix)
    assert n < size * 0.12, (size, n)
    return prefix + body + [encode("-")[0]] * n + suffix


def incident(i):
    return f"event={i:05d} zone={rng.choice('ABCD')} delay={rng.randrange(100, 999)}ms status=OK\n"


def row(key, ids, steps, **meta):
    return dict(id=key, input_ids=ids, new_tokens=steps, **meta)


def dump(name, rows):
    f = root / (name + ".jsonl")
    f.write_bytes("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode())
    print(name, len(rows), len(f.read_bytes()), hashlib.sha256(f.read_bytes()).hexdigest())


long = []
for j in range(6):
    size = [8192, 24576][j % 2]
    body = ""
    used = 0
    while used < size - 145:
        line = incident(rng.randrange(10000))
        body += line
        used += len(encode(line))
    lines = body.splitlines(True)
    code = f"ERR-{rng.randrange(100000, 999999)}"
    lines[int(len(lines) * [0.1, 0.5, 0.9][j // 2])] = f"ALERT failure code={code}\n"
    ids = pack("Inspect this log.", "".join(lines), "Return only the ALERT failure code.", size)
    assert code in tok.decode(ids)
    long.append(row(f"log-{j}", ids, 12, diagnostic_expected=code))
dump("prefill", long)
short = []
for j in range(6):
    body = "".join(incident(rng.randrange(10000)) for _ in range(10))
    query = "Write an incident report with a detailed timeline, risk assessment and recommendations."
    short.append(row(f"report-{j}", pack("Analyze this service.", body, query, 256), 1024))
dump("decode", short)
pool = []
for j in range(64):
    size = [256, 512, 1024, 2048][j % 4]
    body = ""
    query = "Summarize service health and anomalies."
    while True:
        line = incident(rng.randrange(10000))
        if len(encode(body + line)) > size - 41:
            break
        body += line
    pool.append(
        row(
            f"ticket-{j}",
            pack("Review ticket.", body, query, size),
            [32, 64, 128, 64][j % 4],
            arrival_ms=1000 * (j // 8) + [0, 10, 30, 60, 90, 120, 300, 700][j % 8],
        )
    )
dump("tickets", pool)
(root / "manifest.json").write_text(
    json.dumps(
        {
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "revision": revision,
            "seed": seed,
            "tokenizer_sha256": hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest(),
            "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.jsonl"))},
        },
        indent=2,
    )
)
