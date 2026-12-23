"""Auditor for the untrusted I9 artifact and four-option quality/timing evidence."""
import hashlib
import math
from pathlib import Path
import struct

from .core import ROOT, integer, read, require, sha, strict, summary
from .quant_cases import COUNT, WARM, CATEGORIES

SMALL = read(ROOT / "locks/small.json")["files"]
ORIGINAL_BYTES = sum(m["size"] for k, m in SMALL.items() if k.endswith(".safetensors"))
MAX_BYTES = ORIGINAL_BYTES * 2 // 3
MIN_CORRECT = 44
MIN_CLASS = 9
MAX_LOST = 1
MAX_KL = 0.05
TYPES = {"I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F16": 2, "BF16": 2,
         "F32": 4, "I16": 2, "I32": 4, "I64": 8, "F64": 8}


def verify_tensors(path):
    # Parse metadata only. No torch / pickle / candidate imports in the host auditor.
    size = path.stat().st_size
    with path.open("rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        require(0 < length <= min(size - 8, 8 * 2**20), "invalid tensor header")
        table = strict(f.read(length).decode("utf8"))
    ranges = []
    low = 0
    for key, entry in table.items():
        if key == "__metadata__":
            require(isinstance(entry, dict) and all(isinstance(x, str) for x in entry.values()),
                    "invalid metadata")
            continue
        dtype = entry["dtype"]
        require(dtype in TYPES and key and isinstance(entry["shape"], list)
                and len(entry["shape"]) <= 8, "unsupported tensor format")
        n = math.prod(integer(x) for x in entry["shape"]) * TYPES[dtype]
        start, end = entry["data_offsets"]
        require(integer(start, 0) + n == integer(end), "inconsistent tensor size")
        ranges.append((start, end))
        if TYPES[dtype] == 1:
            low += n
    cursor = 0
    for start, end in sorted(ranges):
        require(start == cursor, "overlapping or gapped tensor data")
        cursor = end
    require(cursor + length + 8 == size and low > 0, "missing packed data")
    return dict(tensors=len(ranges), low_bit_bytes=low)


def inspect_artifact(directory):
    directory = Path(directory)
    require(directory.is_dir() and not directory.is_symlink(), "artifact directory")
    files = list(directory.iterdir())
    require({f.name for f in files} == {"config.json", "weights.safetensors"} and
            all(not f.is_symlink() and f.is_file() and f.stat().st_nlink == 1 for f in files),
            "invalid artifact members")
    size = sum(f.stat().st_size for f in files)
    require(0 < size <= MAX_BYTES, "artifact exceeds 2/3 of original size")
    config = directory / "config.json"
    require(config.stat().st_size == SMALL["config.json"]["size"], "config size")
    raw = config.read_bytes()
    require(hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
            == SMALL["config.json"]["git_blob_sha1"], "config mismatch")
    meta = verify_tensors(directory / "weights.safetensors")
    return dict(**meta, bytes=size, original_bytes=ORIGINAL_BYTES, compression=ORIGINAL_BYTES / size,
                sha256={f.name: sha(f) for f in files})


def check_prompt(item):
    ids, opts = item["ids"], item["choices"]
    require(isinstance(ids, list) and isinstance(opts, list) and len(opts) == len(set(opts)) == 4
            and 0 < len(ids) <= 2048 and all(integer(i, 0) < 151936 for i in ids + opts),
            "invalid tokenizer output")


def log_probs(logits):
    require(type(logits) is list and len(logits) == 4 and all(
        type(x) in (int, float) and math.isfinite(x) and abs(x) <= 1e5 for x in logits
    ), "expected four finite logits")
    center = max(logits)
    ln_z = math.log(sum(math.exp(v - center) for v in logits))
    return [(v - center) - ln_z for v in logits]


def check_rows(cases, rows, tokens):
    require(len(cases) == len(rows) == len(tokens) == COUNT + WARM, "missing request")
    hits = dict.fromkeys(CATEGORIES, 0)
    tags, times, distributions = set(), [], []
    prev = 0
    for case, row, token in zip(cases, rows, tokens, strict=True):
        check_prompt(token)
        require(row["input"] == token, "wrong input")
        tag = row["tag"]
        require(isinstance(tag, str) and len(tag) == 32 and tag not in tags
                and row["response"]["tag"] == tag, "missing or reused request tag")
        tags.add(tag)
        start, end = integer(row["start_ns"]), integer(row["end_ns"])
        require(prev <= start < end <= start + 180_000_000_000, "request timeout or wrong clock")
        prev = end
        probs = log_probs(row["response"]["logits"])
        if case["round"] > 0:
            hits[case["category"]] += probs.index(max(probs)) == case["target"]
            times.append((end - start) / 1e6)
            distributions.append(probs)
    n = sum(hits.values())
    duration = (rows[-1]["end_ns"] - rows[WARM]["start_ns"]) / 1e9
    return dict(correct=n, accuracy=n / COUNT, per_class=hits, timed_seconds=duration,
                goodput_rps=n / duration, latency_ms=summary(times)), distributions


def score(cases, tokens, reference, served):
    base, p = check_rows(cases, reference, tokens)
    trial, q = check_rows(cases, served, tokens)
    kl = [max(0.0, sum(math.exp(a) * (a - b) for a, b in zip(u, v, strict=True)))
          for u, v in zip(p, q, strict=True)]
    mean_kl = sum(kl) / len(kl)

    def floor_ok(x):
        return x["correct"] >= MIN_CORRECT and min(x["per_class"].values()) >= MIN_CLASS

    reasons = []
    if not floor_ok(trial):
        reasons.append("accuracy_floor")
    if trial["correct"] < base["correct"] - MAX_LOST:
        reasons.append("accuracy_loss")
    if mean_kl > MAX_KL:
        reasons.append("option_kl")
    if not floor_ok(base):
        status, reasons = "blocked", ["unqualified_bf16"]
    else:
        status = "fail" if reasons else "dev_pass"
    return dict(official=0, profile="I9", status=status, reasons=reasons, objective="goodput_rps",
                value=trial["goodput_rps"] if status == "dev_pass" else None,
                speedup=trial["goodput_rps"] / base["goodput_rps"] if status == "dev_pass" else None,
                bf16=base, quantized=trial, mean_option_kl=mean_kl, worst_option_kl=max(kl))
