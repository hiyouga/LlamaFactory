"""Shared-container development judge. Use an external supervisor for official runs."""

import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

ORDER = [
    (s, p)
    for s in ("original", "date_shift", "follow_up", "follow_up")
    for p in ("tool_call", "answer")
]
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
TURNS = [1, 1, 1, 1, 1, 1, 2, 2]
PROTOCOL = "0.2.1"


def validate_trace(rows):
    if [(r["session"], r["phase"]) for r in rows] != ORDER:
        raise ValueError("Unexpected session or phase order")
    for row, turn in zip(rows, TURNS, strict=True):
        if type(row.get("turn")) is not int or row["turn"] != turn:
            raise ValueError("Unexpected turn")
        a, b = row["prefix"], row["continuation"]
        if (
            type(a) is not list
            or type(b) is not list
            or not a
            or len(b) < 2
            or any(type(v) is not int or v < 0 for v in a + b)
        ):
            raise ValueError("Invalid token sequence")


def code_hash(root):
    if not (root / "engine.py").is_file() or root.is_symlink():
        raise ValueError("Missing submission or engine.py")
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_symlink():
            raise ValueError("Submit regular files only")
        if file.is_file() and "__pycache__" not in file.parts:
            digest.update(file.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def run_turn(engine, row, device, capture):
    x = torch.tensor([row["prefix"]], dtype=torch.long, device=device)
    nxt = torch.tensor([row["continuation"]], dtype=torch.long, device=device)
    saved = []

    def stamp():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    times = []
    for j in range(nxt.shape[1]):
        ids = x if not j else nxt[:, j - 1 : j].clone()
        start = stamp()
        y = engine.step(ids, j == 0)
        if y.ndim != 1 or y.device != x.device or not y.is_floating_point():
            raise ValueError("Expected device logits [vocab]")
        y.argmax()
        times.append(stamp() - start)
        if capture:
            saved.append(y.detach().float().cpu().clone())
    return saved, times[0] * 1000, (len(times) - 1) / sum(times[1:])


def batches(engine, rows, device, capture):
    previous = None
    for row in rows:
        if row["session"] != previous:
            engine.reset()
            previous = row["session"]
        yield run_turn(engine, row, device, capture)


def divergence(a, b):
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid logits")
    p, q = a.double().log_softmax(-1), b.double().log_softmax(-1)
    value = float((p.exp() * (p - q)).sum())
    if not math.isfinite(value):
        raise ValueError("Nonfinite KL")
    return max(0.0, value)


def grade(kl, peak, ttft, tps):
    if not kl or any(not math.isfinite(v) or not 0 <= v < 0.01 for v in kl):
        return 0.0
    if not 0 < peak < 32_000_000_000 or not all(
        math.isfinite(v) and v > 0 for v in (ttft, tps)
    ):
        return 0.0
    return math.sqrt(1000 / ttft * tps / 10)


def read_frozen(folder):
    meta = json.loads((folder / "freeze.json").read_text())
    if meta.get("protocol") != PROTOCOL:
        raise ValueError("Refreeze with the current protocol")
    if set(meta["sha256"]) != {"trace.json", *(f"{i}.pt" for i in range(8))}:
        raise ValueError("Incomplete freeze")
    for name, digest in meta["sha256"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Corrupt frozen asset " + name)
    rows = json.loads((folder / "trace.json").read_text())
    validate_trace(rows)
    return rows, meta


@torch.inference_mode()
def evaluate(engine, folder, device):
    rows, meta = read_frozen(folder)
    for _ in batches(engine, rows, device, False):
        pass
    runs = []
    for _ in range(3):
        run = []
        for i, (actual, ms, tps) in enumerate(batches(engine, rows, device, True)):
            ref = torch.load(folder / f"{i}.pt", map_location="cpu", weights_only=True)
            kl = statistics.mean(
                divergence(a, b) for a, b in zip(ref, actual, strict=True)
            )
            run.append(dict(kl=kl, ttft_ms=ms, tps=tps))
        runs.append(run)
    errors = [max(r[i]["kl"] for r in runs) for i in range(len(rows))]
    detail = []
    for i, row in enumerate(rows):
        detail.append(
            dict(
                session=row["session"],
                turn=row["turn"],
                input_tokens=len(row["prefix"]),
                output_tokens=len(row["continuation"]),
                phase=row["phase"],
                kl=errors[i],
                samples=[r[i] for r in runs],
                ttft_ms=statistics.median(r[i]["ttft_ms"] for r in runs),
                tps=statistics.median(r[i]["tps"] for r in runs),
            )
        )
    return dict(
        source=meta["source"],
        protocol=PROTOCOL,
        revision=meta["revision"],
        freeze_sha256=hashlib.sha256((folder / "freeze.json").read_bytes()).hexdigest(),
        rounds=detail,
        kl=errors,
        ttft_ms=statistics.geometric_mean(d["ttft_ms"] for d in detail),
        tps=statistics.geometric_mean(d["tps"] for d in detail),
    )


def main():
    folder = Path("/tests/frozen")
    if not (folder / "freeze.json").exists():
        raise RuntimeError("Build the frozen reference before Harbor evaluation")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one dedicated GPU")
    import threading
    import pynvml as nv

    nv.nvmlInit()
    if nv.nvmlDeviceGetCount() != 1:
        raise RuntimeError("Expose exactly one GPU to NVML")
    handle = nv.nvmlDeviceGetHandleByIndex(0)
    gpu_name = nv.nvmlDeviceGetName(handle)
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode()
    if gpu_name != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("Wrong GPU for this profile")
    stop = threading.Event()
    samples = []

    def monitor():
        while not stop.is_set():
            samples.append(nv.nvmlDeviceGetMemoryInfo(handle).used)
            stop.wait(0.01)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    workspace = Path("/app/workspace")
    before = code_hash(workspace)
    sys.path.insert(0, "/app/workspace")
    from engine import Engine

    report = evaluate(Engine("/mnt/models"), folder, "cuda")
    if before != code_hash(workspace):
        raise ValueError("Submission changed during evaluation")
    report["candidate_sha256"] = before
    uid = nv.nvmlDeviceGetUUID(handle)
    report["gpu_uuid"] = uid.decode() if isinstance(uid, bytes) else uid
    report["gpu_name"] = gpu_name
    if not thread.is_alive():
        raise RuntimeError("Memory sampler stopped")
    stop.set()
    thread.join()
    peak = max(max(samples), torch.cuda.max_memory_reserved())
    report["peak_bytes"] = peak
    score = grade(report["kl"], peak, report["ttft_ms"], report["tps"])
    out = Path("/logs/verifier")
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "reward.json").write_text(
        json.dumps(dict(reward=score, official=0, ph_verified=0))
    )


if __name__ == "__main__":
    main()
