"""Inside a new per-candidate networkless GPU container, without references or PH."""

import json
import os
import sys
from pathlib import Path


wire = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
sys.path.insert(0, "/submission")
import torch
from engine import Engine


def send(x):
    wire.write(json.dumps(x, allow_nan=False).encode() + b"\n")


torch.manual_seed(20261221)
assert torch.cuda.device_count() == 1
torch.cuda.reset_peak_memory_stats()
e = Engine(Path("/weights"))
torch.cuda.synchronize()
send({"ready": True})
with torch.inference_mode():
    for line in sys.stdin.buffer:
        v = json.loads(line)
        if v == "close":
            torch.cuda.synchronize()
            send(dict(reserved=torch.cuda.max_memory_reserved()))
            break
        if v == "reset":
            e.reset()
            torch.cuda.synchronize()
            send(True)
            continue
        if v == "freeze" and len(sys.argv) == 2 and sys.argv[1] == "--trusted":
            sys.path[:0] = ["/release", "/release/legacy/autoresearch"]
            from reference.freeze import REV, freeze
            from runner.core import read
            from runner.i1 import check_ph
            from runner.release import extract

            event = read(Path("/author/ph.json"))
            check_ph(event, True)
            rows = extract(event, 248320)
            freeze(e, rows, Path("/author/development-reference"), "cuda", "ph-export", REV, event["version"])
            send(True)
            continue
        ids, new = v
        assert len(ids) > 0 and (new or len(ids) == 1)
        x = torch.tensor([ids], device="cuda", dtype=torch.long)
        torch.cuda.synchronize()
        import time

        t = time.perf_counter_ns()
        y = e.step(x, new)
        assert y.is_cuda and y.shape == (248320,) and y.is_floating_point()
        torch.cuda.synchronize()
        us = (time.perf_counter_ns() - t) // 1000
        raw = y.detach().float().contiguous().cpu().numpy().tobytes()
        send([us, len(raw)])
        wire.write(raw)
