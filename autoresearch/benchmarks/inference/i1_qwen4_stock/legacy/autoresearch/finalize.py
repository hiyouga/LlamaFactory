"""Offline decision by the evaluator, using trusted observer exports, never candidate claims."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    str(ROOT / "benchmarks/harbor/i1-qwen4-stock/tests"),
    str(ROOT / "benchmarks/inference/i1_qwen4_stock"),
]
from judge import REV, ORDER, TURNS, PROTOCOL, code_hash, grade, read_frozen
from check_live import check


def require(ok, message):
    if not ok:
        raise ValueError(message)


def adjudicate(metrics, live, pinned_freeze, candidate, ph_version, rows):
    require(
        metrics["protocol"] == PROTOCOL and live["protocol"] == PROTOCOL,
        "Wrong protocol",
    )
    require(metrics["gpu_name"] == "NVIDIA GeForce RTX 5090", "Wrong GPU model")
    require(
        isinstance(ph_version, str)
        and bool(ph_version.strip())
        and live["harness_version"] == ph_version,
        "Wrong PH version",
    )
    require(
        metrics["revision"] == REV and metrics["source"] == "ph-export",
        "Unapproved replay source",
    )
    require(metrics["freeze_sha256"] == pinned_freeze, "Wrong reference")
    require(
        metrics["candidate_sha256"] == live["candidate_sha256"] == candidate,
        "Different submission",
    )
    require(
        live["gpu_uuid"] == metrics["gpu_uuid"]
        and isinstance(live["gpu_uuid"], str)
        and live["gpu_uuid"].strip(),
        "GPU mismatch",
    )
    require(
        live["revision"] == REV and live["harness"] == "PenguinHarness",
        "Wrong live configuration",
    )
    require(
        live["harness_version"] and live["same_engine_verified"] is True,
        "Missing PH or engine audit",
    )
    for phase in ("live", "replay"):
        record = live["resources"][phase]
        require(
            record["cpus"] == 8
            and record["memory_limit_bytes"] == 192 * 2**30
            and record["no_swap"] is True
            and record["exclusive"] is True,
            "Resource isolation",
        )
        require(
            type(record["host_peak_bytes"]) is int
            and 0 < record["host_peak_bytes"] <= 192 * 2**30,
            "Host memory",
        )
    peaks = [metrics["peak_bytes"]] + [
        live["resources"][k]["gpu_peak_bytes"] for k in ("live", "replay")
    ]
    require(all(type(x) is int and 0 < x < 32_000_000_000 for x in peaks), "GPU memory")
    events = live["turns"]
    check(events)
    ids = [e["ph_session_id"] for e in events]
    require(
        all(type(i) is str and i for i in ids)
        and len(set(ids[:3])) == 3
        and ids[2] == ids[3],
        "Session isolation",
    )
    for event in events:
        require(
            event["greedy"] is True and event["tool_order_verified"] is True,
            "PH protocol",
        )
    rounds = metrics["rounds"]
    require([(r["session"], r["phase"]) for r in rounds] == ORDER, "Incomplete replay")
    times = []
    rates = []
    errors = []
    for row, expected, turn in zip(rounds, rows, TURNS, strict=True):
        require(type(row["turn"]) is int and row["turn"] == turn, "Wrong replay turn")
        require(
            row["input_tokens"] == len(expected["prefix"])
            and row["output_tokens"] == len(expected["continuation"]),
            "Token count mismatch",
        )
        samples = row["samples"]
        require(len(samples) == 3, "Expected three timed repeats")
        for sample in samples:
            for key in ("kl", "ttft_ms", "tps"):
                v = sample[key]
                require(
                    type(v) in (int, float)
                    and math.isfinite(v)
                    and (v >= 0 if key == "kl" else v > 0),
                    "Invalid " + key,
                )
            errors.append(sample["kl"])
        times.append(statistics.median(s["ttft_ms"] for s in samples))
        rates.append(statistics.median(s["tps"] for s in samples))
    t = statistics.geometric_mean(times)
    speed = statistics.geometric_mean(rates)
    reward = grade(errors, max(peaks), t, speed)
    require(math.isfinite(reward) and reward > 0, "KL or score")
    return dict(
        reward=reward,
        official=1,
        ph_verified=1,
        ttft_ms=t,
        tps=speed,
        worst_request_kl=max(errors),
        peak_bytes=max(peaks),
    )


def main():
    p = argparse.ArgumentParser()
    for name in ("metrics", "live", "frozen", "submission", "approved"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    try:
        digest = hashlib.sha256((a.frozen / "freeze.json").read_bytes()).hexdigest()
        require(digest == a.approved.read_text().strip(), "Unapproved freeze")
        rows, meta = read_frozen(a.frozen)
        fixtures = ROOT / "benchmarks/inference/i1_qwen4_stock"
        require(
            meta["fixture_hashes"]
            == {
                name: hashlib.sha256((fixtures / name).read_bytes()).hexdigest()
                for name in ("cases.json", "bars.json", "market.py")
            },
            "Fixture mismatch",
        )
        require(
            meta["source"] == "ph-export" and meta["revision"] == REV,
            "Wrong frozen assets",
        )
        result = adjudicate(
            json.loads(a.metrics.read_text(encoding="utf8")),
            json.loads(a.live.read_text(encoding="utf8")),
            digest,
            code_hash(a.submission),
            meta["ph_version"],
            rows,
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        print("NOT ACCEPTED:", exc, file=sys.stderr)
        print(json.dumps(dict(reward=0.0, official=0)))
        return 1
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
