"""Synthetic trusted-record tests, never a real PH result."""

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finalize import adjudicate, REV, ORDER, PROTOCOL, TURNS
from market import CASES, get_daily_bar


def example():
    live = dict(
        protocol=PROTOCOL,
        harness="PenguinHarness",
        harness_version="mock",
        same_engine_verified=True,
        gpu_uuid="demo-gpu",
        candidate_sha256="demo-only",
        revision=REV,
        turns=[],
        resources={},
    )
    for key in ("live", "replay"):
        live["resources"][key] = dict(
            cpus=8,
            memory_limit_bytes=192 * 2**30,
            host_peak_bytes=100 * 2**30,
            no_swap=True,
            exclusive=True,
            gpu_peak_bytes=31_999_999_999,
        )
    for s in CASES:
        for i, t in enumerate(s["turns"], 1):
            args = dict(symbol="NVDA", date=t["date"])
            bar = get_daily_bar(**args)
            live["turns"].append(
                dict(
                    session=s["session"],
                    ph_session_id="mock-" + s["session"],
                    turn=i,
                    prompt=t["prompt"],
                    model_calls=2,
                    greedy=True,
                    tool_order_verified=True,
                    calls=[dict(name="get_daily_bar", args=args, result=bar)],
                    answer=dict(bar),
                )
            )
    m = dict(
        protocol=PROTOCOL,
        gpu_name="NVIDIA GeForce RTX 5090",
        revision=REV,
        source="ph-export",
        gpu_uuid="demo-gpu",
        candidate_sha256="demo-only",
        freeze_sha256="test",
        peak_bytes=30_000_000_000,
        rounds=[],
    )
    for (s, p), turn in zip(ORDER, TURNS, strict=True):
        m["rounds"].append(
            dict(
                session=s,
                turn=turn,
                input_tokens=2,
                output_tokens=3,
                phase=p,
                samples=[
                    dict(kl=0.009999, ttft_ms=t, tps=v)
                    for t, v in [(1000, 10), (800, 12), (1200, 8)]
                ],
            )
        )
    return m, live


def main():
    m, l = example()
    rows = [dict(prefix=[1, 2], continuation=[3, 4, 5]) for _ in ORDER]
    result = adjudicate(m, l, "test", "demo-only", "mock", rows)
    assert abs(result["reward"] - 1) < 1e-10 and result["official"] == 1
    changes = [
        ("m", ["gpu_name"], "NVIDIA GeForce RTX 5090 Laptop GPU"),
        ("m", ["protocol"], "0.2"),
        ("m", ["rounds", 6, "turn"], 1),
        ("m", ["rounds", 7, "output_tokens"], 2),
        ("l", ["turns", 0, "turn"], True),
        ("l", ["harness_version"], "different"),
        ("m", ["rounds", 7, "samples", 2, "kl"], 0.01),
        ("m", ["rounds", 0, "samples", 0, "tps"], float("nan")),
        ("m", ["rounds", 2, "samples"], []),
        ("m", ["peak_bytes"], 32_000_000_000),
        ("m", ["source"], "synthetic-text"),
        ("m", ["freeze_sha256"], "other"),
        ("l", ["resources", "live", "gpu_peak_bytes"], 32_000_000_000),
        ("l", ["resources", "replay", "no_swap"], False),
        ("l", ["resources", "replay", "host_peak_bytes"], 193 * 2**30),
        ("l", ["candidate_sha256"], "other"),
        ("l", ["turns", 3, "ph_session_id"], "lost"),
        ("l", ["turns", 2, "answer", "close"], 0),
        ("l", ["turns", 0, "calls"], []),
        ("l", ["turns", 1, "calls", 0, "name"], "wrong__get_daily_bar"),
        ("l", ["turns", 0, "model_calls"], 3),
        ("l", ["turns", 0, "tool_order_verified"], False),
        ("l", ["turns"], []),
    ]
    for side, where, bad in changes:
        a, b = deepcopy((m, l))
        obj = a if side == "m" else b
        for k in where[:-1]:
            obj = obj[k]
        obj[where[-1]] = bad
        try:
            adjudicate(a, b, "test", "demo-only", "mock", rows)
        except ValueError:
            continue
        raise AssertionError(where)
    print("PASS: valid synthetic decision and", len(changes), "rejections")


if __name__ == "__main__":
    main()
