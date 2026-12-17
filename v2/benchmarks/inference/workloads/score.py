"""Aggregate trusted verifier events. No model or timing verification here."""

import json
import math
import statistics
import sys
from pathlib import Path


root = Path(__file__).parent


def data(task):
    name = {"P": "prefill", "D": "decode", "B": "tickets", "S": "tickets"}[task]
    return [json.loads(s) for s in (root / (name + ".jsonl")).read_text().splitlines()]


def metric(task, events):
    requests = data(task)
    by_id = {e["id"]: e for e in events}
    if len(events) != len(requests) or set(by_id) != {x["id"] for x in requests}:
        raise ValueError("incomplete or duplicate requests")
    ttft = []
    rates = []
    end = []
    timely = 0
    for x in requests:
        e = by_id[x["id"]]
        start = x["arrival_ms"] if task == "S" else 0
        a, b = e["first_ms"], e["last_ms"]
        n = x["new_tokens"]
        if not (e["verified"] is True and e["tokens"] == n and start < a < b and math.isfinite(b)):
            raise ValueError("invalid response")
        ttft.append(a - start)
        rates.append(1000 * (n - 1) / (b - a))
        end.append(b)
        timely += int(a - start <= 500 and b - start <= 500 + 50 * (n - 1))
    if task == "P":
        return statistics.geometric_mean(statistics.median(ttft[i::2]) for i in [0, 1])
    if task == "D":
        return statistics.median(rates)
    if task == "B":
        return sum(x["new_tokens"] for x in requests) * 1000 / max(end)
    return timely * 1000 / max(8000, max(end))


def score(task, base, trial):
    b = metric(task, base)
    if b <= 0:
        raise ValueError("uncalibrated reference")
    try:
        c = metric(task, trial)
    except (ValueError, TypeError, KeyError):
        return 0.0
    return b / c if task == "P" else c / b


if __name__ == "__main__":
    t, b, c = sys.argv[1:]
    print(score(t, json.loads(Path(b).read_text()), json.loads(Path(c).read_text())))
