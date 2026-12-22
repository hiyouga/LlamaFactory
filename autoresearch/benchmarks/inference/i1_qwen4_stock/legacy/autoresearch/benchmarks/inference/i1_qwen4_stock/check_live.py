"""Check normalized events exported by a trusted PH observer."""

import json
import sys
from pathlib import Path
from market import CASES, get_daily_bar


def check(rows):
    expected = [
        (s["session"], i, t) for s in CASES for i, t in enumerate(s["turns"], 1)
    ]
    if len(rows) != len(expected):
        raise ValueError("Missing or extra turns")
    for row, (session, i, turn) in zip(rows, expected, strict=True):
        bar = get_daily_bar("NVDA", turn["date"])
        if type(row["turn"]) is not int or (
            row["session"],
            row["turn"],
            row["prompt"],
        ) != (session, i, turn["prompt"]):
            raise ValueError("Wrong prompt or session")
        if (
            type(row["model_calls"]) is not int
            or row["model_calls"] != 2
            or len(row["calls"]) != 1
            or not all(
                c["name"] in ("get_daily_bar", "mcp__market__get_daily_bar")
                and c["args"] == {"symbol": "NVDA", "date": turn["date"]}
                and c["result"] == bar
                for c in row["calls"]
            )
        ):
            raise ValueError("Missing valid tool round trip")
        if row["answer"] != bar:
            raise ValueError("Wrong OHLCV or identity")
    return True


if __name__ == "__main__":
    check(
        [
            json.loads(line)
            for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
        ]
    )
    print("PASS: four PH turns")
