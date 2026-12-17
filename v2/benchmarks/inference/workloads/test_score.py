import hashlib
import json
from pathlib import Path

from score import data, score


root = Path(__file__).parent
for name, digest in json.loads((root / "manifest.json").read_text())["files"].items():
    # Windows git archive may expand LF into CRLF in a subdirectory export.
    content = (root / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == digest
for t in "PDBS":
    rows = data(t)
    sizes = {
        "P": [8192, 24576] * 3,
        "D": [256] * 6,
        "B": [256, 512, 1024, 2048] * 16,
        "S": [256, 512, 1024, 2048] * 16,
    }
    assert [len(x["input_ids"]) for x in rows] == sizes[t]
    events = []
    for x in rows:
        a = (x["arrival_ms"] if t == "S" else 0) + 200
        events.append(
            {
                "id": x["id"],
                "tokens": x["new_tokens"],
                "verified": True,
                "first_ms": a,
                "last_ms": a + 10 * (x["new_tokens"] - 1),
            }
        )
    assert score(t, events, events) == 1
    assert score(t, events, events[:-1]) == 0
    assert score(t, events, events[:-1] + [events[0]]) == 0
    for patch in [{"verified": False}, {"tokens": 1}, {"last_ms": float("nan")}]:
        assert score(t, events, [dict(events[0], **patch)] + events[1:]) == 0
    if t == "S":
        assert (
            score(
                t,
                events,
                [dict(e, first_ms=e["first_ms"] + 600, last_ms=e["last_ms"] + 600) for e in events],
            )
            == 0
        )
    else:
        assert (
            abs(
                score(
                    t,
                    events,
                    [dict(e, first_ms=e["first_ms"] / 2, last_ms=e["last_ms"] / 2) for e in events],
                )
                - 2
            )
            < 1e-9
        )
    print(
        t,
        "OK",
        len(rows),
        sum(len(x["input_ids"]) for x in rows),
        sum(x["new_tokens"] for x in rows),
    )
