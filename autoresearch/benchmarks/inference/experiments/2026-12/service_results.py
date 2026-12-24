"""Validate selected-source hashes and aggregate arithmetic. No GPU, model, request or submission is loaded."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent
TASKS = {
    "I0": "i0_single",
    "I2": "i2_batch",
    "I3": "i3_long_context",
    "I4": "i4_memory",
    "I6": "i6_decode",
    "I7": "i7_prefix_cache",
    "I8": "i8_ragged",
}
FIELDS = [
    "id",
    "task",
    "variant",
    "phase",
    "engine",
    "gate",
    "objective",
    "value",
    "peak_B",
    "gap_ms",
    "control",
    "ratio",
    "comparison",
    "reason",
]
# Number of requests and total generated tokens per window.
LOADS = {
    "I0": (1, 128),
    "I6": (1, 1024),
    "I7": (4, 256),
    "I2": (8, 512),
    "I8": (4, 864),
    "I3": (1, 32),
    "I4": (1, 128),
}


def digest(file):
    if file.is_symlink() or not file.is_file():
        raise ValueError("file error")
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text())


def check(ok, context):
    if not ok:
        raise ValueError(context)


def same(a, b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def cap(t, v):
    return (8 if v == 0 else 6) * 2**30 if t == "I4" else 32_000_000_000


def load_records():
    data = {"audit": {}, "rows": []}
    for task, folder in TASKS.items():
        directory = ROOT / folder
        doc = read(directory / "runs.json")
        check(doc["official"] == 0, task + " development scope")
        groups = {r["id"].split("/")[0] for r in doc["rows"]}
        check(groups == set(doc["audit"]) and groups.isdisjoint(data["audit"]), task + " audit coverage")
        with (directory / "runs.csv").open(encoding="utf-8-sig", newline="") as file:
            csv_rows = csv.DictReader(file)
            check(csv_rows.fieldnames == FIELDS, task + " CSV columns")
            for a, r in zip(csv_rows, doc["rows"], strict=True):
                key = r["id"]
                check(r["profile"] == task and key.startswith(task), key + " directory")
                auxiliary = (
                    task == "I4"
                    and r["task"] == "I0"
                    and r["phase"] == "control"
                    and r["engine"] == "starter"
                )
                check(r["task"] == task or auxiliary, key + " profile")
                check(a == {k: str(r[k]) if r.get(k) is not None else "" for k in FIELDS}, key + " CSV")
                engine = r["engine"]
                if engine == "starter":
                    source = ROOT / "i5/starter.py"
                else:
                    check(re.fullmatch(r"(?:B-)?" + task + r"-[0-9]{1,2}", engine), key + " engine")
                    source = directory / "engines" / (engine + ".py")
                check(digest(source) == r["engine_sha256"], key + " source")
        data["rows"].extend(doc["rows"])
        data["audit"].update(doc["audit"])
    return data


def verify_runs(data):
    rows = {x["id"]: x for x in data["rows"]}
    check(len(rows) == len(data["rows"]) == 471, "record count or duplicate key")
    check({r["task"] for r in rows.values()} == set(LOADS), "task coverage")
    for key, r in rows.items():
        check(r["phase"] in ("control", "development", "validation", "diagnostic"), key + " phase")
        if r["phase"] in ("control", "development"):
            check((r["phase"] == "control") == (r["engine"] == "starter"), key + " control role")
        check(r["variant"] in ((0, 1) if r["task"] == "I4" else (0,)), key + " variant")
        check((r["phase"] == "diagnostic") == key.startswith("I8b/"), key + " diagnostic")
        if r["phase"] == "diagnostic":
            check("ratio" not in r and "control" not in r, key + " diagnostic cannot be ranked")
        ok = r["passed"]
        check(ok == (r["gate"] == "pass"), key + " pass")
        check(("control" in r) == ("ratio" in r) == ("comparison" in r), key + " incomplete pair")
        if "windows" not in r:
            check(not ok and "ratio" not in r and "value" not in r and r["reason"], key + " blocked")
            if r.get("reason") == "GPU cap exceeded":
                check(r["peak_B"] >= cap(r["task"], r["variant"]), key + " budget")
            if r.get("reason") == "sampler gap" and "gap_ms" in r:
                check(r["gap_ms"] > 100, key + " gap")
            continue
        ws = r["windows"]
        obj = r["objective"]
        check(
            obj == {"I6": "decode_tps", "I7": "followup_ttft_ms"}.get(r["task"], "makespan_ms"),
            key + " objective",
        )
        check(len(ws) == 4 and same(r["value"], median(w["value"] for w in ws[1:])), key + " median")
        check(
            0 < r["peak_B"] < cap(r["task"], r["variant"]) and 0 < r["gap_ms"] <= 100 and r["samples"] > 1,
            key + " resources",
        )
        check(ok == all(w["gate"] == "pass" for w in ws), key + " windows")
        for w in ws:
            jobs, tokens = LOADS[r["task"]]
            check(w["scheduled"] == w["completed"] == jobs, key + " workload")
            check(same(w["system_tps"] * w["makespan_ms"] / 1000, tokens), key + " generated tokens")
            check((w["gate"] == "pass") == (w["wrong"] == 0), key + " correctness")
            if w["wrong"]:
                check(
                    len(w["differences"]) == w["wrong"]
                    and all(
                        d["input_length"] in (1024, 2048, 4096, 8192)
                        and d["first_difference"] >= 1
                        and d["count"] > 0
                        for d in w["differences"]
                    ),
                    key + " divergence",
                )
            if obj in ["makespan_ms", "decode_tps"]:
                check(same(w["value"], w[obj]), key + " metric")
            if obj == "decode_tps":
                check(same(w["value"] * w["medians"]["tpot_ms"], 1000), key + " decode speed")
            if obj == "followup_ttft_ms":
                check(same(w[obj][-1], w["edited_ttft_ms"]), key + " edited document")
                check(len(w[obj]) == 3 and same(w["value"], math.prod(w[obj]) ** (1 / 3)), key + " followup")
        if "ratio" in r:
            check(r["control"] in rows, key + " missing control")
            b = rows[r["control"]]
            check(
                ok
                and r["engine"] != "starter"
                and b["passed"]
                and b["engine"] == "starter"
                and b["id"].split("/")[0] == key.split("/")[0],
                key + " partner",
            )
            check(all(r[k] == b[k] for k in ["task", "profile", "variant", "objective"]), key + " matching")
            check((r["phase"] == "validation") == (b["phase"] == "validation"), key + " phase")
            if r["phase"] == "validation":
                check(key.split("-")[-2] == b["id"].split("-")[-2], key + " held batch")
            actual = r["value"] / b["value"] if obj == "decode_tps" else b["value"] / r["value"]
            check(same(r["ratio"], actual), key + " speed")
            if r["task"] in ("I6", "I7"):
                check(set(r["worst_ratios"]) == {"ttft", "e2e"}, key + " latency coverage")
            expected = actual >= 1 and (r["task"] not in ("I6", "I7") or max(r["worst_ratios"].values()) <= 2)
            check(expected == (r["comparison"] == "pass"), key + " acceptance")
    for identifier, group in data["audit"].items():
        group_rows = [r for k, r in rows.items() if k.split("/")[0] == identifier]
        check(sum("windows" in r for r in group_rows) == group["confirmed"], identifier + " audited")
        check(sum("ratio" in r for r in group_rows) == group["pairs"], identifier + " pairs")
        check(len(group_rows) == group["confirmed"] + group["excluded"], identifier + " excluded")
        check(
            group["validation"] == "post-run" and group["same_device"], identifier + " post-run device check"
        )
    print("Service records", len(rows), "paired", sum("ratio" in r for r in rows.values()))


def verify_long_context():
    long = read(ROOT / "i3_long_context/long-context.json")
    check(
        long["official"] == 0
        and long["diagnostic_only"]
        and long["same_output"]
        and long["context"] == 131072
        and long["output"] == 32,
        "I3 context",
    )
    check(
        len(long["diagnostics"]) == 7
        and len(long["attempts"]) == 2
        and all(
            r["peak"] >= 32_000_000_000 and r["resource"] == "GPU cap exceeded" for r in long["attempts"]
        ),
        "blocked reference",
    )
    chosen = [r for r in long["diagnostics"] if r["engine"] == "I3-7"]
    check(len(chosen) == 3 and all(r.get("resource") == "pass" for r in chosen), "I3 selected runs")
    for obs in long["diagnostics"]:
        label = obs["name"]
        check(obs["speedup"] is None, label + " ratio")
        if "error" in obs:
            continue
        check(
            len(obs["window_ms"]) == 4 and same(median(obs["window_ms"][1:]), obs["median_ms"]),
            label + " median",
        )
        check(
            len(obs["mismatches"]) == 4 and all(len(v) == len(long["attempts"]) for v in obs["mismatches"]),
            label + " outputs",
        )
        if obs["engine"] == "I3-7":
            check(all(wrong == 0 for v in obs["mismatches"] for wrong in v), label + " token drift")
        check(
            (obs["resource"] == "pass")
            == (obs["peak"] < 32_000_000_000 and obs["gap"] <= 100 and not obs["foreign"] and not obs["oom"]),
            label + " resource",
        )
    print("I3 128K diagnostics", len(long["diagnostics"]))


def verify_cpu_checks():
    bits = read(ROOT / "i4_memory/bitcheck.json")
    check(bits["scope"] == "cpu_synthetic_integer_roundtrip" and bits["official"] == 0, "CPU test")
    check(set(bits["engines"]) == {"I4-5", "I4-6", "I4-8", "I4-9"}, "CPU test coverage")
    for key, groups in bits["engines"].items():
        check(
            groups["all_patterns"]["values"] == 4 * 65536
            and sum(g["values"] for g in groups.values()) == 3211264,
            key + " cases",
        )
        check(all(g["wrong"] == 0 for g in groups.values()), key + " round trip")
        check((ROOT / "i4_memory/engines" / (key + ".py")).is_file(), key + " source")
        print(key, "CPU bit-pattern checks", sum(g["values"] for g in groups.values()))
    tiny = read(ROOT / "i8_ragged/i8_cpu.json")
    check(
        tiny["official"] == 0 and tiny["scope"] == "synthetic_tiny_cpu" and tiny["cases"] == 32,
        "I8 CPU scope",
    )
    check(set(tiny["precision"]) == {"bfloat16", "float32"}, "I8 CPU precision")
    variants = {"starter", "B-I8-1", "B-I8-2", "B-I8-3"}
    check(set(tiny["strict_fixture"]) == variants, "I8 original fixture")
    for precision, measurements in tiny["precision"].items():
        check(set(measurements) == variants, "I8 CPU variants")
        for engine, v in measurements.items():
            check(v["schedule_ok"] == tiny["cases"], "I8 CPU schedule")
            check(0 <= v["all_correct"] <= v["schedule_ok"], "I8 CPU cases")
            check((v["wrong_tokens"] == 0) == (v["all_correct"] == 32), "I8 CPU correct")
            check(
                32 - v["all_correct"] <= v["wrong_tokens"] <= 16 * (32 - v["all_correct"]),
                "I8 CPU differences",
            )
            if precision == "bfloat16":
                expected = "token_mismatch" if v["original"] else "pass"
                check(tiny["strict_fixture"][engine] == expected, "I8 CPU fixture mismatch")
    print("I8 CPU synthetic checks", tiny["cases"], "workloads per variant and precision")


def verify():
    data = load_records()
    verify_runs(data)
    verify_long_context()
    verify_cpu_checks()
    return data["rows"]


# Main candidates chosen before validation. Do not select the fastest run after the fact.
SELECTED = (
    ("I0-12", 0),
    ("I6-9", 0),
    ("I7-12", 0),
    ("I2-9", 0),
    ("I8-8", 0),
    ("I3-7", 0),
    ("I4-9", 0),
    ("I4-9", 1),
)


def metric(row, k):
    if k in ("value", "ratio", "peak_B"):
        return row[k]

    def value(w):
        if k == "second":
            return w["followup_ttft_ms"][0]
        if k == "third":
            return w["followup_ttft_ms"][1]
        return w[k] if k in w else w["medians"][k]

    return median(value(w) for w in row["windows"][1:])


def summarize(records):
    rows = {r["id"]: r for r in records}
    out = []
    for eng, v in SELECTED:
        all_rows = [
            r
            for r in rows.values()
            if r["engine"] == eng and r["variant"] == v and r["phase"] == "validation"
        ]
        good = [r for r in all_rows if r["passed"]]
        pairs = [(rows[r["control"]], r) for r in good if r.get("ratio")]
        if not good:
            raise ValueError("missing held validation " + eng)
        candidates = [r for _, r in pairs] or good
        stats = dict(
            engine=eng,
            variant=v,
            validation_attempts=len(all_rows),
            qualified=len(good),
            pairs=len(pairs),
            paired_gains=sum(b["comparison"] == "pass" for a, b in pairs),
            objective=candidates[0]["objective"],
            median_ratio=median(b["ratio"] for a, b in pairs) if pairs else None,
        )
        for key, arr in [("starter", [a for a, b in pairs]), ("candidate", candidates)]:
            if not arr:
                continue
            values = ["value", "ttft_ms", "tpot_ms", "makespan_ms", "system_tps"]
            if eng.startswith("I7"):
                values += ["cold_ttft_ms", "second", "third", "edited_ttft_ms"]
            stats[key] = {k: median(metric(r, k) for r in arr) for k in values}
            stats[key]["max_peak_B"] = max(r["peak_B"] for r in arr)
        stats["ids"] = [r["id"] for r in candidates]
        out.append(stats)
    return out


def main():
    summaries = summarize(verify())
    for result in summaries:
        engine = result["engine"]
        if engine.startswith("I4"):
            engine += " 8 GiB" if result["variant"] == 0 else " 6 GiB"
        if engine.startswith("I3"):
            engine += " 32K only"
        ratio = result["median_ratio"]
        comparison = f"{ratio:.2f}x" if ratio is not None else "no qualified control"
        print(
            f"{engine} {result['objective']}={result['candidate']['value']:.2f}, "
            f"{result['qualified']}/{result['validation_attempts']} qualified, "
            f"pairs={result['pairs']}, {comparison}"
        )


if __name__ == "__main__":
    main()
