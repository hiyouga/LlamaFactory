"""Recompute development summaries without importing submissions or loading weights."""

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as geom
from statistics import mean, median


ROOT = Path(__file__).resolve().parent


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(actual, expected):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12), f"{actual} vs {expected}")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def replay(rows):
    require(len(rows) in (1, 2, 3), "unexpected repeat count")
    for group in rows:
        require(len(group) == 8 and [int(x["i"]) for x in group] == list(range(8)), "request set")
        require(sum(int(x["n"]) for x in group) == 484, "token count")
        for x in group:
            require(0 <= float(x["kl"]) <= float(x["peak_kl"]) < 0.01, "KL")
            require(int(x["top1_diff"]) == int(x["changed"]) == 0, "output mismatch")
    # Take the median across repetitions for each request before aggregating the requests.
    return {
        field: geom(median(float(x[field]) for x in group) for group in zip(*rows, strict=True))
        for field in ("ttft", "tps", "native_ttft", "native_tps")
    }


def eligible(run):
    return (
        run.get("status") == "pass"
        and run.get("exit") == 0
        and run.get("gpu_foreign") is False
        and run["gap"] <= 100
        and run["peak"] < 32_000_000_000
        and run["metrics"]["measured"] == 3
        and run["ph"]["turns"] == 4
        and run["ph"]["identical_trace"]
    )


def i1():
    root = ROOT / "i1"
    report = read(root / "trials.json")
    require(report["official"] == 0, "development only")
    runs = {(r["round"], r["name"]): r for r in report["trials"]}
    groups = defaultdict(lambda: defaultdict(list))
    for x in table(root / "requests.csv"):
        key = int(x["round"]), x["trial"]
        require(key in runs, "unknown trial")
        groups[key][int(x["repeat"])].append(x)
    for item in report["proposals"]:
        if item["status"] == "proposed":
            require(digest(root / "engines" / (item["version"] + ".py")) == item["digest"], "candidate")
    for key, run in runs.items():
        require(digest(root / "engines" / (run["engine"] + ".py")) == run["digest"], "source")
        if "metrics" in run:
            m = run["metrics"]
            # The timed-out control still had the warmup summary when it stopped.
            # Its two complete timed passes are evaluated below as base-segment.
            start = 0 if key == (1, "base") and run["status"] == "timeout" else 1
            rows = [groups[key][i + start] for i in range(m["measured"])]
            for field, value in replay(rows).items():
                close(value, m[field])
            for field in ("mean_kl_max", "point_kl_max", "top1_diff", "nonexact"):
                close(m[field], 0)
        if "ph" in run:
            require(len(run["ph"]["ms"]) == 4, "turns")
            close(geom(run["ph"]["ms"]), run["ph"]["geo_ms"])
    # The recovered segment is the same evidence, not two more independent runs.
    for i in (1, 2):
        base_rows = groups[1, "base"][i]
        recovered = groups[1, "base-segment"][i]
        require(
            recovered and all(dict(x, trial="base") == y for x, y in zip(recovered, base_rows, strict=True)),
            "recovery",
        )
    screen = runs[1, "base-segment"]["metrics"]
    final = runs[1, "confirm1"]
    require(eligible(final), "round 1 confirmation")
    print(f"I1 replay only (2 vs 3 repeats): {final['metrics']['tps'] / screen['tps']:.4f}x decode")
    base = runs[2, "v004-c4"]
    require(eligible(base), "round 2 control")
    for key, run in runs.items():
        if "vs_v004_c4" not in run:
            continue
        require(key[0] == 2 and eligible(run), "unqualified pair")
        ratios = (
            base["metrics"]["ttft"] / run["metrics"]["ttft"],
            run["metrics"]["tps"] / base["metrics"]["tps"],
            base["ph"]["geo_ms"] / run["ph"]["geo_ms"],
        )
        for a, b in zip(ratios, run["vs_v004_c4"]["ratios"], strict=True):
            close(a, b)
        close(geom(ratios), run["vs_v004_c4"]["speed"])
        print(f"I1 {key[1]} vs v004-c4: {geom(ratios):.4f}x composite, {ratios[2]:.4f}x PH")
    data = table(root / "i1-dev-484.csv")
    require(len(data) == 484, "calibration coverage")
    kl = [float(x["exact_kl"]) for x in data]
    flags = [x for x in data if float(x["exact_kl"]) >= 0.01]
    require(len(flags) == 3 and all(float(x["FP32_host_experts_kl"]) < 0.01 for x in flags), "KL flags")
    peak_mean = max(mean(float(x["exact_kl"]) for x in data if x["request"] == str(i)) for i in range(8))
    print(
        f"I1 calibration: {len(flags)}/484 positions >= 0.01, "
        f"max {max(kl):.7f}, max request mean {peak_mean:.7f}"
    )


def pilot(name):
    folder = ROOT / name
    data = read(folder / "pilot.json")
    require(data["official"] == 0, "development only")
    for path, key in (("starter.py", "source_sha256"), ("candidate.py", "digest")):
        require(digest(folder / path) == data["agent"][key], path)
    return data


def i5():
    runs = pilot("i5")["runs"]
    require(len(runs) == 9 and {r["variant"] for r in runs} == set(range(4)), "I5 runs")
    details = read(ROOT / "i5/windows.json")
    require(set(details) == {run["digest"] for run in runs}, "window set")
    for run in runs:
        windows = run["records"]
        require([w["warmup"] for w in windows] == [True, False, False, False], "windows")
        for w, grouped in zip(windows, details[run["digest"]], strict=True):
            require(set(grouped) == {"short", "long"}, "classes")
            for name, group in grouped.items():
                require(0 <= group["both"] <= min(group["correct"], group["on_time"]) <= 16, "joint count")
                close(group["on_time"], 16 * w["pass_by_class"][name])
            require(sum(z["correct"] for z in grouped.values()) == 32 - w["wrong"], "accuracy")
            require(sum(z["both"] for z in grouped.values()) == 32 * w["slo_fraction"], "joint SLO")
            require(w["completed"] == w["scheduled"] == 32, "incomplete requests")
            hits = [w["pass_by_class"][c] * 16 for c in ("short", "long")]
            close(sum(hits) / 32, w["slo_fraction"])
            require((min(hits) < 15 or w["wrong"] > 0) and w["gate"] == "fail", "incorrect pass")
        close(median(w["makespan_ms"] for w in windows[1:]) / 1000, run["median_span_s"])
        close(median(w["slo_fraction"] * 32 for w in windows[1:]), run["median_on_time"])
        require(run["gate"] == "fail", "run gate")
    print("I5: all 9 audited runs failed, 4 configurations, no speedup awarded")


def quantized(result):
    for mode in ("bf16", "quantized"):
        x = result[mode]
        counts = list(x["per_class"].values())
        require(len(counts) == 4 and max(counts) <= 12 and min(counts) >= 9, "class accuracy")
        require(sum(counts) == x["correct"] >= 44, "accuracy")
        close(x["correct"] / x["timed_seconds"], x["goodput_rps"])
    trial, base = result["quantized"], result["bf16"]
    require(trial["correct"] >= base["correct"] - 1, "accuracy loss")
    require(result["status"] == "dev_pass" and 0 <= result["mean_option_kl"] <= 0.05, "quality")
    require(max(result["gpu_peak_bytes"].values()) < 32_000_000_000, "GPU limit")
    artifact = result["artifact"]
    require(0 < artifact["low_bit_bytes"] <= artifact["bytes"] <= 5_363_321_333, "artifact")
    close(artifact["original_bytes"] / artifact["bytes"], artifact["compression"])
    close(trial["goodput_rps"], result["value"])
    close(trial["goodput_rps"] / base["goodput_rps"], result["speedup"])
    return result["value"]


def i9():
    data = pilot("i9_quant")
    pair = data["comparison"]
    lookup = {x["report_sha256"]: x for x in data["runs"].values()}
    base, trial = lookup[pair["starter_sha256"]], lookup[pair["trial_sha256"]]
    require(base["engine_sha256"] == data["agent"]["source_sha256"], "starter hash")
    require(trial["engine_sha256"] == data["agent"]["digest"], "trial hash")
    speedup = quantized(trial) / quantized(base)
    close(speedup, pair["speedup"])
    close(trial["gpu_peak_bytes"]["serve"] - base["gpu_peak_bytes"]["serve"], pair["serve_peak_delta"])
    print(f"I9 pilot: {speedup:.4f}x INT8 starter, {trial['speedup']:.4f}x same-run BF16")


def night(root=ROOT / "i9_quant"):
    """Check source identity, resource flags, eligible pairings and public arithmetic."""
    report = read(root / "night.json")
    csv_rows = table(root / "night.csv")
    require(report["official"] == 0, "development only")
    digests = {"starter": digest(ROOT / "i9_quant/starter.py")}
    require(digests["starter"] == report["baseline_sha256"], "quant starter")
    for candidate in report["proposals"]:
        if candidate.get("status") not in ("proposed", "diagnostic"):
            continue
        key = candidate["trial"]
        require(key not in digests and Path(key).name == key, "engine name")
        digests[key] = digest(root / "engines" / (key + ".py"))
        require(digests[key] == candidate["digest"], "engine hash")
        require(candidate["source_sha256"] in digests.values(), "unknown parent")
    controls = {}
    matched = 0
    focus = []
    for row, summary in zip(report["runs"], csv_rows, strict=True):
        require(
            row["name"] == summary["run"]
            and row["gate"] == summary["gate"]
            and row["engine"] == summary["engine"],
            "index mismatch",
        )
        require(row.get("starter", "") == summary["control"], "different control")
        eligible_pair = row["ok"] and row["gate"] == "dev_pass"
        if not eligible_pair:
            require(
                "vs_starter" not in row and not any(summary[k] for k in ("vs_starter", "vs_bf16", "rps")),
                "unqualified score",
            )
        if "result" not in row:
            require(not eligible_pair, "missing audit")
            continue
        data = row["result"]
        require(row["gate"] == data["status"] and row["digest"] == data["report_sha256"], "evidence identity")
        require(data["engine_sha256"] == digests[row["engine"]], "engine mismatch")
        for k, value in (
            ("mean_kl", data["mean_option_kl"]),
            ("worst_kl", data["worst_option_kl"]),
            ("correct", data["quantized"]["correct"]),
            ("bf16_correct", data["bf16"]["correct"]),
            ("bf16_rps", data["bf16"]["goodput_rps"]),
            ("artifact_B", data["artifact"]["bytes"]),
            ("serve_peak_B", data["gpu_peak_bytes"]["serve"]),
        ):
            close(float(summary[k]), value)
        require(0 <= data["decisions_changed"] <= 48, "changed classifications")
        require(data["mean_option_kl"] <= data["worst_option_kl"] + 1e-12, "KL summary")
        require(set(data["probes"]) == {"bf16", "pack", "serve"}, "missing stage")
        for stage, probe in data["probes"].items():
            require(
                probe["monitor_complete"]
                and probe["max_gap_ms"] <= 100
                and probe["samples"] >= 2
                and not probe["foreign_compute"]
                and not probe["oom_kill"],
                "monitor checks",
            )
            require(data["gpu_peak_bytes"][stage] == probe["gpu_peak_bytes"], "stage peak")
        if not eligible_pair:
            require(data["speedup"] is None and data["value"] is None, "failed ratio")
            continue
        rate = quantized(data)
        close(float(summary["rps"]), rate)
        close(float(summary["vs_bf16"]), data["speedup"])
        if row["engine"] == "starter":
            require(not summary["vs_starter"] and not summary["control"], "starter self comparison")
            controls[row["name"]] = rate
        else:
            require(row.get("starter") in controls, "missing qualified starter")
            close(rate / controls[row["starter"]], row["vs_starter"])
            close(float(summary["vs_starter"]), row["vs_starter"])
            matched += 1
            if row["engine"] == "I9-11":
                focus.append(row)
    require(len(focus) == len({a["starter"] for a in focus}) == 5, "independent controls")
    q_correct = sum(a["result"]["quantized"]["correct"] for a in focus)
    b_correct = sum(a["result"]["bf16"]["correct"] for a in focus)
    rate = median(a["result"]["value"] for a in focus)
    speed = median(a["result"]["speedup"] for a in focus)
    base = median(a["vs_starter"] for a in focus)
    print(
        f"I9-11: {rate:.2f} correct/s, {speed:.3f}x BF16, {base:.3f}x starter, "
        f"{q_correct}/240 vs BF16 {b_correct}/240"
    )

    print(
        f"I9 extended: {len(controls)} controls, {matched} eligible candidate runs, {len(csv_rows)} attempts"
    )


if __name__ == "__main__":
    from service_results import main as service_report

    i1()
    i5()
    i9()
    night()
    service_report()
