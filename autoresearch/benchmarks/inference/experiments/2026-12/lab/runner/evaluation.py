"""Trusted B side of the independent GPU development runs. Stdlib only."""
import json
from pathlib import Path
import secrets
import shutil
from statistics import median

from . import service
from .core import ROOT, RESOURCE, SCORE, read, require, integer, sha, fingerprint, feedback
from .profiles import LAB, TASKS, STARTER, ORACLE, select, enrich
from .isolated import Worker, IMAGE
from .i1 import audit_resources
from .release import audit_samples

DEVICE_FIELDS = ("gpu_uuid", "driver", "power_limit_w", "torch", "image", "gpu_name")
RUNS = SCORE["warmup"] + SCORE["repeats"]


def save(path, data):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=1)
        f.write("\n")


def identify():
    return dict(protocol=LAB["version"], official=0, release=sha(ROOT/"SHA256SUMS"),
                lab=sha(ROOT/"spec/lab.json"), model=sha(ROOT/"locks/small.json"))


def resources(record, cap, code):
    audit_samples(record, record["samples_ns_bytes"])
    audit_resources(record, cap)
    require(record["image"] == IMAGE and record["candidate_sha256"] == code, "wrong image or engine")
    require(record["torch"].split("+")[0] == "2.8.0", "torch version drift")
    for key in DEVICE_FIELDS:
        require(isinstance(record[key], str) and record[key], "missing device identity")
    return {k: record[k] for k in DEVICE_FIELDS}


def check_reference(ref, task, variant):
    require(all(ref[k] == v for k, v in identify().items()), "wrong reference release")
    require(ref["kind"] == "serial_bf16" and ref["chunk"] == 1024, "reference method")
    plan = select(task, variant, ref["seed_offset"])
    require(ref["plan_hash"] == fingerprint(plan), "wrong reference workload")
    resources(ref["environment"], RESOURCE["gpu_peak_exclusive"], sha(ORACLE))
    require(set(ref["answers"]) == {j["rid"] for j in plan["jobs"]}, "reference row set")
    for job in plan["jobs"]:
        ans = ref["answers"][job["rid"]]
        require(isinstance(ans, list) and len(ans) == job["output_tokens"]
                and all(integer(t, 0) < 151936 for t in ans), "bad reference token")
    return plan


def freeze(a):
    path = a.reference
    require(not path.resolve().is_relative_to(ROOT.parent) and not path.exists(), "new private file required")
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    offset = 1 + secrets.randbelow(2**30) if a.private else 0
    p = select(a.task, a.variant, offset)
    answers = {}
    try:
        with Worker(a.gpu, a.base, "small", RESOURCE["gpu_peak_exclusive"], ORACLE) as w:
            for job in p["jobs"]:
                request = dict(job)
                answers[job["rid"]] = w.step(request)
    except Exception as exc:
        failure = path.with_name(path.name + ".failure.json")
        if not failure.exists():
            save(failure, dict(official=0, status="blocked", phase="reference",
                               completed=len(answers), error=str(exc), task=a.task, variant=a.variant))
        raise
    ref = dict(**identify(), kind="serial_bf16", plan_hash=fingerprint(p),
               seed_offset=offset, chunk=1024, environment=w.record, answers=answers)
    try:
        check_reference(ref, a.task, a.variant)
    except Exception as exc:
        save(path.with_name(path.name + ".rejected.json"), dict(reference=ref, reason=str(exc)))
        raise
    save(path, ref)
    return dict(official=0, status="reference_frozen", private=a.private, plan_hash=ref["plan_hash"],
                reference_sha256=sha(path), requests=len(answers))


def rescore(plan, observed, answers):
    """Reconstruct metrics from B timestamps. Independently check every emitted ID."""
    rows = observed["requests"]
    require(observed["policy"] == "fifo" and observed["profile"] == plan["id"]
            and observed["plan_hash"] == fingerprint(plan), "wrong run or policy")
    require(observed["gpu_cap"] == plan["gpu_peak_exclusive"] and observed["rate"] == plan["rate"]
            and observed["inflight"] == plan["inflight"], "changed workload")
    wrong = []
    for job, row in zip(plan["jobs"], rows, strict=True):
        require(fingerprint(job) == fingerprint({k: row[k] for k in job}), "job metadata changed")
        require(len(row["tokens_ms"]) == len(row["ids"]), "token count")
        require(all(integer(tok, 0) < 151936 for tok in row["ids"]), "token range")
        expected = answers[job["rid"]]
        require(len(row["ids"]) <= len(expected), "too many tokens")
        if row["ids"] != expected[:len(row["ids"])]:
            wrong.append(job["rid"])
    base = service.score(plan, rows)
    if plan["rate"] == "burst" and not observed["mixed_prefill_decode_steps"]:
        base.update(gate="fail", scheduling="no mixed step observed")
    # Do not persist candidate-provided metrics. B only stores raw observations here.
    require("metrics" not in observed and "batch_evidence" not in observed, "unexpected derived fields")
    measured = enrich(plan, dict(observed, metrics=base))
    m = measured["metrics"]
    if wrong:
        m.update(gate="fail", mismatched_requests=wrong)
    require(m["objective"] == TASKS[plan["id"]]["objective"], "wrong objective")
    return dict(metrics=m, evidence=measured.get("batch_evidence", {}))


def summarize(plan, raw, answers):
    require(len(raw) == RUNS, "warmup and three measurements required")
    rows = [rescore(plan, obs, answers) for obs in raw]
    timed = [row["metrics"] for row in rows[SCORE["warmup"]:]]
    return dict(gate="pass" if all(r["metrics"]["gate"] == "pass" for r in rows) else "fail",
                objective=timed[0]["objective"], value=median(r["value"] for r in timed),
                warmup=rows[:SCORE["warmup"]], timed=rows[SCORE["warmup"]:])


def validate_dir(path, refpath, task, variant):
    ref = read(refpath)
    plan = check_reference(ref, task, variant)
    meta = read(path/"summary.json")
    require(all(meta[k] == v for k,v in identify().items()), "wrong release")
    require(meta["task"] == task and meta["variant"] == variant
            and meta["plan_hash"] == fingerprint(plan) and meta["reference_sha256"] == sha(refpath),
            "run and reference mismatch")
    require(meta["role"] in ("baseline", "trial"), "unknown role")
    for key in ("engine.py", "raw.json", "resources.json"):
        require(not (path/key).is_symlink() and sha(path/key) == meta["files"][key],
                "changed evidence " + key)
    if meta["role"] == "baseline":
        require(meta["files"]["engine.py"] == sha(STARTER), "wrong initial engine")
    obs = read(path/"resources.json")
    dev = resources(obs, plan["gpu_peak_exclusive"], meta["files"]["engine.py"])
    require(all(dev[k] == ref["environment"][k] for k in DEVICE_FIELDS), "reference environment mismatch")
    rows = read(path/"raw.json")
    require(meta["scores"] == summarize(plan, rows, ref["answers"]), "wrong derived score")
    return meta, dev, rows


def experiment(a):
    ref = read(a.reference)
    plan = check_reference(ref, a.task, a.variant)
    out = a.out.resolve()
    require(out.is_relative_to((a.base/"runs").resolve()) and not out.is_relative_to(ROOT.parent),
            "use a new external BASE/runs directory")
    source = STARTER if a.cmd == "baseline" else a.engine
    require(source and source.is_file() and not source.is_symlink(), "regular engine required")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    engine = out/"engine.py"
    shutil.copyfile(source, engine)
    engine.chmod(0o400)
    phase = "startup"
    try:
        raw = []
        with Worker(a.gpu, a.base, "small", plan["gpu_peak_exclusive"], engine) as w:
            for i in range(RUNS):
                phase = "warmup" if not i else f"measurement_{i}"
                require(w.step("reset") is True, "worker failed reset")
                obs = service.run(plan, w)
                obs.pop("metrics")
                raw.append(obs)
        phase = "evidence"
        save(out/"resources.json", w.record)
        save(out/"raw.json", raw)
        resources(w.record, plan["gpu_peak_exclusive"], sha(engine))
        summary = dict(**identify(), task=a.task, variant=a.variant, role=a.cmd,
                       plan_hash=fingerprint(plan), reference_sha256=sha(a.reference),
                       files={k: sha(out/k) for k in ("engine.py", "raw.json", "resources.json")},
                       scores=summarize(plan, raw, ref["answers"]))
        save(out/"summary.json", summary)
        return audit(a)
    except Exception as exc:
        save(out/"failure.json", dict(official=0, phase=phase, error=str(exc), completed_windows=len(raw),
                                     engine=sha(engine), task=a.task, variant=a.variant))
        for i, data in enumerate(raw):
            save(out/f"partial-{i}.json", data)
        raise


def audit(a):
    meta, dev, rows = validate_dir(a.out, a.reference, a.task, a.variant)
    obs = read(a.out/"resources.json")
    return dict(official=0, role=meta["role"], task=a.task, variant=a.variant, status=meta["scores"]["gate"],
                peak_bytes=obs["gpu_peak_bytes"], environment=dev, scores=meta["scores"],
                evidence_sha256=sha(a.out/"summary.json"))


def compare(a):
    base, dev, b = validate_dir(a.baseline, a.reference, a.task, a.variant)
    trial, device, t = validate_dir(a.out, a.reference, a.task, a.variant)
    require(dev == device and base["role"] == "baseline" and trial["role"] == "trial", "pair mismatch")
    require(base["scores"]["gate"] == "pass", "baseline unqualified, recalibrate before ranking")
    x, y = trial["scores"], base["scores"]
    reasons = []
    if x["gate"] != "pass":
        reasons.append("candidate gate")
    gaps = []
    for job_idx, job in enumerate(select(a.task, a.variant)["jobs"]):
        def worst(windows):
            times = []
            for obs in windows[SCORE["warmup"]:]:
                r = obs["requests"][job_idx]
                if r["status"] != "ok":
                    return None
                start = r.get("ready_ms", r["arrival_ms"])
                times.append((r["tokens_ms"][0] - start, r["tokens_ms"][-1] - start))
            return tuple(max(z) for z in zip(*times))
        cw, bw = worst(t), worst(b)
        if cw and bw:
            gaps.append(dict(rid=job["rid"], ttft=cw[0]/bw[0], e2e=cw[1]/bw[1]))
    delta = None
    if y["value"] > 0 and x["value"] > 0:
        delta = feedback(x["value"], y["value"], y["objective"] in ("goodput_rps", "decode_tps"),
                         elapsed=a.elapsed)
        if delta["speedup"] < 1:
            reasons.append("no gain")
    else:
        reasons.append("zero objective")
    return dict(official=0, task=a.task, variant=a.variant, objective=y["objective"], comparison=delta,
                status="fail" if reasons else "pass", reasons=reasons,
                reward=0 if reasons else delta["speedup"], worst_ratios=gaps,
                baseline=sha(a.baseline/"summary.json"), candidate=sha(a.out/"summary.json"))
