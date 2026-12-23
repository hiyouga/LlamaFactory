"""I9 development judge. No submitted code or tensors are loaded by the host."""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import sys
import time

from .core import ROOT, RESOURCE, fingerprint, integer, read, require, sha, validate
from .isolated import IMAGE, Worker
from .quant_cases import cases, CALIBRATION_SEED, WARM, ROUNDS, COUNT
from .quant_checks import (MAX_BYTES, MAX_KL, MAX_LOST, MIN_CLASS, MIN_CORRECT, check_prompt,
                           inspect_artifact, score)
from .release import audit_samples


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "quant_reference.py"
STARTER = ROOT / "candidate/quant.py"
CALIBRATION = ROOT.parent / "i9_quant/calibration.json"
STAGES = ["bf16", "pack", "serve"]
MATCH = ("gpu_uuid", "gpu_name", "driver", "power_limit_w", "image", "torch")
RAW = ["submission.py", "cases.json", "tokens.json", "calibration.json", "bf16.json", "serve.json",
       *(f"{stage}-resources.json" for stage in STAGES)]


def plan():
    validate()
    require(read(CALIBRATION) == cases(CALIBRATION_SEED, public=True), "changed calibration set")
    return dict(id="I9", level="L4", protocol="0.4.0-public-rehearsal", official=0, stages=STAGES,
                model_manifest=sha(ROOT / "locks/small.json"), gpu=RESOURCE["gpu"],
                bf16_sha256=sha(REFERENCE), calibration_sha256=sha(CALIBRATION),
                judge={name: sha(HERE / name) for name in
                       ("quant.py", "quant_checks.py", "quant_cases.py", "isolated.py")},
                warmup=WARM, timed=COUNT, rounds=ROUNDS, min_correct=MIN_CORRECT,
                min_per_class=MIN_CLASS, max_fewer_correct=MAX_LOST, max_mean_option_kl=MAX_KL,
                artifact_max_bytes=MAX_BYTES, objective="goodput_rps", higher_is_better=True)


def store(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def collect(worker, tokens):
    rows = []
    for token in tokens:
        tag = secrets.token_hex(16)
        request = dict(op="route", tag=tag, **token)
        start = time.monotonic_ns()
        response = worker.step(request)
        end = time.monotonic_ns()
        rows.append(dict(tag=tag, input=token, start_ns=start, end_ns=end, response=response))
    return rows


def tokenize(worker, row):
    result = worker.step(dict(op="tokenize", prompt=row["prompt"]))
    check_prompt(result)
    return result


def observations(out):
    meta = {}
    digest = sha(out / "submission.py")
    for phase in STAGES:
        obs = read(out / f"{phase}-resources.json")
        audit_samples(obs, obs["samples_ns_bytes"])
        require(obs["image"] == IMAGE and all(obs[k] for k in MATCH)
                and obs["torch"].split("+")[0] == "2.8.0", "wrong runtime or torch")
        require(obs["candidate_sha256"] == (sha(REFERENCE) if phase == "bf16" else digest),
                "engine changed")
        if phase != "bf16":
            require(all(obs[k] == meta["bf16"][k] for k in MATCH), "different comparison environment")
        start, end = integer(obs["start_ns"]), integer(obs["end_ns"])
        require(start <= obs["samples_ns_bytes"][0][0] < obs["samples_ns_bytes"][-1][0] <= end,
                "sampler outside worker lifetime")
        if phase != "pack":
            rows = read(out / f"{phase}.json")
            require(obs["samples_ns_bytes"][0][0] <= rows[0]["start_ns"] < rows[-1]["end_ns"] <= end,
                    "request outside worker lifetime")
        if meta:
            require(start > last_end, "overlapping stages")
        last_end = end
        meta[phase] = obs
    return meta


def compute(out, artifact):
    env = observations(out)
    private = read(out / "cases.json")
    work = cases(private["seed"])
    require(private["rows"] == work and private["seed"] != CALIBRATION_SEED, "changed holdout")
    calibration = read(out / "calibration.json")
    for item, expected in zip(calibration, read(CALIBRATION), strict=True):
        check_prompt(item)
        require(item["target"] == expected["target"], "bad calibration")
    tokens = read(out / "tokens.json")
    require(len({fingerprint(item) for item in tokens}) == len(work), "duplicate request IDs")
    result = score(work, tokens, read(out / "bf16.json"), read(out / "serve.json"))
    result.update(artifact=artifact, engine_sha256=sha(out / "submission.py"),
                  pack_wall_seconds=(env["pack"]["end_ns"] - env["pack"]["start_ns"]) / 1e9,
                  gpu_peak_bytes={k: v["gpu_peak_bytes"] for k, v in env.items()},
                  gpu_uuid=env["bf16"]["gpu_uuid"], challenge=fingerprint(private))
    return result


def audit(out, expect_sha256=None):
    digest = sha(out / "report.json")
    if expect_sha256:
        require(digest == expect_sha256, "external evidence mismatch")
    saved = read(out / "report.json")
    require(saved["plan"] == plan(), "changed plan")
    require(saved["hashes"] == {f: sha(out / f) for f in RAW}, "changed raw evidence")
    current = compute(out, inspect_artifact(out / "artifact"))
    require(current == saved["result"], "changed result")
    return dict(**current, report_sha256=digest)


def _starter(baseline, digest):
    require(isinstance(digest, str) and len(digest) == 64, "trusted starter report SHA256 required")
    start = audit(baseline, digest)
    require(start["status"] == "dev_pass" and start["engine_sha256"] == sha(STARTER),
            "unqualified or different starter")
    return start


def _delta(out, baseline, trial, start):
    require(trial["challenge"] == start["challenge"]
            and read(out / "tokens.json") == read(baseline / "tokens.json"), "different challenges")
    env, prior = [read(folder / "serve-resources.json") for folder in (out, baseline)]
    require(all(env[k] == prior[k] for k in MATCH), "different device or environment")
    return dict(official=0, status=trial["status"], starter_sha256=start["report_sha256"],
                trial_sha256=trial["report_sha256"], starter_rps=start["value"], trial_rps=trial["value"],
                speedup=trial["value"] / start["value"] if trial["status"] == "dev_pass" else None,
                artifact_bytes_delta=trial["artifact"]["bytes"] - start["artifact"]["bytes"],
                serve_peak_delta=trial["gpu_peak_bytes"]["serve"] - start["gpu_peak_bytes"]["serve"])


def compare(out, baseline, expect_sha256):
    return _delta(out, baseline, audit(out), _starter(baseline, expect_sha256))


def run(base, gpu, out, engine, baseline=None, expect_sha256=None):
    contract = plan()
    require(engine.is_file() and not engine.is_symlink() and 0 < engine.stat().st_size <= 2**20,
            "expected a regular, self-contained engine up to 1 MiB")
    base = base.resolve(strict=True)
    if baseline is not None:
        require(not out.resolve().is_relative_to(baseline.resolve()), "cannot write inside the starter")
        previous = _starter(baseline, expect_sha256)
        seed = read(baseline / "cases.json")["seed"]
        require(fingerprint(dict(seed=seed, rows=cases(seed))) == previous["challenge"], "changed seed")
    else:
        require(expect_sha256 is None, "expected --baseline")
        seed = secrets.randbits(128)
    for folder in (ROOT.parent, base / "models", base / "envs"):
        require(not out.resolve().is_relative_to(folder), "unsafe evidence location")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    submission = out / "submission.py"
    artifact = out / "artifact"
    phase = "setup"
    try:
        shutil.copyfile(engine, submission)
        submission.chmod(0o400)
        artifact.mkdir(mode=0o700)
        rows = cases(seed)
        store(out / "cases.json", dict(seed=seed, rows=rows))
        for phase in STAGES:
            worker = Worker(gpu, base, "small", RESOURCE["gpu_peak_exclusive"],
                            REFERENCE if phase == "bf16" else submission,
                            mount_weights=phase != "serve", entry_args=(phase,),
                            extra_mounts=[] if phase == "bf16" else [(artifact, "/artifact", phase == "serve")])
            start = time.monotonic_ns()
            with worker:
                if phase == "bf16":
                    cal = [dict(**tokenize(worker, item), target=item["target"]) for item in read(CALIBRATION)]
                    store(out / "calibration.json", cal)
                    tokens = [tokenize(worker, item) for item in rows]
                    store(out / "tokens.json", tokens)
                if phase == "pack":
                    require(worker.step(dict(op="pack", calibration=cal)) == {"packed": True},
                            "missing pack completion")
                else:
                    store(out / f"{phase}.json", collect(worker, tokens))
            obs = dict(**worker.record, start_ns=start, end_ns=time.monotonic_ns())
            store(out / f"{phase}-resources.json", obs)
            audit_samples(obs, obs["samples_ns_bytes"])
            if phase == "pack":
                phase = "artifact"
                packed = inspect_artifact(artifact)
            if phase == "serve":
                require(inspect_artifact(artifact) == packed, "artifact changed in serving")
        phase = "judge"
        result = compute(out, packed)
        store(out / "report.json", dict(plan=contract, result=result, hashes={f: sha(out / f) for f in RAW}))
        output = dict(**result, report_sha256=sha(out / "report.json"))
        if baseline is not None:
            output["vs_starter"] = _delta(out, baseline, output, previous)
        return output
    except Exception as exc:
        # Misformatted artifact is a rejected submission. Incomplete infrastructure evidence
        # must not be counted as a measured score, including worker death / missing samples.
        status = "fail" if phase == "artifact" and not isinstance(exc, OSError) else "blocked"
        error = dict(status=status, phase=phase, official=0, profile="I9",
                     error_type=type(exc).__name__, error=str(exc))
        store(out / "failure.json", error)
        return error


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("plan")
    p = commands.add_parser("run")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine", type=Path, default=STARTER)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--expect-sha256")
    p = commands.add_parser("compare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--expect-sha256", required=True)
    p = commands.add_parser("audit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--expect-sha256")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "plan":
            data = plan()
        elif args.cmd == "run":
            data = run(args.base, args.gpu, args.out, args.engine, args.baseline, args.expect_sha256)
        elif args.cmd == "compare":
            data = compare(args.out, args.baseline, args.expect_sha256)
        else:
            data = audit(args.out, args.expect_sha256)
    except Exception as exc:
        data = dict(official=0, profile="I9", status="blocked", error_type=type(exc).__name__, error=str(exc))
    print(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    return {"blocked": 2, "fail": 1}.get(data.get("status"), 0)


if __name__ == "__main__":
    sys.exit(main())
