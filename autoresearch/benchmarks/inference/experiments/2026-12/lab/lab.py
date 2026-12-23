"""Development CLI for the I5 and I9 public exercises. No model calls without an explicit GPU action."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from runner import evaluation, service
from runner.core import ROOT, read, require, validate, fingerprint
from runner.profiles import LAB, TASKS, SERVICE, enrich, plans, select
from runner.preflight import inspect_host
from runtime.verify_bundle import check
from runner import quant


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["list", "plan", "simulate", "check", "freeze", "baseline",
                                  "trial", "audit", "compare", "run", "validate"])
    p.add_argument("task", choices=list(TASKS), nargs="?")
    p.add_argument("--variant", type=int)
    p.add_argument("--gpu", type=int)
    p.add_argument("--base", type=Path, default=Path(os.environ.get("I1_BASE", "~/data/rsi-i1")).expanduser())
    for opt in ("reference", "engine", "out", "baseline"):
        p.add_argument("--"+opt, type=Path)
    p.add_argument("--private", action="store_true", help="freeze a fresh challenge, independent of A")
    p.add_argument("--elapsed", type=int, default=0)
    p.add_argument("--expect-sha256", help="externally recorded report digest for audit")
    return p.parse_args()


def simulate(p):
    obs = enrich(p, service.run(p, service.Sim()))
    return dict(task=p["id"], status="simulation_only", plan_hash=fingerprint(p),
                jobs=len(p["jobs"]), virtual_gate=obs["metrics"]["gate"],
                driver_steps=sum(obs["batch_histogram"].values()))


def main(a):
    release = check()
    validate()
    if a.cmd == "list":
        return LAB
    if a.cmd == "validate":
        require(set(TASKS) == {"I5", "I9"}, "expected I5 and I9")
        samples = [simulate(p) for task in SERVICE for p in plans(task)]
        for item in TASKS.values():
            for name in ("PROBLEM.md",):
                require((ROOT.parent/item["dir"]/name).is_file(), "missing problem file")
        return dict(status="contracts_checked", official=0, release=release, service_plans=len(samples),
                    quantization=quant.plan())
    require(a.task, "task required")
    require(not a.private or a.cmd == "freeze", "--private belongs to freeze")
    if a.task == "I9":
        require(a.variant in (None, 0), "I9 has one independent run")
        if a.cmd == "plan":
            return quant.plan()
        if a.cmd == "simulate":
            raise ValueError("I9 requires real logits. Run --selftest for negative and CPU tests.")
    else:
        if a.cmd in ("plan", "simulate"):
            work = plans(a.task) if a.variant is None else [select(a.task, a.variant)]
            if a.cmd == "plan":
                return dict(official=0, task=a.task, configurations=work)
            return dict(official=0, backend="virtual_clock", simulations=[simulate(p) for p in work])
        if a.variant is None:
            require(TASKS[a.task]["variants"] == 1 or a.cmd == "check", "specify --variant")
            a.variant = 0
        select(a.task, a.variant)
    if a.cmd in ("check", "freeze", "baseline", "trial", "run"):
        require(a.gpu is not None and a.gpu >= 0, "set --gpu to an idle device")
    if a.cmd == "check":
        return inspect_host(a.base, a.gpu, a.task)
    require(a.cmd == "freeze" or a.out, "expected --out")
    if a.task == "I9":
        if a.cmd == "audit":
            return quant.audit(a.out, a.expect_sha256)
        if a.cmd == "compare":
            require(a.baseline and a.expect_sha256, "baseline and pinned report digest required")
            return quant.compare(a.out, a.baseline, a.expect_sha256)
        require(a.cmd == "run", "use run I9 for all three isolated stages")
        require(a.out.resolve().is_relative_to((a.base/"runs").resolve()), "use a fresh BASE/runs subdirectory")
        return quant.run(a.base, a.gpu, a.out, a.engine or quant.STARTER, a.baseline, a.expect_sha256)
    require(a.reference, "B-side --reference is required")
    if a.cmd == "freeze":
        return evaluation.freeze(a)
    if a.cmd in ("baseline", "trial"):
        require((a.cmd == "trial") == bool(a.engine), "trial requires --engine, baseline uses fixed starter")
        return evaluation.experiment(a)
    if a.cmd == "audit":
        report = evaluation.audit(a)
        require(not a.expect_sha256 or a.expect_sha256 == report["evidence_sha256"], "evidence digest mismatch")
        return report
    require(a.cmd == "compare" and a.baseline, "need compare and --baseline")
    return evaluation.compare(a)


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:] == ["--selftest"]:
        suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
    try:
        args = options()
        value = main(args)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
        if isinstance(value, dict) and value.get("status") in ("blocked", "fail", "invalid"):
            sys.exit(2)
    except (ValueError, RuntimeError, TypeError, OSError, LookupError, ArithmeticError,
            AssertionError, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(status="blocked_or_invalid", official=0, error=type(exc).__name__,
                              message=str(exc)), ensure_ascii=False))
        sys.exit(1)
