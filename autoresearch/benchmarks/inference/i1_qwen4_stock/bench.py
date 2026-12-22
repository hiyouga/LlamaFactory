"""Run from the trusted host. All public outputs are development-only."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import subprocess
from runner.core import (read, validate, verify_model, plans, feedback, sha, fingerprint,
                         CFG, TASKS, VERSION, ROOT, require)
from runner.i1 import check_ph, compare, audit_resources
from runner.service import Sim, run


def save(path, obj):
    with Path(path).open("x",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


def selected(a):
    if a.task=="all":
        require(a.variant is None,"select task before variant")
        return [p for t in TASKS if t!="I1" for p in plans(t)]
    variants=plans(a.task)
    if a.variant is None:
        return variants
    require(0<=a.variant<len(variants),"no such variant")
    return [variants[a.variant]]


def trial(a):
    from runner.isolated import Worker
    out=a.out.resolve()
    require(out.is_relative_to((a.base/"runs").resolve()),"save in data/rsi-i1/runs")
    out.mkdir(parents=True,exist_ok=False)
    work=selected(a)
    require(a.backend=="toy" or len(work)==1,"one small-model trial at a time")
    tests=[]
    with Worker(a.gpu,a.base,a.backend,min(p["gpu_peak_exclusive"] for p in work),a.engine) as w:
        for i,plan in enumerate(work):
            w.step("reset")
            refs=None
            if a.reference:
                ref=read(a.reference)
                require(a.backend=="small" and ref["kind"]=="independent_cached_bf16" and
                        len(work)==1 and ref["plan_hash"]==fingerprint(plan) and
                        ref["model_manifest"]==sha(ROOT/"locks/small.json"),"reference profile")
                refs=ref["answers"]
                require(set(refs)=={j["rid"] for j in plan["jobs"]} and
                        all(len(refs[j["rid"]])==j["output_tokens"] for j in plan["jobs"]),"reference lengths")
            r=run(plan,w,a.policy,refs)
            if a.backend=="small":
                r["reference_sha256"]=sha(a.reference) if a.reference else None
            raw=out/f"{i}.json"
            save(raw,{"plan":plan,"run":r})
            r.pop("requests")
            r.update(raw_sha256=sha(raw),input_lengths=sorted({j["input_tokens"] for j in plan["jobs"]}))
            tests.append(r)
    obs=w.record
    save(out/"samples.json",obs.pop("samples_ns_bytes"))
    obs["samples_sha256"]=sha(out/"samples.json")
    save(out/"resources.json",obs)
    for p in work:
        audit_resources(obs,p["gpu_peak_exclusive"])
    result=dict(official=0,backend=a.backend,protocol=VERSION,environment=obs,
                finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                scope="one process, peak shared by listed workloads",contracts=validate(),tests=tests)
    save(out/"summary.json",result)
    return dict(official=0,out=str(out),samples=obs["samples"],peak=obs["gpu_peak_bytes"],
                cases=[(t["profile"],t["metrics"]["gate"],t["mixed_prefill_decode_steps"]) for t in tests])


def main():
    parser=argparse.ArgumentParser()
    subs=parser.add_subparsers(dest="cmd",required=True)
    subs.add_parser("validate")
    subs.add_parser("example")
    subs.add_parser("sensitivity")
    p=subs.add_parser("audit-run")
    p.add_argument("run_dir",type=Path)
    p=subs.add_parser("service-compare")
    p.add_argument("trial",type=Path)
    p.add_argument("baseline",type=Path)
    p=subs.add_parser("review")
    for k in ("bundle","approval","model","secret"):
        p.add_argument(k,type=Path)
    p=subs.add_parser("export-trace")
    p.add_argument("events")
    p.add_argument("--vocab",type=int,required=True)
    subs.add_parser("private-init").add_argument("secret")
    p=subs.add_parser("private-check")
    p.add_argument("events")
    p.add_argument("secret")
    p.add_argument("--live",action="store_true")
    subs.add_parser("plan").add_argument("task",choices=TASKS)
    p=subs.add_parser("verify-model")
    p.add_argument("model",choices=["small","stock"])
    p.add_argument("directory",type=Path)
    p=subs.add_parser("ph")
    p.add_argument("events")
    p.add_argument("--live",action="store_true")
    p=subs.add_parser("compare")
    p.add_argument("candidate")
    p.add_argument("baseline")
    for opt in ("best","elapsed","tokens","cny"):
        p.add_argument("--"+opt,type=float,default=None if opt=="best" else 0)
    for cmd in ("simulate","trial"):
        p=subs.add_parser(cmd)
        p.add_argument("task",choices=["all","I0","I2","I3","I4","I5"])
        p.add_argument("--variant",type=int)
        p.add_argument("--policy",choices=["fifo","shortest"],default="fifo")
        if cmd=="trial":
            p.add_argument("--gpu",required=True,type=int)
            p.add_argument("--base",type=Path,default=Path.home()/"data/rsi-i1")
            p.add_argument("--backend",choices=["toy","small"],default="toy")
            p.add_argument("--engine",type=Path)
            p.add_argument("--out",type=Path,required=True)
            p.add_argument("--reference",type=Path)
    a=parser.parse_args()
    manifest=validate()
    if a.cmd.startswith("private-"):
        from runner.holdout import check,create
        return create(a.secret) if a.cmd=="private-init" else check(read(a.events),read(a.secret),a.live)
    if a.cmd in ("audit-run","service-compare"):
        from runner.service import audit_directory,diff
        return audit_directory(a.run_dir) if a.cmd=="audit-run" else diff(a.trial,a.baseline)
    if a.cmd=="review":
        from runner.release import review
        return review(a.bundle,a.approval,a.model,a.secret)
    if a.cmd=="export-trace":
        from runner.release import extract
        return extract(read(a.events),a.vocab)
    if a.cmd=="sensitivity":
        from runner.sensitivity import regressions
        return regressions()
    if a.cmd=="example":
        from runner.release import example
        return example()
    if a.cmd=="validate":
        return manifest
    if a.cmd=="plan":
        return plans(a.task)
    if a.cmd=="verify-model":
        return verify_model(a.directory,a.model)
    if a.cmd=="ph":
        return check_ph(read(a.events),a.live)
    if a.cmd=="compare":
        r=compare(read(a.candidate),read(a.baseline))
        r["iteration"]=feedback(r["raw_speedup"],1,True,a.elapsed,a.tokens,a.cny,a.best)
        r["next_action"]=("stop_budget" if r["iteration"]["stop"] else "inspect_regression" if r["reasons"] else "retain_for_validation")
        r["reproduce"]=[sys.executable,"-B","bench.py","compare",a.candidate,a.baseline,"--elapsed",str(a.elapsed),
                        "--tokens",str(a.tokens),"--cny",str(a.cny)]+([] if a.best is None else ["--best",str(a.best)])
        r["trial_sha256"]=sha(a.candidate)
        r["baseline_sha256"]=sha(a.baseline)
        return r
    if a.cmd=="trial":
        return trial(a)
    return dict(backend="simulation",official=0,variants=[
        {k:v for k,v in run(p,Sim(),a.policy).items() if k!="requests"} for p in selected(a)])


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        print(json.dumps(main(),ensure_ascii=False,allow_nan=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError,RuntimeError,subprocess.SubprocessError,AttributeError,ZeroDivisionError) as exc:
        print(json.dumps(dict(official=0,status="invalid",reward=0,error=str(exc)),ensure_ascii=False))
        sys.exit(1)
