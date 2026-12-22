"""Prepare a local, single-file Codex iteration. Only --run invokes a model."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from verify_bundle import ROOT, check


def command(executable, config):
    args = [
        executable,
        "exec",
        "--model",
        config["model"],
        "-c",
        "model_reasoning_effort=" + config["reasoning_effort"],
        "--sandbox",
        config["sandbox"],
        "--skip-git-repo-check",
        "--ignore-user-config",
    ]
    if config["ephemeral"]:
        args.append("--ephemeral")
    return args + ["-"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=["I1", "I3"])
    parser.add_argument("--engine", type=Path, help="Best passing engine.py to start from")
    parser.add_argument("--feedback", type=Path, help="Public feedback only, no private cases or traces")
    parser.add_argument("--elapsed", type=int, default=0, help="Previously consumed agent seconds")
    parser.add_argument("--out", type=Path, help="New directory outside the benchmark")
    parser.add_argument("--run", action="store_true", help="Invoke Codex and consume account quota")
    args = parser.parse_args()
    release = check()
    config = json.loads((ROOT / "runtime/agent.json").read_text())
    budget = json.loads((ROOT / "spec/suite.json").read_text(encoding="utf-8"))["budget"]
    remaining = budget["agent_seconds"] - args.elapsed
    if remaining <= 0 or args.elapsed < 0:
        parser.error("invalid or exhausted agent budget")
    if args.profile == "I1":
        problem = ROOT / "PROBLEM.md"
        starter = ROOT / "legacy/autoresearch/benchmarks/harbor/i1-qwen4-stock/environment/engine.py"
    else:
        problem = ROOT.parent / "i3_long_context/PROBLEM.md"
        starter = ROOT / "candidate/engine.py"
    source = args.engine or starter
    if source.is_symlink() or not source.is_file():
        parser.error("expected a regular engine file")
    content = source.read_bytes()
    prompt = "\n\n".join(
        [
            "Optimize only engine.py for " + args.profile + ". Do not modify the task or use remote tools. "
            "The evaluator will run separately. Report the hypothesis, changes and expected effect.",
            problem.read_text(encoding="utf-8"),
            (ROOT / "AGENTS.md").read_text(encoding="utf-8").split("## 两类接口")[1].split("## 优化循环")[0],
            args.feedback.read_text(encoding="utf-8") if args.feedback else "Initial iteration.",
        ]
    )
    exe = shutil.which("codex")
    cmd = command(exe or "codex", config)
    report = dict(
        profile=args.profile,
        agent=config,
        command=["codex", *cmd[1:]],
        release=release,
        budget_seconds=remaining,
        dry_run=not args.run,
        initial_sha256=hashlib.sha256(content).hexdigest(),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        official=0,
    )
    if not args.run:
        print(json.dumps(report, indent=2))
        return
    if not exe or not args.out or args.out.resolve().is_relative_to(ROOT.parent):
        parser.error("need local Codex and a fresh --out outside the suite")
    out = args.out.resolve()
    workspace = out / "workspace"
    out.mkdir(parents=True, exist_ok=False)
    workspace.mkdir()
    engine = workspace / "engine.py"
    engine.write_bytes(content)
    env = os.environ.copy()
    for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "I1_PRIVATE_CASES"):
        env.pop(name, None)
    start = time.monotonic()
    try:
        with (out / "agent.log").open("xb") as log:
            proc = subprocess.run(
                cmd,
                input=prompt.encode(),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=workspace,
                timeout=remaining,
            )
        report["exit_code"] = proc.returncode
        if proc.returncode:
            raise RuntimeError("Codex failed. See the local agent.log")
        if set(workspace.iterdir()) != {engine} or engine.is_symlink() or not engine.is_file():
            raise ValueError("Only a regular engine.py can be submitted")
        candidate = engine.read_bytes()
        compile(candidate, "engine.py", "exec")
        report["candidate_sha256"] = hashlib.sha256(candidate).hexdigest()
        if report["initial_sha256"] == report["candidate_sha256"]:
            raise ValueError("No change to engine.py")
        report["status"] = "pending_evaluation"
    finally:
        report.setdefault("status", "failed")
        report["elapsed_seconds"] = time.monotonic() - start
        (out / "iteration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
