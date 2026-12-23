"""Workload selection and score reconstruction for the new independent tracks."""


from . import batches
from .core import ROOT, read, require, integer

LAB = read(ROOT / "spec/lab.json")
TASKS = LAB["tasks"]
SERVICE = [k for k, t in TASKS.items() if "objective" in t]
STARTER = ROOT / "candidate/cached.py"
ORACLE = ROOT / "runner/oracle.py"


def plans(task):
    require(task == "I5", "only I5 uses the service protocol in this package")
    return batches.plans(task)


def select(task, variant, offset=0):
    entries = plans(task)
    require(integer(variant, 0) < len(entries) == TASKS[task]["variants"], "invalid variant")
    require(integer(offset, 0) <= 2**30, "invalid challenge offset")
    p = entries[variant]
    for job in p["jobs"]:
        job["seed"] += offset
    return p


def enrich(plan, report):
    require(plan["id"] == "I5", "unknown service")
    return batches.enrich(plan, report)
