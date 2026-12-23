"""I2/I5/I8 service workloads. Audit synchronous batch boundaries on the host."""
from collections import Counter, defaultdict

from . import core, service
from .core import fingerprint, integer, num, require


def plans(task):
    require(task in ("I2", "I5", "I8"), "unknown batch workload")
    if task != "I8":
        return core.plans(task)
    # Same session and seed convention as I2. A single release, no second round.
    plan = core.plans("I2")[0]
    plan.update(id="I8", jobs=plan["jobs"][:4])
    for job, n, m in zip(plan["jobs"], (1024, 2048, 4096, 8192), (32, 64, 256, 512), strict=True):
        job.update(input_tokens=n, output_tokens=m, bucket="short" if n < 8192 else "long")
    return [plan]


def _locked_plan(plan):
    require(plan["jobs"], "empty batch plan")
    salt = integer(plan["jobs"][0]["seed"], 0) - core.CFG["seed"]
    require(0 <= salt <= 2**30, "invalid batch seed offset")
    variants = plans(plan["id"])
    for variant in variants:
        for job in variant["jobs"]:
            job["seed"] += salt
    require(fingerprint(plan) in {fingerprint(p) for p in variants}, "changed batch plan")


def _timeline(plan, rows):
    """Each step has a single host receive timestamp for all returned tokens."""
    require(len(rows) == len(plan["jobs"]), "missing requests")
    events = defaultdict(set)
    for job, row in zip(plan["jobs"], rows, strict=True):
        require(fingerprint({k: row.get(k) for k in job}) == fingerprint(job), "changed batch request")
        times = row["tokens_ms"]
        require(len(row["ids"]) == len(times) <= job["output_tokens"], "invalid token count")
        require(all(integer(t, 0) < 151936 for t in row["ids"]), "token outside vocabulary")
        if row["status"] != "ok":
            require(row["status"] == "timeout" and row["valid"] is False
                    and len(times) < job["output_tokens"], "unsupported failed request")
        require(("dispatch_ms" in row) == bool(times), "missing or invented dispatch")
        if times:
            start = num(row["dispatch_ms"])
            for t in times:
                require(num(t) > start, "non-increasing token clock")
                events[t].add(job["rid"])
                start = t
        if plan["kind"] == "static":
            require("admit_ms" not in row, "static admission")
            if job["turn"] > 1 and times:
                require(row.get("ready_ms") == row["dispatch_ms"], "invalid barrier release")
        elif "admit_ms" in row:
            require(num(row["admit_ms"]) >= job["arrival_ms"], "early admission")
        else:
            require(not times, "missing admission")
    require(events, "no batch steps")
    return events


def _reconstruct(plan, report, rows):
    """Replay the driver's dispatch decisions, including idle gaps and waiting jobs."""
    events = _timeline(plan, rows)
    waiting, active, order = list(rows), [], []
    histogram = Counter()
    mixed = peak = previous = 0
    for end in sorted(events):
        # In steps without a new admission/dispatch, the preceding reply is the
        # earliest possible scheduler tick. A vacancy cannot skip a waiting job.
        ticks = {r[k] for r in waiting for k in ("admit_ms", "dispatch_ms")
                 if k in r and previous <= r[k] < end}
        require(len(ticks) <= 1, "inconsistent batch clock")
        now = next(iter(ticks), previous)
        if plan["kind"] == "static":
            ready = [] if active else waiting[:plan["batch"]]
        else:
            ready = [r for r in waiting if r["arrival_ms"] <= now][:plan["inflight"] - len(active)]
            admitted = [r for r in waiting if r.get("admit_ms", end) < end]
            require(ready == admitted, "incorrect admission or inflight limit")
            if report["policy"] == "shortest":
                ready.sort(key=lambda r: (r["input_tokens"], r["arrival_ms"]))
        peak = max(peak, len(active) + len(ready))
        fresh = ready[:plan["batch"] - len(active)]
        require(all(r.get("dispatch_ms") == now for r in fresh), "wrong dispatch time")
        mixed += int(bool(active and fresh))
        for r in fresh:
            waiting.remove(r)
            order.append(r["rid"])
        active.extend(fresh)
        require({r["rid"] for r in active} == events[end], "invalid batch membership")
        histogram[len(active)] += 1
        active = [r for r in active if r["status"] != "ok" or r["tokens_ms"][-1] != end]
        previous = end
    if waiting or active:
        require(all(r["status"] == "timeout" for r in waiting + active), "unfinished batch")
        require(all(r.get("admit_ms", 0) < previous for r in waiting), "admission after last reply")
    require(order == report["dispatch_order"], "changed dispatch order")
    require(report["batch_histogram"] in (dict(histogram), {str(k): v for k, v in histogram.items()}),
            "changed batch histogram")
    require(integer(report["mixed_prefill_decode_steps"], 0) == mixed, "changed mixed steps")
    return dict(driver_steps=sum(histogram.values()), max_batch=max(histogram), peak_inflight=peak,
                observed_output_tokens=sum(k * v for k, v in histogram.items()),
                unfinished=[r["rid"] for r in rows if r["status"] != "ok"],
                never_dispatched=[r["rid"] for r in waiting])


def enrich(plan, report):
    """Validate measured batch geometry. Reference token checks belong to the outer judge."""
    _locked_plan(plan)
    require(report["policy"] in ("fifo", "shortest"), "unknown scheduler")
    require(report["profile"] == plan["id"] and report["plan_hash"] == fingerprint(plan)
            and report["rate"] == plan["rate"] and report["inflight"] == plan["inflight"]
            and report["gpu_cap"] == plan["gpu_peak_exclusive"], "wrong batch metadata")
    rows = report["requests"]
    evidence = _reconstruct(plan, report, rows)
    metrics = service.score(plan, rows)
    if report["metrics"].get("correctness") == "no reference":
        metrics.update(gate="unverified", correctness="no reference")
    if plan["rate"] == "burst" and not report["mixed_prefill_decode_steps"]:
        metrics.update(gate="fail", scheduling="no mixed step observed")
    require(report["metrics"] == metrics, "batch metrics disagree with trace")
    if plan["id"] == "I5":
        evidence["missed_slo_by_class"] = {
            group: 16 - round(16 * fraction) for group, fraction in metrics["pass_by_class"].items()
        }
        evidence["worst_queue_ms_by_class"] = {
            group: max((r["dispatch_ms"] - r["arrival_ms"] for r in rows
                        if r["bucket"] == group and "dispatch_ms" in r), default=None)
            for group in metrics["pass_by_class"]
        }
    require(report.get("batch_evidence", evidence) == evidence, "changed batch evidence")
    report["batch_evidence"] = evidence
    return report
