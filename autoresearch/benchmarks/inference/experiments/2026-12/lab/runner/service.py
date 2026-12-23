"""Open-loop job scheduling and measurements. Time uses ms; GPU calls are synchronous."""
from collections import Counter, defaultdict
import time
from .core import TASKS, SCORE, summary, require, num, integer, fingerprint, read, sha, plans, validate, feedback


def score(plan,rows):
    task = plan["id"]
    require(task in TASKS or task in ("I6", "I7", "I8"), "unknown service plan")
    contract = TASKS.get(task, {})
    jobs=plan["jobs"]
    require(len(rows)==len(jobs)>0 and {r["rid"] for r in rows}=={j["rid"] for j in jobs},
            "missing or duplicate completions")
    expected={j["rid"]:j for j in jobs}
    totals=Counter()
    passed=Counter()
    times=defaultdict(list)
    n=correct=0
    worst=None
    for r in rows:
        j=expected[r["rid"]]
        require(r["arrival_ms"]==j["arrival_ms"],"changed arrival")
        group=j["bucket"]
        totals[group]+=1
        if r["status"] in ["timeout","failed","rejected"]:
            continue
        require(r["status"]=="ok" and r["valid"] is True,"wrong result")
        stamps=r["tokens_ms"]
        require(len(r["ids"])==len(stamps),"missing generated tokens")
        require(len(stamps)==j["output_tokens"]>=2,"short response")
        series=[num(v) for v in [r["arrival_ms"],r["dispatch_ms"],*stamps]]
        require(series==sorted(series) and stamps[-1]>stamps[0],"clock order")
        n+=len(stamps)
        correct+=1
        intervals=[b-a for a,b in zip(stamps,stamps[1:])]
        times["itl_ms"].extend(intervals)
        a=num(r.get("ready_ms",r["arrival_ms"]))
        if plan["kind"]=="static" and j["turn"]>1:
            boundary=max(q["tokens_ms"][-1] for q in rows if expected[q["rid"]]["turn"]==j["turn"]-1)
            require(a>=boundary,"missing barrier")
        else:
            require(a==r["arrival_ms"],"shifted release")
        m={"ttft":stamps[0]-a,"tpot":(stamps[-1]-stamps[0])/(len(stamps)-1),"e2e":stamps[-1]-a}
        for k,val in m.items():
            times[k+"_ms"].append(val)
        release=r.get("ready_ms",a)
        admitted=r.get("admit_ms",release)
        require(a<=release<=admitted<=r["dispatch_ms"],"admission order")
        times["queue_ms"].append(r["dispatch_ms"]-release)
        times["client_wait_ms"].append(admitted-release)
        times["batch_wait_ms"].append(r["dispatch_ms"]-admitted)
        slo=contract.get("slo",{}).get(group,{})
        if m["e2e"]<=SCORE["timeout_ms"] and all(m[k]<=v for k,v in slo.items()):
            passed[group]+=1
        if worst is None or m["e2e"]>worst["e2e_ms"]:
            worst=dict(rid=r["rid"],e2e_ms=m["e2e"])
    require(correct>0,"no completed requests")
    span=max(r["tokens_ms"][-1] for r in rows if r["status"]=="ok")-min(j["arrival_ms"] for j in jobs)
    require(span>0,"empty measurement")
    rates={k:passed[k]/v for k,v in totals.items()}
    online=plan["kind"]=="continuous"
    duration=plan["window_ms"] if online else span
    goodput=sum(passed.values())*1000/duration
    ok=min(rates.values())>=contract.get("min_class_pass",1)
    return dict(official=0,scheduled=len(jobs),completed=correct,failed=len(jobs)-correct,
                success_rate=correct/len(jobs),makespan_ms=span,system_tps=n*1000/span,
                goodput_rps=goodput,slo_fraction=sum(passed.values())/len(jobs),
                pass_by_class=rates,worst_request=worst,
                timing={k:summary(v) for k,v in times.items()},
                gate="pass" if ok else "fail",
                objective=("goodput_rps" if online else "makespan_ms"),
                value=goodput if online else span)


class Sim:
    """Deterministic functional test; time is virtual."""
    def __init__(self):
        self.clock=0.0

    def now(self):
        return self.clock

    def wait(self,at):
        self.clock=max(at,self.clock)

    def step(self,items):
        self.clock+=4+len(items)*0.3+sum(x["input_tokens"] for x in items if x["step"]==0)/128
        return [expected_token(x) for x in items]


def expected_token(x):
    # Known toy contract; real model scoring needs a separately approved output trace.
    return (x["seed"]+x["turn"]+x["input_tokens"]+x["step"])%97


def run(plan,backend,policy="fifo",references=None):
    require(policy in ("fifo","shortest"),"unknown scheduler")
    start=backend.now()
    jobs=[dict(x, tokens_ms=[], ids=[], status="ok", valid=True) for x in plan["jobs"]]
    todo=jobs.copy()
    active=[]
    steps=Counter()
    mixed=0
    order=[]
    while todo or active:
        now=backend.now()-start
        if now>SCORE["timeout_ms"]+max(j["arrival_ms"] for j in jobs):
            for j in todo+active:
                j.update(status="timeout",valid=False)
            break
        # Static batches use a barrier between turns. Continuous arrivals never shift
        # when a previous request stalls. Waiting in the driver counts as queueing.
        if plan["kind"]=="static":
            if not active:
                active,todo=todo[:plan["batch"]],todo[plan["batch"]:]
                if active[0]["turn"]>1:
                    for j in active:
                        # All second turns are released together at the first barrier.
                        j["ready_ms"]=now
        else:
            arrived=[j for j in todo if j["arrival_ms"]<=now]
            queued=[j for j in arrived if "admit_ms" in j]
            room=max(0,plan["inflight"]-len(active)-len(queued))
            for j in [j for j in arrived if "admit_ms" not in j][:room]:
                j["admit_ms"]=now
            ready=[j for j in arrived if "admit_ms" in j]
            if policy=="shortest":
                ready.sort(key=lambda j:(j["input_tokens"],j["arrival_ms"]))
            room=min(plan["batch"],plan["inflight"])-len(active)
            for j in ready[:room]:
                active.append(j)
                todo.remove(j)
        if not active:
            backend.wait(start+min(j["arrival_ms"] for j in todo))
            continue
        items=[]
        for j in active:
            if not j["tokens_ms"]:
                j["dispatch_ms"]=now
                order.append(j["rid"])
            items.append({k:j[k] for k in ("rid","session","seed","input_tokens","output_tokens","turn")}
                         | {"step":len(j["tokens_ms"])})
            if "document" in j:
                from .handbook import prompt_ids
                if not j["tokens_ms"]:
                    items[-1]["prompt_ids"] = prompt_ids(j)
                items[-1]["seed"] = 0   # A sees only the current prompt, never the assembly seed.
        steps[len(active)]+=1
        mixed+=int(any(x["step"]==0 for x in items) and any(x["step"]>0 for x in items))
        out=backend.step(items)
        end=backend.now()-start
        require(isinstance(out,list) and len(out)==len(active),"wrong batch result")
        for x,j,token in zip(items,active,out,strict=True):
            integer(token,0)
            if references is not None:
                require(token==references[j["rid"]][x["step"]],"different token from approved reference")
            elif not getattr(backend,"real_weights",False):
                require(token==expected_token(x),"wrong toy token")
            j["tokens_ms"].append(end)
            j["ids"].append(token)
        active=[j for j in active if len(j["tokens_ms"])<j["output_tokens"]]
    report=score(plan,jobs)
    if getattr(backend,"real_weights",False) and references is None:
        report.update(gate="unverified", correctness="no reference")
    if plan["rate"]=="burst" and mixed==0:
        report.update(gate="fail", scheduling="no mixed step observed")
    return dict(plan_hash=fingerprint(plan),profile=plan["id"],rate=plan["rate"],
                inflight=plan["inflight"],gpu_cap=plan["gpu_peak_exclusive"],policy=policy,
                batch_histogram=dict(steps),mixed_prefill_decode_steps=mixed,
                dispatch_order=order,metrics=report,requests=jobs)


def audit_directory(path):
    from .release import audit_samples
    from .i1 import audit_resources
    s=read(path/"summary.json")
    require(s["contracts"]==validate() and s["tests"] and s["official"]==0,"untrusted summary")
    env=read(path/"resources.json")
    require(env==s["environment"] and sha(path/"samples.json")==env["samples_sha256"],"changed resources")
    audit_samples(env,read(path/"samples.json"))
    count=0
    for i,test in enumerate(s["tests"]):
        file=path/f"{i}.json"
        require(sha(file)==test["raw_sha256"],"changed measurements")
        d=read(file)
        p=d["plan"]
        r=d["run"]
        require(p in plans(test["profile"]) and fingerprint(p)==test["plan_hash"],"plan mismatch")
        audit_resources(env,p["gpu_peak_exclusive"])
        require(all(test[k]==v for k,v in r.items() if k!="requests"),"edited summary")
        raw=r["requests"]
        metrics=score(p,raw)
        require(all(r["metrics"][k]==v for k,v in metrics.items() if k!="gate"),"score mismatch")
        batches=defaultdict(list)
        for job,row in zip(p["jobs"],raw,strict=True):
            require(all(row[k]==v for k,v in job.items()),"request changed")
            for step,(tok,stamp) in enumerate(zip(row["ids"],row["tokens_ms"],strict=True)):
                if s["backend"]=="toy":
                    require(tok==expected_token(dict(job,step=step)),"incorrect CUDA fixture")
                batches[stamp].append(step)
        hist=Counter(str(len(v)) for v in batches.values())
        mixed=sum(0 in v and max(v)>0 for v in batches.values())
        require(hist==r["batch_histogram"] and mixed==r["mixed_prefill_decode_steps"],"batch mismatch")
        require(not (p["rate"]=="burst" and mixed==0) or r["metrics"]["gate"]=="fail","no interleaving")
        if r["metrics"]["gate"]=="pass":
            require(metrics["gate"]=="pass","incorrect gate")
        count+=len(raw)
    return dict(official=0,backend=s["backend"],verified_profiles=len(s["tests"]),requests=count,
                samples=env["samples"],peak_bytes=env["gpu_peak_bytes"],summary_sha256=sha(path/"summary.json"))


def diff(trial,base):
    for p in (trial,base):
        audit_directory(p)
    a,b=[read(p/"summary.json") for p in (trial,base)]
    require(a["backend"]==b["backend"],"backend mismatch")
    for field in ("gpu_uuid","image","torch","driver","power_limit_w"):
        require(a["environment"][field]==b["environment"][field],"different "+field)
    changes=[]
    for x,y in zip(a["tests"],b["tests"],strict=True):
        require(x["plan_hash"]==y["plan_hash"],"different plans")
        if a["backend"]=="small":
            require(x["reference_sha256"] and x["reference_sha256"]==y["reference_sha256"],"different oracle")
        m,n=x["metrics"],y["metrics"]
        require(n["gate"]=="pass","unqualified baseline")
        change=feedback(m["value"],n["value"],n["objective"]=="goodput_rps") if m["gate"]=="pass" else None
        changes.append(dict(profile=x["profile"],rate=x["rate"],inflight=x["inflight"],
            plan_hash=x["plan_hash"],objective=n["objective"],gate=m["gate"],comparison=change,
            worst=m["worst_request"],pass_by_class=m["pass_by_class"]))
    return dict(official=0,backend=a["backend"],deltas=changes)
