"""Stock task: separate PH behavior, device replay and wall-clock summaries."""
import math
from statistics import geometric_mean as gm, median
from .core import (TURNS, MARKET, CFG, SCORE, VERSION, RESOURCE, strict, num, integer,
                   require, summary, feedback, plans, read, fingerprint, ROOT)


def check_ph(e, real=False, expected=TURNS, market=MARKET):
    require((e.get("challenge",False) is True)==(expected is not TURNS),"challenge cannot enter I1")
    require(e["harness"]=="PenguinHarness Core" and e["protocol"]==VERSION and
            e["version"]=="0.2.22" and e["backend"] in ("local-http","fixture"),"PH protocol")
    if real:
        require(e["backend"]=="local-http","fixture cannot qualify")
    turns=e["turns"]
    require(len(turns)==len(TURNS)==4,"four user turns required")
    ids=[]
    elapsed=[]
    stages=[]
    for row,(s,n,t) in zip(turns,expected,strict=True):
        sid=row["ph_session_id"]
        require(isinstance(sid,str) and sid.strip() and (row["session"],integer(row["turn"]),
                row["prompt"])==(s,n,t["prompt"]),"session or prompt")
        ids.append(sid)
        require(integer(row["model_calls"])==2 and len(row["calls"])==1,"invalid tool count")
        call=row["calls"][0]
        require(call["name"]=="mcp__market__get_daily_bar" and
                call["args"]=={"symbol":"NVDA","date":t["date"]},"unauthorized tool or arguments")
        raw=strict(row["raw_answer"])
        require(raw==row["answer"]==call["result"]==market[t["date"]],"wrong data or extra fields")
        require([r["phase"] for r in row["requests"]]==["tool_call","answer"],"request order")
        a,b=row["requests"]
        timeline=[a["start_ms"],a["end_ms"],call["start_ms"],call["end_ms"],
                  b["start_ms"],b["end_ms"],row["turn_e2e_ms"]]
        require(list(map(num,timeline))==sorted(timeline) and
                0 < timeline[-1] <= SCORE["timeout_ms"],"invalid E2E or timeout")
        kinds=[v["kind"] for v in row["events"] if not v["kind"].startswith("partial_")]
        require(kinds.count("request_begin")==kinds.count("request_end")==2 and
                kinds.count("tool_call")==kinds.count("tool_call_output")==kinds.count("text")==1 and
                kinds.index("tool_call")<kinds.index("tool_call_output")<kinds.index("text"),
                "unverified PH event order")
        require(kinds in (["request_begin","tool_call","approval_decision","request_end","tool_call_output","request_begin","text","request_end"],
                          ["request_begin","tool_call","approval_decision","tool_call_output","request_end","request_begin","text","request_end"]),
                "unexpected harness event")
        require(all(ev["kind"] in kinds+["partial_tool_call_output","partial_text","partial_tool_call"]
                    for ev in row["events"]),"unknown partial event")
        times=[num(x["at_ms"]) for x in row["events"]]
        require(times==sorted(times) and times[-1]<=timeline[-1],"event clock")
        elapsed.append(timeline[-1])
        model_ms=(timeline[1]-timeline[0])+(timeline[5]-timeline[4])
        tool_ms=timeline[3]-timeline[2]
        stages.append(dict(model_requests_ms=model_ms,tool_ms=tool_ms,
                           harness_ms=max(0,timeline[-1]-model_ms-tool_ms)))
    require(len(set(ids[:3]))==3 and ids[2]==ids[3],"cross-session contamination")
    require(len({row["calls"][0]["id"] for row in turns})==4 and
            all(isinstance(row["calls"][0]["id"],str) and row["calls"][0]["id"] for row in turns),
            "missing or duplicate tool invocation")
    return dict(stages=stages,turn_ms=elapsed,turn_geomean_ms=gm(elapsed),turns_passed=4,
                backend=e["backend"],official=0,wall=summary(elapsed))


def validate_trace(rows,vocab):
    require(len(rows)==8,"expected eight rows")
    for r,x in zip(rows,plans("I1"),strict=True):
        require(integer(r["turn"])==x["turn"] and r["session"]==x["session"] and
                r["phase"]==x["phase"],"wrong trace order")
        a,b=r["prefix"],r["continuation"]
        require(type(a) is list and type(b) is list and len(a)>0 and
                2<=len(b)<=CFG["generation"]["max_new_tokens"] and
                all(type(i) is int and 0<=i<vocab for i in a+b),"invalid token trace")
    require(len({tuple(r["prefix"]) for r in rows})==8,"duplicate contexts")
    return [(len(r["prefix"]),len(r["continuation"])) for r in rows]


def replay(metrics, lengths):
    require(len(metrics["rounds"])==8==len(lengths),"replay count")
    ts,rs,errors,worst=[],[],[],[]
    for row,plan,lens in zip(metrics["rounds"],plans("I1"),lengths,strict=True):
        require(integer(row["turn"])==plan["turn"] and row["session"]==plan["session"] and
                row["phase"]==plan["phase"],"wrong replay order")
        require((integer(row["input_tokens"]),integer(row["output_tokens"],2))==tuple(lens),
                "token count mismatch")
        samples=row["samples"]
        require(len(samples)==SCORE["repeats"],"incomplete repeats")
        t=[num(s["ttft_ms"],positive=True) for s in samples]
        v=[num(s["tps"],positive=True) for s in samples]
        errors.extend(num(s["kl"]) for s in samples)
        ts.append(median(t))
        rs.append(median(v))
        worst.append(dict(ttft_ms=max(t),tps=min(v)))
    require(max(errors)<SCORE["kl_exclusive"],"KL boundary")
    require(integer(metrics["peak_bytes"])<RESOURCE["gpu_peak_exclusive"],"GPU boundary")
    return dict(ttft_ms=gm(ts),decode_tps=gm(rs),max_kl=max(errors),samples=len(errors),
                legacy_reward=math.sqrt(1000/gm(ts)*gm(rs)/10),worst=worst)


def compare(candidate,baseline):
    # This is a second score. Never overwrite the v0.2.1 device score.
    for key in ["protocol","suite_hash","workload_hash","gpu_uuid","image","model_manifest",
                "ph_version","environment","lengths"]:
        require(candidate[key]==baseline[key] and candidate[key],"incomparable "+key if key not in ("lengths",) else "different lengths")
    require(candidate["protocol"]==VERSION and candidate["ph_version"]=="0.2.22","protocol")
    for f in ("revision","protocol","freeze_sha256","source"):
        require(candidate["metrics"][f]==baseline["metrics"][f] and candidate["metrics"][f],
                "different reference "+f)
    def parse(value):
        require(value["metrics"]["protocol"]=="0.2.1" and value["suite_hash"]==fingerprint(CFG),"suite binding")
        return replay(value["metrics"],value["lengths"]),check_ph(value["ph"])
    x,xt=parse(candidate)
    y,yt=parse(baseline)
    require(xt["backend"]==yt["backend"],"mock/live mix")
    ratios=[a/b for a,b in zip(xt["turn_ms"],yt["turn_ms"],strict=True)]
    tail=[max(a["ttft_ms"]/b["ttft_ms"],b["tps"]/a["tps"])
          for a,b in zip(x["worst"],y["worst"],strict=True)]
    parts={"ttft":y["ttft_ms"]/x["ttft_ms"],"decode":x["decode_tps"]/y["decode_tps"],
           "e2e":yt["turn_geomean_ms"]/xt["turn_geomean_ms"]}
    speed=gm(parts.values())
    reasons=[]
    if max(ratios)>SCORE["max_turn_factor"]:
        reasons.append("turn_e2e_regression")
    if max(tail)>SCORE["tail_factor"]:
        reasons.append("slow_repeat_regression")
    if speed<SCORE["minimum_speedup"]:
        reasons.append("below_baseline")
    return dict(official=0,status="regressed" if reasons else "dev_pass",backend=xt["backend"],
        ph_breakdown=xt['stages'],reward=0 if reasons else speed,raw_speedup=speed,components=parts,reasons=reasons,
        worst_turn=ratios.index(max(ratios))+1,worst_request=tail.index(max(tail))+1,
        turn_ratios=ratios,tail_ratios=tail,legacy_reward=x["legacy_reward"],
        max_kl=x["max_kl"],deltas={k:feedback(x[k],y[k],k=="decode_tps")
                                   for k in ("ttft_ms","decode_tps")},
        turn_e2e=feedback(xt["turn_geomean_ms"],yt["turn_geomean_ms"],False))


def audit_resources(r, cap):
    require(r["device_count"]==1 and r["gpu_name"]==RESOURCE["gpu"] and
            r["network"]=="none" and r["root_readonly"] is True,"container isolation")
    require(r["cpu_quota"]==8 and r["memory_limit"]==RESOURCE["memory_bytes"]
            and r["swap_limit"]==0,"wrong cgroup")
    require(0<integer(r["host_peak_bytes"])<=RESOURCE["memory_bytes"],"host memory")
    require(0<integer(r["gpu_peak_bytes"])<cap,"GPU cap exceeded")
    require(integer(r["samples"],2) and num(r["max_gap_ms"],positive=True)<=RESOURCE["max_sample_gap_ms"]
            and r["monitor_complete"] is True,"sampler gap")
    require(r["foreign_compute"] is False and r["oom_kill"]==0,"shared GPU or OOM")
    return True
