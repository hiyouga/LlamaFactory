"""Common contract, plans, input verification. No GPU or third-party imports."""
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "legacy/autoresearch"
DATA = OLD / "benchmarks/inference/i1_qwen4_stock"
TASK = OLD / "benchmarks/harbor/i1-qwen4-stock"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def strict(text):
    def pairs(kv):
        result = dict(kv)
        require(len(result) == len(kv), "duplicate JSON key")
        return result
    def bad(value):
        raise ValueError("not finite: " + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=bad)


def read(path):
    return strict(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def num(v, lo=0, *, positive=False):
    require(type(v) in (int, float) and math.isfinite(v)
            and (v > lo if positive else v >= lo), "invalid number or units")
    return v


def integer(v, lo=1):
    require(type(v) is int and v >= lo, "invalid integer")
    return v


def pct(xs, p):
    require(xs and 0 < p <= 100, "undefined percentile")
    return sorted(xs)[math.ceil(len(xs) * p / 100) - 1]


def summary(values):
    return {"count": len(values), "max": max(values, default=None),
            **{f"p{p}": pct(values, p) if values else None for p in (50, 95, 99)},
            "p99_sample_sufficient": len(values) >= CFG["scoring"]["percentile_min_count"]}


CFG = read(ROOT / "spec/suite.json")
VERSION = CFG["version"]
TASKS = {t["id"]: t for t in CFG["tasks"]}
CASES, BARS = [read(DATA / name) for name in ("cases.json", "bars.json")]
MARKET = {b["date"]: b for b in BARS}
TURNS = [(c["session"], i, t) for c in CASES for i,t in enumerate(c["turns"],1)]
RESOURCE = CFG["resource"]
SCORE = CFG["scoring"]


def validate(c=CFG):
    require(c["version"] == "0.3.0", "protocol")
    require(c["model"]["revision"] == read(ROOT / "locks/model.json")["revision"]
            and c["model"]["repo"] == "Qwen/Qwen4-35B-A3B", "stock model revision")
    small=read(ROOT/"locks/small.json")
    require(small["repo"]=="Qwen/Qwen3-4B-Instruct-2507" and
            small["revision"]=="cdbee75f17c01a7cc42f958dc650907174af0554","small revision")
    integer(c["seed"], 0)
    require(c["generation"]["greedy"] is True and c["generation"]["temperature"] == 0
            and c["generation"]["truncation"] is False
            and c["generation"]["reasoning_effort"] == "off"
            and c["generation"]["preserve_thinking"] is False, "generation")
    integer(c["generation"]["max_new_tokens"], 2)
    require(c["resource"] == dict(gpu="NVIDIA GeForce RTX 5090",gpu_count=1,cpus=8,
            memory_bytes=192*2**30,swap_bytes=0,network="none",gpu_peak_exclusive=32000000000,
            monitor_interval_ms=10,max_sample_gap_ms=100), "resource contract")
    s=c["scoring"]
    require((s["warmup"],s["repeats"],s["kl_exclusive"])==(1,3,0.01),"replay protocol")
    for k in ["tail_factor","max_turn_factor","minimum_speedup","timeout_ms","percentile_min_count"]:
        num(s[k], positive=True)
    for k in ("agent_seconds","verify_seconds"):
        integer(c["budget"][k])
    for k in ("agent_token_cap","cny_cap"):
        if c["budget"][k] is not None:
            num(c["budget"][k],positive=True)
    require([x["id"] for x in c["tasks"]] == [f"I{i}" for i in range(6)], "suite IDs")
    kinds=["single","ph","static","long","low","continuous"]
    for t,k in zip(c["tasks"], kinds, strict=True):
        require(t["kind"]==k and t["model"]==("stock" if k=="ph" else "small"),"task type")
        for f in ["batch","users","turns"]:
            integer(t[f])
        if k=="ph":
            require((t["batch"],t["users"],t["turns"],t["input"],t["output"])==(1,3,4,[],None),"PH")
            continue
        require(t["input"] and integer(t["output"],2)<=c["generation"]["max_new_tokens"],"length")
        for n in t["input"]:
            require(integer(n)+t["output"]<=262144,"context")
        if k=="static":
            require(t["users"]==t["batch"]>1 and t["turns"]>1,"static batch")
        elif k=="continuous":
            require(t["batch"]>1 and t["rates"]==["steady","burst"] and
                    t["max_inflight"]==[8,32] and t["users"]>=32,"continuous batch")
            integer(t["window_ms"])
            num(t["min_class_pass"],positive=True)
            require(t["min_class_pass"]<=1,"fairness")
            for label in ("short","long"):
                for f in ("ttft","tpot","e2e"):
                    num(t["slo"][label][f],positive=True)
        elif k=="low":
            require(t["gpu_caps"]==[8*2**30,6*2**30],"low caps")
    require(fingerprint(c)==(ROOT/"locks/config.sha256").read_text().strip(),"unapproved spec")
    for line in (ROOT/"locks/legacy.sha256").read_text().splitlines():
        digest, name = line.split("  ",1)
        require(sha(OLD/name)==digest,"legacy modified: "+name)
    return {"protocol":VERSION,"tasks":list(TASKS),"spec_sha256":sha(ROOT/"spec/suite.json"),
            "fixture_hashes":{f:sha(DATA/f) for f in ["cases.json","market.py","bars.json"]}}


def verify_model(directory, kind):
    manifest=read(ROOT/("locks/model.json" if kind=="stock" else "locks/small.json"))
    root=Path(directory).resolve(strict=True)
    total=0
    require(not any(p.is_symlink() or p.suffix in (".py",".bin",".pt",".pkl") for p in root.rglob("*")),
            "unexpected model executable, symlink, or alternate weight")
    require({p.name for p in root.glob("*.safetensors")} ==
            {p for p in manifest["files"] if p.endswith(".safetensors")},"unmatched shard set")
    for name,meta in manifest["files"].items():
        p=root/name
        require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root)
                and p.stat().st_size==meta["size"],"missing or wrong size: "+name)
        total+=meta["size"]
        if "sha256" in meta:
            require(sha(p)==meta["sha256"],"weight hash: "+name)
        else:
            raw=p.read_bytes()
            # Git object identifier supplied by the model repository for small config files.
            require(hashlib.sha1(b"blob %d\0"%len(raw)+raw).hexdigest()==meta["git_blob_sha1"],
                    "metadata hash: "+name)
    return dict(repo=manifest["repo"],revision=manifest["revision"],bytes=total,manifest=fingerprint(manifest))


def plans(task, seed=None):
    t=TASKS[task]
    seed=CFG["seed"] if seed is None else integer(seed,0)
    if task=="I1":
        return [dict(id=task,phase=phase,session=s,turn=n,prompt=r["prompt"])
                for s,n,r in TURNS for phase in ("tool_call","answer")]
    caps=t.get("gpu_caps",[RESOURCE["gpu_peak_exclusive"]])
    variants=[]
    for cap in caps:
        for rate in t.get("rates",["fixed"]):
            for slots in t.get("max_inflight",[t["batch"]]):
                lengths=t["input"] if task=="I3" else [None]
                for length in lengths:
                    jobs=[]
                    for turn in range(t["turns"]):
                        for i in range(t["users"]):
                            n=length or t["input"][(i+turn)%len(t["input"])]
                            if task=="I2":
                                n=t["input"][min(turn,len(t["input"])-1)]
                            j=len(jobs)
                            at=0
                            if rate=="steady":
                                at=i*t["window_ms"]/t["users"]
                            if rate=="burst":
                                at=(i//16)*t["window_ms"]/2 + (i%16)//4*12
                            jobs.append(dict(rid=f"s{i}-t{turn+1}",session=i,turn=turn+1,
                                arrival_ms=at,input_tokens=n,output_tokens=t["output"],seed=seed+i,
                                bucket="short" if n<8192 else "long"))
                    variants.append(dict(id=task,kind=t["kind"],rate=rate,inflight=slots,
                        batch=t["batch"],gpu_peak_exclusive=cap,window_ms=t.get("window_ms"),
                        jobs=jobs))
    return variants


def feedback(trial, baseline, higher, elapsed=0, tokens=0, cny=0, best=None):
    num(trial,positive=True)
    num(baseline,positive=True)
    num(elapsed)
    num(tokens)
    num(cny)
    if best is not None:
        num(best,positive=True)
    b=CFG["budget"]
    left={}
    for k,x in (("agent_seconds",elapsed),("agent_token_cap",tokens),("cny_cap",cny)):
        left[k]=None if b[k] is None else b[k]-num(x)
    return dict(current=trial,baseline=baseline,best_qualified=best,
        speedup=trial/baseline if higher else baseline/trial,
        change_pct=(trial/baseline-1)*100,direction="max" if higher else "min",
        budget_left=left,stop=any(v is not None and v<=0 for v in left.values()))
