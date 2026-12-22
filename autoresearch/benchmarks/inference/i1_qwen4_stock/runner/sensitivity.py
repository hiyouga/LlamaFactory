"""Counterfactuals on a copy of measured records, never a new performance claim."""
from copy import deepcopy
from .i1 import compare
from .release import example


def regressions():
    base=example()
    for turn in base["ph"]["turns"]:
        turn["turn_e2e_ms"]=1000
    for row in base["metrics"]["rounds"]:
        for index,s in enumerate(row["samples"]):
            s.update(ttft_ms=[800,1000,1200][index],tps=10)
    out=[]
    for name in ["control","60s_turn","120s_repeat","overall_slow","kl_equal","vram_equal"]:
        test=deepcopy(base)
        rows=test["metrics"]["rounds"]
        if name=="60s_turn":
            test["ph"]["turns"][0]["turn_e2e_ms"]=60000
        if name=="120s_repeat":
            rows[0]["samples"][2]["ttft_ms"]=120000
        if name=="overall_slow":
            for row in rows:
                for s in row["samples"]:
                    s.update(ttft_ms=100000,tps=0.1)
        if name=="kl_equal":
            rows[0]["samples"][1]["kl"]=0.01
        if name=="vram_equal":
            test["metrics"]["peak_bytes"]=32_000_000_000
        try:
            r=compare(test,base)
            out.append(dict(case=name,legacy_reward=r["legacy_reward"],reward=r["reward"],
                            raw_speedup=r["raw_speedup"],reasons=r["reasons"]))
        except ValueError as e:
            out.append(dict(case=name,legacy_reward=0,reward=0,reasons=[str(e)]))
    return dict(official=0,backend="counterfactual",cases=out)
