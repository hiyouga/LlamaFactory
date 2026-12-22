import unittest
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from runner.core import (ROOT, CFG, TURNS, SCORE, read, strict, validate, verify_model,
                         plans, feedback, summary, fingerprint, sha)
from runner.i1 import check_ph, validate_trace, compare, replay, audit_resources
from runner.service import Sim, run, score, audit_directory, diff
from runner.release import example, extract, review, audit_samples
from runner.holdout import generate, check, create

PROOFS=ROOT/"proofs"
D=PROOFS/"cuda-raw"


class Fields(unittest.TestCase):
    def test_legacy_and_protocol(self):
        self.assertEqual(len((ROOT/"locks/legacy.sha256").read_text().splitlines()),22)
        self.assertEqual(len(validate()["tasks"]),6)

    def test_no_silent_changes(self):
        for group,k,v in (("generation","temperature",1),("resource","cpus",6),
                          ("scoring","kl_exclusive",0.011),("budget","agent_seconds",3700)):
            cfg=deepcopy(CFG)
            cfg[group][k]=v
            with self.assertRaises(ValueError):
                validate(cfg)

    def test_weight_pair(self):
        self.assertEqual(sum(f.endswith(".safetensors") for f in read(ROOT/"locks/model.json")["files"]),33)
        with TemporaryDirectory() as d:
            for t in ["stock","small"]:
                with self.assertRaises(ValueError):
                    verify_model(d,t)

    def test_strict_parse(self):
        for value in ('{"date":2,"date":3}',"[NaN]","-Infinity"):
            with self.assertRaises(ValueError):
                strict(value)

    def test_plans(self):
        self.assertEqual([len(plans("I"+str(i))) for i in range(6)],[1,8,1,2,2,4])
        self.assertEqual([p["jobs"][0]["input_tokens"] for p in plans("I3")],[32768,131072])
        self.assertEqual(plans("I0")[0]["jobs"],plans("I4")[1]["jobs"])
        self.assertNotEqual(fingerprint(plans("I5")),fingerprint(plans("I5",919)))

    def test_budget(self):
        self.assertTrue(feedback(2,1,True,3600)["stop"])
        self.assertIsNone(feedback(2,1,True)["budget_left"]["agent_token_cap"])
        self.assertEqual(feedback(1,2,False,best=1.5)["speedup"],2)
        with self.assertRaises(ValueError):
            feedback(1,1,True,tokens=-1)


class PH(unittest.TestCase):
    def setUp(self):
        self.e=read(PROOFS/"ph-fixture.json")

    def test_real_mcp_fixture(self):
        self.assertEqual(check_ph(self.e)["turns_passed"],4)
        self.assertFalse(check_ph(self.e)["wall"]["p99_sample_sufficient"])
        with self.assertRaises(ValueError):
            check_ph(self.e,True)

    def test_forbidden_actions(self):
        for field,value in [("name","other_tool"),("args",{"date":"2025-10-30","symbol":"NVDA"}),
                            ("result",{"volume":0}),("start_ms",99999)]:
            x=deepcopy(self.e)
            x["turns"][0]["calls"][0][field]=value
            with self.assertRaises(ValueError):
                check_ph(x)

    def test_extra_tool_and_retry(self):
        for key,value in (("model_calls",3),("calls",[]),("calls",self.e["turns"][0]["calls"]*2)):
            x=deepcopy(self.e)
            x["turns"][0][key]=value
            with self.assertRaises(ValueError):
                check_ph(x)

    def test_cross_session(self):
        self.e["turns"][3]["ph_session_id"]="wrong"
        with self.assertRaises(ValueError):
            check_ph(self.e)

    def test_event_order(self):
        self.e["turns"][0]["events"].insert(0,dict(at_ms=0,kind="unexpected"))
        with self.assertRaises(ValueError):
            check_ph(self.e)

    def test_leakage(self):
        self.e["turns"][0]["answer"]["debug"]="unexpected"
        with self.assertRaises(ValueError):
            check_ph(self.e)

    def test_public_cannot_replace_private(self):
        secret=generate()
        self.assertNotEqual(fingerprint(secret),fingerprint(generate()))
        with self.assertRaises(ValueError):
            check(self.e,secret)
        with self.assertRaises(ValueError):
            create(ROOT/"challenge.json")

    def test_synthetic_private_roundtrip(self):
        secret=generate()
        self.e["challenge"]=True
        cases=[t for c in secret["cases"] for t in c["turns"]]
        for r,t in zip(self.e["turns"],cases,strict=True):
            r["prompt"]=t["prompt"]
            r["answer"]=next(b for b in secret["bars"] if b["date"]==t["date"])
            r["raw_answer"]=__import__("json").dumps(r["answer"])
            r["calls"][0].update(result=r["answer"],untrusted_text=secret["notice"])
        self.assertEqual(check(self.e,secret)["passed"],4)
        with self.assertRaises(ValueError):
            check_ph(self.e)
        with self.assertRaises(ValueError):
            check(self.e,generate())

    def test_bound_trace(self):
        self.e["backend"]="local-http"
        for i,q in enumerate(q for r in self.e["turns"] for q in r["requests"]):
            q["trace"]={"prefix":[1,2,i],"continuation":[5,6]}
        rows=extract(self.e,8)
        self.assertEqual(len(rows),8)
        for bad in (-1,8,True,3.5):
            rows[2]["prefix"][1]=bad
            with self.assertRaises(ValueError):
                validate_trace(rows,8)

    def test_qualification_fails_closed(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                review(PROOFS,PROOFS/"ph-fixture.json",Path(d),PROOFS/"tiny.json")


class Stock(unittest.TestCase):
    def setUp(self):
        self.a=example()
        self.b=deepcopy(self.a)

    def test_sensitivity(self):
        from runner.sensitivity import regressions
        self.assertEqual(regressions(),read(PROOFS/"sensitivity.json"))
        self.assertEqual([r["reward"] for r in regressions()["cases"]],[1,0,0,0,0,0])

    def test_tiny_actual_replay(self):
        data=read(PROOFS/"tiny.json")
        self.assertEqual(data["dtype"],"torch.bfloat16")
        self.assertEqual(sum(map(len,data["audit"]["positions"])),32)
        self.assertEqual(data["report"],replay(data["metrics"],data["lengths"]))
        self.assertEqual(data["report"]["samples"],24)

    def test_recompute_reject_aggregate_trick(self):
        self.b["metrics"].update(tps=1000000,ttft_ms=0)
        self.assertEqual(compare(self.b,self.a)["reward"],1)
        self.assertEqual(compare(self.b,self.a)["official"],0)

    def test_slow_single_repeat(self):
        self.b["metrics"]["rounds"][2]["samples"][2]["ttft_ms"]=120000
        r=compare(self.b,self.a)
        self.assertIn("slow_repeat_regression",r["reasons"])
        self.assertEqual(r["reward"],0)

    def test_slow_live(self):
        self.a["ph"]["turns"][0]["turn_e2e_ms"]=1000
        self.b["ph"]["turns"][0]["turn_e2e_ms"]=60000
        r=compare(self.b,self.a)
        self.assertIn("turn_e2e_regression",r["reasons"])
        self.assertEqual(r["worst_turn"],1)
        self.assertEqual(r["reward"],0)

    def test_kl_and_numerics(self):
        for key,value in [("kl",0.01),("kl",float("nan")),("tps",0),("ttft_ms",True)]:
            self.b=deepcopy(self.a)
            self.b["metrics"]["rounds"][0]["samples"][0][key]=value
            with self.assertRaises(ValueError):
                compare(self.b,self.a)

    def test_count_and_budget(self):
        for key,value in (("samples",[]),("output_tokens",50)):
            self.b=deepcopy(self.a)
            self.b["metrics"]["rounds"][1][key]=value
            with self.assertRaises(ValueError):
                compare(self.b,self.a)

    def test_matching(self):
        for key in ("gpu_uuid","workload_hash","image","model_manifest","environment"):
            with self.assertRaises(ValueError):
                compare({**self.a,key:"changed"},self.b)

    def test_vram_exact_cap(self):
        self.b["metrics"]["peak_bytes"]=32_000_000_000
        with self.assertRaises(ValueError):
            compare(self.b,self.a)

    def test_regress(self):
        for row in self.b["metrics"]["rounds"]:
            for sample in row["samples"]:
                sample["tps"]*=0.9
        self.assertIn("below_baseline",compare(self.b,self.a)["reasons"])


class GPU(unittest.TestCase):
    def test_resource_faults(self):
        obs=read(D/"resources.json")
        self.assertEqual(sha(ROOT/"candidate/engine.py"),obs["candidate_sha256"])
        for key,value in (("foreign_compute",True),("oom_kill",1),("max_gap_ms",101),("network","bridge"),
                          ("monitor_complete",False),("swap_limit",1),("gpu_peak_bytes",6*2**30)):
            with self.assertRaises(ValueError):
                audit_resources({**obs,key:value},6*2**30)

    def test_monitor_integrity(self):
        obs=read(D/"resources.json")
        data=read(D/"samples.json")
        audit_samples(obs,data)
        data[0][1]+=64*2**30
        with self.assertRaises(ValueError):
            audit_samples(obs,data)

    def test_raw_reconstruction(self):
        self.assertEqual(audit_directory(D)["requests"],141)
        self.assertEqual(len(diff(D,D)["deltas"]),10)

    def test_static_barrier(self):
        r=run(plans("I2")[0],Sim())
        self.assertEqual(r["batch_histogram"],{4:128})
        self.assertGreater(r["requests"][4]["ready_ms"],0)

    def test_mixed_steps(self):
        for p in plans("I5"):
            r=run(p,Sim(),"shortest")
            self.assertGreater(r["mixed_prefill_decode_steps"],0)
            self.assertEqual(r["metrics"]["scheduled"],32)

    def test_no_completion_shortcut(self):
        p=plans("I5")[2]
        rows=run(p,Sim())["requests"]
        for row in rows[::2]:
            row.update(status="rejected",valid=False)
        self.assertEqual(score(p,rows)["gate"],"fail")
        self.assertEqual(score(p,rows)["success_rate"],0.5)
        with self.assertRaises(ValueError):
            score(p,rows[:-1])

    def test_shifted_and_short(self):
        p=plans("I0")[0]
        row=run(p,Sim())["requests"][0]
        for k,v in [("ready_ms",1),("arrival_ms",1000),("tokens_ms",[1]),("valid",False)]:
            with self.assertRaises(ValueError):
                score(p,[{**row,k:v}])

    def test_no_reference(self):
        b=Sim()
        b.real_weights=True
        self.assertEqual(run(plans("I0")[0],b)["metrics"]["gate"],"unverified")
        with self.assertRaises(ValueError):
            run(plans("I0")[0],b,references={"s0-t1":[-1]})

    def test_small_sample(self):
        self.assertFalse(summary(list(range(99)))["p99_sample_sufficient"])
        self.assertTrue(summary(list(range(100)))["p99_sample_sufficient"])
