"""Evaluator-only, serial independent output oracle for the non-stock profiles."""
import argparse
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from .core import ROOT, plans, sha, fingerprint, require, validate, verify_model


@torch.inference_mode()
def solve(model,work):
    answers={}
    histories={}
    for job in work["jobs"]:
        k=job["session"]
        prev=histories[k] if job["turn"]>1 else []
        count=job["input_tokens"]-len(prev)
        require(count>0,"invalid history")
        gen=torch.Generator().manual_seed(job["seed"]+1000003*job["turn"])
        prompt=prev+torch.randint(100,20000,(count,),generator=gen).tolist()
        x=torch.tensor([prompt],device="cuda")
        emitted=[]
        cache=None
        for _ in range(job["output_tokens"]):
            out=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
            cache=out.past_key_values
            scores=out.logits[0,-1]
            require(bool(torch.isfinite(scores).all()),"invalid reference logits")
            x=scores.argmax().reshape(1,1)
            emitted.append(int(x.item()))
        histories[k]=prompt+emitted
        answers[job["rid"]]=emitted
        del cache,out
    return dict(model_manifest=sha(ROOT/"locks/small.json"),plan_hash=fingerprint(work),
                kind="independent_cached_bf16",answers=answers)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("task",choices=["I0","I2","I3","I4","I5"])
    arg.add_argument("variant",type=int)
    arg.add_argument("model",type=Path)
    arg.add_argument("out",type=Path)
    args=arg.parse_args()
    validate()
    require(0<=args.variant<len(plans(args.task)),"invalid variant")
    verify_model(args.model,"small")
    model=AutoModelForCausalLM.from_pretrained(
        args.model,dtype=torch.bfloat16,attn_implementation="sdpa",use_safetensors=True,
        local_files_only=True,device_map="auto").eval()
    result=solve(model,plans(args.task)[args.variant])
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
