"""Evaluator-only. Independent of candidate. Requires trusted PH IDs, a full model and torch."""
from pathlib import Path
import sys
import json
import os
os.environ["USE_HUB_KERNELS"]="0"
import torch
from transformers import AutoModelForMultimodalLM
from .core import CFG, OLD, SCORE, read, require, verify_model, sha, validate
from .release import extract
sys.path.insert(0,str(OLD))
from reference.freeze import freeze, Reference
from judge import divergence


@torch.inference_mode()
def uncached_audit(model,rows,frozen):
    positions=[]
    dtype=str(next(model.parameters()).dtype)
    require(dtype=="torch.bfloat16","reference dtype")
    for i,row in enumerate(rows):
        golden=torch.load(frozen/f"{i}.pt",map_location="cpu",weights_only=True)
        prefix=row["prefix"].copy()
        errors=[]
        for token,ref in zip(row["continuation"],golden,strict=True):
            ids=torch.tensor([prefix],device="cuda")
            logits=model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[0,-1].float().cpu()
            kl=divergence(ref,logits)
            require(kl<SCORE["kl_exclusive"],f"uncached mismatch request {i} position {len(errors)}")
            errors.append(kl)
            prefix.append(token)
        positions.append(errors)
    return dict(method="uncached",dtype=dtype,positions=positions,freeze_sha256=sha(frozen/"freeze.json"))


def main(folder,ph_file,target):
    validate()
    ident=verify_model(folder,"stock")
    ph=read(ph_file)
    rows=extract(ph,read(folder/"config.json")["text_config"]["vocab_size"])
    target.mkdir(parents=True,exist_ok=False)
    model=AutoModelForMultimodalLM.from_pretrained(folder,dtype=torch.bfloat16,use_safetensors=True,
        local_files_only=True,device_map="auto",attn_implementation="eager").eval()
    model.set_experts_implementation("eager")
    require("disk" not in model.hf_device_map.values(),"disk offload")
    frozen=target/"frozen"
    freeze(Reference(model),rows,frozen,"cuda","ph-export",ident["revision"],ph["version"])
    audit=uncached_audit(model,rows,frozen)
    (target/"reference-audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False))
    print(json.dumps(dict(official=0,reference=audit["freeze_sha256"],model=ident)))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
