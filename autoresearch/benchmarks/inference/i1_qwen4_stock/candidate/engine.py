"""Service entry. stdin/stdout JSON Lines. No verifier, logs, keys or reference mounts."""
import sys
import json
import torch

kind = sys.argv[1]
if kind not in ("toy","small"):
    raise ValueError(kind)
if torch.cuda.device_count()!=1:
    raise RuntimeError("one GPU required")

state={}
if kind=="small":
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, use_safetensors=True, device_map="auto",
        dtype=torch.bfloat16, attn_implementation="sdpa",
        max_memory={0: int(sys.argv[2]),"cpu":"148GiB"}).eval()
    if "disk" in getattr(model,"hf_device_map",{}).values():
        raise RuntimeError("disk offload forbidden")


@torch.inference_mode()
def batch(rows):
    keys=[x["session"] for x in rows]
    if kind=="toy":
        # Pairs of opposite values cancel. A deterministic reduction exercises real
        # variable-length CUDA batches, with one recurrent state per session.
        width=max((x["input_tokens"] for x in rows if x["step"]==0),default=1)
        ix=torch.arange(width,device="cuda",dtype=torch.long)
        size=torch.tensor([x["input_tokens"] if x["step"]==0 else 0 for x in rows],device="cuda")
        signal=torch.where(ix[None,:]<size[:,None],1-2*(ix%2),0).sum(-1)
        prior=torch.stack([state[k] if r["step"] else
            torch.tensor(r["seed"]+r["turn"]+r["input_tokens"],device="cuda")
            for k,r in zip(keys,rows,strict=True)])
        y=(prior+signal)%97
        for i,k in enumerate(keys):
            state[k]=y[i]+1
        return y.tolist()
    # Functional BF16 baseline. Recomputes the causal prefix per step. Full-length
    # cells must be feasibility-tested before freezing a comparative leaderboard.
    for k,r in zip(keys,rows,strict=True):
        if r["step"]==0:
            prev=state.get(k,[]) if r["turn"]>1 else []
            length=r["input_tokens"]-len(prev)
            if length<=0:
                raise ValueError("non-growing turn")
            gen=torch.Generator().manual_seed(r["seed"]+r["turn"]*1000003)
            state[k]=prev+torch.randint(100,20000,(length,),generator=gen).tolist()
    n=max(len(state[k]) for k in keys)
    ids=torch.zeros(len(keys),n,device="cuda",dtype=torch.long)
    for i,k in enumerate(keys):
        ids[i,-len(state[k]):]=torch.tensor(state[k],device="cuda")
    mask=ids.ne(0).long()
    # Generated token 0 is legal, so construct the mask from lengths.
    mask=(torch.arange(n,device="cuda")[None,:] >=
          torch.tensor([n-len(state[k]) for k in keys],device="cuda")[:,None]).long()
    pos=(mask.cumsum(-1)-1).clamp(min=0)
    logits=model(input_ids=ids,attention_mask=mask,position_ids=pos,
                 use_cache=False,logits_to_keep=1).logits
    if not torch.isfinite(logits).all():
        raise ValueError("nonfinite logits")
    result=logits[:,-1,:].argmax(-1).tolist()
    for k,tok in zip(keys,result,strict=True):
        state[k].append(tok)
    return result


def emit(value):
    print(json.dumps(value,allow_nan=False),flush=True)


emit({"ready":kind,"devices":torch.cuda.device_count(),"torch":str(torch.__version__)})
for raw in sys.stdin:
    msg=json.loads(raw)
    if msg=="close":
        emit({"reserved":torch.cuda.max_memory_reserved()})
        break
    if msg=="reset":
        state.clear()
        emit(True)
    else:
        emit(batch(msg))
