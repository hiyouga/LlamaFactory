"""B-only I9 BF16 oracle. Never mounted into either submission process."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def tokenize(tokenizer, prompt):
    letters = [tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"]
    if any(len(x) != 1 for x in letters):
        raise ValueError("routing option is not one token")
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
        return_dict=False,
    )
    return dict(ids=ids, choices=[x[0] for x in letters])


@torch.inference_mode()
def forward(model, msg, device="cuda"):
    inputs = torch.as_tensor(msg["ids"], dtype=torch.long, device=device).unsqueeze(0)
    scores = model(inputs, use_cache=False, logits_to_keep=1).logits[0, -1, :]
    return dict(tag=msg["tag"], logits=[float(x) for x in scores[msg["choices"]].tolist()])


def main():
    if sys.argv[1] != "small" or sys.argv[3] != "bf16" or torch.cuda.device_count() != 1:
        raise RuntimeError("invalid reference worker")
    tokenizer = AutoTokenizer.from_pretrained("/weights", local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")
    emit(dict(ready="small", devices=1, torch=str(torch.__version__)))
    for line in sys.stdin:
        msg = json.loads(line)
        if msg == "close":
            emit(dict(reserved=torch.cuda.max_memory_reserved()))
            break
        if msg["op"] == "tokenize":
            emit(tokenize(tokenizer, msg["prompt"]))
        elif msg["op"] == "route":
            emit(forward(model, msg))
        else:
            raise ValueError("unknown operation")


if __name__ == "__main__":
    main()
