"""Trusted serial BF16 reference. Executed in its own fresh offline container."""
import json
import sys
import torch
from transformers import AutoModelForCausalLM


def render(job, history):
    rng = torch.Generator(device="cpu")
    n = job["input_tokens"]
    if "prompt_ids" in job:
        return list(job["prompt_ids"])
    prefix = [] if job["turn"] == 1 else history[job["session"]]
    rng.manual_seed(1000003 * job["turn"] + job["seed"])
    if len(prefix) >= n:
        raise ValueError("invalid prefix")
    return prefix + torch.randint(low=100, high=20000, size=(n - len(prefix),), generator=rng).tolist()


@torch.inference_mode()
def generate(model, job, history, device="cuda", chunk=1024):
    text = render(job, history)
    if len(text) + job["output_tokens"] > model.config.max_position_embeddings:
        raise ValueError("reference context exceeds model capacity")
    prefill = torch.tensor([text], device=device)
    current = None
    for part in prefill.split(chunk, dim=1):
        current = model(input_ids=part, use_cache=True, logits_to_keep=1,
                        past_key_values=None if current is None else current.past_key_values)
    result = []
    for i in range(job["output_tokens"]):
        scores = current.logits[0, -1]
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("nonfinite BF16 reference")
        token = scores.argmax()
        result.append(int(token))
        if i + 1 < job["output_tokens"]:
            current = model(input_ids=token.view(1, 1), past_key_values=current.past_key_values,
                            use_cache=True, logits_to_keep=1)
    history[job["session"]] = text + result
    return result


def main():
    if torch.cuda.device_count() != 1 or sys.argv[1] != "small":
        raise RuntimeError("expected a single CUDA device")
    model = AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, use_safetensors=True, trust_remote_code=False,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    print(json.dumps(dict(ready="small", devices=1, torch=str(torch.__version__))), flush=True)
    history = {}
    for data in sys.stdin:
        job = json.loads(data)
        if job == "close":
            print(json.dumps({"reserved": torch.cuda.max_memory_reserved()}), flush=True)
            return
        print(json.dumps(generate(model, job, history)), flush=True)


if __name__ == "__main__":
    main()
