"""Single-file independent starting point for the v0.4 service tasks."""
import json
import sys

import torch
from transformers import AutoModelForCausalLM

CHUNK = 1024


def prompt(row, history):
    def draw(seed, count):
        gen = torch.Generator().manual_seed(seed)
        return torch.randint(100, 20000, (count,), generator=gen).tolist()

    if "prompt_ids" in row:
        if len(row["prompt_ids"]) != row["input_tokens"]:
            raise ValueError("short document")
        return list(row["prompt_ids"])
    previous = history[row["session"]] if row["turn"] > 1 else []
    return previous + draw(row["seed"] + 1000003 * row["turn"], row["input_tokens"] - len(previous))


class Engine:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
        self.reset()

    def reset(self):
        self.history = {}
        self.prefixes = {}
        self.active = {}

    def _trim(self, cache, length):
        current = cache.get_seq_length()
        if length < current:
            cache.crop(length - current)

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    @torch.inference_mode()
    def step(self, rows):
        result = []
        for row in rows:
            rid = row["rid"]
            slot = row["session"]
            if row["step"] == 0:
                seq = prompt(row, self.history)
                turn = row["turn"]
                saved = self.prefixes.pop(slot, None)
                cache = None
                start = 0
                document = None
                if "prompt_ids" in row:
                    limit = ((len(seq) - 1) // CHUNK) * CHUNK
                    document = seq[:limit]
                    if saved is not None and saved[0] + 1 == turn:
                        _, previous, previous_cache = saved
                        for offset in range(0, min(limit, len(previous)), CHUNK):
                            end = offset + CHUNK
                            if previous[offset:end] != document[offset:end]:
                                break
                            start = end
                        if start:
                            cache = previous_cache
                            self._trim(cache, start)
                else:
                    self.history[slot] = seq
                ids = torch.tensor([seq[start:]], dtype=torch.long, device=self.device)
                for block in ids.split(CHUNK, dim=1):
                    logits, cache = self.forward(block, None, cache)
            else:
                cache, last, document, turn = self.active.pop(rid)
                ids = torch.tensor([[last]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            token = logits.argmax(-1).item()
            result.append(token)
            if document is None:
                self.history[slot].append(token)
            if row["step"] + 1 < row["output_tokens"]:
                self.active[rid] = (cache, token, document, turn)
            elif document:
                self._trim(cache, len(document))
                self.prefixes[slot] = (turn, document, cache)
        return result


def main():
    if sys.argv[1] != "small" or torch.cuda.device_count() != 1:
        raise RuntimeError("one GPU required, small backend only")
    # Reserve space for CUDA, KV and the layer being transferred on the I4 caps.
    budget = int(sys.argv[2])
    model = AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, use_safetensors=True, trust_remote_code=False,
        device_map="auto" if budget < 8 * 2**30 else {"": 0},
        max_memory={0: budget, "cpu": "148GiB"}, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    if "disk" in getattr(model, "hf_device_map", {}).values():
        raise RuntimeError("disk offload forbidden")
    engine = Engine(model)
    print(json.dumps(dict(ready="small", devices=1, torch=str(torch.__version__))), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        if msg == "reset":
            engine.reset()
            value = True
        elif msg == "close":
            print(json.dumps({"reserved": torch.cuda.max_memory_reserved()}), flush=True)
            return
        else:
            value = engine.step(msg)
        print(json.dumps(value, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
