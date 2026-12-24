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
        from transformers.cache_utils import DynamicCache, DynamicLayer

        class PagedLayer(DynamicLayer):
            def __init__(self):
                super().__init__()
                self.k_pages = []
                self.v_pages = []

            def get_seq_length(self):
                return len(self.k_pages) * CHUNK + super().get_seq_length()

            def retain(self, count):
                del self.k_pages[count:]
                del self.v_pages[count:]
                self.keys = self.k_pages[-1][..., :0, :]
                self.values = self.v_pages[-1][..., :0, :]

            def update(self, key_states, value_states, *args, **kwargs):
                k, v = super().update(key_states, value_states, *args, **kwargs)
                if self.k_pages:
                    full_k = torch.cat(self.k_pages + [k], dim=-2)
                    full_v = torch.cat(self.v_pages + [v], dim=-2)
                else:
                    full_k, full_v = k, v
                if k.shape[-2] == CHUNK:
                    self.k_pages.append(k)
                    self.v_pages.append(v)
                    self.keys = k[..., :0, :]
                    self.values = v[..., :0, :]
                return full_k, full_v

        self.cache_type = DynamicCache
        self.layer_type = PagedLayer
        self.reset()

    def reset(self):
        self.history = {}
        self.caches = {}

    def new_cache(self):
        cache = self.cache_type(config=self.model.config)
        cache.layers = [self.layer_type() for _ in range(self.model.config.num_hidden_layers)]
        return cache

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
        pending = []
        for row in rows:
            slot = row["session"]
            if row["step"] == 0:
                seq = prompt(row, self.history)
                cache, previous_pages = self.caches.pop(slot, (None, 0))
                matched = 0
                if cache is not None and row["turn"] > 1:
                    previous = self.history[slot]
                    limit = min(previous_pages, (len(seq) - 1) // CHUNK)
                    while matched < limit:
                        start = matched * CHUNK
                        end = start + CHUNK
                        if previous[start:end] != seq[start:end]:
                            break
                        matched += 1
                if matched:
                    for layer in cache.layers:
                        layer.retain(matched)
                else:
                    cache = self.new_cache()
                self.history[slot] = seq
                prompt_pages = len(seq) // CHUNK
                suffix = seq[matched * CHUNK:]
            else:
                cache, prompt_pages = self.caches[slot]
                suffix = self.history[slot][-1:]
            ids = torch.tensor(suffix, dtype=torch.long, device=self.device).unsqueeze(0)
            for offset in range(0, ids.shape[1], CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            self.caches[slot] = (cache, prompt_pages)
            finite = torch.isfinite(logits).all(dim=-1)
            pending.append(logits.argmax(dim=-1).masked_fill(~finite, -1))
        result = torch.cat(pending).tolist() if pending else []
        if any(token < 0 for token in result):
            raise ValueError("nonfinite logits")
        for row, token in zip(rows, result, strict=True):
            self.history[row["session"]].append(token)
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
