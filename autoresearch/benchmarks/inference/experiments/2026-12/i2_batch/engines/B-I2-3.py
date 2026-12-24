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

        class SlabLayer(DynamicLayer):
            def bind(self, storage, keep):
                if keep:
                    storage[..., :keep, :].copy_(self.kv_slab[..., :keep, :])
                self.kv_slab = storage
                self.device = storage.device
                self.dtype = storage.dtype
                self.keys, self.values = storage[..., :keep, :].unbind(0)
                self.is_initialized = True

            def get_seq_length(self):
                return self.keys.shape[-2] if self.is_initialized else 0

            def update(self, key_states, value_states, *args, **kwargs):
                start = self.get_seq_length()
                end = start + key_states.shape[-2]
                if end > self.kv_slab.shape[-2]:
                    shape = list(self.kv_slab.shape)
                    shape[-2] = ((end + CHUNK - 1) // CHUNK) * CHUNK
                    self.bind(self.kv_slab.new_empty(shape), start)
                self.kv_slab[0, ..., start:end, :].copy_(key_states)
                self.kv_slab[1, ..., start:end, :].copy_(value_states)
                self.keys, self.values = self.kv_slab[..., :end, :].unbind(0)
                return self.keys, self.values

        self.cache_type = DynamicCache
        self.layer_type = SlabLayer
        self.reset()

    def reserve_cache(self, cache, matched, length):
        cfg = self.model.config
        heads = cfg.num_key_value_heads
        dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        layers = cache.layers
        pages = (length + CHUNK - 1) // CHUNK
        width = max(1, len(layers) // (pages + 1))
        capacity = pages * CHUNK + max(1, CHUNK // (2 * width))
        keep = matched * CHUNK
        for offset in range(0, len(layers), width):
            group = layers[offset:offset + width]
            slab = torch.empty((len(group), 2, 1, heads, capacity, dim),
                               dtype=self.model.dtype, device=self.device)
            for layer, storage in zip(group, slab.unbind(0), strict=True):
                layer.bind(storage, keep)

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
                if not matched:
                    cache = self.new_cache()
                self.reserve_cache(cache, matched, len(seq))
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
