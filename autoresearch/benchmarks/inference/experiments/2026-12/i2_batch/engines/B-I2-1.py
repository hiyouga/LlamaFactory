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
        self.caches = {}

    def _new_cache(self):
        from transformers.cache_utils import Cache, DynamicLayer

        class SessionLayer(DynamicLayer):
            _buffer = None

            def update(self, key_states, value_states, *args, **kwargs):
                start = self.get_seq_length()
                if start == 0:
                    return super().update(key_states, value_states, *args, **kwargs)
                end = start + key_states.shape[-2]
                if end > self._capacity:
                    raise ValueError("KV capacity exceeded")
                if self._buffer is None or self._buffer.shape[-2] < self._capacity:
                    shape = (2, *key_states.shape[:-2], self._capacity, key_states.shape[-1])
                    buf = key_states.new_empty(shape)
                    buf[0, ..., :start, :].copy_(self.keys)
                    buf[1, ..., :start, :].copy_(self.values)
                    self._buffer = buf
                self.keys = self._buffer[0, ..., :end, :]
                self.values = self._buffer[1, ..., :end, :]
                self.keys[..., start:end, :].copy_(key_states)
                self.values[..., start:end, :].copy_(value_states)
                return self.keys, self.values

        return Cache(layers=[SessionLayer() for _ in range(self.model.config.num_hidden_layers)])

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
        if not rows:
            return []
        outputs = []
        for row in rows:
            slot = row["session"]
            growing = False
            if row["step"] == 0:
                seq = prompt(row, self.history)
                width = len(seq)
                if not width:
                    raise ValueError("empty prompt")
                saved = self.caches.pop(slot, None)
                start = 0
                if saved is not None and row.get("turn", 1) > 1:
                    cache, aligned = saved
                    start = min(aligned, ((width - 1) // CHUNK) * CHUNK)
                    if seq[:start] != self.history[slot][:start]:
                        start = 0
                capacity = width + row["output_tokens"] - 1
                if start:
                    cache.crop(start - cache.get_seq_length())
                    growing = capacity > cache.layers[0]._capacity
                else:
                    cache = self._new_cache()
                del saved
                for layer in cache.layers:
                    layer._capacity = capacity
                self.history[slot] = seq
                aligned = (width // CHUNK) * CHUNK
                ids = torch.tensor([seq[start:]], dtype=torch.long, device=self.device)
                for offset in range(0, ids.shape[1], CHUNK):
                    logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            else:
                cache, aligned = self.caches[slot]
                ids = torch.tensor([[self.history[slot][-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
            self.caches[slot] = (cache, aligned)
            outputs.append(logits)
            if growing:
                torch.cuda.empty_cache()
        logits = torch.cat(outputs, dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        tokens = logits.argmax(-1).tolist()
        for row, token in zip(rows, tokens, strict=True):
            self.history[row["session"]].append(token)
        return tokens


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
