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
        from transformers import DynamicCache

        class PrefixCache(DynamicCache):
            def __init__(self, config, capacity):
                super().__init__(config=config)
                self.capacity = capacity
                self._buffers = {}

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                start = self.get_seq_length(layer_idx)
                end = start + key_states.shape[-2]
                if end > self.capacity:
                    raise ValueError("KV capacity exceeded")
                if start == 0:
                    return super().update(key_states, value_states, layer_idx, *args, **kwargs)
                layer = self.layers[layer_idx]
                buf = self._buffers.get(layer_idx)
                if buf is None:
                    buf = key_states.new_empty((2, *key_states.shape[:-2], self.capacity, key_states.shape[-1]))
                    buf[0, ..., :start, :].copy_(layer.keys)
                    buf[1, ..., :start, :].copy_(layer.values)
                    self._buffers[layer_idx] = buf
                buf[0, ..., start:end, :].copy_(key_states)
                buf[1, ..., start:end, :].copy_(value_states)
                layer.keys = buf[0, ..., :end, :]
                layer.values = buf[1, ..., :end, :]
                return layer.keys, layer.values

        self._cache_type = PrefixCache
        self.model = model
        self.device = device
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache, bias_buffer=None):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        elif bias_buffer is not None and ids.shape[1] > 1:
            past = cache.get_seq_length()
            if past:
                q = ids.shape[1]
                total = past + q
                bias = bias_buffer[:q * total].view(1, 1, q, total)
                bias.fill_(float("-inf")).triu_(diagonal=past + 1)
                args["attention_mask"] = bias
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    @torch.inference_mode()
    def step(self, rows):
        # One cohort per admission step. A finished slot never participates again.
        new = [r for r in rows if r["step"] == 0]
        active = {r["rid"]: r for r in rows}
        result = {}
        if new:
            self.groups.extend(([r["rid"]], None, None) for r in new)
        keep = []
        for keys, cache, mask in self.groups:
            group = [active[k] for k in keys]
            slots = [r["session"] for r in group]
            if cache is None:
                for row, slot in zip(group, slots, strict=True):
                    self.history[slot] = prompt(row, self.history)
                width = max(len(self.history[k]) for k in slots)
                ids = torch.zeros((len(slots), width), dtype=torch.long, device=self.device)
                padded = any(len(self.history[k]) != width for k in slots)
                if padded:
                    mask = torch.zeros_like(ids)
                for i, k in enumerate(slots):
                    seq = self.history[k]
                    ids[i, -len(seq):] = torch.tensor(seq, device=self.device)
                    if padded:
                        mask[i, -len(seq):] = 1
                capacity = width + group[0]["output_tokens"] - 1
                cache = self._cache_type(self.model.config, capacity)
                bias_buffer = None
                if mask is None and width > CHUNK:
                    bias_buffer = torch.empty(CHUNK * width, dtype=self.model.dtype, device=self.device)
                for offset in range(0, width, CHUNK):
                    end = min(offset + CHUNK, width)
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache, bias_buffer)
                del bias_buffer
            else:
                ids = torch.tensor([[self.history[k][-1]] for k in slots], device=self.device)
                if mask is not None:
                    mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
                logits, cache = self.forward(ids, mask, cache)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            live = []
            for i, (r, token) in enumerate(zip(group, logits.argmax(-1).tolist(), strict=True)):
                self.history[slots[i]].append(token)
                result[r["rid"]] = token
                if r["step"] + 1 < r["output_tokens"]:
                    live.append(i)
            if live:
                if len(live) != len(keys):
                    index = torch.tensor(live, device=self.device)
                    cache.batch_select_indices(index)
                    if mask is not None:
                        mask = mask.index_select(0, index)
                keep.append(([keys[i] for i in live], cache, mask))
        self.groups = keep
        return [result[row["rid"]] for row in rows]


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
