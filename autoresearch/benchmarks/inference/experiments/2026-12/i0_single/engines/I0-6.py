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
        from transformers.cache_utils import DynamicCache

        class DecodeCache(DynamicCache):
            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                layer = self.layers[layer_idx]
                k, v = self.targets[layer_idx]
                start = layer.keys.shape[-2]
                k[..., start:, :].copy_(key_states)
                v[..., start:, :].copy_(value_states)
                layer.keys, layer.values = k, v
                return layer.keys, layer.values

        self.model = model
        self.device = device
        self._cache_type = DecodeCache
        self._stream = torch.cuda.Stream(device=device)
        self._stream.wait_stream(torch.cuda.current_stream(device))
        self._graphs = {}
        self._warmed_lengths = set()
        self._kv = None
        self._busy = False
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        with torch.cuda.stream(self._stream):
            self._release()

    def _release(self):
        if self._busy:
            self._kv.zero_()
            self._prompt_ids.zero_()
            self._token.zero_()
            self._busy = False

    def _views(self, n):
        return self._kv[..., :n, :]

    def _bind(self, cache, remaining):
        first = cache.layers[0].keys
        _, heads, n, dim = first.shape
        required = n + remaining
        if self._kv is None or self._capacity < required:
            self._graphs.clear()
            self._pool = torch.cuda.graph_pool_handle()
            self._capacity = 1 << (required - 1).bit_length()
            self._kv = first.new_empty((len(cache.layers), 2, 1, heads, self._capacity, dim))
            self._prompt_ids = torch.empty((1, self._capacity), dtype=torch.long, device=self.device)
            self._token = torch.empty((1, 1), dtype=torch.long, device=self.device)
        self._busy = True
        for layer, (k, v) in zip(cache.layers, self._views(n), strict=True):
            k.copy_(layer.keys)
            v.copy_(layer.values)
        return n

    def _greedy(self, logits):
        valid = torch.isfinite(logits).all()
        return logits.argmax(-1, keepdim=True).masked_fill_(~valid, -1)

    def _decode(self, n):
        graph = self._graphs.get(n)
        if graph is None:
            cache = self._cache_type(config=self.model.config)
            for layer, (k, v) in zip(cache.layers, self._views(n), strict=True):
                layer.keys = k
                layer.values = v
                layer.dtype = k.dtype
                layer.device = k.device
                layer.is_initialized = True
            cache.targets = self._views(n + 1)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._pool)
            try:
                logits, _ = self.forward(self._token, None, cache)
                self._token.copy_(self._greedy(logits))
            finally:
                graph.capture_end()
            self._graphs[n] = graph
        graph.replay()
        return self._token

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _prefill(self, ids):
        cache = None
        for offset in range(0, ids.shape[1], CHUNK):
            logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
        return self._greedy(logits), cache

    def _start(self, seq, remaining):
        n = len(seq)
        if (self._busy or remaining <= 0 or self._kv is None or
                n + remaining > self._capacity or n not in self._warmed_lengths):
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            result = self._prefill(ids)
            self._warmed_lengths.add(n)
            return result
        self._busy = True
        ids = self._prompt_ids[:, :n]
        ids.copy_(torch.tensor([seq], dtype=torch.long), non_blocking=True)
        key = ('prefill', n)
        graph = self._graphs.get(key)
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._pool)
            try:
                chosen, cache = self._prefill(ids)
                self._bind(cache, remaining)
                self._token.copy_(chosen)
            finally:
                graph.capture_end()
            self._graphs[key] = graph
        graph.replay()
        return self._token, n

    def _one(self, row):
        rid = row["rid"]
        slot = row["session"]
        fresh = row["step"] == 0
        remaining = row["output_tokens"] - row["step"] - 1
        state = None if fresh else self.groups.pop(rid)
        if isinstance(state, int):
            chosen = self._decode(state)
            state += 1
        elif fresh:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            chosen, state = self._start(seq, remaining)
        else:
            ids = torch.tensor([[self.history[slot][-1]]], dtype=torch.long, device=self.device)
            logits, state = self.forward(ids, None, state)
            chosen = self._greedy(logits)
            if remaining > 0 and not self._busy:
                state = self._bind(state, remaining)
                self._token.copy_(chosen)
        token = chosen.item()
        if token < 0:
            raise ValueError("nonfinite logits")
        self.history[slot].append(token)
        if remaining > 0:
            self.groups[rid] = state
        elif isinstance(state, int):
            self._release()
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self._stream):
            return [self._one(row) for row in rows]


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
