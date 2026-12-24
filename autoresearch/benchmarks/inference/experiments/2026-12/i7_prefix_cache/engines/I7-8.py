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
        from transformers import AttentionInterface, DynamicCache
        from transformers.masking_utils import AttentionMaskInterface

        native_sdpa = AttentionInterface()["sdpa"]

        def grouped_sdpa(module, query, key, value, attention_mask=None,
                         dropout=0.0, scaling=None, **kwargs):
            b, h, m, d = query.shape
            heads = key.shape[1]
            if (b != 1 or m <= 1 or key.shape[2] <= m or heads == h
                    or h % heads or attention_mask is None
                    or attention_mask.ndim != 4 or attention_mask.shape[:2] != (1, 1)
                    or dropout != 0.0):
                return native_sdpa(module, query, key, value, attention_mask,
                                   dropout=dropout, scaling=scaling, **kwargs)
            groups = h // heads
            q = query[0].unflatten(0, (heads, groups))
            k = key.transpose(0, 1).expand(-1, groups, -1, -1)
            v = value.transpose(0, 1).expand(-1, groups, -1, -1)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask, dropout_p=0.0,
                is_causal=False, scale=scaling)
            return out.permute(2, 0, 1, 3).contiguous().view(1, m, h, d), None

        AttentionInterface.register("prefix_grouped_sdpa", grouped_sdpa)
        AttentionMaskInterface.register("prefix_grouped_sdpa", AttentionMaskInterface()["sdpa"])
        model.set_attn_implementation("prefix_grouped_sdpa")

        class Buffer(DynamicCache):
            def __init__(self, config, dtype, width, capacity, session):
                super().__init__(config=config)
                self.width = width
                self.capacity = capacity
                self.session = session
                self.prefix = []
                self.begin = 0
                self.end = 0
                dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
                buf = torch.empty((config.num_hidden_layers, 2, 1,
                                   config.num_key_value_heads, capacity, dim),
                                  dtype=dtype, device=device)
                self.kv = [pair.unbind(0) for pair in buf.unbind(0)]
                self.positions = torch.arange(capacity, device=device).unsqueeze(0)
                self.inputs = torch.empty((1, CHUNK), dtype=torch.long, device=device)
                self.graphs = {}
                self.pool = None

            def get_seq_length(self, layer_idx=0, **kwargs):
                return self.begin

            def get_mask_sizes(self, *args, **kwargs):
                return self.end, 0

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                k, v = self.kv[layer_idx]
                k[:, :, self.begin:self.end].copy_(key_states)
                v[:, :, self.begin:self.end].copy_(value_states)
                if self.begin == 0:
                    return key_states, value_states
                return k[:, :, :self.end], v[:, :, :self.end]

        self.Buffer = Buffer
        self.model = model
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.active = {}
        self.idle = None

    def forward(self, ids, mask, cache):
        out = self.model(input_ids=ids, attention_mask=mask,
                         position_ids=cache.positions[:, cache.begin:cache.end],
                         past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1], out.past_key_values

    def _block(self, cache, ids, offset):
        n = ids.shape[1]
        cache.begin = offset
        cache.end = offset + n
        if offset == 0 or n == 1:
            return self.forward(ids, None, cache)[0]
        key = (offset, n)
        record = cache.graphs.get(key)
        if record is None:
            pos = cache.positions
            future = pos[:, :cache.end] > pos[:, offset:cache.end].transpose(0, 1)
            mask = torch.zeros((1, 1, n, cache.end), dtype=cache.kv[0][0].dtype,
                               device=self.device)
            mask.masked_fill_(future, float("-inf"))
            if offset < 2 * CHUNK:
                return self.forward(ids, mask, cache)[0]
            fixed = cache.inputs[:, :n]
            fixed.copy_(ids)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=cache.pool)
            logits, _ = self.forward(fixed, mask, cache)
            graph.capture_end()
            if cache.pool is None:
                cache.pool = graph.pool()
            cache.graphs[key] = (graph, logits, mask)
        else:
            graph, logits, mask = record
            cache.inputs[:, :n].copy_(ids)
        graph.replay()
        return logits

    def _prefill(self, row):
        session = row["session"]
        seq = prompt(row, self.history)
        implicit = "prompt_ids" not in row
        if implicit:
            self.history[session] = seq
        else:
            self.history.pop(session, None)
        width = len(seq)
        capacity = width + row["output_tokens"]
        cache = self.idle
        self.idle = None
        if (cache is None or cache.session != session or row.get("turn") == 1
                or cache.width != width or cache.capacity < capacity):
            cache = self.Buffer(self.model.config, self.model.dtype, width, capacity, session)
        limit = ((width - 1) // CHUNK) * CHUNK
        start = 0
        while start < limit and start + CHUNK <= len(cache.prefix):
            end = start + CHUNK
            if cache.prefix[start:end] != seq[start:end]:
                break
            start = end
        cache.begin = cache.end = start
        cache.prefix = cache.prefix[:start]
        ids = torch.tensor(seq[start:], dtype=torch.long, device=self.device).unsqueeze(0)
        for offset in range(start, width, CHUNK):
            i = offset - start
            logits = self._block(cache, ids[:, i:i + CHUNK], offset)
        cache.prefix = seq[:limit]
        return logits, cache, implicit

    def _one(self, row):
        rid = row["rid"]
        if row["step"] == 0:
            logits, cache, implicit = self._prefill(row)
        else:
            cache, previous, implicit = self.active.pop(rid)
            ids = torch.tensor([[previous]], dtype=torch.long, device=self.device)
            logits = self._block(cache, ids, cache.end)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        token = logits.argmax(-1).item()
        if implicit:
            self.history[row["session"]].append(token)
        if row["step"] + 1 < row["output_tokens"]:
            self.active[rid] = (cache, token, implicit)
        else:
            cache.begin = cache.end = len(cache.prefix)
            self.idle = cache
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self.stream):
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
