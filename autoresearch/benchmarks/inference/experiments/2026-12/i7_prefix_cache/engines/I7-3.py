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
        self.live = {}
        self.prefill_stream = None
        self.graph_enabled = torch.device(self.device).type == "cuda"

    def new_cache(self, capacity):
        from transformers.cache_utils import Cache, DynamicLayer

        class BufferedLayer(DynamicLayer):
            def __init__(self):
                super().__init__()
                self.buffers = None

            def update(self, key_states, value_states, *args, **kwargs):
                start = self.get_seq_length()
                if self.buffers is None and start == 0:
                    return super().update(key_states, value_states, *args, **kwargs)
                count = key_states.size(-2)
                end = start + count
                if self.buffers is None or end > self.buffers[0].size(-2):
                    size = max(capacity, ((end + CHUNK - 1) // CHUNK) * CHUNK)

                    def reserve(x):
                        buf = x.new_empty((*x.shape[:-2], size, x.size(-1)))
                        buf.narrow(-2, 0, start).copy_(x)
                        return buf

                    self.buffers = reserve(self.keys), reserve(self.values)
                kb, vb = self.buffers
                kb.narrow(-2, start, count).copy_(key_states)
                vb.narrow(-2, start, count).copy_(value_states)
                self.keys = kb.narrow(-2, 0, end)
                self.values = vb.narrow(-2, 0, end)
                return self.keys, self.values

        return Cache(layers=[BufferedLayer() for _ in range(self.model.config.num_hidden_layers)])

    @staticmethod
    def trim(cache, n):
        current = cache.get_seq_length()
        if n < current:
            cache.crop(n - current)

    def prefill(self, row):
        slot = row["session"]
        seq = prompt(row, self.history)
        saved = self.prefixes.pop(slot, None)
        prefix = None
        start = 0
        if "prompt_ids" in row:
            limit = ((len(seq) - 1) // CHUNK) * CHUNK
            prefix = seq[:limit]
        else:
            self.history[slot] = seq
        if saved is not None and prefix:
            old, cache = saved
            common = min(len(old), len(prefix))
            while start < common:
                end = start + CHUNK
                if old[start:end] != prefix[start:end]:
                    break
                start = end
            self.trim(cache, start)
        else:
            cache = self.new_cache(len(seq) + row["output_tokens"])
        stream = None
        if prefix and self.graph_enabled:
            if self.prefill_stream is None:
                self.graph_enabled = all(p.is_cuda for p in self.model.parameters())
                if self.graph_enabled:
                    self.prefill_stream = torch.cuda.Stream(device=self.device)
            stream = self.prefill_stream
        if stream is not None:
            caller = torch.cuda.current_stream(self.device)
            stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            ids = torch.tensor([seq[start:]], dtype=torch.long, device=self.device)
            for chunk in ids.split(CHUNK, dim=1):
                if stream is not None and chunk.size(1) < CHUNK:
                    logits, cache = self.graph_tail(chunk, cache)
                else:
                    logits, cache = self.forward(chunk, None, cache)
        if stream is not None:
            caller.wait_stream(stream)
        return logits, cache, prefix

    def graph_tail(self, ids, cache):
        layers = cache.layers
        start = cache.get_seq_length()
        end = start + ids.size(1)
        plan = getattr(cache, "tail_graph", None)
        if plan is not None:
            offset, buffers, graph, static_ids, scores = plan
            if (offset != start or static_ids.shape != ids.shape or
                    any(layer.buffers is not buf for layer, buf in zip(layers, buffers))):
                cache.tail_graph = None
                return self.forward(ids, None, cache)
            static_ids.copy_(ids)
        else:
            buffers = tuple(layer.buffers for layer in layers)
            if any(buf is None or buf[0].size(-2) < end for buf in buffers):
                return self.forward(ids, None, cache)
            previous = [(layer.keys, layer.values) for layer in layers]
            static_ids = ids.clone()
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=self.prefill_stream):
                    scores, _ = self.forward(static_ids, None, cache)
            except RuntimeError:
                for layer, (keys, values) in zip(layers, previous):
                    layer.keys, layer.values = keys, values
                self.graph_enabled = False
                return self.forward(ids, None, cache)
            cache.tail_graph = (start, buffers, graph, static_ids, scores)
        graph.replay()
        for layer, (kb, vb) in zip(layers, buffers):
            layer.keys = kb.narrow(-2, 0, end)
            layer.values = vb.narrow(-2, 0, end)
        logits = scores.clone()
        scores.zero_()
        static_ids.zero_()
        return logits, cache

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
            slot = row["session"]
            key = (slot, row["rid"])
            if row["step"] == 0:
                logits, cache, prefix = self.prefill(row)
            else:
                cache, prefix, last = self.live.pop(key)
                ids = torch.tensor([[last]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            token = logits.argmax(-1).item()
            result.append(token)
            if prefix is None:
                self.history[slot].append(token)
            if row["step"] + 1 < row["output_tokens"]:
                self.live[key] = (cache, prefix, token)
            elif prefix:
                self.trim(cache, len(prefix))
                self.prefixes[slot] = (prefix, cache)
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
