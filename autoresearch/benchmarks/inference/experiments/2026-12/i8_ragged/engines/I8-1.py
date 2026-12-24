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
        from transformers import AttentionInterface
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        self.sdpa = sdpa_attention_forward
        AttentionInterface.register("engine_decode_segment", self._boundary)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.caches = {}
        self.parts = []
        self.tail = None
        self.static_pair = None
        self.selected = None
        self.warmups = 0

    @staticmethod
    def _select(logits):
        return torch.stack((torch.isfinite(logits).all().long(), logits.argmax(-1)[0]))

    def _attend(self, cache, index, part):
        module, query, key, value, scaling = part
        keys, values = cache.update(key, value, index)
        # The single query can attend to the entire prefix including itself.
        return self.sdpa(module, query, keys, values, None, dropout=0.0,
                         scaling=scaling, is_causal=False)[0]

    @staticmethod
    def _boundary(module, query, key, value, attention_mask, **kwargs):
        engine, cache = kwargs["engine_graph_context"]
        graph = engine.tail
        graph.capture_end()
        graph.replay()
        part = (module, query, key, value, kwargs.get("scaling"))
        output = engine._attend(cache, len(engine.parts), part)
        engine.parts.append((graph, part, output))
        engine.tail = torch.cuda.CUDAGraph()
        engine.tail.capture_begin()
        return output, None

    def _capture(self, pair, cache):
        self.static_pair = pair.clone()
        self.tail = torch.cuda.CUDAGraph()
        self.model.set_attn_implementation("engine_decode_segment")
        try:
            self.tail.capture_begin()
            out = self.model(input_ids=self.static_pair[0],
                             position_ids=self.static_pair[1],
                             use_cache=False, logits_to_keep=1,
                             engine_graph_context=(self, cache))
            self.selected = self._select(out.logits[:, -1])
            self.tail.capture_end()
            self.tail.replay()
        finally:
            self.model.set_attn_implementation("sdpa")
        return self.selected

    def _decode(self, pair, cache):
        if self.warmups < 3:
            logits, cache = self.forward(pair[0], None, cache)
            self.warmups += 1
            return self._select(logits), cache
        if self.tail is None:
            return self._capture(pair, cache), cache
        self.static_pair.copy_(pair)
        for index, (graph, part, buffer) in enumerate(self.parts):
            graph.replay()
            buffer.copy_(self._attend(cache, index, part))
        self.tail.replay()
        return self.selected, cache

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
        with torch.cuda.stream(self.stream):
            continuing = [self.history[r["session"]] for r in rows if r["step"] != 0]
            if continuing:
                pairs = torch.tensor([[seq[-1], len(seq) - 1] for seq in continuing],
                                     dtype=torch.long, device=self.device)
                pairs = iter(pairs.reshape(-1, 2, 1, 1).unbind(0))
            choices = torch.empty((len(rows), 2), dtype=torch.long, device=self.device)
            for i, row in enumerate(rows):
                rid = row["rid"]
                slot = row["session"]
                if row["step"] == 0:
                    seq = prompt(row, self.history)
                    self.history[slot] = seq
                    ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                    cache = None
                    for offset in range(0, len(seq), CHUNK):
                        logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
                    selected = self._select(logits)
                else:
                    cache = self.caches.pop(rid)
                    selected, cache = self._decode(next(pairs), cache)
                choices[i].copy_(selected)
                if row["step"] + 1 < row["output_tokens"]:
                    self.caches[rid] = cache
            decisions = choices.tolist()
        if not all(finite for finite, token in decisions):
            raise ValueError("nonfinite logits")
        result = []
        for row, (_, token) in zip(rows, decisions, strict=True):
            self.history[row["session"]].append(token)
            result.append(token)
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
