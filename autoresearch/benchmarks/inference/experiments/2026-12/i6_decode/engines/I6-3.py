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
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.spare = None
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    class Decoder:
        def __init__(self, model, cache, required):
            self.model = model
            self.layers = model.model.layers
            self.capacity = ((required + CHUNK - 1) // CHUNK) * CHUNK
            sample = cache.layers[0].keys
            batch, heads, _, dim = sample.shape
            self.bank = sample.new_empty((len(self.layers), 2, batch, heads, self.capacity, dim))
            self.kv = [pair.unbind(0) for pair in self.bank.unbind(0)]
            self.position = torch.empty((1,), dtype=torch.long, device=sample.device)
            self.decision = self.position.new_empty((2,))
            self.ids = self.decision[:1].view(1, 1)
            self.context = sample.new_empty((1, 1, self.layers[0].self_attn.q_proj.out_features))
            self.scales = [layer.self_attn.scaling for layer in self.layers]
            self.graphs = []
            self.warm = 3

        @staticmethod
        def select(logits, decision):
            decision[-1].copy_(torch.isfinite(logits).all())
            decision[:-1].copy_(logits.argmax(-1))

        def prepare(self, cache, length):
            self.position.fill_(length)
            for (keys, values), layer in zip(self.kv, cache.layers, strict=True):
                keys.narrow(2, 0, length).copy_(layer.keys)
                values.narrow(2, 0, length).copy_(layer.values)

        @staticmethod
        def rotate(x, cos, sin):
            a, b = x.chunk(2, dim=-1)
            return x * cos + torch.cat((-b, a), dim=-1) * sin

        def segment(self, i, carry):
            if i == 0:
                x = self.model.model.embed_tokens(self.ids)
                cos, sin = self.model.model.rotary_emb(x, self.position.view(1, 1))
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            else:
                x, cos, sin = carry
                previous = self.layers[i - 1]
                x = x + previous.self_attn.o_proj(self.context)
                x = x + previous.mlp(previous.post_attention_layernorm(x))
            if i == len(self.layers):
                logits = self.model.lm_head(self.model.model.norm(x))[:, -1]
                self.select(logits, self.decision)
                self.position.add_(1)
                return self.decision
            layer = self.layers[i]
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            shape = (1, 1, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            v = attn.v_proj(h).view(shape).transpose(1, 2)
            q = self.rotate(q, cos, sin)
            k = self.rotate(k, cos, sin)
            keys, values = self.kv[i]
            keys.index_copy_(2, self.position, k)
            values.index_copy_(2, self.position, v)
            return q, (x, cos, sin)

        def decode(self, end):
            carry = None
            for i in range(len(self.layers) + 1):
                if self.warm:
                    out = self.segment(i, carry)
                else:
                    if i == len(self.graphs):
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin()
                        try:
                            out = self.segment(i, carry)
                        finally:
                            graph.capture_end()
                        self.graphs.append((graph, out))
                    graph, out = self.graphs[i]
                    graph.replay()
                if i == len(self.layers):
                    if self.warm:
                        self.warm -= 1
                    return out
                q, carry = out
                keys, values = self.kv[i]
                z = torch.nn.functional.scaled_dot_product_attention(
                    q, keys.narrow(2, 0, end), values.narrow(2, 0, end),
                    dropout_p=0.0, is_causal=False, scale=self.scales[i],
                    enable_gqa=True)
                self.context.copy_(z.transpose(1, 2).reshape_as(self.context))

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self.stream):
            return self.run_rows(rows)

    def run_rows(self, rows):
        # Independent serial requests preserve single-request BF16 arithmetic.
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
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
                if group[0]["output_tokens"] > 1:
                    required = width + group[0]["output_tokens"] - 1
                    decoder = self.spare
                    self.spare = None
                    if decoder is None or decoder.capacity < required:
                        decoder = self.Decoder(self.model, cache, required)
                    decoder.prepare(cache, width)
                    cache = decoder
                    decision = decoder.decision
                else:
                    decision = ids.new_empty((len(slots) + 1,))
                self.Decoder.select(logits, decision)
            else:
                decision = cache.decode(len(self.history[slots[0]]))
            *tokens, finite = decision.tolist()
            if not finite:
                raise ValueError("nonfinite logits")
            live = []
            for i, (r, token) in enumerate(zip(group, tokens, strict=True)):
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
            elif isinstance(cache, self.Decoder):
                cache.bank.zero_()
                self.spare = cache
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
