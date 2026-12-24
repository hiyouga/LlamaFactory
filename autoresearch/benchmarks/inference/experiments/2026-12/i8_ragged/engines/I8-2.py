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
        from transformers import AttentionInterface
        self.model = model
        self.device = device
        self.sdpa = AttentionInterface()["sdpa"]
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.graphs = []
        self.layout = None
        self.history = {}
        self.states = {}

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _pick(self, logits):
        token = logits.argmax(-1, keepdim=True)
        return token.masked_fill_(~torch.isfinite(logits).all(), -1)

    def _prefill(self, row):
        seq = prompt(row, self.history)
        self.history[row["session"]] = seq
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        cache = None
        for chunk in ids.split(CHUNK, dim=1):
            logits, cache = self.forward(chunk, None, cache)
        token = self._pick(logits)
        if row["output_tokens"] > 1:
            n = len(seq)
            capacity = n + row["output_tokens"] - 1

            def reserve(t):
                buf = t.new_empty((*t.shape[:-2], capacity, t.shape[-1]))
                buf[..., :n, :].copy_(t)
                return buf

            kv = [(reserve(layer.keys), reserve(layer.values)) for layer in cache.layers]
            proj = self.model.model.layers[0].self_attn.o_proj
            self.states[row["rid"]] = {
                "seq": seq, "kv": kv, "token": token,
                "pos": torch.tensor([n], dtype=torch.long, device=self.device),
                "context": proj.weight.new_empty((1, 1, proj.in_features)),
            }
        return token

    def _rotate(self, x, cos, sin):
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-b, a), dim=-1) * sin

    def _segment(self, i, states, carry):
        base = self.model.model
        if i == 0:
            hidden = [base.embed_tokens(s["token"]) for s in states]
            rotary = [base.rotary_emb(x, s["pos"].view(1, 1))
                      for x, s in zip(hidden, states, strict=True)]
        else:
            hidden, rotary, _ = carry
            layer = base.layers[i - 1]
            mlp = layer.mlp
            projected = [layer.self_attn.o_proj(s["context"]) for s in states]
            residual = [x + y for x, y in zip(hidden, projected, strict=True)]
            normed = [layer.post_attention_layernorm(x) for x in residual]
            gate = [mlp.gate_proj(x) for x in normed]
            up = [mlp.up_proj(x) for x in normed]
            products = [mlp.act_fn(g) * u for g, u in zip(gate, up, strict=True)]
            down = [mlp.down_proj(x) for x in products]
            hidden = [x + y for x, y in zip(residual, down, strict=True)]

        if i == len(base.layers):
            normed = [base.norm(x) for x in hidden]
            logits = [self.model.lm_head(x)[:, -1] for x in normed]
            for s, scores in zip(states, logits, strict=True):
                s["token"].copy_(self._pick(scores))
                s["pos"].add_(1)
            return [s["token"] for s in states]

        layer = base.layers[i]
        attn = layer.self_attn
        normed = [layer.input_layernorm(x) for x in hidden]
        queries = [attn.q_proj(x) for x in normed]
        keys = [attn.k_proj(x) for x in normed]
        values = [attn.v_proj(x) for x in normed]
        shape = (1, 1, -1, attn.head_dim)
        for j, s in enumerate(states):
            q = attn.q_norm(queries[j].view(shape)).transpose(1, 2)
            k = attn.k_norm(keys[j].view(shape)).transpose(1, 2)
            v = values[j].view(shape).transpose(1, 2)
            cos, sin = rotary[j]
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            queries[j] = self._rotate(q, cos, sin)
            k = self._rotate(k, cos, sin)
            kbuf, vbuf = s["kv"][i]
            kbuf.index_copy_(2, s["pos"], k)
            vbuf.index_copy_(2, s["pos"], v)
        return hidden, rotary, queries

    def _decode(self, keys):
        states = [self.states[k] for k in keys]
        lengths = [len(s["seq"]) for s in states]
        warm = keys != self.layout
        if warm:
            self.graphs = []
            self.layout = keys
        layers = self.model.model.layers
        carry = None
        for i in range(len(layers) + 1):
            if warm:
                carry = self._segment(i, states, carry)
            else:
                if i == len(self.graphs):
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        output = self._segment(i, states, carry)
                    finally:
                        graph.capture_end()
                    self.graphs.append((graph, output))
                graph, carry = self.graphs[i]
                graph.replay()
            if i == len(layers):
                return carry
            attn = layers[i].self_attn
            for s, n, q in zip(states, lengths, carry[2], strict=True):
                k, v = s["kv"][i]
                context, _ = self.sdpa(
                    attn, q, k[:, :, :n, :], v[:, :, :n, :],
                    attention_mask=None, dropout=0.0,
                    scaling=attn.scaling, is_causal=False)
                s["context"].copy_(context.reshape(1, 1, -1))

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        with torch.cuda.stream(self.stream):
            result = {}
            keys = tuple(r["rid"] for r in rows if r["step"] != 0)
            for row in rows:
                if row["step"] == 0:
                    result[row["rid"]] = self._prefill(row)
            if keys:
                result.update(zip(keys, self._decode(keys), strict=True))
            tokens = torch.cat([result[r["rid"]] for r in rows]).flatten().tolist()
            if any(t < 0 for t in tokens):
                raise ValueError("nonfinite logits")
            for row, token in zip(rows, tokens, strict=True):
                self.history[row["session"]].append(token)
                if row["step"] + 1 >= row["output_tokens"]:
                    self.graphs = []
                    self.layout = None
                    self.states.pop(row["rid"], None)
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
