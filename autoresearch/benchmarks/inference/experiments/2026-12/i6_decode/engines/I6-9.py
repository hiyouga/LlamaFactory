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
        self._base = model.model
        self._stream = torch.cuda.Stream(device=device)
        self._aux = torch.cuda.Stream(device=device)
        self._stream.wait_stream(torch.cuda.current_stream(device))
        self._capacity = 0
        self._graphs = []
        self._warm = 0
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        self._busy = False
        if self._capacity:
            with torch.cuda.stream(self._stream):
                for buf in (self._kv, self._qkv, self._out, self._ids, self._pos):
                    buf.zero_()
                if self._warm:
                    self._x.zero_()
                    self._rot.zero_()

    def _allocate(self, needed):
        layers = self._base.layers
        a = layers[0].self_attn
        d = a.head_dim
        nq = a.q_proj.out_features // d
        nk = a.k_proj.out_features // d
        w = a.q_proj.weight
        self._capacity = ((needed + CHUNK - 1) // CHUNK) * CHUNK
        self._gqa = nq != nk
        self._ids = torch.empty((1, 1), dtype=torch.long, device=w.device)
        self._pos = torch.empty(1, dtype=torch.long, device=w.device)
        self._qkv = w.new_empty((nq + 2 * nk, d))
        self._qk = self._qkv[:nq + nk]
        self._q = self._qkv[:nq].view(1, -1)
        self._k = self._qkv[nq:nq + nk].view(1, -1)
        self._v = self._qkv[nq + nk:].view(1, -1)
        self._query = self._q.view(1, nq, 1, d)
        self._pair = self._qkv[nq:].view(2, 1, nk, 1, d)
        self._halves = self._qk.view(nq + nk, 2, d // 2)
        self._out = w.new_empty((1, w.shape[1]))
        self._kv = w.new_empty((len(layers), 2, 1, nk, self._capacity, d))
        self._gain = []
        self._attention = []
        for layer, kv in zip(layers, self._kv.unbind(0), strict=True):
            a = layer.self_attn
            self._gain.append(torch.cat((a.q_norm.weight.expand(nq, -1),
                                         a.k_norm.weight.expand(nk, -1)), dim=0))
            self._attention.append((kv[0], kv[1], a.o_proj.weight.t(), a.scaling))

    def _bind(self, cache, length, needed, choice):
        if not self._capacity:
            self._allocate(needed)
        for src, (k, v, _, _) in zip(cache.layers, self._attention, strict=True):
            k.narrow(2, 0, length).copy_(src.keys)
            v.narrow(2, 0, length).copy_(src.values)
        self._ids.copy_(choice)
        self._pos.fill_(length)
        self._busy = True

    def _pick(self, logits):
        return torch.where(torch.isfinite(logits).all(),
                           logits.argmax(-1, keepdim=True), -1)

    def _segment(self, i):
        layers = self._base.layers
        if i == 0:
            self._x = self._base.embed_tokens(self._ids)
            cos, sin = self._base.rotary_emb(self._x, self._pos.view(1, 1))
            c0, c1 = cos.reshape(2, -1).unbind(0)
            s0, s1 = sin.reshape(2, -1).unbind(0)
            self._rot = torch.stack((c0, s1, -s0, c1)).view(2, 2, -1)
        else:
            prev = layers[i - 1]
            self._x.add_(self._out)
            mlp = prev.mlp
            post = prev.post_attention_layernorm(self._x)
            self._aux.wait_stream(self._stream)
            gate = mlp.gate_proj(post)
            with torch.cuda.stream(self._aux):
                up = mlp.up_proj(post)
            gate = mlp.act_fn(gate)
            self._stream.wait_stream(self._aux)
            self._x.add_(mlp.down_proj(gate * up))
        if i == len(layers):
            logits = self.model.lm_head(self._base.norm(self._x))[:, -1]
            self._ids.copy_(self._pick(logits))
            self._pos.add_(1)
            return
        layer = layers[i]
        a = layer.self_attn
        h = layer.input_layernorm(self._x).view(1, -1)
        self._aux.wait_stream(self._stream)
        with torch.cuda.stream(self._aux):
            torch.mm(h, a.k_proj.weight.t(), out=self._k)
        torch.mm(h, a.q_proj.weight.t(), out=self._q)
        self._stream.wait_stream(self._aux)
        with torch.cuda.stream(self._aux):
            torch.mm(h, a.v_proj.weight.t(), out=self._v)
        f = self._qk.float()
        inv = torch.rsqrt(f.square().mean(-1, keepdim=True) + self.model.config.rms_norm_eps)
        norm = (f * inv).to(self._qk.dtype) * self._gain[i]
        products = norm.view(norm.shape[0], 2, 1, -1) * self._rot
        torch.add(products[:, 0], products[:, 1], out=self._halves)
        self._stream.wait_stream(self._aux)
        self._kv[i].index_copy_(3, self._pos, self._pair)

    def _decode(self, length):
        ready = bool(self._graphs)
        record = not ready and self._warm >= 3
        count = len(self._attention)
        for i in range(count + 1):
            if ready:
                self._graphs[i].replay()
            elif record:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                try:
                    self._segment(i)
                finally:
                    graph.capture_end()
                self._graphs.append(graph)
                graph.replay()
            else:
                self._segment(i)
            if i < count:
                k, v, weight, scale = self._attention[i]
                attended = torch.nn.functional.scaled_dot_product_attention(
                    self._query, k.narrow(2, 0, length), v.narrow(2, 0, length),
                    dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=self._gqa)
                torch.mm(attended.reshape(1, -1), weight, out=self._out)
        if not ready:
            self._warm += 1
        return self._ids.item()

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _one(self, row):
        rid = row["rid"]
        slot = row["session"]
        more = row["step"] + 1 < row["output_tokens"]
        if row["step"] == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            length = len(seq)
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, length, CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            choice = self._pick(logits)
            needed = length + row["output_tokens"] - 1
            if more and not self._busy and (not self._capacity or needed <= self._capacity):
                self._bind(cache, length, needed, choice)
                cache = None
            token = choice.item()
        else:
            seq = self.history[slot]
            cache = self.groups.pop(rid)
            if cache is None:
                token = self._decode(len(seq))
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
                token = self._pick(logits).item()
        if token < 0:
            raise ValueError("nonfinite logits")
        seq.append(token)
        if more:
            self.groups[rid] = cache
        elif cache is None:
            self._busy = False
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
