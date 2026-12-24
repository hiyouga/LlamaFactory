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
    @torch.inference_mode()
    def __init__(self, model, device="cuda"):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        self.model = model
        self.device = device
        self._sdpa = sdpa_attention_forward
        self._stream = torch.cuda.Stream(device=device)
        self._graphs = {}
        self._warmed = False
        self._kv = None
        self._reply = torch.empty(2, dtype=torch.long, device=device)
        self._other = torch.empty_like(self._reply)
        self._weights = []
        for layer in model.model.layers:
            a = layer.self_attn
            nq = a.q_proj.out_features // a.head_dim
            nk = a.k_proj.out_features // a.head_dim
            self._weights.append(torch.cat((a.q_norm.weight.expand(nq, -1),
                                            a.k_norm.weight.expand(nk, -1)), dim=0))
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        self._busy = False
        self._reply.zero_()
        self._other.zero_()
        if self._kv is not None:
            self._kv.zero_()

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _load_cache(self, cache, length, capacity):
        layers = cache.layers
        key = layers[0].keys
        if self._kv is None or self._kv.size(-2) < capacity:
            self._graphs.clear()
            self._kv = key.new_empty((len(layers), 2, *key.shape[:-2],
                                      capacity, key.size(-1)))
        for bank, layer in zip(self._kv, layers, strict=True):
            bank[0, ..., :length, :].copy_(layer.keys)
            bank[1, ..., :length, :].copy_(layer.values)

    def _select(self, logits, reply):
        reply[1].copy_(torch.isfinite(logits).all())
        torch.argmax(logits, dim=-1, out=reply[:1])

    def _decode(self, pos):
        base = self.model.model
        h = base.embed_tokens(self._reply[:1].view(1, 1))
        positions = torch.arange(pos, pos + 1, device=h.device, dtype=torch.long).view(1, 1)
        cos, sin = base.rotary_emb(h, positions)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        end = pos + 1
        for i, layer in enumerate(base.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            d = a.head_dim
            q = a.q_proj(x).view(1, 1, -1, d)
            k = a.k_proj(x).view(1, 1, -1, d)
            v = a.v_proj(x).view(1, 1, -1, d).transpose(1, 2)
            nq = q.size(2)

            # Share elementwise kernels while retaining both original reduction shapes.
            f = torch.cat((q, k), dim=2).float()
            square = f.pow(2)
            variance = f.new_empty((*f.shape[:-1], 1))
            torch.mean(square[:, :, :nq], dim=-1, keepdim=True, out=variance[:, :, :nq])
            torch.mean(square[:, :, nq:], dim=-1, keepdim=True, out=variance[:, :, nq:])
            norm = f * torch.rsqrt(variance + a.q_norm.variance_epsilon)
            z = (self._weights[i] * norm.to(q.dtype)).transpose(1, 2)
            half = d // 2
            rotated = torch.cat((-z[..., half:], z[..., :half]), dim=-1)
            qk = z * cos + rotated * sin
            query = qk[:, :nq]
            keys, values = self._kv[i].unbind(0)
            keys[:, :, pos:end].copy_(qk[:, nq:])
            values[:, :, pos:end].copy_(v)

            # The single query can attend to exactly the populated causal prefix.
            attn, _ = self._sdpa(a, query, keys[:, :, :end], values[:, :, :end],
                                 attention_mask=None, dropout=0.0,
                                 scaling=a.scaling, is_causal=False)
            h = h + a.o_proj(attn.reshape(1, 1, -1).contiguous())
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        logits = self.model.lm_head(base.norm(h))[:, -1]
        self._select(logits, self._reply)

    def _advance(self, pos):
        graph = self._graphs.get(pos)
        if graph is None:
            current = torch.cuda.current_stream(self.device)
            self._stream.wait_stream(current)
            with torch.cuda.stream(self._stream):
                if not self._warmed:
                    self._decode(pos)
                    self._warmed = True
                else:
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        self._decode(pos)
                    finally:
                        graph.capture_end()
                    self._graphs[pos] = graph
            current.wait_stream(self._stream)
        if graph is not None:
            graph.replay()

    @torch.inference_mode()
    def step(self, rows):
        result = []
        for row in rows:
            rid = row["rid"]
            slot = row["session"]
            live = row["step"] + 1 < row["output_tokens"]
            logits = None
            if row["step"] == 0:
                seq = prompt(row, self.history)
                ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                cache = None
                for offset in range(0, len(seq), CHUNK):
                    logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
                if live and not self._busy:
                    self._load_cache(cache, len(seq), len(seq) + row["output_tokens"] - 1)
                    self._busy = True
                    cache = None
            else:
                seq, cache = self.groups.pop(rid)
                if cache is None:
                    self._advance(len(seq) - 1)
                else:
                    ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                    logits, cache = self.forward(ids, None, cache)
            reply = self._reply if cache is None else self._other
            if logits is not None:
                self._select(logits, reply)
            token, finite = reply.tolist()
            if not finite:
                raise ValueError("nonfinite logits")
            seq.append(token)
            self.history[slot] = seq
            result.append(token)
            if live:
                self.groups[rid] = (seq, cache)
            elif cache is None:
                self._busy = False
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
