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
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        self._sdpa = sdpa_attention_forward
        self._token = torch.empty((1, 1), dtype=torch.long, device=device)
        self._position = torch.empty_like(self._token)
        self._invalid = torch.full_like(self._token, -1)
        self._qk_weights = []
        with torch.inference_mode():
            for layer in model.model.layers:
                a = layer.self_attn
                if (a.q_proj.bias is not None or a.k_proj.bias is not None or
                        a.q_norm.variance_epsilon != a.k_norm.variance_epsilon):
                    self._qk_weights.append(None)
                else:
                    self._qk_weights.append(torch.cat((
                        a.q_norm.weight.expand(a.q_proj.out_features // a.head_dim, -1),
                        a.k_norm.weight.expand(a.k_proj.out_features // a.head_dim, -1)
                    ), dim=0))
        self._stream = torch.cuda.Stream(device=device)
        self._stream.wait_stream(torch.cuda.current_stream(device))
        self._kv = None
        self._graphs = {}
        self._warmed = False
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        self._busy = False
        if self._kv is not None:
            with torch.cuda.stream(self._stream):
                self._kv.zero_()
                self._token.zero_()
                self._position.zero_()

    def _bind(self, cache, length, capacity):
        first = cache.layers[0].keys
        if self._kv is None or self._kv.shape[1] < capacity:
            self._graphs.clear()
            self._pool = torch.cuda.graph_pool_handle()
            self._kv = first.new_empty((len(cache.layers), capacity, 2, first.shape[1], first.shape[-1]))
        for i, layer in enumerate(cache.layers):
            self._kv[i, :length, 0].copy_(layer.keys[0].transpose(0, 1))
            self._kv[i, :length, 1].copy_(layer.values[0].transpose(0, 1))

    def _select(self, logits):
        valid = torch.isfinite(logits).all()
        best = logits.argmax(-1, keepdim=True)
        torch.where(valid, best, self._invalid, out=self._token)

    @staticmethod
    def _rotate(x, coefficients):
        half = coefficients.shape[-1]
        products = x.reshape(-1, 1, 2, half) * coefficients
        return (products[:, :, 0, :] + products[:, :, 1, :]).reshape_as(x)

    def _decode(self, length):
        base = self.model.model
        hidden = base.embed_tokens(self._token)
        self._position.fill_(length)
        cos, sin = base.rotary_emb(hidden, self._position)
        half = cos.shape[-1] // 2
        c = cos.reshape(2, half)
        s = sin.reshape(2, half)
        coefficients = torch.stack((c[0], -s[0], s[1], c[1])).view(1, 2, 2, half)
        for i, layer in enumerate(base.layers):
            residual = hidden
            x = layer.input_layernorm(hidden)
            a = layer.self_attn
            shape = (1, 1, -1, a.head_dim)
            weights = self._qk_weights[i]
            if weights is None:
                q = a.q_norm(a.q_proj(x).view(shape))
                k = a.k_norm(a.k_proj(x).view(shape))
                q = self._rotate(q, coefficients).transpose(1, 2)
                k = self._rotate(k, coefficients)
            else:
                nq = a.q_proj.out_features
                nk = a.k_proj.out_features
                pair = x.new_empty((nq + nk,))
                row = x.view(1, -1)
                torch.mm(row, a.q_proj.weight.t(), out=pair[:nq].view(1, nq))
                torch.mm(row, a.k_proj.weight.t(), out=pair[nq:].view(1, nk))
                u = pair.view(shape).float()
                variance = u.pow(2).mean(-1, keepdim=True)
                normalized = (u * torch.rsqrt(variance + a.q_norm.variance_epsilon)).to(pair.dtype)
                rotated = self._rotate(weights * normalized, coefficients).reshape(-1)
                q = rotated[:nq].view(shape).transpose(1, 2)
                k = rotated[nq:].view(shape)
            v = a.v_proj(x).view(shape)
            buf = self._kv[i]
            torch.stack((k[0, 0], v[0, 0]), dim=0, out=buf[length])
            keys = buf[:length + 1, 0].unsqueeze(0).transpose(1, 2)
            values = buf[:length + 1, 1].unsqueeze(0).transpose(1, 2)
            attention, _ = self._sdpa(a, q, keys, values, attention_mask=None,
                                      dropout=0.0, scaling=a.scaling, is_causal=False)
            hidden = residual + a.o_proj(attention.reshape(1, 1, -1).contiguous())
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
        logits = self.model.lm_head(base.norm(hidden))[:, -1]
        self._select(logits)

    def _advance(self, length):
        if not self._warmed:
            self._decode(length)
            self._warmed = True
            return
        graph = self._graphs.get(length)
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._pool)
            try:
                self._decode(length)
            finally:
                graph.capture_end()
            self._graphs[length] = graph
        graph.replay()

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
        live = row["step"] + 1 < row["output_tokens"]
        if row["step"] == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            if live and not self._busy:
                self._bind(cache, len(seq), len(seq) + row["output_tokens"] - 1)
                self._select(logits)
                cache = None
        else:
            seq = self.history[slot]
            cache = self.groups.pop(rid)
            if cache is None:
                self._advance(len(seq) - 1)
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
        if cache is None:
            token = self._token.item()
            if token < 0:
                raise ValueError("nonfinite logits")
            self._busy = live
        else:
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            token = logits.argmax(-1).item()
        seq.append(token)
        if live:
            self.groups[rid] = cache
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
