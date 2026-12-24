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
        self.capacity = 0
        self.graphs = []
        self.warm = 0
        self.invalid = torch.full((1,), -1, dtype=torch.long, device=device)
        self.stream = None
        if (torch.device(device).type == 'cuda' and
                all(p.is_cuda for p in model.parameters()) and
                not getattr(model.config, 'attention_bias', False)):
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = {}
        self.busy = False

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _allocate(self, needed):
        self.body = self.model.model
        self.layers = self.body.layers
        self.capacity = ((needed + CHUNK - 1) // CHUNK) * CHUNK
        self.eps = self.model.config.rms_norm_eps
        a = self.layers[0].self_attn
        d = a.head_dim
        nq = a.q_proj.out_features // d
        nk = a.k_proj.out_features // d
        h = a.q_proj.in_features
        self.half = d // 2
        self.gqa = nq != nk
        dtype = a.q_proj.weight.dtype

        def alloc(*shape):
            return torch.empty(shape, dtype=dtype, device=self.device)

        self.zero32 = torch.zeros((1,), dtype=torch.float32, device=self.device)
        self.token = torch.empty((1, 1), dtype=torch.long, device=self.device)
        self.pos = torch.empty((1,), dtype=torch.long, device=self.device)
        self.hidden = alloc(1, 1, h)
        self.attn_out = alloc(1, 1, h)
        self.out_flat = self.attn_out.view(1, h)
        self.rot = alloc(2, 2, self.half)
        self.qkv = alloc(nq + 2 * nk, d)
        q, k, v = self.qkv.split((nq, nk, nk), dim=0)
        self.q_flat = q.view(1, -1)
        self.k_flat = k.view(1, -1)
        self.v_flat = v.view(1, -1)
        self.query = q.view(1, nq, 1, d)
        self.qk = self.qkv[:nq + nk]
        self.kv_source = self.qkv[nq:].view(2, 1, nk, 1, d)
        self.stores = []
        self.attention = []
        self.qk_weights = []
        for layer in self.layers:
            a = layer.self_attn
            store = alloc(2, 1, nk, self.capacity, d)
            self.stores.append(store)
            self.attention.append((store[0], store[1], a.o_proj.weight.t(), a.scaling))
            self.qk_weights.append(torch.cat((a.q_norm.weight.expand(nq, d),
                                              a.k_norm.weight.expand(nk, d)), dim=0))

    def _bind(self, cache, length, token):
        for store, layer in zip(self.stores, cache.layers, strict=True):
            store[0, :, :, :length, :].copy_(layer.keys)
            store[1, :, :, :length, :].copy_(layer.values)
        self.pos.fill_(length)
        self.token.fill_(token)
        self.busy = True

    def _rms(self, x, weight):
        # A dimensioned FP32 operand promotes both BF16 factors before squaring.
        square = torch.addcmul(self.zero32, x, x)
        variance = square.mean(dim=-1, keepdim=True)
        inv = torch.rsqrt(variance + self.eps)
        rounded = torch.empty_like(x)
        torch.mul(x, inv, out=rounded)
        return weight * rounded

    def _pick(self, logits):
        return torch.where(torch.isfinite(logits).all(), logits.argmax(dim=-1), self.invalid)

    def _segment(self, i):
        if i == 0:
            self.hidden.copy_(self.body.embed_tokens(self.token))
            cos, sin = self.body.rotary_emb(self.hidden, self.pos.view(1, 1))
            c0, c1 = cos.reshape(2, self.half).unbind(0)
            s0, s1 = sin.reshape(2, self.half).unbind(0)
            torch.stack((c0, s1, -s0, c1), dim=0, out=self.rot.view(4, self.half))
        else:
            prev = self.layers[i - 1]
            self.hidden.add_(self.attn_out)
            mlp_in = self._rms(self.hidden, prev.post_attention_layernorm.weight)
            self.hidden.add_(prev.mlp(mlp_in))
        if i == len(self.layers):
            final = self._rms(self.hidden, self.body.norm.weight)
            self.token.copy_(self._pick(self.model.lm_head(final)))
            self.pos.add_(1)
            return
        layer = self.layers[i]
        a = layer.self_attn
        x = self._rms(self.hidden, layer.input_layernorm.weight).view(1, -1)
        torch.mm(x, a.q_proj.weight.t(), out=self.q_flat)
        torch.mm(x, a.k_proj.weight.t(), out=self.k_flat)
        torch.mm(x, a.v_proj.weight.t(), out=self.v_flat)
        normalized = self._rms(self.qk, self.qk_weights[i])
        products = normalized.view(-1, 2, 1, self.half) * self.rot
        torch.add(products[:, 0], products[:, 1], out=self.qk.view(-1, 2, self.half))
        self.stores[i].index_copy_(3, self.pos, self.kv_source)

    def _capture(self):
        pool = torch.cuda.graph_pool_handle()
        for i in range(len(self.layers) + 1):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)
            try:
                self._segment(i)
            finally:
                graph.capture_end()
            self.graphs.append(graph)

    def _decode(self, length):
        if not self.graphs and self.warm >= 3:
            self._capture()
        graphs = self.graphs
        sdpa = torch.nn.functional.scaled_dot_product_attention
        for i, (key, value, out_weight, scale) in enumerate(self.attention):
            if graphs:
                graphs[i].replay()
            else:
                self._segment(i)
            attended = sdpa(self.query, key[:, :, :length, :], value[:, :, :length, :],
                            dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=self.gqa)
            torch.mm(attended.reshape(1, -1), out_weight, out=self.out_flat)
        if graphs:
            graphs[-1].replay()
        else:
            self._segment(len(self.layers))
            self.warm += 1
        return self.token.item()

    def _one(self, row):
        rid = row['rid']
        slot = row['session']
        first = row['step'] == 0
        live = row['step'] + 1 < row['output_tokens']
        if first:
            seq = prompt(row, self.history)
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            token = self._pick(logits).item()
        else:
            seq, cache = self.groups.pop(rid)
            if cache is None:
                token = self._decode(len(seq))
                self.busy = live
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
                token = self._pick(logits).item()
        if token < 0:
            raise ValueError('nonfinite logits')
        if first and live and not self.busy and self.stream is not None:
            needed = len(seq) + row['output_tokens'] - 1
            if not self.capacity:
                self._allocate(needed)
            if needed <= self.capacity:
                self._bind(cache, len(seq), token)
                cache = None
        seq.append(token)
        self.history[slot] = seq
        if live:
            self.groups[rid] = (seq, cache)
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
