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
        self.groups = {}
        self.plan = None
        self.compute = torch.cuda.Stream(device=self.device)
        self.kv_stream = torch.cuda.Stream(device=self.device)
        self.compute.wait_stream(torch.cuda.current_stream(self.device))

    def _allocate(self, session, width):
        core = self.model.model
        dtype = core.embed_tokens.weight.dtype
        kv = []
        for layer in core.layers:
            attn = layer.self_attn
            dim = attn.head_dim
            heads = attn.k_proj.out_features // dim
            pair = torch.empty((2, 1, heads, width, dim), device=self.device, dtype=dtype)
            kv.append(pair.unbind(0))
        return dict(session=session, owner=None, prefix=[], kv=kv,
                    ids=torch.empty((1, width), device=self.device, dtype=torch.long),
                    positions=torch.arange(width, device=self.device).unsqueeze(0),
                    tail=torch.empty((1, 1, core.config.hidden_size), device=self.device, dtype=dtype),
                    graphs={}, pool=torch.cuda.graph_pool_handle())

    @staticmethod
    def _rotate(x, cos, sin):
        left, right = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-right, left), dim=-1) * sin

    def _prefill_mlp(self, mlp, x):
        if x.shape[1] >= CHUNK:
            return mlp(x)
        self.kv_stream.wait_stream(self.compute)
        gate = mlp.gate_proj(x)
        with torch.cuda.stream(self.kv_stream):
            up = mlp.up_proj(x)
        gate = mlp.act_fn(gate)
        self.compute.wait_stream(self.kv_stream)
        return mlp.down_proj(gate * up)

    def _block(self, plan, start, end, bias):
        import torch.nn.functional as F
        core = self.model.model
        length = end - start
        hidden = core.embed_tokens(plan['ids'][:, start:end])
        cos, sin = core.rotary_emb(hidden, plan['positions'][:, start:end])
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for layer, (keys, values) in zip(core.layers, plan['kv'], strict=True):
            attn = layer.self_attn
            shape = (1, length, -1, attn.head_dim)
            x = layer.input_layernorm(hidden)
            self.kv_stream.wait_stream(self.compute)
            with torch.cuda.stream(self.kv_stream):
                k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
                v = attn.v_proj(x).view(shape).transpose(1, 2)
                keys[:, :, start:end].copy_(self._rotate(k, cos, sin))
                values[:, :, start:end].copy_(v)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            q = self._rotate(q, cos, sin)
            self.compute.wait_stream(self.kv_stream)
            if bias is None:
                y = F.scaled_dot_product_attention(
                    q, keys[:, :, :end].contiguous(), values[:, :, :end].contiguous(),
                    is_causal=length > 1, scale=attn.scaling,
                    enable_gqa=q.shape[1] != keys.shape[1])
                y = y.transpose(1, 2).contiguous().view(1, length, -1)
            else:
                heads = keys.shape[1]
                groups = q.shape[1] // heads
                query = q[0].unflatten(0, (heads, groups))
                key = keys[0, :, :end].unsqueeze(1).expand(-1, groups, -1, -1)
                value = values[0, :, :end].unsqueeze(1).expand(-1, groups, -1, -1)
                y = F.scaled_dot_product_attention(query, key, value, attn_mask=bias,
                                                   is_causal=False, scale=attn.scaling)
                y = y.permute(2, 0, 1, 3).contiguous().view(1, length, -1)
            hidden = hidden + attn.o_proj(y)
            hidden = hidden + self._prefill_mlp(layer.mlp, layer.post_attention_layernorm(hidden))
        plan['tail'].copy_(core.norm(hidden)[:, -1:])

    def _prefill(self, row, seq):
        width = len(seq)
        session = row['session']
        plan = self.plan
        if (plan is None or plan['session'] != session or plan['ids'].shape[1] != width
                or plan['owner'] in self.groups):
            self.plan = None
            plan = None
            plan = self._allocate(session, width)
            self.plan = plan
        limit = ((width - 1) // CHUNK) * CHUNK
        start = 0
        if row.get('turn') != 1:
            while start + CHUNK <= min(limit, len(plan['prefix'])):
                stop = start + CHUNK
                if seq[start:stop] != plan['prefix'][start:stop]:
                    break
                start = stop
        plan['prefix'] = plan['prefix'][:start]
        plan['ids'][:, start:].copy_(torch.tensor([seq[start:]], device=self.device, dtype=torch.long))
        for offset in range(start, width, CHUNK):
            end = min(offset + CHUNK, width)
            if offset in plan['graphs']:
                graph, bias = plan['graphs'][offset]
                graph.replay()
            else:
                bias = None
                if offset and end - offset > 1:
                    bias = torch.full((end - offset, end), -torch.inf,
                                      device=self.device, dtype=plan['tail'].dtype)
                    bias.triu_(diagonal=offset + 1)
                if offset < 2 * CHUNK:
                    self._block(plan, offset, end, bias)
                else:
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=plan['pool'])
                    self._block(plan, offset, end, bias)
                    graph.capture_end()
                    plan['graphs'][offset] = (graph, bias)
                    graph.replay()
            logits = self.model.lm_head(plan['tail'])[:, -1]
        plan['prefix'] = seq[:limit]
        plan['owner'] = row['rid']
        return logits, plan['kv']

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
        from transformers import DynamicCache
        result = []
        with torch.cuda.stream(self.compute):
            for row in rows:
                rid = row['rid']
                session = row['session']
                if row['step'] == 0:
                    seq = prompt(row, self.history)
                    history = None if 'prompt_ids' in row else seq
                    logits, kv = self._prefill(row, seq)
                    cache = None
                else:
                    previous, cache, kv, history = self.groups.pop(rid)
                    if cache is None:
                        cache = DynamicCache(config=self.model.config)
                        for index, (key, value) in enumerate(kv):
                            cache.update(key, value, index)
                        kv = None
                    ids = torch.tensor([[previous]], device=self.device, dtype=torch.long)
                    logits, cache = self.forward(ids, None, cache)
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                token = logits.argmax(-1).item()
                result.append(token)
                if history is not None:
                    history.append(token)
                    self.history[session] = history
                if row['step'] + 1 < row['output_tokens']:
                    self.groups[rid] = (token, cache, kv, history)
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
