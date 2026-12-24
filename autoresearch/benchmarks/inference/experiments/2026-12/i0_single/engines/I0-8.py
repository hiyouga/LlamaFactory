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
        self.kv = None
        self.graphs = {}
        self.warmed = False
        self.busy = False
        self.reset()

    def _release(self):
        self.kv.zero_()
        self.token.zero_()
        self.position.zero_()
        self.busy = False

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        if self.busy:
            with torch.cuda.stream(self.stream):
                self._release()

    def _bind(self, cache, length, capacity, token):
        layers = cache.layers
        base = layers[0].keys
        if self.kv is None or self.kv.shape[-2] < capacity:
            self.graphs.clear()
            self.kv = None
            self.pool = torch.cuda.graph_pool_handle()
            self.kv = base.new_empty((len(layers), 2, *base.shape[:-2], capacity, base.shape[-1]))
            self.token = torch.empty_like(token)
            self.position = torch.empty_like(token)
            self.zero32 = torch.zeros((1,), dtype=torch.float32, device=self.device)
        for i, layer in enumerate(layers):
            self.kv[i, 0, ..., :length, :].copy_(layer.keys)
            self.kv[i, 1, ..., :length, :].copy_(layer.values)
        self.token.copy_(token)
        self.busy = True

    def _norm(self, x, norm):
        # A non-scalar FP32 operand promotes both BF16 inputs before multiplication.
        squares = torch.addcmul(self.zero32, x, x)
        variance = squares.mean(-1, keepdim=True)
        scale = torch.rsqrt(variance + norm.variance_epsilon)
        rounded = torch.empty_like(x)
        torch.mul(x, scale, out=rounded)
        return norm.weight * rounded

    def _select(self, logits):
        finite = torch.isfinite(logits).all()
        return logits.argmax(-1, keepdim=True).masked_fill_(~finite, -1)

    def _decode(self, n):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        core = self.model.model
        self.position.fill_(n)
        hidden = core.embed_tokens(self.token)
        cos, sin = core.rotary_emb(hidden, self.position)
        for i, block in enumerate(core.layers):
            attn = block.self_attn
            x = self._norm(hidden, block.input_layernorm)
            shape = (*x.shape[:-1], -1, attn.head_dim)
            q = self._norm(attn.q_proj(x).view(shape), attn.q_norm).transpose(1, 2)
            k = self._norm(attn.k_proj(x).view(shape), attn.k_norm).transpose(1, 2)
            v = attn.v_proj(x).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys, values = self.kv[i].unbind(0)
            keys[..., n:n + 1, :].copy_(k)
            values[..., n:n + 1, :].copy_(v)
            # The single query can attend to the entire populated prefix.
            z, _ = sdpa_attention_forward(
                attn, q, keys[..., :n + 1, :], values[..., :n + 1, :],
                attention_mask=None, dropout=0.0, scaling=attn.scaling, is_causal=False)
            z = z.reshape(*hidden.shape[:-1], -1).contiguous()
            hidden = hidden + attn.o_proj(z)
            hidden = hidden + block.mlp(self._norm(hidden, block.post_attention_layernorm))
        logits = self.model.lm_head(self._norm(hidden, core.norm))[:, -1]
        self.token.copy_(self._select(logits))

    def _advance(self, n):
        graph = self.graphs.get(n)
        if graph is None:
            if not self.warmed:
                self._decode(n)
                self.warmed = True
                return self.token
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool)
            try:
                self._decode(n)
            finally:
                graph.capture_end()
            self.graphs[n] = graph
        graph.replay()
        return self.token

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
        with torch.cuda.stream(self.stream):
            for row in rows:
                rid = row["rid"]
                fresh = row["step"] == 0
                live = row["step"] + 1 < row["output_tokens"]
                if fresh:
                    seq = prompt(row, self.history)
                    self.history[row["session"]] = seq
                    ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                    cache = None
                    for offset in range(0, len(seq), CHUNK):
                        logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
                    picked = self._select(logits)
                else:
                    seq, cache = self.groups.pop(rid)
                    if cache is None:
                        picked = self._advance(len(seq) - 1)
                    else:
                        ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                        logits, cache = self.forward(ids, None, cache)
                        picked = self._select(logits)
                token = picked.item()
                if token < 0:
                    raise ValueError("nonfinite logits")
                if live:
                    if fresh and not self.busy:
                        self._bind(cache, len(seq), len(seq) + row["output_tokens"] - 1, picked)
                        cache = None
                    self.groups[rid] = (seq, cache)
                elif cache is None:
                    self._release()
                seq.append(token)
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
