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
        self.groups = []

    class _Cache:
        def __init__(self, capacity):
            self.capacity = ((capacity + 7) // 8) * 8
            self.length = 0
            self.kv = []
            self.layout = None

        def get_seq_length(self, layer_idx=0):
            return self.length

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            if layer_idx == len(self.kv):
                shape = (1, key_states.shape[1], self.capacity, key_states.shape[-1])
                self.kv.append((key_states.new_empty(shape), value_states.new_empty(shape)))
            keys, values = self.kv[layer_idx]
            start = self.length
            end = start + key_states.shape[2]
            keys[:, :, start:end].copy_(key_states)
            values[:, :, start:end].copy_(value_states)
            return keys[:, :, :end], values[:, :, :end]

    def _layout(self, cache, x):
        kv_heads = cache.kv[0][0].shape[1]
        heads = self.model.config.num_attention_heads
        groups = heads // kv_heads
        indices = torch.arange(CHUNK * heads, device=x.device)
        order = indices.view(CHUNK // 8, 8, kv_heads, groups).flip(0).permute(2, 0, 1, 3).reshape(-1)
        inverse = torch.empty_like(order)
        inverse.scatter_(0, order, indices)
        width = cache.capacity + CHUNK - 8
        columns = torch.arange(width, device=x.device)
        limits = (torch.arange(8, device=x.device) + cache.capacity - 7).repeat_interleave(groups)
        bias = x.new_zeros((8 * groups, width))
        bias.masked_fill_(columns.unsqueeze(0) >= limits.unsqueeze(1), -torch.inf)
        zero = torch.zeros((1,), dtype=torch.float32, device=x.device)
        return order, inverse, bias, zero

    def _rms(self, norm, x, zero, inplace=False):
        variance = torch.addcmul(zero, x, x).mean(-1, keepdim=True)
        scale = variance.add_(norm.variance_epsilon).rsqrt_()
        y = x if inplace else torch.empty_like(x)
        torch.mul(x, scale, out=y)
        return y.mul_(norm.weight)

    def _rotate(self, x, cos, swapped_sin, dst):
        cross = x * swapped_sin
        torch.mul(x, cos, out=dst)
        left, right = dst.chunk(2, dim=-1)
        positive, negative = cross.chunk(2, dim=-1)
        left.add_(negative)
        right.add_(positive)

    def _prefill(self, x, rope, cache, end):
        if cache.layout is None:
            cache.layout = self._layout(cache, x)
        order, inverse, bias, zero = cache.layout
        mask = bias[:, cache.capacity - end:].unfold(1, end, 8).unsqueeze(0)
        cos, sin = rope
        cos = cos.unsqueeze(2)
        first, second = sin.chunk(2, dim=-1)
        swapped_sin = torch.cat((second, -first), dim=-1).unsqueeze(2)
        expanded_heads = bias.shape[0]
        start = cache.length
        for layer, (keys, values) in zip(self.model.model.layers, cache.kv, strict=True):
            attn = layer.self_attn
            dim = attn.head_dim
            shape = (1, CHUNK, -1, dim)
            hidden = self._rms(layer.input_layernorm, x, zero)
            q = self._rms(attn.q_norm, attn.q_proj(hidden).view(shape), zero, True)
            k = self._rms(attn.k_norm, attn.k_proj(hidden).view(shape), zero, True)
            values[:, :, start:end].copy_(attn.v_proj(hidden).view(shape).transpose(1, 2))
            self._rotate(q, cos, swapped_sin, q)
            self._rotate(k, cos, swapped_sin, keys[:, :, start:end].transpose(1, 2))
            q = q.reshape(-1, dim).index_select(0, order)
            q = q.view(keys.shape[1], CHUNK // 8, expanded_heads, dim).transpose(1, 2)
            k = keys[0, :, :end].unsqueeze(1).expand(-1, expanded_heads, -1, -1)
            v = values[0, :, :end].unsqueeze(1).expand(-1, expanded_heads, -1, -1)
            out = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=attn.scaling)
            out = out.transpose(1, 2).reshape(-1, dim).index_select(0, inverse).view(1, CHUNK, -1)
            x = x + attn.o_proj(out)
            x = x + layer.mlp(self._rms(layer.post_attention_layernorm, x, zero))
        return x

    def forward(self, ids, mask, cache):
        core = self.model.model
        start = cache.length
        end = start + ids.shape[1]
        positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
        x = core.embed_tokens(ids)
        rope = core.rotary_emb(x, positions)
        if start and ids.shape[1] == CHUNK:
            x = self._prefill(x, rope, cache, end)
        else:
            if start and ids.shape[1] > 1:
                mask = (torch.arange(end, device=ids.device) <= positions.unsqueeze(-1)).unsqueeze(1)
            for layer in core.layers:
                x = layer(x, attention_mask=mask, position_ids=positions,
                          position_embeddings=rope, past_key_values=cache, use_cache=True)
                if isinstance(x, tuple):
                    x = x[0]
        cache.length = end
        logits = self.model.lm_head(core.norm(x)[:, -1:])
        return logits[:, -1], cache

    @torch.inference_mode()
    def step(self, rows):
        # One cohort per admission step. A finished slot never participates again.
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
                cache = self._Cache(width + group[0]["output_tokens"] - 1)
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
            else:
                ids = torch.tensor([[self.history[k][-1]] for k in slots], device=self.device)
                if mask is not None:
                    mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
                logits, cache = self.forward(ids, mask, cache)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            live = []
            for i, (r, token) in enumerate(zip(group, logits.argmax(-1).tolist(), strict=True)):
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
