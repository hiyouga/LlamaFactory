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
        def __init__(self, width, outputs):
            self.capacity = width + outputs - 1
            self.span = width // CHUNK * CHUNK
            self.used = 0
            self.kv = {}
            self.bank = None

        def get_seq_length(self, layer_idx=0):
            return self.used

        def rotate(self, states, pair, out=None):
            cosine, swapped_sine = pair
            cross = states * swapped_sine
            states.mul_(cosine)
            if out is None:
                out = states
            half = states.shape[-1] // 2
            torch.sub(states[..., :half], cross[..., half:], out=out[..., :half])
            torch.add(states[..., half:], cross[..., :half], out=out[..., half:])
            return out

        def update(self, key_states, value_states, layer_idx, *args, rotary_pair=None, **kwargs):
            end = self.used + key_states.shape[-2]
            if end > self.capacity:
                raise ValueError("KV capacity exceeded")
            if layer_idx not in self.kv:
                shape = (*key_states.shape[:-2], self.capacity, key_states.shape[-1])
                self.kv[layer_idx] = (key_states.new_empty(shape), value_states.new_empty(shape))
            k, v = self.kv[layer_idx]
            target = k[:, :, self.used:end]
            if rotary_pair is None:
                target.copy_(key_states)
            else:
                self.rotate(key_states, rotary_pair, target)
            v[:, :, self.used:end].copy_(value_states)
            return k[:, :, :end], v[:, :, :end]

        def attend(self, q, k, v, scale):
            _, heads, n, d = q.shape
            h = k.shape[1]
            length = k.shape[2]
            groups = heads // h
            stride = 8
            rows = n // stride
            if self.bank is None:
                bank = q.new_zeros((stride, groups, self.span + n - stride))
                tail = q.new_full((stride, n), float('-inf')).triu_(diagonal=1)
                bank[:, :, self.span - stride:].copy_(tail[:, None, :])
                self.bank = bank.view(1, stride * groups, -1)
                indices = torch.arange(n * h, device=q.device)
                self.pack = indices.view(rows, stride, h).flip((0,)).permute(2, 0, 1).reshape(-1)
                self.unpack = indices.view(h, rows, stride).flip((1,)).permute(1, 2, 0).reshape(-1)
            # Row i of residue j represents position n - stride * (i + 1) + j.
            bias = self.bank[..., self.span - length:].unfold(-1, length, stride)
            packed = q.transpose(1, 2).reshape(n * h, groups * d).index_select(0, self.pack)
            packed = packed.view(h, rows, stride * groups, d).transpose(1, 2)
            keys = k.transpose(0, 1).expand(h, stride * groups, length, d)
            values = v.transpose(0, 1).expand(h, stride * groups, length, d)
            y = torch.nn.functional.scaled_dot_product_attention(
                packed, keys, values, attn_mask=bias, dropout_p=0.0,
                is_causal=False, scale=scale)
            y = y.transpose(1, 2).reshape(n * h, groups * d)
            return y.index_select(0, self.unpack).view(1, n, heads * d)

    def forward(self, ids, mask, cache):
        body = self.model.model
        n = ids.shape[1]
        start = cache.used
        end = start + n
        positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
        x = body.embed_tokens(ids)
        rope = body.rotary_emb(x, positions)
        grouped = start > 0 and n == CHUNK
        if grouped:
            sin_lo, sin_hi = rope[1].chunk(2, dim=-1)
            rotary_pair = (rope[0].unsqueeze(1), torch.cat((sin_hi, sin_lo), dim=-1).unsqueeze(1))
        if start and 1 < n < CHUNK:
            mask = x.new_full((1, 1, n, end), float('-inf')).triu_(diagonal=start + 1)
        for layer in body.layers:
            a = layer.self_attn
            hidden = layer.input_layernorm(x)
            if grouped:
                shape = (1, n, -1, a.head_dim)
                q = a.q_norm(a.q_proj(hidden).view(shape)).transpose(1, 2)
                k = a.k_norm(a.k_proj(hidden).view(shape)).transpose(1, 2)
                v = a.v_proj(hidden).view(shape).transpose(1, 2)
                q = cache.rotate(q, rotary_pair)
                k, v = cache.update(k, v, a.layer_idx, rotary_pair=rotary_pair)
                projected = a.o_proj(cache.attend(q, k, v, a.scaling))
            else:
                projected = a(hidden_states=hidden, position_embeddings=rope,
                              attention_mask=mask, position_ids=positions,
                              past_key_values=cache, use_cache=True)[0]
            x = x + projected
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        cache.used = end
        logits = self.model.lm_head(body.norm(x)[:, -1:, :])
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
                cache = self._Cache(width, group[0]["output_tokens"])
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
