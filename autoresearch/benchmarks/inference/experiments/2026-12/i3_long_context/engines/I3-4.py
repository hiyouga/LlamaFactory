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

    def forward(self, ids, mask, cache):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        net = self.model.model
        batch, length = ids.shape
        start = cache["used"]
        end = start + length
        if end > cache["capacity"]:
            raise ValueError("cache capacity exceeded")
        x = net.embed_tokens(ids)
        positions = torch.arange(start, end, device=ids.device).unsqueeze(0)
        cos, sin = net.rotary_emb(x, positions)
        if mask is not None:
            groups = net.config.num_attention_heads // net.config.num_key_value_heads
            bias = mask[:groups * length, :end]
            diagonal = bias[:, start:end].view(groups, length, length)
            diagonal.copy_(x.new_full((length, length), float("-inf")).triu_(1))
            bias = bias[None, None, :, :]

        for index, layer in enumerate(net.layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            dim = attn.head_dim
            shape = (batch, length, -1, dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            v = attn.v_proj(h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            heads = k.shape[1]
            if start == 0:
                size = (batch, heads, cache["capacity"], dim)
                cache["kv"].append((k.new_empty(size), v.new_empty(size)))
            keys, values = cache["kv"][index]
            keys[:, :, start:end].copy_(k)
            values[:, :, start:end].copy_(v)
            k = keys[:, :, :end]
            v = values[:, :, :end]
            if mask is None:
                y, _ = sdpa_attention_forward(
                    attn, q, k, v, None, dropout=0.0,
                    scaling=attn.scaling, is_causal=start == 0 and length > 1)
            else:
                q = q.reshape(batch, heads, groups * length, dim)
                y = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=bias, dropout_p=0.0,
                    is_causal=False, scale=attn.scaling)
                y = y.reshape(batch, heads, groups, length, dim).permute(0, 3, 1, 2, 4)
            x = x + attn.o_proj(y.reshape(batch, length, -1).contiguous())
            x = x + layer.mlp(layer.post_attention_layernorm(x))

        if mask is not None:
            diagonal.zero_()
        cache["used"] = end
        logits = self.model.lm_head(net.norm(x)[:, -1:, :])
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
                seq = self.history[slots[0]]
                width = len(seq)
                ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                cache = {"capacity": width + group[0]["output_tokens"] - 1,
                         "used": 0, "kv": []}
                for offset in range(0, width, CHUNK):
                    end = min(offset + CHUNK, width)
                    if offset and end - offset > 1 and mask is None:
                        config = self.model.config
                        groups = config.num_attention_heads // config.num_key_value_heads
                        pitch = (width + 7) // 8 * 8
                        mask = torch.zeros((groups * CHUNK, pitch),
                                           dtype=torch.bfloat16, device=self.device)
                    logits, cache = self.forward(ids[:, offset:end],
                                                 mask if end - offset > 1 else None, cache)
                mask = None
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
