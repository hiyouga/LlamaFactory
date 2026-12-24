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

    def _reserve(self, slot, length, extra, prefix):
        old = self.groups.get(slot)
        capacity = length + extra
        if old is not None and old[1] >= capacity:
            self.groups[slot] = (length, old[1], old[2], old[3])
            return old[3]
        base = self.model.model
        depth = len(base.layers)
        heads = self.model.config.num_key_value_heads
        dim = base.layers[0].self_attn.head_dim
        stride = 2 * heads * capacity * dim
        blocks = []
        layers = []
        if old is not None:
            for block in old[2]:
                count = min(depth - len(layers), block.numel() // stride)
                if count:
                    blocks.append(block)
                    layers.extend(block[:count * stride].view(count, 2, heads, capacity, dim).unbind(0))
        recycled = len(layers)
        if recycled < depth:
            count = depth - recycled
            block = torch.empty(count * stride, dtype=base.embed_tokens.weight.dtype,
                                device=self.device)
            blocks.append(block)
            layers.extend(block.view(count, 2, heads, capacity, dim).unbind(0))
        if prefix:
            for index in range(depth - 1, -1, -1):
                source = old[3][index][:, :, :prefix]
                if index < recycled:
                    source = source.clone()
                layers[index][:, :, :prefix].copy_(source)
        self.groups[slot] = (length, capacity, blocks, layers)
        return layers

    def _linear(self, module, x):
        if x.shape[0] == 1:
            return module(x)
        return torch.cat([module(part) for part in x.split(1)], dim=0)

    def _norm(self, module, x):
        if x.shape[0] == 1:
            return module(x)
        f = x.float()
        variance = torch.cat([part.mean(-1, keepdim=True) for part in f.pow(2).split(1)], dim=0)
        normalized = f * torch.rsqrt(variance + self.model.config.rms_norm_eps)
        return module.weight * normalized.to(x.dtype)

    def forward(self, ids, offsets, caches):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        base = self.model.model
        batch, width = ids.shape
        x = base.embed_tokens(ids)
        positions = torch.tensor(offsets, dtype=torch.long, device=self.device).unsqueeze(1)
        mask = None
        if width > 1:
            positions = positions + torch.arange(width, device=self.device)
            if offsets[0]:
                columns = torch.arange(offsets[0] + width, device=self.device)
                mask = (columns[None, :] <= positions[0, :, None])[None, None]
        rotations = [base.rotary_emb(x[i:i + 1], positions[i:i + 1]) for i in range(batch)]
        if batch == 1:
            cos, sin = rotations[0]
        else:
            cos = torch.cat([pair[0] for pair in rotations], dim=0)
            sin = torch.cat([pair[1] for pair in rotations], dim=0)

        for index, layer in enumerate(base.layers):
            attn = layer.self_attn
            dim = attn.head_dim
            shape = (batch, width, -1, dim)
            h = self._norm(layer.input_layernorm, x)
            q = self._norm(attn.q_norm, self._linear(attn.q_proj, h).view(shape)).transpose(1, 2)
            k = self._norm(attn.k_norm, self._linear(attn.k_proj, h).view(shape)).transpose(1, 2)
            v = self._linear(attn.v_proj, h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            outputs = []
            for i, start in enumerate(offsets):
                end = start + width
                keys, values = caches[i][index].unbind(0)
                keys[:, start:end].copy_(k[i])
                values[:, start:end].copy_(v[i])
                keys = keys[:, :end]
                values = values[:, :end]
                if mask is None:
                    context, _ = sdpa_attention_forward(
                        attn, q[i:i + 1], keys.unsqueeze(0), values.unsqueeze(0),
                        attention_mask=None, dropout=0.0, scaling=attn.scaling,
                        is_causal=width > 1)
                else:
                    # Each KV head is an independent batch of its associated query heads.
                    heads = keys.shape[0]
                    group = q.shape[1] // heads
                    queries = q[i].reshape(heads, group, width, dim)
                    grouped_keys = keys.unsqueeze(1).expand(-1, group, -1, -1)
                    grouped_values = values.unsqueeze(1).expand(-1, group, -1, -1)
                    context = torch.nn.functional.scaled_dot_product_attention(
                        queries, grouped_keys, grouped_values, attn_mask=mask,
                        dropout_p=0.0, is_causal=False, scale=attn.scaling)
                    context = context.reshape(1, -1, width, dim).transpose(1, 2)
                outputs.append(attn.o_proj(context.reshape(1, width, -1).contiguous()))
            x = x + (outputs[0] if batch == 1 else torch.cat(outputs, dim=0))
            h = self._norm(layer.post_attention_layernorm, x)
            mlp = layer.mlp
            if batch == 1:
                x = x + mlp(h)
            else:
                gate = mlp.act_fn(self._linear(mlp.gate_proj, h))
                up = self._linear(mlp.up_proj, h)
                x = x + self._linear(mlp.down_proj, gate * up)
        x = self._norm(base.norm, x)
        return self._linear(self.model.lm_head, x[:, -1:, :])[:, -1]

    def _prefill(self, row):
        slot = row["session"]
        seq = prompt(row, self.history)
        previous = self.history.get(slot, [])
        prefix = 0
        if slot in self.groups:
            limit = min(self.groups[slot][0], len(seq) - 1)
            while prefix + CHUNK <= limit:
                end = prefix + CHUNK
                if previous[prefix:end] != seq[prefix:end]:
                    break
                prefix = end
        cache = self._reserve(slot, len(seq), row["output_tokens"], prefix)
        self.history[slot] = seq
        ids = torch.tensor([seq[prefix:]], dtype=torch.long, device=self.device)
        for offset in range(0, ids.shape[1], CHUNK):
            logits = self.forward(ids[:, offset:offset + CHUNK], [prefix + offset], [cache])
        return logits[0]

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        scores = [None] * len(rows)
        pending = []
        for i, row in enumerate(rows):
            if row["step"] == 0:
                scores[i] = self._prefill(row)
            else:
                pending.append(i)
        if pending:
            slots = [rows[i]["session"] for i in pending]
            ids = torch.tensor([[self.history[s][-1]] for s in slots],
                               dtype=torch.long, device=self.device)
            offsets = [len(self.history[s]) - 1 for s in slots]
            caches = [self.groups[s][3] for s in slots]
            decoded = self.forward(ids, offsets, caches)
            for i, score in zip(pending, decoded, strict=True):
                scores[i] = score
        logits = torch.stack(scores, dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        tokens = logits.argmax(-1).tolist()
        for row, token in zip(rows, tokens, strict=True):
            self.history[row["session"]].append(token)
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
