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
        from transformers.cache_utils import DynamicLayer

        class KVLayer(DynamicLayer):
            def __init__(self, buf, length):
                super().__init__()
                self.buf = buf
                self.device = buf.device
                self.dtype = buf.dtype
                self.keys, self.values = buf[..., :length, :].unbind(0)
                self.is_initialized = True

            def get_seq_length(self):
                return self.keys.shape[-2]

            def update(self, key_states, value_states, *args, **kwargs):
                start = self.keys.shape[-2]
                end = start + key_states.shape[-2]
                self.buf[0, ..., start:end, :].copy_(key_states)
                self.buf[1, ..., start:end, :].copy_(value_states)
                self.keys, self.values = self.buf[..., :end, :].unbind(0)
                return self.keys, self.values

        self.layer_type = KVLayer
        self.model = model
        self.device = device
        self.reset()

    def reset(self):
        self.history = {}
        self.sessions = {}

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def prefill(self, row):
        from transformers.cache_utils import DynamicCache

        slot = row["session"]
        seq = prompt(row, self.history)
        old, old_len, pools = self.sessions.get(slot, (None, 0, []))
        prefix = 0
        if old is not None and row["turn"] > 1:
            previous = self.history[slot]
            limit = min(old_len, len(seq) - 1)
            while prefix + CHUNK <= limit:
                end = prefix + CHUNK
                if previous[prefix:end] != seq[prefix:end]:
                    break
                prefix = end

        cfg = self.model.config
        count = cfg.num_hidden_layers
        old_cap = old.layers[0].buf.shape[-2] if old is not None else 0
        cap = max(old_cap, len(seq) + row["output_tokens"])
        shape = (2, 1, cfg.num_key_value_heads, cap, cfg.head_dim)
        size = 2 * cfg.num_key_value_heads * cap * cfg.head_dim
        blocks = []
        for pool in pools:
            n = min(count - len(blocks), pool.numel() // size)
            if n:
                blocks.extend(pool[:n * size].view(n, *shape).unbind(0))
        recycled = len(blocks)
        if recycled < count:
            pool = torch.empty((count - recycled) * size, dtype=torch.bfloat16,
                               device=self.device)
            pools.append(pool)
            blocks.extend(pool.view(-1, *shape).unbind(0))
        if prefix and cap > old_cap:
            for i in range(count - 1, -1, -1):
                src = old.layers[i].buf[..., :prefix, :]
                blocks[i][..., :prefix, :].copy_(src.clone() if i < recycled else src)

        cache = DynamicCache(config=cfg)
        cache.layers = [self.layer_type(block, prefix) for block in blocks]
        ids = torch.tensor(seq[prefix:], dtype=torch.long, device=self.device).unsqueeze(0)
        for chunk in ids.split(CHUNK, dim=1):
            logits, cache = self.forward(chunk, None, cache)
        self.history[slot] = seq
        self.sessions[slot] = (cache, len(seq), pools)
        return logits

    def decode(self, slots):
        body = self.model.model
        caches = [self.sessions[s][0] for s in slots]
        inputs = torch.tensor([[self.history[s][-1] for s in slots],
                               [cache.get_seq_length() for cache in caches]],
                              dtype=torch.long, device=self.device)
        states = body.embed_tokens(inputs[0].view(-1, 1)).split(1, dim=0)
        positions = inputs[1].view(-1, 1).split(1, dim=0)
        rotations = [body.rotary_emb(x, p)
                     for x, p in zip(states, positions, strict=True)]

        for layer in body.layers:
            residuals = []
            for x, pos, rot, cache in zip(states, positions, rotations, caches, strict=True):
                attn = layer.self_attn(
                    hidden_states=layer.input_layernorm(x),
                    position_embeddings=rot, attention_mask=None,
                    position_ids=pos, past_key_values=cache, use_cache=True)[0]
                residuals.append(x + attn)

            normed = [layer.post_attention_layernorm(x) for x in residuals]
            mlp = layer.mlp
            gates = [mlp.gate_proj(x) for x in normed]
            ups = [mlp.up_proj(x) for x in normed]
            products = [mlp.act_fn(g) * u for g, u in zip(gates, ups, strict=True)]
            downs = [mlp.down_proj(x) for x in products]
            states = [x + y for x, y in zip(residuals, downs, strict=True)]

        return [self.model.lm_head(body.norm(x))[:, -1] for x in states]

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        scores = [None] * len(rows)
        pending = []
        for i, row in enumerate(rows):
            if row["step"] == 0:
                scores[i] = self.prefill(row)
            else:
                pending.append(i)
        if pending:
            slots = [rows[i]["session"] for i in pending]
            for i, logits in zip(pending, self.decode(slots), strict=True):
                scores[i] = logits
        logits = torch.cat(scores, dim=0)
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
