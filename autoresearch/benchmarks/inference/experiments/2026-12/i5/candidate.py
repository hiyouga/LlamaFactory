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
        self.kv = {}

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def prefill(self, row):
        seq = prompt(row, self.history)
        self.history[row["session"]] = seq
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        cache = None
        for chunk in ids.split(CHUNK, dim=1):
            logits, cache = self.forward(chunk, None, cache)
        if row["output_tokens"] > 1:
            length = len(seq)
            capacity = length + row["output_tokens"] - 1

            def reserve(tensor):
                buf = tensor.new_empty((*tensor.shape[:-2], capacity, tensor.shape[-1]))
                buf.narrow(-2, 0, length).copy_(tensor)
                return buf

            self.kv[row["rid"]] = [(reserve(layer.keys), reserve(layer.values))
                                   for layer in cache.layers]
        return logits

    def decode(self, rows):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        net = self.model.model
        batch = len(rows)
        seqs = [self.history[r["session"]] for r in rows]
        positions = [len(seq) - 1 for seq in seqs]
        inputs = torch.tensor([[seq[-1] for seq in seqs], positions],
                              dtype=torch.long, device=self.device)
        x = net.embed_tokens(inputs[0].unsqueeze(-1))
        cos, sin = net.rotary_emb(x, inputs[1].unsqueeze(-1))
        slots = [(slice(i, i + 1), positions[i], self.kv[r["rid"]])
                 for i, r in enumerate(rows)]
        for layer_idx, layer in enumerate(net.layers):
            attn = layer.self_attn
            h = layer.input_layernorm(x)
            shape = (batch, 1, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
            v = attn.v_proj(h).view(shape).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            contexts = []
            for index, pos, buffers in slots:
                keys, values = buffers[layer_idx]
                keys.narrow(-2, pos, 1).copy_(k[index])
                values.narrow(-2, pos, 1).copy_(v[index])
                context, _ = sdpa_attention_forward(
                    attn, q[index], keys.narrow(-2, 0, pos + 1),
                    values.narrow(-2, 0, pos + 1), attention_mask=None,
                    dropout=0.0, scaling=attn.scaling, is_causal=False)
                contexts.append(context)
            context = contexts[0] if batch == 1 else torch.cat(contexts, dim=0)
            x = x + attn.o_proj(context.reshape(batch, 1, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.model.lm_head(net.norm(x))[:, -1]

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        active = [r for r in rows if r["step"] != 0]
        new = [r for r in rows if r["step"] == 0]
        parts = []
        if active:
            parts.append(self.decode(active))
        for row in new:
            parts.append(self.prefill(row))
        logits = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        result = {}
        for row, token in zip(active + new, logits.argmax(-1).tolist(), strict=True):
            self.history[row["session"]].append(token)
            rid = row["rid"]
            result[rid] = token
            if row["step"] + 1 >= row["output_tokens"]:
                self.kv.pop(rid, None)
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
