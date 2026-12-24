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
        self._work = torch.cuda.Stream(device=device)
        self._aux = torch.cuda.Stream(device=device)
        self._work.wait_stream(torch.cuda.current_stream(device))
        self._warmed = False
        self._free = []
        self.groups = {}
        self.reset()

    class _Slot:
        def __init__(self, device):
            self.reply = torch.empty(2, dtype=torch.long, device=device)
            self.kv = None
            self.graphs = {}
            self.pos = 0

        def seed(self, cache, length, capacity):
            if self.kv is None or self.kv.size(-2) < capacity:
                self.graphs.clear()
                self.pool = torch.cuda.graph_pool_handle()
                k = cache.layers[0].keys
                self.kv = k.new_empty((len(cache.layers), 2, *k.shape[:-2], capacity, k.shape[-1]))
            for buf, layer in zip(self.kv, cache.layers, strict=True):
                buf[0, ..., :length, :].copy_(layer.keys)
                buf[1, ..., :length, :].copy_(layer.values)
            self.pos = length

        def select(self, logits):
            self.reply[:1].copy_(logits.argmax(-1))
            self.reply[1].copy_(torch.isfinite(logits).all())

    def _release(self, slot):
        slot.reply.zero_()
        if slot.kv is not None:
            slot.kv.zero_()
        slot.pos = 0
        self._free.append(slot)

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        with torch.cuda.stream(self._work):
            for slot in self.groups.values():
                self._release(slot)
        self.groups = {}

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _prefill(self, row, slot):
        seq = prompt(row, self.history)
        self.history[row["session"]] = seq
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        cache = None
        for offset in range(0, len(seq), CHUNK):
            logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
        slot.select(logits)
        if row["output_tokens"] > 1:
            slot.seed(cache, len(seq), len(seq) + row["output_tokens"] - 1)

    def _decode(self, slot, pos):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        base = self.model.model
        ids = slot.reply[:1].view(1, 1)
        x = base.embed_tokens(ids)
        cos, sin = base.rotary_emb(x, torch.full_like(ids, pos))
        end = pos + 1
        for layer, buf in zip(base.layers, slot.kv, strict=True):
            a = layer.self_attn
            h = layer.input_layernorm(x)
            shape = (*h.shape[:-1], -1, a.head_dim)
            keys, values = buf.unbind(0)
            self._aux.wait_stream(self._work)
            with torch.cuda.stream(self._aux):
                k = a.k_norm(a.k_proj(h).view(shape)).transpose(1, 2)
                v = a.v_proj(h).view(shape).transpose(1, 2)
                values[..., pos:end, :].copy_(v)
            q = a.q_norm(a.q_proj(h).view(shape)).transpose(1, 2)
            self._work.wait_stream(self._aux)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            keys[..., pos:end, :].copy_(k)
            attn, _ = sdpa_attention_forward(
                a, q, keys[..., :end, :], values[..., :end, :],
                attention_mask=None, dropout=0.0, scaling=a.scaling,
                is_causal=False, sliding_window=getattr(a, 'sliding_window', None))
            x = x + a.o_proj(attn.reshape(*h.shape[:-1], -1).contiguous())
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        slot.select(self.model.lm_head(base.norm(x))[:, -1])

    def _advance(self, slot):
        pos = slot.pos
        if not self._warmed:
            self._decode(slot, pos)
            self._warmed = True
        else:
            graph = slot.graphs.get(pos)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=slot.pool)
                try:
                    self._decode(slot, pos)
                finally:
                    graph.capture_end()
                slot.graphs[pos] = graph
            graph.replay()
        slot.pos = pos + 1

    @torch.inference_mode()
    def step(self, rows):
        result = []
        with torch.cuda.stream(self._work):
            for row in rows:
                rid = row["rid"]
                if row["step"] == 0:
                    slot = self._free.pop() if self._free else self._Slot(self.device)
                    self._prefill(row, slot)
                else:
                    slot = self.groups.pop(rid)
                    self._advance(slot)
                token, finite = slot.reply.tolist()
                if not finite:
                    raise ValueError("nonfinite logits")
                self.history[row["session"]].append(token)
                result.append(token)
                if row["step"] + 1 < row["output_tokens"]:
                    self.groups[rid] = slot
                else:
                    self._release(slot)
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
