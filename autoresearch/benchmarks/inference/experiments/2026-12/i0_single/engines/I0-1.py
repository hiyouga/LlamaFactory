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
        self.decode_stream = torch.cuda.Stream(device=device)
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _capture_decode(self, values):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

        net = self.model.model
        layers = net.layers
        inputs = tuple(torch.empty_like(t) for t in values)
        h, cos, sin = inputs
        context = h.new_empty((*h.shape[:-1], layers[0].self_attn.o_proj.in_features))
        stages = []
        for i in range(len(layers) + 1):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                if i:
                    prev = layers[i - 1]
                    h = h + prev.self_attn.o_proj(context)
                    h = h + prev.mlp(prev.post_attention_layernorm(h))
                if i < len(layers):
                    layer = layers[i]
                    attn = layer.self_attn
                    x = layer.input_layernorm(h)
                    shape = (*x.shape[:-1], -1, attn.head_dim)
                    q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
                    k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
                    v = attn.v_proj(x).view(shape).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                else:
                    logits = self.model.lm_head(net.norm(h))[:, -1]
            finally:
                graph.capture_end()
            if i < len(layers):
                stages.append((graph, attn, q, k, v, h))
        return inputs, context, stages, graph, logits

    def _decode(self, ids, cache, plan):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward

        net = self.model.model
        h = net.embed_tokens(ids)
        positions = torch.full_like(ids, cache.get_seq_length())
        cos, sin = net.rotary_emb(h, positions)
        values = (h, cos, sin)
        if plan is None:
            plan = self._capture_decode(values)
        inputs, context, stages, tail, logits = plan
        for dst, src in zip(inputs, values, strict=True):
            dst.copy_(src)
        for graph, attn, q, k, v, residual in stages:
            graph.replay()
            k, v = cache.update(k, v, attn.layer_idx)
            output, _ = sdpa_attention_forward(
                attn, q, k, v, None, dropout=0.0, scaling=attn.scaling,
                sliding_window=getattr(attn, 'sliding_window', None))
            context.copy_(output.reshape_as(context))
        tail.replay()
        return logits, plan

    @torch.inference_mode()
    def step(self, rows):
        self.decode_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.decode_stream):
            return self._step(rows)

    def _step(self, rows):
        active = {r["rid"]: r for r in rows}
        result = {}
        self.groups.extend(([r["rid"]], None, None, None)
                           for r in rows if r["step"] == 0)
        keep = []
        for keys, cache, mask, plan in self.groups:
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
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
            else:
                ids = torch.tensor([[self.history[k][-1]] for k in slots], device=self.device)
                if mask is not None:
                    mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
                if group[0]["step"] == 1:
                    # Warm up the decode kernels with the first actual token.
                    logits, cache = self.forward(ids, mask, cache)
                else:
                    logits, plan = self._decode(ids, cache, plan)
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
                keep.append(([keys[i] for i in live], cache, mask, plan))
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
