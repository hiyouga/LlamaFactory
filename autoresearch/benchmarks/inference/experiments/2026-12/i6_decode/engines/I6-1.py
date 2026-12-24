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
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        self.model = model
        self.device = device
        self.sdpa = sdpa_attention_forward
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []
        self.graphs = []
        self.warmups = 0
        self.token_id = None
        self.position = None
        self.attention_output = None

    def _segment(self, index, x, angles):
        body = self.model.model
        if index == 0:
            x = body.embed_tokens(self.token_id)
            angles = body.rotary_emb(x, self.position)
        else:
            previous = body.layers[index - 1]
            x = x + previous.self_attn.o_proj(self.attention_output)
            x = x + previous.mlp(previous.post_attention_layernorm(x))
        if index == len(body.layers):
            return self.model.lm_head(body.norm(x))[:, -1]
        layer = body.layers[index]
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        shape = (1, 1, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(h).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(h).view(shape)).transpose(1, 2)
        v = attn.v_proj(h).view(shape).transpose(1, 2)
        cos = angles[0].unsqueeze(1)
        sin = angles[1].unsqueeze(1)

        def rotate(z):
            first, second = z.chunk(2, dim=-1)
            return z * cos + torch.cat((-second, first), dim=-1) * sin

        return x, angles, rotate(q), rotate(k), v

    def _run_segment(self, index, x, angles):
        if self.warmups < 3:
            return self._segment(index, x, angles)
        if index == len(self.graphs):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                outputs = self._segment(index, x, angles)
            finally:
                graph.capture_end()
            self.graphs.append((graph, outputs))
        graph, outputs = self.graphs[index]
        graph.replay()
        return outputs

    def _decode(self, token, position, cache):
        if self.token_id is None:
            self.token_id = torch.empty((1, 1), dtype=torch.long, device=self.device)
            self.position = torch.empty_like(self.token_id)
        self.token_id.fill_(token)
        self.position.fill_(position)
        layers = self.model.model.layers
        x = angles = None
        for i, layer in enumerate(layers):
            x, angles, q, k, v = self._run_segment(i, x, angles)
            k, v = cache.update(k, v, i)
            attn = layer.self_attn
            y, _ = self.sdpa(attn, q, k, v, attention_mask=None,
                             dropout=0.0, scaling=attn.scaling)
            y = y.reshape(1, 1, -1).contiguous()
            if self.attention_output is None:
                self.attention_output = torch.empty_like(y)
            self.attention_output.copy_(y)
        logits = self._run_segment(len(layers), x, angles)
        self.warmups = min(3, self.warmups + 1)
        return logits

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
        with torch.cuda.stream(self.stream):
            return self._step(rows)

    def _step(self, rows):
        # Each request retains independent serial shapes and its own KV cache.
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
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
            else:
                seq = self.history[slots[0]]
                logits = self._decode(seq[-1], len(seq) - 1, cache)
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
