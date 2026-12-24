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
        self.capacity = 0
        self.lane = object()
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []
        self.busy = False

    def _allocate(self, capacity):
        base = self.model.model
        a = base.layers[0].self_attn
        d = a.head_dim
        nq = a.q_proj.out_features // d
        nk = a.k_proj.out_features // d
        h = a.q_proj.in_features
        w = a.q_proj.weight
        self.graphs = []
        self.warm = 0
        self.ids = torch.empty((1, 1), dtype=torch.long, device=w.device)
        self.bad = torch.full_like(self.ids, -1)
        self.pos = torch.empty((1,), dtype=torch.long, device=w.device)
        self.hidden = w.new_empty((1, 1, h))
        self.o = w.new_empty((1, h))
        buf = w.new_empty((nq + 2 * nk, d))
        self.q_out = buf[:nq].view(1, -1)
        self.k_out = buf[nq:nq + nk].view(1, -1)
        self.v_out = buf[nq + nk:].view(1, -1)
        self.qk = buf[:nq + nk]
        self.query = buf[:nq].view(1, nq, 1, d)
        self.pair = buf[nq:].view(2, 1, nk, 1, d)
        self.gqa = nq != nk
        self.kv = []
        self.norm_weights = []
        self.attn = []
        for layer in base.layers:
            a = layer.self_attn
            block = w.new_empty((2, 1, nk, capacity, d))
            self.kv.append(block)
            self.norm_weights.append(torch.cat((a.q_norm.weight.expand(nq, -1),
                                                a.k_norm.weight.expand(nk, -1)), dim=0))
            self.attn.append((block[0], block[1], a.o_proj.weight.t(), a.scaling))
        self.capacity = capacity

    def _segment(self, i):
        base = self.model.model
        if i == 0:
            self.hidden.copy_(base.embed_tokens(self.ids))
            cos, sin = base.rotary_emb(self.hidden, self.pos.view(1, 1))
            c = cos.reshape(2, -1)
            s = sin.reshape(2, -1)
            self.coeff = torch.stack((c[0], -s[0], s[1], c[1])).view(2, 2, -1)
        else:
            prev = base.layers[i - 1]
            self.hidden.add_(self.o)
            x = prev.post_attention_layernorm(self.hidden)
            mlp = prev.mlp
            self.side.wait_stream(self.work)
            with torch.cuda.stream(self.side):
                up = mlp.up_proj(x)
            gate = mlp.act_fn(mlp.gate_proj(x))
            self.work.wait_stream(self.side)
            self.hidden.add_(mlp.down_proj(gate.mul_(up)))
        if i == len(base.layers):
            logits = self.model.lm_head(base.norm(self.hidden))
            torch.where(torch.isfinite(logits).all(), logits.argmax(-1), self.bad, out=self.ids)
            self.pos.add_(1)
            return
        layer = base.layers[i]
        a = layer.self_attn
        x = layer.input_layernorm(self.hidden).view(1, -1)
        self.side.wait_stream(self.work)
        with torch.cuda.stream(self.side):
            torch.mm(x, a.q_proj.weight.t(), out=self.q_out)
            q_ready = self.side.record_event()
            torch.mm(x, a.v_proj.weight.t(), out=self.v_out)
        torch.mm(x, a.k_proj.weight.t(), out=self.k_out)
        self.work.wait_event(q_ready)
        f = self.qk.float()
        variance = f.pow(2).mean(-1, keepdim=True)
        f.mul_(torch.rsqrt(variance + a.q_norm.variance_epsilon))
        self.qk.copy_(f)
        self.qk.mul_(self.norm_weights[i])
        halves = self.qk.view(self.qk.shape[0], 2, -1)
        products = halves.unsqueeze(1) * self.coeff
        torch.add(products[:, :, 0], products[:, :, 1], out=halves)
        self.work.wait_stream(self.side)
        self.kv[i].index_copy_(3, self.pos, self.pair)

    def _decode(self, seq, cache, remaining):
        if self.capacity == 0:
            self.work = torch.cuda.Stream(device=self.device)
            self.side = torch.cuda.Stream(device=self.device)
        n = len(seq)
        if cache is not self.lane:
            self.work.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.work):
            if cache is not self.lane:
                if self.capacity < n + remaining:
                    self._allocate(n + remaining)
                self.ids.fill_(seq[-1])
                self.pos.fill_(n - 1)
                for block, source in zip(self.kv, cache.layers, strict=True):
                    block[0, :, :, :n - 1].copy_(source.keys)
                    block[1, :, :, :n - 1].copy_(source.values)
            capture = not self.graphs and self.warm >= 3
            count = len(self.attn)
            for i in range(count + 1):
                if capture:
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    self._segment(i)
                    graph.capture_end()
                    self.graphs.append(graph)
                    graph.replay()
                elif self.graphs:
                    self.graphs[i].replay()
                else:
                    self._segment(i)
                if i < count:
                    k, v, weight, scale = self.attn[i]
                    y = torch.nn.functional.scaled_dot_product_attention(
                        self.query, k[:, :, :n], v[:, :, :n],
                        dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=self.gqa)
                    torch.mm(y.transpose(1, 2).reshape(1, -1), weight, out=self.o)
            if not self.graphs:
                self.warm += 1
            token = self.ids.item()
        if token < 0:
            raise ValueError("nonfinite logits")
        return token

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
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
            elif cache is self.lane or not self.busy:
                r = group[0]
                seq = self.history[slots[0]]
                token = self._decode(seq, cache, r["output_tokens"] - r["step"])
                seq.append(token)
                result[r["rid"]] = token
                self.busy = r["step"] + 1 < r["output_tokens"]
                if self.busy:
                    keep.append((keys, self.lane, None))
                continue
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
