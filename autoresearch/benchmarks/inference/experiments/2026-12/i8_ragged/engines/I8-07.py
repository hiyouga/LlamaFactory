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
        self.stream = torch.cuda.Stream(device=self.device)

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _prefill(self, slots, seqs):
        core = self.model.model
        att = core.layers[0].self_attn
        d = att.head_dim
        nk = att.k_proj.out_features // d
        capacity = slots[-1][2]
        bank = tuple(core.embed_tokens.weight.new_empty((2, nk, capacity, d))
                     for _ in core.layers)
        scores = []
        for (_, start, stop), seq in zip(slots, seqs, strict=True):
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            scores.append(logits)
            end = start + len(seq)
            for dst, src in zip(bank, cache.layers, strict=True):
                dst[0, :, start:end].copy_(src.keys[0])
                dst[1, :, start:end].copy_(src.values[0])
            del cache
        logits = torch.cat(scores, dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        return bank, logits.argmax(-1).tolist()

    class _Decode:
        def __init__(self, model, slots, bank, seqs, stream):
            self.core = model.model
            self.head = model.lm_head
            self.layers = self.core.layers
            self.eps = model.config.rms_norm_eps
            self.bank = bank
            self.root = stream
            self.b = b = len(slots)
            self.lengths = [len(seq) for seq in seqs]
            order = sorted(range(b), key=lambda j: self.lengths[j], reverse=True)
            self.primary = order[0]
            self.jobs = tuple((j, torch.cuda.Stream(device=stream.device), torch.cuda.Event())
                              for j in order[1:])
            self.ready = torch.cuda.Event()
            self.pool = torch.cuda.graph_pool_handle()
            self.graphs = []
            self.warm = False
            weight = self.core.embed_tokens.weight
            device = weight.device
            hidden = weight.shape[1]
            att = self.layers[0].self_attn
            d = att.head_dim
            self.nq = nq = att.q_proj.out_features // d
            nk = att.k_proj.out_features // d
            ff = self.layers[0].mlp.gate_proj.out_features
            self.scales = tuple(layer.self_attn.scaling for layer in self.layers)
            self.pos = torch.tensor([[n - 1] for n in self.lengths],
                                    dtype=torch.long, device=device)
            self.kv_write_positions = self.pos[:, 0] + torch.tensor([s for _, s, _ in slots],
                                                        dtype=torch.long, device=device)
            self.result = torch.empty(b + 1, dtype=torch.long, device=device)
            self.ids = self.result[:b]
            self.ids.copy_(torch.tensor([seq[-1] for seq in seqs],
                                        dtype=torch.long, device=device))
            self.x = weight.new_empty((b, 1, hidden))
            self.tmp = torch.empty_like(self.x)
            self.context = weight.new_empty((b, 1, nq * d))
            self.gate = weight.new_empty((b, 1, ff))
            self.up = torch.empty_like(self.gate)
            self.logits = weight.new_empty((b, self.head.weight.shape[0]))
            self.cos = weight.new_empty((b, 1, 1, d))
            self.sin = torch.empty_like(self.cos)
            self.hvar = torch.empty((b, 1, 1), dtype=torch.float32, device=device)
            self.qvar = torch.empty((b, 1, nq + nk, 1), dtype=torch.float32, device=device)
            self.qkv = weight.new_empty((b, 1, nq + 2 * nk, d))
            self.q, self.k, self.v = self.qkv.split((nq, nk, nk), dim=2)
            self.qk = self.qkv[:, :, :nq + nk]
            self.kvsrc = self.qkv[:, 0, nq:].view(b, 2, nk, d).permute(1, 2, 0, 3)
            self.queries = tuple(self.q[j:j + 1].transpose(1, 2) for j in range(b))
            self.targets = tuple(self.context[j].view(1, 1, nq, d).transpose(1, 2)
                                 for j in range(b))
            self.views = tuple(tuple((keys[None, :, s:e], values[None, :, s:e])
                                     for _, s, e in slots) for keys, values in bank)
            self.qkweights = tuple(torch.cat((layer.self_attn.q_norm.weight.expand(nq, -1),
                                              layer.self_attn.k_norm.weight.expand(nk, -1)), dim=0)
                                   for layer in self.layers)

        def _norm(self, x, weight):
            f = x.float()
            square = f.pow(2)
            if x.ndim == 4:
                var = self.qvar
                q = self.nq
                for j in range(self.b):
                    torch.mean(square[j:j + 1, :, :q], dim=-1, keepdim=True,
                               out=var[j:j + 1, :, :q])
                    torch.mean(square[j:j + 1, :, q:], dim=-1, keepdim=True,
                               out=var[j:j + 1, :, q:])
            else:
                var = self.hvar
                for j in range(self.b):
                    torch.mean(square[j:j + 1], dim=-1, keepdim=True, out=var[j:j + 1])
            return weight * (f * torch.rsqrt(var + self.eps)).to(x.dtype)

        def _project(self, x, *pairs):
            ops = tuple((module.weight.t(), dst) for module, dst in pairs)
            for _, side, _ in self.jobs:
                side.wait_stream(self.root)
            for j, side, _ in self.jobs:
                with torch.cuda.stream(side):
                    for w, dst in ops:
                        torch.mm(x[j], w, out=dst[j].view(1, -1))
            j = self.primary
            for w, dst in ops:
                torch.mm(x[j], w, out=dst[j].view(1, -1))
            for _, side, _ in self.jobs:
                self.root.wait_stream(side)

        def _segment(self, i):
            if i == 0:
                torch.index_select(self.core.embed_tokens.weight, 0, self.ids,
                                   out=self.x[:, 0])
                for j in range(self.b):
                    cos, sin = self.core.rotary_emb(self.x[j:j + 1], self.pos[j:j + 1])
                    self.cos[j].copy_(cos)
                    self.sin[j].copy_(sin)
            else:
                prev = self.layers[i - 1]
                self._project(self.context, (prev.self_attn.o_proj, self.tmp))
                self.x.add_(self.tmp)
                z = self._norm(self.x, prev.post_attention_layernorm.weight)
                mlp = prev.mlp
                self._project(z, (mlp.gate_proj, self.gate), (mlp.up_proj, self.up))
                self._project(mlp.act_fn(self.gate) * self.up, (mlp.down_proj, self.tmp))
                self.x.add_(self.tmp)
            if i == len(self.layers):
                z = self._norm(self.x, self.core.norm.weight)
                self._project(z, (self.head, self.logits))
                self.result[-1].copy_(torch.isfinite(self.logits).all())
                torch.argmax(self.logits, dim=-1, out=self.ids)
                self.pos.add_(1)
                self.kv_write_positions.add_(1)
                return
            layer = self.layers[i]
            att = layer.self_attn
            z = self._norm(self.x, layer.input_layernorm.weight)
            self._project(z, (att.q_proj, self.q), (att.k_proj, self.k), (att.v_proj, self.v))
            z = self._norm(self.qk, self.qkweights[i])
            first, second = z.chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            torch.add(z * self.cos, rotated * self.sin, out=self.qk)
            self.bank[i].index_copy_(2, self.kv_write_positions, self.kvsrc)

        def _attention_row(self, i, j):
            keys, values = self.views[i][j]
            n = self.lengths[j]
            output = torch.nn.functional.scaled_dot_product_attention(
                self.queries[j], keys.narrow(2, 0, n), values.narrow(2, 0, n),
                dropout_p=0.0, is_causal=False, scale=self.scales[i], enable_gqa=True)
            self.targets[j].copy_(output)

        def _attention(self, i):
            if not self.jobs:
                self._attention_row(i, self.primary)
                return
            self.ready.record(self.root)
            self._attention_row(i, self.primary)
            for j, side, done in self.jobs:
                with torch.cuda.stream(side):
                    side.wait_event(self.ready)
                    self._attention_row(i, j)
                    done.record(side)
            for _, _, done in self.jobs:
                self.root.wait_event(done)

        def decode_step(self):
            count = len(self.layers)
            for i in range(count + 1):
                if not self.warm:
                    self._segment(i)
                else:
                    if i == len(self.graphs):
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(pool=self.pool)
                        try:
                            self._segment(i)
                        finally:
                            graph.capture_end()
                        self.graphs.append(graph)
                    self.graphs[i].replay()
                if i < count:
                    self._attention(i)
            self.warm = True
            values = self.result.tolist()
            if not values[-1]:
                raise ValueError("nonfinite logits")
            self.lengths = [n + 1 for n in self.lengths]
            return values[:-1]

    def _step(self, rows):
        active = {r["rid"]: r for r in rows}
        new = [r for r in rows if r["step"] == 0]
        if new:
            slots = []
            start = 0
            for row in new:
                seq = prompt(row, self.history)
                self.history[row["session"]] = seq
                end = start + len(seq) + row["output_tokens"] - 1
                slots.append((row["rid"], start, end))
                start = end
            self.groups.append((slots, None, None))
        keep = []
        result = {}
        for slots, bank, decoder in self.groups:
            group = [active[k] for k, _, _ in slots]
            seqs = [self.history[r["session"]] for r in group]
            if bank is None:
                bank, tokens = self._prefill(slots, seqs)
            else:
                if decoder is None:
                    decoder = self._Decode(self.model, slots, bank, seqs, self.stream)
                tokens = decoder.decode_step()
            live = []
            for slot, row, seq, token in zip(slots, group, seqs, tokens, strict=True):
                seq.append(token)
                result[row["rid"]] = token
                if row["step"] + 1 < row["output_tokens"]:
                    live.append(slot)
            if live:
                keep.append((live, bank, decoder if len(live) == len(slots) else None))
        self.groups = keep
        return [result[row["rid"]] for row in rows]

    @torch.inference_mode()
    def step(self, rows):
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            return self._step(rows)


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
