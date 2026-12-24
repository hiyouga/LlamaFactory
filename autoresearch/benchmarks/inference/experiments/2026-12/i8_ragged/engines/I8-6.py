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
        self.streams = []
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

    @staticmethod
    def _pick(logits):
        return torch.where(torch.isfinite(logits).all(-1), logits.argmax(-1), -1)

    def _kv(self, slab, member):
        _, _, base, capacity = member
        heads = self.model.config.num_key_value_heads
        return slab.narrow(0, base, 2 * heads * capacity).view(
            2, 1, heads, capacity, -1).unbind(0)

    def _prefill(self, rows):
        cfg = self.model.config
        core = self.model.model
        root = self.streams[0]
        members = []
        inputs = []
        total = 0
        for row in rows:
            slot = row['session']
            seq = prompt(row, self.history)
            self.history[slot] = seq
            capacity = len(seq) + row['output_tokens'] - 1
            members.append((row['rid'], slot, total, capacity))
            total += 2 * cfg.num_key_value_heads * capacity
            inputs.append(torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0))
        bank = torch.empty((len(core.layers), total, core.layers[0].self_attn.head_dim),
                           device=self.device, dtype=core.embed_tokens.weight.dtype)
        peers = self.streams[1:len(rows)]
        for stream in peers:
            stream.wait_stream(root)
        scores = []
        for i, (member, ids) in enumerate(zip(members, inputs, strict=True)):
            with torch.cuda.stream(self.streams[i]):
                cache = None
                width = ids.shape[1]
                for start in range(0, width, CHUNK):
                    logits, cache = self.forward(ids[:, start:start + CHUNK], None, cache)
                scores.append(logits)
                for j, layer in enumerate(cache.layers):
                    k, v = self._kv(bank[j], member)
                    k.narrow(2, 0, width).copy_(layer.keys)
                    v.narrow(2, 0, width).copy_(layer.values)
                del cache
        for stream in peers:
            root.wait_stream(stream)
        return members, bank, self._pick(torch.cat(scores, dim=0)).tolist()

    def _decoder(self, members, bank):
        from torch.nn.functional import scaled_dot_product_attention

        core = self.model.model
        blocks = core.layers
        cfg = self.model.config
        b = len(members)
        nq = cfg.num_attention_heads
        nk = cfg.num_key_value_heads
        d = blocks[0].self_attn.head_dim
        scale = blocks[0].self_attn.scaling
        eps = cfg.rms_norm_eps
        root = self.streams[0]
        peers = self.streams[1:b]
        slots = [m[1] for m in members]
        starts = [len(self.history[s]) - 1 for s in slots]
        ids = torch.tensor([self.history[s][-1] for s in slots],
                           device=self.device, dtype=torch.long)
        pos = torch.tensor(starts, device=self.device, dtype=torch.long)
        indices = torch.tensor(
            [base + h * capacity + p
             for (_, _, base, capacity), p in zip(members, starts, strict=True)
             for h in range(2 * nk)], device=self.device, dtype=torch.long)
        raw = bank.new_empty((b, nq + 2 * nk, d))
        qdst, kdst, vdst = raw.flatten(1).split((nq * d, nk * d, nk * d), dim=1)
        rotated = bank.new_empty((b, nq + nk, d))
        context = bank.new_empty((b, nq * d))
        queries = [rotated[i, :nq].view(1, 1, nq, d).transpose(1, 2) for i in range(b)]
        qk_weights = [torch.cat((block.self_attn.q_norm.weight.expand(nq, -1),
                                 block.self_attn.k_norm.weight.expand(nk, -1)), dim=0)
                      for block in blocks]

        def project_group(x, layers, outputs=None):
            weights = tuple(layer.weight.t() for layer in layers)
            if outputs is None:
                outputs = tuple(x.new_empty((b, weight.shape[1])) for weight in weights)

            def run(i):
                row = x[i:i + 1]
                for weight, out in zip(weights, outputs, strict=True):
                    torch.mm(row, weight, out=out[i].view(1, -1))

            if peers:
                fork = root.record_event()
                for stream in peers:
                    stream.wait_event(fork)
            run(0)
            for i, stream in enumerate(peers, 1):
                with torch.cuda.stream(stream):
                    run(i)
            for stream in peers:
                root.wait_stream(stream)
            return outputs

        def project(x, layer):
            return project_group(x, (layer,))[0]

        def rms(x, weight, qk=False):
            z = x.float()
            squares = z.pow(2)
            if qk:
                means = [part.mean(-1, keepdim=True)
                         for row in squares.unbind(0)
                         for part in row.split((nq, nk), dim=0)]
                variance = torch.cat(means, dim=0).view(b, nq + nk, 1)
            elif b == 1:
                variance = squares.mean(-1, keepdim=True)
            else:
                variance = torch.cat([row.mean(-1, keepdim=True)
                                      for row in squares.split(1, dim=0)], dim=0)
            return weight * (z * torch.rsqrt(variance + eps)).to(x.dtype)

        def before_attention(x, j, cos, sin):
            block = blocks[j]
            attn = block.self_attn
            y = rms(x, block.input_layernorm.weight)
            project_group(y, (attn.q_proj, attn.k_proj, attn.v_proj),
                          (qdst, kdst, vdst))
            qk = rms(raw[:, :nq + nk], qk_weights[j], True)
            left, right = qk.chunk(2, dim=-1)
            half = torch.cat((-right, left), dim=-1)
            torch.add(qk * cos, half * sin, out=rotated)
            update = torch.cat((rotated[:, nq:], raw[:, nq + nk:]), dim=1)
            bank[j].index_copy_(0, indices, update.reshape(-1, d))

        def after_attention(x, block):
            x = x + project(context, block.self_attn.o_proj)
            y = rms(x, block.post_attention_layernorm.weight)
            mlp = block.mlp
            gate, up = project_group(y, (mlp.gate_proj, mlp.up_proj))
            return x + project(mlp.act_fn(gate) * up, mlp.down_proj)

        pool = torch.cuda.graph_pool_handle()
        graphs = []
        for j in range(len(blocks) + 1):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)
            try:
                if j == 0:
                    x = core.embed_tokens(ids)
                    phases = [core.rotary_emb(x[i:i + 1, None], pos[i:i + 1, None])
                              for i in range(b)]
                    if b == 1:
                        cos, sin = phases[0]
                    else:
                        cos = torch.cat([p[0] for p in phases], dim=0)
                        sin = torch.cat([p[1] for p in phases], dim=0)
                else:
                    x = after_attention(x, blocks[j - 1])
                if j < len(blocks):
                    before_attention(x, j, cos, sin)
                else:
                    logits = project(rms(x, core.norm.weight), self.model.lm_head)
                    ids.copy_(self._pick(logits))
                    pos.add_(1)
                    indices.add_(1)
            finally:
                graph.capture_end()
            graphs.append(graph)

        stages = []
        for j, graph in enumerate(graphs[:-1]):
            views = [(queries[i], *self._kv(bank[j], member))
                     for i, member in enumerate(members)]
            stages.append((graph, views))
        last = graphs[-1]
        while True:
            lengths = [len(self.history[s]) for s in slots]
            for graph, views in stages:
                graph.replay()
                outputs = [scaled_dot_product_attention(
                    q, k.narrow(2, 0, length), v.narrow(2, 0, length),
                    is_causal=False, dropout_p=0.0, scale=scale,
                    enable_gqa=nq != nk).reshape(1, nq * d)
                    for (q, k, v), length in zip(views, lengths, strict=True)]
                if b == 1:
                    context.copy_(outputs[0])
                else:
                    torch.cat(outputs, dim=0, out=context)
            last.replay()
            yield ids.tolist()

    @torch.inference_mode()
    def step(self, rows):
        if not rows:
            return []
        new = [r for r in rows if r['step'] == 0]
        active = {r['rid']: r for r in rows}
        while len(self.streams) < len(new):
            self.streams.append(torch.cuda.Stream(device=self.device))
        root = self.streams[0]
        if new:
            root.wait_stream(torch.cuda.current_stream(self.device))
        keep = []
        result = {}

        def finish(members, bank, tokens, decoder=None):
            if any(token < 0 for token in tokens):
                raise ValueError('nonfinite logits')
            live = []
            for member, token in zip(members, tokens, strict=True):
                rid, slot, _, _ = member
                row = active[rid]
                self.history[slot].append(token)
                result[rid] = token
                if row['step'] + 1 < row['output_tokens']:
                    live.append(member)
            if live:
                if decoder is None or len(live) != len(members):
                    decoder = self._decoder(live, bank)
                keep.append((live, bank, decoder))

        with torch.cuda.stream(root):
            for members, bank, decoder in self.groups:
                finish(members, bank, next(decoder), decoder)
            if new:
                finish(*self._prefill(new))
        self.groups = keep
        return [result[row['rid']] for row in rows]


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
