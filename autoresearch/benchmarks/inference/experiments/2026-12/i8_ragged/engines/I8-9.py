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
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _pick(self, logits):
        return torch.where(torch.isfinite(logits).all(), logits.argmax(-1), -1)

    def _prefill(self, g, rows):
        starts = {}
        total = 0
        for r in rows:
            seq = prompt(r, self.history)
            self.history[r['session']] = seq
            starts[r['rid']] = total
            total += len(seq) + r['output_tokens'] - 1
        g['starts'] = starts
        scores = []
        for r in rows:
            seq = self.history[r['session']]
            ids = torch.tensor(seq, dtype=torch.long, device=self.device).unsqueeze(0)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            scores.append(logits)
            if 'kv' not in g:
                sample = cache.layers[0].keys
                g['kv'] = sample.new_empty((len(cache.layers), 2, sample.shape[1], total, sample.shape[-1]))
            start = starts[r['rid']]
            end = start + len(seq)
            for j, layer in enumerate(cache.layers):
                g['kv'][j, 0, :, start:end].copy_(layer.keys[0])
                g['kv'][j, 1, :, start:end].copy_(layer.values[0])
        return self._pick(torch.cat(scores, dim=0))

    def _plan(self, g, b):
        body = self.model.model
        first = body.layers[0]
        kv = g['kv']
        d = kv.shape[-1]
        nk = kv.shape[2]
        nq = first.self_attn.q_proj.weight.shape[0] // d
        h = body.embed_tokens.weight.shape[1]
        m = first.mlp.gate_proj.weight.shape[0]
        if 'side' not in g:
            g['side'] = [torch.cuda.Stream(device=self.device) for _ in range(b - 1)]
        p = {'stream': g['stream'], 'side': g['side'][:b - 1],
             'graphs': [], 'kv': kv, 'nq': nq, 'nk': nk,
             'feed': torch.empty((3, b), dtype=torch.long, device=self.device),
             'res': kv.new_empty((b, h)), 'out': kv.new_empty((b, h)),
             'gate': kv.new_empty((b, m)), 'up': kv.new_empty((b, m)),
             'qkv': kv.new_empty((b, nq + 2 * nk, d)), 'q': kv.new_empty((b, nq, d)),
             'cos': kv.new_empty((b, 1, d)), 'sin': kv.new_empty((b, 1, d)),
             'logits': kv.new_empty((b, self.model.lm_head.weight.shape[0])),
             'tokens': torch.empty((b,), dtype=torch.long, device=self.device)}
        p['queries'] = p['q'].view(b, 1, nq, 1, d).unbind(0)
        p['outputs'] = p['out'].split(1, dim=0)
        p['weights'] = tuple(layer.self_attn.o_proj.weight.t() for layer in body.layers)
        p['scales'] = tuple(layer.self_attn.scaling for layer in body.layers)
        if 'gains' not in g:
            g['gains'] = tuple(torch.cat((layer.self_attn.q_norm.weight.expand(nq, -1),
                                          layer.self_attn.k_norm.weight.expand(nk, -1)), dim=0)
                               for layer in body.layers)
        p['gains'] = g['gains']
        return p

    def _norm(self, x, weight, split=0):
        f = x.float()
        sq = f.square()
        variance = f.new_empty((*f.shape[:-1], 1))
        for i in range(f.shape[0]):
            if split:
                torch.mean(sq[i, :split], dim=-1, keepdim=True, out=variance[i, :split])
                torch.mean(sq[i, split:], dim=-1, keepdim=True, out=variance[i, split:])
            else:
                torch.mean(sq[i:i + 1], dim=-1, keepdim=True, out=variance[i:i + 1])
        return weight * (f * torch.rsqrt(variance + self.model.config.rms_norm_eps)).to(x.dtype)

    def _project(self, p, x, pairs):
        def project_row(i):
            row = x[i:i + 1]
            for module, dst in pairs:
                torch.mm(row, module.weight.t(), out=dst[i].view(1, -1))
        main = p['stream']
        for i, stream in enumerate(p['side'], 1):
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                project_row(i)
        project_row(0)
        for stream in p['side']:
            main.wait_stream(stream)

    def _segment(self, p, j):
        body = self.model.model
        if j == 0:
            x = body.embed_tokens(p['feed'][0])
            p['res'].copy_(x)
            cos, sin = body.rotary_emb(x.unsqueeze(1), p['feed'][1].unsqueeze(1))
            p['cos'].copy_(cos)
            p['sin'].copy_(sin)
        else:
            prev = body.layers[j - 1]
            residual = p['res'] + p['out']
            x = self._norm(residual, prev.post_attention_layernorm.weight)
            mlp = prev.mlp
            self._project(p, x, ((mlp.gate_proj, p['gate']), (mlp.up_proj, p['up'])))
            x = mlp.act_fn(p['gate']) * p['up']
            self._project(p, x, ((mlp.down_proj, p['out']),))
            torch.add(residual, p['out'], out=p['res'])
        if j == len(body.layers):
            x = self._norm(p['res'], body.norm.weight)
            self._project(p, x, ((self.model.lm_head, p['logits']),))
            p['tokens'].copy_(self._pick(p['logits']))
            return
        layer = body.layers[j]
        attn = layer.self_attn
        x = self._norm(p['res'], layer.input_layernorm.weight)
        nq, nk = p['nq'], p['nk']
        q, k, v = p['qkv'].split((nq, nk, nk), dim=1)
        self._project(p, x, ((attn.q_proj, q), (attn.k_proj, k), (attn.v_proj, v)))
        qk = self._norm(p['qkv'][:, :nq + nk], p['gains'][j], nq)
        left, right = qk.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        qk = qk * p['cos'] + rotated * p['sin']
        p['q'].copy_(qk[:, :nq])
        update = torch.stack((qk[:, nq:], v), dim=0).transpose(1, 2)
        p['kv'][j].index_copy_(2, p['feed'][2], update)

    def _attention(self, p, j, prefixes):
        from torch.nn.functional import scaled_dot_product_attention
        weight = p['weights'][j]
        for i, keys, values in prefixes:
            y = scaled_dot_product_attention(p['queries'][i], keys[j], values[j],
                                             dropout_p=0.0, is_causal=False,
                                             scale=p['scales'][j], enable_gqa=True)
            y = y.reshape(1, -1)
            torch.mm(y, weight, out=p['outputs'][i])

    def _decode(self, g, rows):
        warm = g.get('plan') is None
        if warm:
            g['plan'] = self._plan(g, len(rows))
        p = g['plan']
        seqs = [self.history[r['session']] for r in rows]
        positions = [len(seq) - 1 for seq in seqs]
        starts = [g['starts'][r['rid']] for r in rows]
        indices = [start + pos for start, pos in zip(starts, positions, strict=True)]
        feed = torch.tensor([[seq[-1] for seq in seqs], positions, indices], dtype=torch.long)
        p['feed'].copy_(feed, non_blocking=True)
        lanes = ([], [])
        costs = [0, 0]
        projection = p['weights'][0].numel()
        kv_width = 2 * p['nk'] * g['kv'].shape[-1]
        for i in sorted(range(len(rows)), key=lambda i: positions[i], reverse=True):
            length = positions[i] + 1
            view = g['kv'].narrow(3, starts[i], length)
            lane = 0 if costs[0] <= costs[1] else 1
            lanes[lane].append((i, view[:, :1].unbind(0), view[:, 1:].unbind(0)))
            costs[lane] += projection + kv_width * length
        main = p['stream']
        worker = p['side'][0] if lanes[1] else None
        graphs = p['graphs']
        count = len(self.model.model.layers)
        for j in range(count + 1):
            if warm:
                self._segment(p, j)
            elif j < len(graphs):
                graphs[j].replay()
            else:
                graph = torch.cuda.CUDAGraph()
                pool = graphs[0].pool() if graphs else None
                graph.capture_begin(pool=pool)
                self._segment(p, j)
                graph.capture_end()
                graphs.append(graph)
                graph.replay()
            if j < count:
                if worker is None:
                    self._attention(p, j, lanes[0])
                else:
                    worker.wait_stream(main)
                    with torch.cuda.stream(worker):
                        self._attention(p, j, lanes[0])
                    self._attention(p, j, lanes[1])
                    main.wait_stream(worker)
        return p['tokens']

    @torch.inference_mode()
    def step(self, rows):
        new = [r for r in rows if r['step'] == 0]
        active = {r['rid']: r for r in rows}
        result = {}
        if new:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self.groups.append({'keys': [r['rid'] for r in new], 'stream': stream})
        keep = []
        for g in self.groups:
            group = [active[k] for k in g['keys']]
            with torch.cuda.stream(g['stream']):
                if 'kv' not in g:
                    tokens = self._prefill(g, group).tolist()
                else:
                    tokens = self._decode(g, group).tolist()
            if any(token < 0 for token in tokens):
                raise ValueError('nonfinite logits')
            live = []
            for r, token in zip(group, tokens, strict=True):
                self.history[r['session']].append(token)
                result[r['rid']] = token
                if r['step'] + 1 < r['output_tokens']:
                    live.append(r['rid'])
            if live:
                if len(live) != len(group):
                    g['plan'] = None
                g['keys'] = live
                keep.append(g)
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
