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
        self.core = model.model
        self.layers = self.core.layers
        a = self.layers[0].self_attn
        self.dim = a.head_dim
        self.nq = a.q_proj.out_features // self.dim
        self.nk = a.k_proj.out_features // self.dim
        self.eps = model.config.rms_norm_eps
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = []
        self.qk_weights = None

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _pick(self, logits):
        valid = torch.isfinite(logits).all(dim=-1)
        return logits.argmax(dim=-1).masked_fill_(~valid, -1)

    def _prefill(self, group, rows):
        if self.qk_weights is None:
            self.qk_weights = []
            for layer in self.layers:
                a = layer.self_attn
                self.qk_weights.append(torch.cat((a.q_norm.weight.expand(self.nq, -1),
                                                  a.k_norm.weight.expand(self.nk, -1)), dim=0))
        bases = {}
        capacity = 0
        for row in rows:
            slot = row["session"]
            seq = prompt(row, self.history)
            self.history[slot] = seq
            bases[row["rid"]] = capacity
            capacity += len(seq) + row["output_tokens"] - 1
        group["bases"] = bases
        banks = [torch.empty((2, self.nk, capacity, self.dim), dtype=torch.bfloat16,
                             device=self.device) for _ in self.layers]
        group["banks"] = banks
        tokens = []
        for row in rows:
            seq = self.history[row["session"]]
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            tokens.append(self._pick(logits))
            start = bases[row["rid"]]
            end = start + len(seq)
            for bank, layer in zip(banks, cache.layers, strict=True):
                bank[0, :, start:end].copy_(layer.keys[0])
                bank[1, :, start:end].copy_(layer.values[0])
            del cache
        return torch.cat(tokens).tolist()

    def _linear(self, module, x, out=None):
        if out is None:
            out = x.new_empty((x.shape[0], module.out_features))
        weight = module.weight.t()
        for j in range(x.shape[0]):
            src = x[j].view(1, -1)
            dst = out[j].view(1, -1)
            if module.bias is None:
                torch.mm(src, weight, out=dst)
            else:
                torch.addmm(module.bias, src, weight, out=dst)
        return out

    def _rms(self, x, weight, split=0):
        f = x.float()
        squares = f.pow(2)
        variance = f.new_empty((*f.shape[:-1], 1))
        for j in range(x.shape[0]):
            if split:
                torch.mean(squares[j:j + 1, :split], dim=-1, keepdim=True,
                           out=variance[j:j + 1, :split])
                torch.mean(squares[j:j + 1, split:], dim=-1, keepdim=True,
                           out=variance[j:j + 1, split:])
            else:
                torch.mean(squares[j:j + 1], dim=-1, keepdim=True,
                           out=variance[j:j + 1])
        return weight * (f * torch.rsqrt(variance + self.eps)).to(x.dtype)

    def _piece(self, i, banks, d, previous):
        if i == 0:
            x = self.core.embed_tokens(d["ids"])
            cos, sin = self.core.rotary_emb(x.unsqueeze(1), d["pos"].unsqueeze(1))
        else:
            x, cos, sin, _ = previous
            layer = self.layers[i - 1]
            x = x + self._linear(layer.self_attn.o_proj, d["attention"])
            h = self._rms(x, layer.post_attention_layernorm.weight)
            mlp = layer.mlp
            gate = self._linear(mlp.gate_proj, h)
            up = self._linear(mlp.up_proj, h)
            x = x + self._linear(mlp.down_proj, mlp.act_fn(gate) * up)
        if i == len(self.layers):
            h = self._rms(x, self.core.norm.weight)
            logits = self._linear(self.model.lm_head, h)
            d["ids"].copy_(self._pick(logits))
            d["pos"].add_(1)
            d["write"].add_(1)
            return None
        layer = self.layers[i]
        a = layer.self_attn
        h = self._rms(x, layer.input_layernorm.weight)
        b = x.shape[0]
        boundary = self.nq + self.nk
        packed = x.new_empty((b, boundary + self.nk, self.dim))
        self._linear(a.q_proj, h, packed[:, :self.nq])
        self._linear(a.k_proj, h, packed[:, self.nq:boundary])
        self._linear(a.v_proj, h, packed[:, boundary:])
        qk = self._rms(packed[:, :boundary], self.qk_weights[i], self.nq)
        left, right = qk.chunk(2, dim=-1)
        rotated = torch.cat((-right, left), dim=-1)
        torch.add(qk * cos, rotated * sin, out=packed[:, :boundary])
        kv = packed[:, self.nq:].view(b, 2, self.nk, self.dim).permute(1, 2, 0, 3)
        banks[i].index_copy_(2, d["write"], kv)
        return x, cos, sin, packed[:, :self.nq]

    def _decode(self, group, rows):
        sequences = [self.history[r["session"]] for r in rows]
        starts = [group["bases"][r["rid"]] for r in rows]
        spans = [(start, start + len(seq)) for start, seq in zip(starts, sequences, strict=True)]
        warm = "decode" not in group
        if warm:
            group["decode"] = {
                "ids": torch.tensor([seq[-1] for seq in sequences], dtype=torch.long, device=self.device),
                "pos": torch.tensor([len(seq) - 1 for seq in sequences], dtype=torch.long, device=self.device),
                "write": torch.tensor([end - 1 for _, end in spans], dtype=torch.long, device=self.device),
                "attention": torch.empty((len(rows), self.nq * self.dim), dtype=torch.bfloat16, device=self.device),
                "graphs": [],
                "pool": torch.cuda.graph_pool_handle(),
            }
        d = group["decode"]
        graphs = d["graphs"]
        banks = group["banks"]
        state = None
        for i in range(len(self.layers) + 1):
            if warm:
                state = self._piece(i, banks, d, state)
            elif i < len(graphs):
                graph, state = graphs[i]
                graph.replay()
            else:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=d["pool"])
                state = self._piece(i, banks, d, state)
                graph.capture_end()
                graphs.append((graph, state))
                graph.replay()
            if i == len(self.layers):
                break
            queries = state[3]
            outputs = []
            scale = self.layers[i].self_attn.scaling
            for j, (start, end) in enumerate(spans):
                q = queries[j].view(1, 1, self.nq, self.dim).transpose(1, 2)
                k = banks[i][0, :, start:end].unsqueeze(0)
                v = banks[i][1, :, start:end].unsqueeze(0)
                y = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, dropout_p=0.0, is_causal=False, scale=scale,
                    enable_gqa=self.nq != self.nk)
                outputs.append(y.transpose(1, 2).reshape(1, -1))
            torch.cat(outputs, dim=0, out=d["attention"])
        return d["ids"].tolist()

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self.stream):
            new = [r for r in rows if r["step"] == 0]
            active = {r["rid"]: r for r in rows}
            result = {}
            if new:
                self.groups.append({"keys": [r["rid"] for r in new]})
            keep = []
            for group in self.groups:
                keys = group["keys"]
                batch = [active[k] for k in keys]
                if "banks" not in group:
                    tokens = self._prefill(group, batch)
                else:
                    tokens = self._decode(group, batch)
                if -1 in tokens:
                    raise ValueError("nonfinite logits")
                live = []
                for r, token in zip(batch, tokens, strict=True):
                    self.history[r["session"]].append(token)
                    result[r["rid"]] = token
                    if r["step"] + 1 < r["output_tokens"]:
                        live.append(r["rid"])
                if live:
                    if len(live) != len(keys):
                        group.pop("decode", None)
                    group["keys"] = live
                    keep.append(group)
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
