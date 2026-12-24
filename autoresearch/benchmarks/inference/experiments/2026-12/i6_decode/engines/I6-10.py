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
        self.compute = torch.cuda.Stream(device=device)
        self.keys_stream = torch.cuda.Stream(device=device)
        self.values_stream = torch.cuda.Stream(device=device)
        self.compute.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = {}

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    class State:
        pass

    def _choose(self, logits):
        token = logits.argmax(-1)
        return token.masked_fill_(~torch.isfinite(logits).all(), -1)

    def _allocate(self, cache, token, length, outputs):
        s = self.State()
        layers = self.model.model.layers
        a = layers[0].self_attn
        w = a.q_proj.weight
        d = a.head_dim
        nq = a.q_proj.out_features // d
        nk = a.k_proj.out_features // d
        pitch = (length + outputs - 1) | 1
        s.length = length
        s.steps = 0
        s.token = token
        s.pos = torch.full((1,), length, dtype=torch.long, device=self.device)
        s.x = w.new_empty((1, a.q_proj.in_features))
        s.o = torch.empty_like(s.x)
        s.up = w.new_empty((1, layers[0].mlp.up_proj.out_features))
        s.rot = w.new_empty((4, d // 2))
        s.qkv = w.new_empty((nq + 2 * nk, d))
        s.q = s.qkv[:nq].view(1, -1)
        s.k = s.qkv[nq:nq + nk].view(1, -1)
        s.v = s.qkv[nq + nk:].view(1, -1)
        s.qk = s.qkv[:nq + nk]
        s.query = s.qkv[:nq].view(1, nq, 1, d)
        s.pair = s.qkv[nq:].view(2, nk, 1, d).transpose(0, 1)
        s.weights = []
        s.banks = []
        s.graphs = [None] * (len(layers) + 1)
        s.memory = w.new_empty((len(layers), nk, 2, pitch, d))
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            bank = s.memory[i]
            key, value = bank.unbind(1)
            key[:, :length].copy_(cache.layers[i].keys[0])
            value[:, :length].copy_(cache.layers[i].values[0])
            s.banks.append((bank, key.unsqueeze(0), value.unsqueeze(0),
                            attn.o_proj.weight.t(), attn.scaling))
            s.weights.append(torch.cat((attn.q_norm.weight.expand(nq, -1),
                                        attn.k_norm.weight.expand(nk, -1)), dim=0))
        return s

    def _prefill(self, row):
        slot = row["session"]
        seq = prompt(row, self.history)
        self.history[slot] = seq
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        cache = None
        for offset in range(0, len(seq), CHUNK):
            logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
        token = self._choose(logits)
        if row["output_tokens"] > 1:
            self.groups[row["rid"]] = self._allocate(cache, token, len(seq), row["output_tokens"])
        return token

    def _segment(self, s, i):
        net = self.model.model
        layers = net.layers
        x = s.x
        if i == 0:
            x.copy_(net.embed_tokens(s.token))
            cos, sin = net.rotary_emb(x.unsqueeze(1), s.pos.view(1, 1))
            c0, c1 = cos.reshape(-1).chunk(2)
            s0, s1 = sin.reshape(-1).chunk(2)
            torch.stack((c0, -s0, s1, c1), out=s.rot)
        else:
            prev = layers[i - 1]
            mlp = prev.mlp
            x.add_(s.o)
            h = prev.post_attention_layernorm(x)
            self.keys_stream.wait_stream(self.compute)
            with torch.cuda.stream(self.keys_stream):
                torch.mm(h, mlp.up_proj.weight.t(), out=s.up)
            gate = mlp.act_fn(mlp.gate_proj(h))
            self.compute.wait_stream(self.keys_stream)
            x.add_(mlp.down_proj(gate * s.up))
            if i == len(layers):
                logits = self.model.lm_head(net.norm(x))
                s.token.copy_(self._choose(logits))
                s.pos.add_(1)
                return
        layer = layers[i]
        attn = layer.self_attn
        h = layer.input_layernorm(x)
        self.keys_stream.wait_stream(self.compute)
        self.values_stream.wait_stream(self.compute)
        with torch.cuda.stream(self.keys_stream):
            torch.mm(h, attn.k_proj.weight.t(), out=s.k)
        with torch.cuda.stream(self.values_stream):
            torch.mm(h, attn.v_proj.weight.t(), out=s.v)
        torch.mm(h, attn.q_proj.weight.t(), out=s.q)
        self.compute.wait_stream(self.keys_stream)
        z = s.qk.float()
        variance = z.pow(2).mean(-1, keepdim=True)
        z = (z * torch.rsqrt(variance + attn.q_norm.variance_epsilon)).to(s.qk.dtype)
        z = z * s.weights[i]
        half = attn.head_dim // 2
        products = z.view(-1, 1, 2, half) * s.rot.view(1, 2, 2, half)
        torch.add(products[:, :, 0], products[:, :, 1], out=s.qk.view(-1, 2, half))
        self.compute.wait_stream(self.values_stream)
        s.banks[i][0].index_copy_(2, s.pos, s.pair)

    def _run_segment(self, s, i):
        if s.steps < 3:
            self._segment(s, i)
            return
        graph = s.graphs[i]
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            self._segment(s, i)
            graph.capture_end()
            s.graphs[i] = graph
        graph.replay()

    def _decode(self, s):
        s.length += 1
        n = s.length
        for i, (_, key, value, weight, scale) in enumerate(s.banks):
            self._run_segment(s, i)
            attended = torch.nn.functional.scaled_dot_product_attention(
                s.query, key[:, :, :n], value[:, :, :n],
                dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=True)
            torch.mm(attended.reshape(1, -1), weight, out=s.o)
        self._run_segment(s, len(s.banks))
        s.steps += 1
        return s.token

    @torch.inference_mode()
    def step(self, rows):
        result = []
        with torch.cuda.stream(self.compute):
            for row in rows:
                rid = row["rid"]
                if row["step"] == 0:
                    chosen = self._prefill(row)
                else:
                    chosen = self._decode(self.groups[rid])
                token = int(chosen.item())
                if token < 0:
                    raise ValueError("nonfinite logits")
                self.history[row["session"]].append(token)
                result.append(token)
                if row["step"] + 1 >= row["output_tokens"]:
                    self.groups.pop(rid, None)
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
