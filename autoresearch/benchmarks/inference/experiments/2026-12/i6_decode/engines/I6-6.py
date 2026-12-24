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
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.capacity = 0
        self.segments = []
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.pending = {}
        self.busy = False
        if self.capacity:
            with torch.cuda.stream(self.stream):
                self.pages.zero_()
                self.next_id.zero_()
                self.position.zero_()
                self.context.zero_()

    def _reserve(self, required, sample):
        self.segments = []
        self.warm_steps = 0
        self.capacity = 1 << (required - 1).bit_length()
        attn = self.layers[0].self_attn
        self.dim = attn.head_dim
        self.nq = attn.q_proj.out_features // self.dim
        self.nkv = attn.k_proj.out_features // self.dim
        self.scale = attn.scaling
        self.eps = self.model.config.rms_norm_eps
        self.pages = sample.new_empty((len(self.layers), 2, 1, self.nkv, self.capacity, self.dim))
        self.kv = [tuple(page.unbind(0)) for page in self.pages.unbind(0)]
        self.context = sample.new_empty((1, self.nq, 1, self.dim))
        self.next_id = torch.empty((1, 1), dtype=torch.long, device=self.device)
        self.position = torch.empty((1,), dtype=torch.long, device=self.device)
        self.qk_weights = []
        for layer in self.layers:
            a = layer.self_attn
            self.qk_weights.append(torch.cat((a.q_norm.weight.expand(self.nq, -1),
                                              a.k_norm.weight.expand(self.nkv, -1)), dim=0))

    def _bind(self, cache, chosen, width, required):
        if required > self.capacity:
            self._reserve(required, cache.layers[0].keys)
        for (keys, values), past in zip(self.kv, cache.layers, strict=True):
            keys[:, :, :width].copy_(past.keys)
            values[:, :, :width].copy_(past.values)
        self.next_id.copy_(chosen)
        self.position.fill_(width)
        self.busy = True

    @staticmethod
    def _choose(logits):
        valid = torch.isfinite(logits).all()
        return logits.argmax(dim=-1, keepdim=True).masked_fill_(~valid, -1)

    def _segment(self, i, state):
        if i == 0:
            x = self.core.embed_tokens(self.next_id)
            cos, sin = self.core.rotary_emb(x, self.position.view(1, 1))
            cl, cr = cos.chunk(2, dim=-1)
            sl, sr = sin.chunk(2, dim=-1)
            # Coefficients indexed by input half, output half and channel.
            rotation = torch.stack((cl, sr, -sl, cr)).view(2, 2, -1)
        else:
            x, rotation, _ = state
            prev = self.layers[i - 1]
            x = x + prev.self_attn.o_proj(self.context.view(1, 1, -1))
            x = x + prev.mlp(prev.post_attention_layernorm(x))
        if i == len(self.layers):
            logits = self.model.lm_head(self.core.norm(x))[:, -1]
            self.next_id.copy_(self._choose(logits))
            self.position.add_(1)
            return None
        layer = self.layers[i]
        a = layer.self_attn
        y = layer.input_layernorm(x)
        qk = torch.cat((a.q_proj(y), a.k_proj(y)), dim=-1).view(1, -1, self.dim)
        v = a.v_proj(y).view(1, self.nkv, 1, self.dim)
        # Each reduction still spans exactly one head. Round before applying its weight.
        fp = qk.float()
        variance = fp.pow(2).mean(-1, keepdim=True)
        unit = fp * torch.rsqrt(variance + self.eps)
        qk = self.qk_weights[i] * unit.to(qk.dtype)
        # Materialize both BF16 products before adding their contributions.
        products = qk.view(-1, 2, 1, self.dim // 2) * rotation
        left, right = products.unbind(1)
        qk = (left + right).view(1, -1, self.dim)
        q, k = qk.unsqueeze(2).split((self.nq, self.nkv), dim=1)
        keys, values = self.kv[i]
        keys.index_copy_(2, self.position, k)
        values.index_copy_(2, self.position, v)
        return x, rotation, q

    def _decode(self, length):
        replay = bool(self.segments)
        record = not replay and self.warm_steps >= 3
        state = None
        for i in range(len(self.layers) + 1):
            if replay:
                graph, state = self.segments[i]
                graph.replay()
            elif record:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin()
                state = self._segment(i, state)
                graph.capture_end()
                self.segments.append((graph, state))
                graph.replay()
            else:
                state = self._segment(i, state)
            if state is not None:
                keys, values = self.kv[i]
                # The prefix ends at the current token, so all visible keys are causal.
                out = torch.nn.functional.scaled_dot_product_attention(
                    state[2], keys[:, :, :length], values[:, :, :length],
                    dropout_p=0.0, is_causal=False, scale=self.scale, enable_gqa=True)
                self.context.copy_(out)
        if not replay and not record:
            self.warm_steps += 1
        return self.next_id.item()

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _one(self, row):
        rid = row["rid"]
        slot = row["session"]
        more = row["step"] + 1 < row["output_tokens"]
        if row["step"] == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            chosen = self._choose(logits)
            if more and not self.busy:
                self._bind(cache, chosen, len(seq), len(seq) + row["output_tokens"] - 1)
                cache = None
            token = chosen.item()
        else:
            seq = self.history[slot]
            cache = self.pending.pop(rid)
            if cache is None:
                token = self._decode(len(seq))
                self.busy = more
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
                token = self._choose(logits).item()
        if token < 0:
            raise ValueError("nonfinite logits")
        seq.append(token)
        if more:
            self.pending[rid] = cache
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self.stream):
            return [self._one(row) for row in rows]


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
