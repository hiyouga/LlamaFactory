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
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))
        self.plan = None
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        self.busy = False
        if self.plan is not None:
            with torch.cuda.stream(self.stream):
                self.plan.clear()

    class _Decode:
        def __init__(self, model, capacity):
            self.base = model.model
            self.head = model.lm_head
            self.blocks = self.base.layers
            self.eps = model.config.rms_norm_eps
            self.capacity = capacity
            a = self.blocks[0].self_attn
            self.dim = a.head_dim
            self.nq = a.q_proj.out_features // self.dim
            nk = a.k_proj.out_features // self.dim
            ref = a.q_proj.weight
            self.kv = ref.new_empty((len(self.blocks), 2, 1, nk, capacity, self.dim))
            self.memory = [pair.unbind(0) for pair in self.kv.unbind(0)]
            self.context = ref.new_empty((1, self.nq, 1, self.dim))
            self.ids = torch.empty((1, 1), dtype=torch.long, device=ref.device)
            self.pos = torch.empty((1,), dtype=torch.long, device=ref.device)
            self.invalid = torch.full_like(self.ids, -1)
            self.weights = []
            self.scales = []
            for block in self.blocks:
                attn = block.self_attn
                self.weights.append(torch.cat((attn.q_norm.weight.expand(self.nq, -1),
                                               attn.k_norm.weight.expand(nk, -1)), dim=0))
                self.scales.append(attn.scaling)
            self.pool = torch.cuda.graph_pool_handle()
            self.graphs = []
            self.warm = 0
            self.length = 0

        def clear(self):
            self.length = 0
            self.kv.zero_()
            self.ids.zero_()
            self.pos.zero_()
            self.context.zero_()

        def start(self, cache, length, token):
            for (keys, values), layer in zip(self.memory, cache.layers, strict=True):
                keys.narrow(2, 0, length).copy_(layer.keys)
                values.narrow(2, 0, length).copy_(layer.values)
            self.length = length
            self.pos.fill_(length)
            self.ids.fill_(token)

        def rms(self, x, weight):
            f = x.float()
            inv = torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)
            rounded = torch.empty_like(x)
            torch.mul(f, inv, out=rounded)
            return weight * rounded

        def segment(self, i, previous):
            if i == 0:
                h = self.base.embed_tokens(self.ids)
                cos, sin = self.base.rotary_emb(h, self.pos.view(1, 1))
                cos = cos.reshape(1, self.dim)
                sin = sin.reshape(1, self.dim)
            else:
                h, cos, sin, _ = previous
                block = self.blocks[i - 1]
                h = h + block.self_attn.o_proj(self.context.view(1, 1, -1))
                h = h + block.mlp(self.rms(h, block.post_attention_layernorm.weight))
            if i == len(self.blocks):
                logits = self.head(self.rms(h, self.base.norm.weight))
                valid = torch.isfinite(logits).all()
                torch.where(valid, logits.argmax(-1), self.invalid, out=self.ids)
                self.pos.add_(1)
                return None
            block = self.blocks[i]
            attn = block.self_attn
            x = self.rms(h, block.input_layernorm.weight)
            q = attn.q_proj(x).view(-1, self.dim)
            k = attn.k_proj(x).view(-1, self.dim)
            v = attn.v_proj(x).view(1, -1, 1, self.dim)
            qk = self.rms(torch.cat((q, k), dim=0), self.weights[i])
            half = self.dim // 2
            rotated = torch.cat((-qk[:, half:], qk[:, :half]), dim=-1)
            qk = qk * cos + rotated * sin
            query = qk[:self.nq].view(1, 1, self.nq, self.dim).transpose(1, 2)
            key = qk[self.nq:].view(1, -1, 1, self.dim)
            keys, values = self.memory[i]
            keys.index_copy_(2, self.pos, key)
            values.index_copy_(2, self.pos, v)
            return h, cos, sin, query

        def attend(self, i, query, length):
            keys, values = self.memory[i]
            out = torch.nn.functional.scaled_dot_product_attention(
                query, keys.narrow(2, 0, length), values.narrow(2, 0, length),
                dropout_p=0.0, is_causal=False, scale=self.scales[i], enable_gqa=True)
            self.context.copy_(out)

        def advance(self):
            length = self.length + 1
            if self.graphs:
                for i, (graph, state) in enumerate(self.graphs):
                    graph.replay()
                    if state is not None:
                        self.attend(i, state[3], length)
            else:
                capture = self.warm >= 3
                state = None
                for i in range(len(self.blocks) + 1):
                    if capture:
                        graph = torch.cuda.CUDAGraph()
                        graph.capture_begin(pool=self.pool)
                    state = self.segment(i, state)
                    if capture:
                        graph.capture_end()
                        self.graphs.append((graph, state))
                        graph.replay()
                    if state is not None:
                        self.attend(i, state[3], length)
                self.warm += 1
            self.length = length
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

    def _pick(self, logits):
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        return logits.argmax(-1).item()

    def _request(self, row):
        rid = row["rid"]
        slot = row["session"]
        step = row["step"]
        if step == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            token = self._pick(logits)
        else:
            seq = self.history[slot]
            cache = self.groups.pop(rid)
            if not self.busy:
                length = len(seq) - 1
                needed = length + row["output_tokens"] - step
                if self.plan is None or self.plan.capacity < needed:
                    capacity = ((needed + CHUNK - 1) // CHUNK) * CHUNK
                    self.plan = self._Decode(self.model, capacity)
                self.plan.start(cache, length, seq[-1])
                cache = self.plan
                self.busy = True
            if cache is self.plan:
                token = cache.advance()
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
                token = self._pick(logits)
        seq.append(token)
        if step + 1 < row["output_tokens"]:
            self.groups[rid] = cache
        elif cache is self.plan:
            self.busy = False
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self.stream):
            return [self._request(row) for row in rows]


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
