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
        self._stream = torch.cuda.Stream(device=device)
        self._stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(self._stream), torch.no_grad():
            self._packed = [torch.cat((layer.mlp.gate_proj.weight,
                                       layer.mlp.up_proj.weight), dim=0)
                            for layer in model.model.layers]
            self._token = torch.empty((1, 1), dtype=torch.long, device=device)
        self._bank = None
        self._graphs = {}
        self._pool = None
        self._warmed = False
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        with torch.cuda.stream(self._stream):
            self._token.zero_()
            if self._bank is not None:
                self._bank.zero_()

    class _Prefix:
        def __init__(self, bank, position):
            self.bank = bank
            self.position = position

        def get_seq_length(self, layer_idx=0):
            return self.position

        def update(self, key_states, value_states, layer_idx, *args, **kwargs):
            block = self.bank[layer_idx]
            p = self.position
            torch.stack((key_states[0, :, 0], value_states[0, :, 0]),
                        dim=0, out=block[p])
            k, v = block[:p + 1].unbind(1)
            return k.unsqueeze(0).transpose(1, 2), v.unsqueeze(0).transpose(1, 2)

    def _bind(self, cache, length, capacity):
        layers = cache.layers
        first = layers[0].keys
        if self._bank is None or self._bank.shape[1] < capacity:
            self._graphs.clear()
            self._pool = torch.cuda.graph_pool_handle()
            self._bank = first.new_empty((len(layers), capacity, 2,
                                          first.shape[1], first.shape[-1]))
        for i, layer in enumerate(layers):
            torch.stack((layer.keys[0].transpose(0, 1),
                         layer.values[0].transpose(0, 1)),
                        dim=1, out=self._bank[i, :length])

    def _choose(self, logits):
        token = logits.argmax(dim=-1, keepdim=True)
        return token.masked_fill_(~torch.isfinite(logits).all(), -1)

    def _decode(self, position):
        base = self.model.model
        cache = self._Prefix(self._bank, position)
        h = base.embed_tokens(self._token)
        positions = torch.full_like(self._token, position)
        rope = base.rotary_emb(h, positions)
        for layer, packed in zip(base.layers, self._packed, strict=True):
            attn, _ = layer.self_attn(
                hidden_states=layer.input_layernorm(h),
                position_embeddings=rope,
                attention_mask=None,
                position_ids=positions,
                past_key_values=cache)
            h = h + attn
            x = layer.post_attention_layernorm(h)
            gate, up = torch.nn.functional.linear(x, packed).chunk(2, dim=-1)
            h = h + layer.mlp.down_proj(layer.mlp.act_fn(gate) * up)
        logits = self.model.lm_head(base.norm(h))[:, -1]
        self._token.copy_(self._choose(logits))

    def _advance(self, position):
        if not self._warmed:
            self._decode(position)
            self._warmed = True
        else:
            graph = self._graphs.get(position)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=self._pool)
                try:
                    self._decode(position)
                finally:
                    graph.capture_end()
                self._graphs[position] = graph
            graph.replay()
        return self._token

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
        live = row["step"] + 1 < row["output_tokens"]
        if row["step"] == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            chosen = self._choose(logits)
            if live and not self.groups:
                self._bind(cache, len(seq), len(seq) + row["output_tokens"] - 1)
                self._token.copy_(chosen)
                cache = None
        else:
            seq = self.history[slot]
            cache = self.groups.pop(rid)
            if cache is None:
                chosen = self._advance(len(seq) - 1)
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
                chosen = self._choose(logits)
        token = int(chosen.item())
        if token < 0:
            raise ValueError("nonfinite logits")
        seq.append(token)
        if live:
            self.groups[rid] = cache
        elif cache is None:
            self._token.zero_()
            self._bank.zero_()
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self._stream):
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
