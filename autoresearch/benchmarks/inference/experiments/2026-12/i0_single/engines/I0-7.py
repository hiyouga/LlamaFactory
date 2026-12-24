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
        from transformers.cache_utils import DynamicCache

        class PairedCache(DynamicCache):
            bank = None
            pos = 0

            def get_seq_length(self, *args, **kwargs):
                return self.pos

            def get_mask_sizes(self, *args, **kwargs):
                return self.pos + 1, 0

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                block = self.bank[layer_idx]
                end = self.pos + 1
                torch.cat((key_states, value_states), dim=0,
                          out=block[:, :, self.pos:end, :])
                return block[:1, :, :end, :], block[1:, :, :end, :]

        self._paired = PairedCache(config=model.config)
        self._graphs = {}
        self._pool = None
        self._warmed = False
        self._stream = None
        if torch.device(device).type == 'cuda' and all(p.is_cuda for p in model.parameters()):
            self._token = torch.empty((1, 1), dtype=torch.long, device=device)
            self._stream = torch.cuda.Stream(device=device)
            self._stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    @torch.inference_mode()
    def reset(self):
        self.history = {}
        self.groups = {}
        self._busy = False
        self._paired.pos = 0
        if self._paired.bank is not None:
            with torch.cuda.stream(self._stream):
                self._paired.bank.zero_()
                self._token.zero_()

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _bind(self, cache, length, capacity):
        layers = cache.layers
        key = layers[0].keys
        bank = self._paired.bank
        if bank is None or bank.size(3) < capacity:
            self._graphs.clear()
            self._pool = None
            self._warmed = False
            bank = key.new_empty((len(layers), 2, key.size(1), capacity, key.size(-1)))
            self._paired.bank = bank
        for block, layer in zip(bank, layers, strict=True):
            torch.cat((layer.keys, layer.values), dim=0,
                      out=block[:, :, :length, :])
        self._paired.pos = length

    def _select(self, logits):
        valid = torch.isfinite(logits).all(dim=-1, keepdim=True)
        torch.argmax(logits, dim=-1, keepdim=True, out=self._token)
        self._token.masked_fill_(~valid, -1)

    def _compute(self):
        logits, _ = self.forward(self._token, None, self._paired)
        self._select(logits)

    def _decode(self, length):
        self._paired.pos = length
        graph = self._graphs.get(length)
        if graph is None:
            if not self._warmed:
                self._compute()
                self._warmed = True
                return
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self._pool)
            try:
                self._compute()
            finally:
                graph.capture_end()
            if self._pool is None:
                self._pool = graph.pool()
            self._graphs[length] = graph
        graph.replay()

    def _single(self, row):
        rid = row['rid']
        slot = row['session']
        live = row['step'] + 1 < row['output_tokens']
        if row['step'] == 0:
            seq = prompt(row, self.history)
            self.history[slot] = seq
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for offset in range(0, len(seq), CHUNK):
                logits, cache = self.forward(ids[:, offset:offset + CHUNK], None, cache)
            if live and self._stream is not None and not self._busy:
                self._bind(cache, len(seq), len(seq) + row['output_tokens'] - 1)
                cache = self._paired
                self._select(logits)
        else:
            seq = self.history[slot]
            cache = self.groups.pop(rid)
            if cache is self._paired:
                self._decode(len(seq) - 1)
            else:
                ids = torch.tensor([[seq[-1]]], dtype=torch.long, device=self.device)
                logits, cache = self.forward(ids, None, cache)
        if cache is self._paired:
            token = self._token.item()
            if token < 0:
                raise ValueError("nonfinite logits")
            self._busy = live
        else:
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            token = logits.argmax(-1).item()
        seq.append(token)
        if live:
            self.groups[rid] = cache
        return token

    @torch.inference_mode()
    def step(self, rows):
        with torch.cuda.stream(self._stream):
            return [self._single(row) for row in rows]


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
