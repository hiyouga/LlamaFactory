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
        from transformers.cache_utils import DynamicCache

        class SessionCache(DynamicCache):
            def __init__(self, config):
                super().__init__(config=config)
                self.depth = config.num_hidden_layers
                self.heads = config.num_key_value_heads
                self.width = config.head_dim
                self.capacity = 0
                self.prompt_len = 0
                self.blocks = []
                self.kv = []
                self.used = [0] * self.depth

            def reserve(self, capacity, prefix):
                self.used = [prefix] * self.depth
                if capacity <= self.capacity:
                    return
                shape = (2, self.heads, capacity, self.width)
                size = 2 * self.heads * capacity * self.width
                blocks = []
                recycled = 0
                for block in self.blocks:
                    count = block.numel() // size
                    if count:
                        blocks.append(block.view(-1)[:count * size].view(count, *shape))
                        recycled += count
                if recycled < self.depth:
                    blocks.append(torch.empty((self.depth - recycled, *shape),
                                              dtype=torch.bfloat16, device=device))
                slots = [slot for block in blocks for slot in block.unbind(0)]
                if prefix:
                    # Enlarged slots move toward higher addresses within each block.
                    for i in range(self.depth - 1, -1, -1):
                        src = self.kv[i][:, :, :prefix, :]
                        if i < recycled:
                            src = src.clone()
                        slots[i][:, :, :prefix, :].copy_(src)
                self.blocks = blocks
                self.kv = slots
                self.capacity = capacity

            def get_seq_length(self, layer_idx=0):
                return self.used[layer_idx]

            def get_mask_sizes(self, query_length, layer_idx=0):
                return self.used[layer_idx] + query_length, 0

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                start = self.used[layer_idx]
                end = start + key_states.shape[-2]
                if end > self.capacity:
                    raise ValueError("KV capacity exceeded")
                buf = self.kv[layer_idx]
                buf[:1, :, start:end, :].copy_(key_states)
                buf[1:, :, start:end, :].copy_(value_states)
                self.used[layer_idx] = end
                return buf[:1, :, :end, :], buf[1:, :, :end, :]

        self.cache_type = SessionCache
        self.model = model
        self.device = device
        self.reset()

    def reset(self):
        self.history = {}
        self.caches = {}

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
        if not rows:
            return []
        packed = []
        pending = []
        for row in rows:
            slot = row["session"]
            start = len(packed)
            if row["step"] == 0:
                seq = prompt(row, self.history)
                previous = self.history.get(slot, [])
                if row["turn"] == 1 or slot not in self.caches:
                    self.caches[slot] = self.cache_type(self.model.config)
                cache = self.caches[slot]
                prefix = 0
                limit = min(cache.prompt_len, cache.get_seq_length(), len(seq) - 1)
                while prefix + CHUNK <= limit:
                    end = prefix + CHUNK
                    if previous[prefix:end] != seq[prefix:end]:
                        break
                    prefix = end
                cache.reserve(len(seq) + row["output_tokens"] - 1, prefix)
                cache.prompt_len = len(seq)
                self.history[slot] = seq
                packed.extend(seq[prefix:])
            else:
                cache = self.caches[slot]
                packed.append(self.history[slot][-1])
            pending.append((cache, start, len(packed)))

        ids = torch.tensor(packed, dtype=torch.long, device=self.device).unsqueeze(0)
        outputs = []
        for cache, start, stop in pending:
            for offset in range(start, stop, CHUNK):
                end = min(offset + CHUNK, stop)
                logits, cache = self.forward(ids[:, offset:end], None, cache)
            outputs.append(logits)
        logits = torch.cat(outputs, dim=0)
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        tokens = logits.argmax(-1).tolist()
        for row, token in zip(rows, tokens, strict=True):
            self.history[row["session"]].append(token)
        return tokens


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
