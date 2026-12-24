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
        from transformers import AttentionInterface
        from transformers.masking_utils import AttentionMaskInterface

        standard = AttentionInterface()["sdpa"]

        def prefix_sdpa(module, query, key, value, attention_mask,
                        dropout=0.0, scaling=None, **kwargs):
            if attention_mask is None or query.shape[1] != key.shape[1]:
                return standard(module, query, key, value, attention_mask,
                                dropout=dropout, scaling=scaling, **kwargs)
            output = torch.nn.functional.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask,
                dropout_p=dropout, is_causal=False, scale=scaling)
            return output.transpose(1, 2).contiguous(), None

        name = "shared_prefix_bias_sdpa"
        AttentionInterface.register(name, prefix_sdpa)
        AttentionMaskInterface.register(name, AttentionMaskInterface()["sdpa"])
        model.set_attn_implementation(name)
        self.model = model
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = {}
        self.graphs = {}
        self.biases = {}
        self.bank = None
        self.buffer = None
        self.positions = None
        self.pool = None
        self.owner = None
        self.prefix = []
        self.warmed = False

    def _allocate(self, width, outputs):
        from transformers import DynamicCache

        cfg = self.model.config
        device = self.device
        dtype = self.model.dtype
        heads = cfg.num_attention_heads
        kv_heads = cfg.num_key_value_heads
        repeats = heads // kv_heads
        dim = cfg.head_dim
        layers = cfg.num_hidden_layers
        capacity = ((width + outputs + 127) // 128) * 128

        class PrefixCache(DynamicCache):
            def __init__(self):
                super().__init__(config=cfg)
                self.pos = 0
                self.capacity = capacity
                self.compact = torch.empty(
                    (layers, 2, 1, kv_heads, capacity, dim),
                    device=device, dtype=dtype)
                self.expanded = torch.empty(
                    (layers, 2, 1, heads, width, dim),
                    device=device, dtype=dtype)

            def get_seq_length(self, layer_idx=0, *args, **kwargs):
                return self.pos

            def get_mask_sizes(self, query_length, layer_idx=0):
                if isinstance(query_length, torch.Tensor):
                    query_length = query_length.shape[0]
                return self.pos + query_length, 0

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                start = self.pos
                size = key_states.shape[-2]
                end = start + size
                small = self.compact[layer_idx]
                for index, states in enumerate((key_states, value_states)):
                    small[index, :, :, start:end, :].copy_(states)
                    if size > 1:
                        target = self.expanded[layer_idx, index].view(
                            1, kv_heads, repeats, width, dim)
                        target[:, :, :, start:end, :].copy_(states.unsqueeze(2))
                if start == 0:
                    return key_states, value_states
                source = self.expanded[layer_idx] if size > 1 else small
                return source[0, :, :, :end, :], source[1, :, :, :end, :]

        self.bank = PrefixCache()
        self.buffer = torch.empty((1, width), dtype=torch.long, device=device)
        self.positions = torch.arange(width, device=device).unsqueeze(0)
        self.pool = torch.cuda.graph_pool_handle()

    def _block(self, start, end):
        self.bank.pos = start
        ids = self.buffer[:, start:end]
        size = end - start
        if start == 0 or size == 1:
            return self.forward(ids, None, self.bank)[0]
        if start in self.graphs:
            graph, logits = self.graphs[start]
            graph.replay()
            return logits
        if start not in self.biases:
            self.biases[start] = torch.full(
                (1, 1, size, end), -torch.inf, dtype=self.model.dtype,
                device=self.device).triu_(diagonal=start + 1)
        bias = self.biases[start]
        positions = self.positions[:, start:end]

        def run():
            return self.model(input_ids=ids, attention_mask=bias,
                              position_ids=positions, past_key_values=self.bank,
                              use_cache=True, logits_to_keep=1).logits[:, -1]

        if not self.warmed:
            self.warmed = True
            return run()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin(pool=self.pool)
        try:
            logits = run()
        finally:
            graph.capture_end()
        self.graphs[start] = (graph, logits)
        graph.replay()
        return logits

    def _prefill(self, row, seq, serial):
        width = len(seq)
        outputs = row["output_tokens"]
        if serial and width > CHUNK and self.bank is None:
            self._allocate(width, outputs)
        if (not serial or self.bank is None or self.buffer.shape[1] != width
                or width + outputs > self.bank.capacity):
            ids = torch.tensor([seq], dtype=torch.long, device=self.device)
            cache = None
            for start in range(0, width, CHUNK):
                logits, cache = self.forward(ids[:, start:start + CHUNK], None, cache)
            return logits, cache
        slot = row["session"]
        if self.owner != slot or row.get("turn") == 1:
            self.owner = slot
            self.prefix = []
        limit = ((width - 1) // CHUNK) * CHUNK
        start = 0
        while start + CHUNK <= min(limit, len(self.prefix)):
            end = start + CHUNK
            if seq[start:end] != self.prefix[start:end]:
                break
            start = end
        self.prefix = self.prefix[:start]
        self.bank.pos = start
        self.buffer[:, start:].copy_(torch.tensor(
            [seq[start:]], dtype=torch.long, device=self.device))
        for offset in range(start, width, CHUNK):
            end = min(offset + CHUNK, width)
            logits = self._block(offset, end)
        self.bank.pos = width
        self.prefix = seq[:limit]
        return logits, self.bank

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
        current = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(current)
        serial = len(rows) == 1 and not self.groups
        result = []
        with torch.cuda.stream(self.stream):
            for row in rows:
                rid = row["rid"]
                slot = row["session"]
                if row["step"] == 0:
                    seq = prompt(row, self.history)
                    remember = "prompt_ids" not in row
                    if remember:
                        self.history[slot] = seq
                    else:
                        self.history.pop(slot, None)
                    logits, cache = self._prefill(row, seq, serial)
                else:
                    cache, previous, remember = self.groups.pop(rid)
                    ids = torch.tensor([[previous]], dtype=torch.long, device=self.device)
                    logits, cache = self.forward(ids, None, cache)
                    if cache is self.bank:
                        self.bank.pos += 1
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                token = logits.argmax(-1).item()
                result.append(token)
                if remember:
                    self.history[slot].append(token)
                if row["step"] + 1 < row["output_tokens"]:
                    self.groups[rid] = (cache, token, remember)
                elif cache is self.bank:
                    self.bank.pos = len(self.prefix)
        current.wait_stream(self.stream)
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
