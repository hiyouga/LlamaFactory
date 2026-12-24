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
        from transformers import DynamicCache

        class SessionCache(DynamicCache):
            def __init__(self, config, slot, inputs, capacity, hot):
                super().__init__(config=config)
                self.slot = slot
                self.inputs = inputs
                self.capacity = capacity
                self.hot = hot
                self.pos = 0
                self.stop = 0
                self.prefix = []
                self.raw = {}
                self.expanded = {}
                self.wide = False
                self.graphs = {}
                self.pool = None

            def get_seq_length(self, layer_idx=0, **kwargs):
                return self.pos

            def get_mask_sizes(self, *args, **kwargs):
                return self.stop, 0

            def crop(self, max_length):
                if max_length < 0:
                    max_length += self.pos
                if not 0 <= max_length <= self.pos:
                    raise ValueError('invalid cache length')
                self.pos = self.stop = max_length

            def prepare_expanded(self, shared, copies):
                if not self.expanded:
                    shared = 0
                if shared == self.pos:
                    return
                width = self.inputs.shape[1]
                for index, pair in self.raw.items():
                    if index not in self.expanded:
                        self.expanded[index] = tuple(
                            x.new_empty((x.shape[0], x.shape[1], copies, width, x.shape[-1]))
                            for x in pair)
                    for src, dst in zip(pair, self.expanded[index], strict=True):
                        dst[:, :, :, shared:self.pos].copy_(src[:, :, shared:self.pos].unsqueeze(2))

            def update(self, key_states, value_states, layer_idx, *args, **kwargs):
                a, b = self.pos, self.stop
                if layer_idx not in self.raw:
                    self.raw[layer_idx] = tuple(
                        x.new_empty((x.shape[0], x.shape[1], self.capacity, x.shape[-1]))
                        for x in (key_states, value_states))
                k, v = self.raw[layer_idx]
                k[:, :, a:b].copy_(key_states)
                v[:, :, a:b].copy_(value_states)
                if self.wide:
                    ek, ev = self.expanded[layer_idx]
                    ek[:, :, :, a:b].copy_(key_states.unsqueeze(2))
                    ev[:, :, :, a:b].copy_(value_states.unsqueeze(2))
                    return ek.flatten(1, 2)[:, :, :b], ev.flatten(1, 2)[:, :, :b]
                if a == 0:
                    return key_states.contiguous(), value_states.contiguous()
                return k[:, :, :b], v[:, :, :b]

        self.cache_type = SessionCache
        cfg = model.config
        self.copies = cfg.num_attention_heads // cfg.num_key_value_heads
        self.attentions = tuple(
            module for module in model.modules()
            if self.copies > 1 and getattr(module, 'num_key_value_groups', None) == self.copies)
        if len(self.attentions) != cfg.num_hidden_layers:
            self.attentions = ()
        self.stream = None
        if torch.device(device).type == 'cuda':
            self.stream = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        self.reset()

    def reset(self):
        self.history = {}
        self.groups = {}
        self.saved = None

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _block(self, ids, cache, wide):
        if not wide:
            return self.forward(ids, None, cache)[0]
        cache.wide = True
        try:
            for module in self.attentions:
                module.num_key_value_groups = 1
            return self.forward(ids, None, cache)[0]
        finally:
            for module in self.attentions:
                module.num_key_value_groups = self.copies
            cache.wide = False

    def _prefill(self, row):
        slot = row['session']
        seq = prompt(row, self.history)
        width = len(seq)
        capacity = width + row['output_tokens'] - 1
        limit = (width - 1) // CHUNK * CHUNK
        hot = not self.groups
        cache = self.saved if hot else None
        if hot:
            self.saved = None
        if (cache is None or cache.slot != slot or row.get('turn') == 1
                or cache.inputs.shape[1] != width or cache.capacity < capacity):
            cache = None
            inputs = torch.empty((1, width), dtype=torch.long, device=self.device)
            cache = self.cache_type(self.model.config, slot, inputs, capacity, hot)
        shared = 0
        available = min(limit, len(cache.prefix), cache.get_seq_length())
        while shared + CHUNK <= available:
            end = shared + CHUNK
            if seq[shared:end] != cache.prefix[shared:end]:
                break
            shared = end
        if shared < cache.get_seq_length():
            cache.crop(shared - cache.get_seq_length())
        cache.prefix = seq[:limit] if hot else []
        source = torch.tensor(seq[shared:], dtype=torch.long).unsqueeze(0)
        cache.inputs[:, shared:].copy_(source, non_blocking=True)
        for offset in range(shared, width, CHUNK):
            end = min(offset + CHUNK, width)
            cache.stop = end
            ids = cache.inputs[:, offset:end]
            wide = bool(hot and self.attentions and offset > 0
                        and end - offset > 1)
            if wide and offset == CHUNK:
                cache.prepare_expanded(shared, self.copies)
            if hot and self.stream is not None and offset >= 2 * CHUNK:
                if offset not in cache.graphs:
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=cache.pool)
                    try:
                        static_logits = self._block(ids, cache, wide)
                    finally:
                        graph.capture_end()
                    if cache.pool is None:
                        cache.pool = graph.pool()
                    cache.graphs[offset] = (graph, static_logits)
                graph, logits = cache.graphs[offset]
                graph.replay()
            else:
                logits = self._block(ids, cache, wide)
            cache.pos = end
        history = None
        if 'prompt_ids' not in row:
            history = seq
            self.history[slot] = history
        return logits, cache, history

    def _step(self, rows):
        result = []
        for row in rows:
            rid = row['rid']
            if row['step'] == 0:
                logits, cache, history = self._prefill(row)
            else:
                cache, previous, history = self.groups.pop(rid)
                ids = torch.tensor([[previous]], dtype=torch.long, device=self.device)
                cache.stop = cache.pos + 1
                logits, _ = self.forward(ids, None, cache)
                cache.pos = cache.stop
            if not torch.isfinite(logits).all():
                raise ValueError('nonfinite logits')
            token = logits.argmax(-1).item()
            result.append(token)
            if history is not None:
                history.append(token)
            if row['step'] + 1 < row['output_tokens']:
                self.groups[rid] = (cache, token, history)
            elif cache.hot:
                target = len(cache.prefix)
                if target < cache.get_seq_length():
                    cache.crop(target - cache.get_seq_length())
                self.saved = cache
        return result

    @torch.inference_mode()
    def step(self, rows):
        if self.stream is None:
            return self._step(rows)
        with torch.cuda.stream(self.stream):
            return self._step(rows)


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
