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
        self.reset()

    def reset(self):
        self.history = {}
        self.idle = {}
        self.live = {}

    def _new_state(self, width, capacity, reusable):
        from transformers.cache_utils import Cache, DynamicLayer

        class BufferLayer(DynamicLayer):
            def __init__(self):
                super().__init__()
                self.used = 0

            def get_seq_length(self):
                return self.used

            def crop(self, max_length):
                if max_length < 0:
                    max_length += self.used
                self.used = max(0, min(self.used, max_length))

            def update(self, key_states, value_states, *args, **kwargs):
                if not self.is_initialized:
                    self.dtype = key_states.dtype
                    self.device = key_states.device
                    self.keys = key_states.new_empty((*key_states.shape[:-2], capacity, key_states.shape[-1]))
                    self.values = value_states.new_empty((*value_states.shape[:-2], capacity, value_states.shape[-1]))
                    self.is_initialized = True
                start = self.used
                end = start + key_states.shape[-2]
                self.keys[..., start:end, :].copy_(key_states)
                self.values[..., start:end, :].copy_(value_states)
                self.used = end
                return self.keys[..., :end, :], self.values[..., :end, :]

        layers = [BufferLayer() for _ in range(self.model.config.num_hidden_layers)]
        return dict(cache=Cache(layers=layers), capacity=capacity,
                    ids=torch.empty((1, width), dtype=torch.long, device=self.device),
                    token=torch.empty((1, 1), dtype=torch.long, device=self.device),
                    doc=[] if reusable else None, graphs={},
                    pool=torch.cuda.graph_pool_handle() if reusable and not self.live and not self.idle else None)

    def _trim(self, cache, length):
        current = cache.get_seq_length()
        if length < current:
            cache.crop(length - current)

    def forward(self, ids, mask, cache):
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    def _run(self, state, ids, select):
        logits, _ = self.forward(ids, None, state['cache'])
        if select:
            finite = torch.isfinite(logits).all()
            greedy = logits.argmax(-1, keepdim=True)
            state['token'].copy_(torch.where(finite, greedy, -1))

    def _prefill(self, row):
        slot = row['session']
        seq = prompt(row, self.history)
        width = len(seq)
        capacity = width + row['output_tokens']
        reusable = 'prompt_ids' in row
        state = self.idle.pop(slot, None)
        if not reusable:
            self.history[slot] = seq
            state = None
        else:
            self.history.pop(slot, None)
        if row.get('turn') == 1:
            state = None
        if state is None or state['ids'].shape[1] != width or state['capacity'] < capacity:
            state = self._new_state(width, capacity, reusable)

        start = 0
        if reusable:
            boundary = ((width - 1) // CHUNK) * CHUNK
            blocks = [seq[i:i + CHUNK] for i in range(0, boundary, CHUNK)]
            for old, current in zip(state['doc'], blocks):
                if old != current:
                    break
                start += CHUNK
            state['doc'] = blocks
        cache = state['cache']
        self._trim(cache, start)
        ids = state['ids']
        ids[0, start:].copy_(torch.tensor(seq[start:], dtype=torch.long), non_blocking=True)

        for offset in range(start, width, CHUNK):
            end = min(offset + CHUNK, width)
            part = ids[:, offset:end]
            if state['pool'] is None or offset < 3 * CHUNK:
                self._run(state, part, end == width)
                continue
            graph = state['graphs'].get(offset)
            if graph is None:
                # Real earlier chunks warm up the stream and allocate all persistent KV buffers.
                graph = torch.cuda.CUDAGraph()
                graph.capture_begin(pool=state['pool'])
                try:
                    self._run(state, part, end == width)
                finally:
                    graph.capture_end()
                state['graphs'][offset] = graph
            # Graphs share only temporary allocations and run in increasing offset order.
            graph.replay()
            for layer in cache.layers:
                layer.used = end
        return state

    def _one(self, row):
        rid = row['rid']
        slot = row['session']
        if row['step'] == 0:
            state = self._prefill(row)
            self.live[rid] = state
        else:
            state = self.live[rid]
            self._run(state, state['token'], True)
        token = state['token'].item()
        if token < 0:
            raise ValueError('nonfinite logits')
        if state['doc'] is None:
            self.history[slot].append(token)
        if row['step'] + 1 >= row['output_tokens']:
            del self.live[rid]
            if state['doc'] is not None:
                self._trim(state['cache'], len(state['doc']) * CHUNK)
                state['token'].fill_(-1)
                self.idle[slot] = state
        return token

    @torch.inference_mode()
    def step(self, rows):
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            result = [self._one(row) for row in rows]
        caller.wait_stream(self.stream)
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
