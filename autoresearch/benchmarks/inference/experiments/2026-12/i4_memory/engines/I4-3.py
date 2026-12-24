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
        budget = int(sys.argv[2])
        limit = budget * 100 // 76 - 1536 * 2**20
        total = sum(p.numel() * p.element_size() for p in model.parameters())
        layers = model.model.layers
        sample = layers[0].mlp.down_proj.weight
        size = sample.numel() * sample.element_size()
        count = 1 + (total - limit + size - 1) // size if total > limit else 0
        selected = []
        for i, layer in enumerate(layers):
            n = (i + 1) * count // len(layers) - i * count // len(layers)
            if n >= 2:
                selected.append(layer.mlp.gate_proj)
            if n >= 3:
                selected.append(layer.mlp.up_proj)
            if n >= 1:
                selected.append(layer.mlp.down_proj)
        self.host = []
        for proj in selected:
            self.host.append(proj.weight.detach().contiguous().pin_memory())
            proj.weight = None
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        model.model.to(device)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
        else:
            model.lm_head.to(device)
        if selected:
            self.slot = torch.empty(sample.numel(), dtype=sample.dtype, device=device)
            self.transfer = torch.cuda.Stream(device=device)
            self.consumed = torch.cuda.Event()
            self.ready = torch.cuda.Event()
            for proj, weight in zip(selected, self.host, strict=True):
                proj.weight = torch.nn.Parameter(self.slot.view_as(weight), requires_grad=False)
                proj.register_forward_pre_hook(self._wait_weight)
                proj.register_forward_hook(self._advance_weight)
        self.reset()

    def _stage_weight(self):
        self.consumed.record()
        self.transfer.wait_event(self.consumed)
        with torch.cuda.stream(self.transfer):
            self.slot.copy_(self.host[self.cursor].view(-1), non_blocking=True)
            self.ready.record()

    def _wait_weight(self, module, args):
        self.ready.wait()

    def _advance_weight(self, module, args, output):
        self.cursor += 1
        if self.cursor < len(self.host):
            self._stage_weight()

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        if self.host:
            self.cursor = 0
            self._stage_weight()
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    @torch.inference_mode()
    def step(self, rows):
        # One cohort per admission step. A finished slot never participates again.
        new = [r for r in rows if r["step"] == 0]
        active = {r["rid"]: r for r in rows}
        result = {}
        if new:
            self.groups.append(([r["rid"] for r in new], None, None))
        keep = []
        for keys, cache, mask in self.groups:
            group = [active[k] for k in keys]
            slots = [r["session"] for r in group]
            if cache is None:
                for row, slot in zip(group, slots, strict=True):
                    self.history[slot] = prompt(row, self.history)
                width = max(len(self.history[k]) for k in slots)
                ids = torch.zeros((len(slots), width), dtype=torch.long, device=self.device)
                padded = any(len(self.history[k]) != width for k in slots)
                if padded:
                    mask = torch.zeros_like(ids)
                for i, k in enumerate(slots):
                    seq = self.history[k]
                    ids[i, -len(seq):] = torch.tensor(seq, device=self.device)
                    if padded:
                        mask[i, -len(seq):] = 1
                for offset in range(0, width, CHUNK):
                    end = offset + CHUNK
                    logits, cache = self.forward(ids[:, offset:end],
                                                 None if mask is None else mask[:, :end], cache)
            else:
                ids = torch.tensor([[self.history[k][-1]] for k in slots], device=self.device)
                if mask is not None:
                    mask = torch.cat([mask, torch.ones_like(ids)], dim=1)
                logits, cache = self.forward(ids, mask, cache)
            if not torch.isfinite(logits).all():
                raise ValueError("nonfinite logits")
            live = []
            for i, (r, token) in enumerate(zip(group, logits.argmax(-1).tolist(), strict=True)):
                self.history[slots[i]].append(token)
                result[r["rid"]] = token
                if r["step"] + 1 < r["output_tokens"]:
                    live.append(i)
            if live:
                if len(live) != len(keys):
                    index = torch.tensor(live, device=self.device)
                    cache.batch_select_indices(index)
                    if mask is not None:
                        mask = mask.index_select(0, index)
                keep.append(([keys[i] for i in live], cache, mask))
        self.groups = keep
        return [result[row["rid"]] for row in rows]


def main():
    if sys.argv[1] != "small" or torch.cuda.device_count() != 1:
        raise RuntimeError("one GPU required, small backend only")
    # Reserve space for CUDA, KV and the layer being transferred on the I4 caps.
    budget = int(sys.argv[2])
    model = AutoModelForCausalLM.from_pretrained(
        "/weights", local_files_only=True, use_safetensors=True, trust_remote_code=False,
        device_map={"": "cpu"},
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
