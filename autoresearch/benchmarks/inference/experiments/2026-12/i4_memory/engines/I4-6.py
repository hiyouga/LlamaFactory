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
        limit = budget * 100 // 76 - 1600 * 2**20
        total = sum(p.numel() * p.element_size() for p in model.parameters())
        layers = model.model.layers
        sample = layers[0].mlp.down_proj.weight
        size = sample.numel() * sample.element_size()
        block = 3 * size // 4
        mlps = [p for layer in layers for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
        target = 5 * max(0, total - limit) // 2
        count = min(len(mlps), (target + size - 1) // size)
        selected = [p for i, p in enumerate(mlps)
                    if (i + 1) * count // len(mlps) > i * count // len(mlps)]
        remaining = target - count * size
        for layer in layers:
            if remaining <= 0:
                break
            attn = layer.self_attn
            for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
                selected.append(proj)
                remaining -= proj.weight.numel() * proj.weight.element_size()
        self.host = []
        records = []
        used = total + 2 * (size + block)
        for proj in selected:
            weight = proj.weight
            payload, table, bad, patch = self._pack(weight)
            records.append((proj, weight.shape, payload, table, bad, patch))
            used -= weight.numel() * weight.element_size()
            used += sum(t.numel() * t.element_size() for t in (payload, table, bad, patch))
            proj.weight = None
        spill = min(count, max(0, (used - limit + block - 1) // block))
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        model.model.to(device)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
        else:
            model.lm_head.to(device)
        if records:
            arena_size = sum(r[2].numel() for r in records) - spill * block
            arena = torch.empty(arena_size, dtype=torch.uint8, device=device)
            words = torch.empty(sample.numel() // 2, dtype=torch.int32, device=device)
            indices = torch.empty_like(words)
            self.blocks = {}
            self.buffers = [torch.empty(block, dtype=torch.uint8, device=device) for _ in range(min(2, spill))]
            self.transfer = torch.cuda.Stream(device=device)
            self.consumed = [torch.cuda.Event() for _ in self.buffers]
            self.ready = [torch.cuda.Event() for _ in self.buffers]
            offset = 0
            for j, (proj, shape, payload, table, bad, patch) in enumerate(records):
                if j < count and (j + 1) * spill // count > j * spill // count:
                    stream_id = len(self.host)
                    self.host.append(payload.pin_memory())
                    source = None
                else:
                    stream_id = -1
                    source = arena[offset:offset + payload.numel()]
                    source.copy_(payload)
                    offset += payload.numel()
                n = payload.numel() // 3
                dst = words[:n]
                self.blocks[proj] = (stream_id, source, table.to(device), bad.to(device),
                                     patch.to(device), dst, indices[:n])
                proj.weight = torch.nn.Parameter(dst.view(sample.dtype).view(shape), requires_grad=False)
                proj.register_forward_pre_hook(self._unpack_weight)
        self.reset()

    @staticmethod
    def _pack(weight):
        raw = weight.detach().contiguous().view(torch.uint8).view(-1, 4)
        keys = raw[:, 3].int().mul_(256).add_(raw[:, 1])
        frequent = torch.bincount(keys[::32].long(), minlength=65536).topk(256).indices
        mapping = torch.full((65536,), -1, dtype=torch.int16)
        mapping[frequent] = torch.arange(256, dtype=torch.int16)
        codes = mapping.index_select(0, keys)
        bad = (codes < 0).nonzero().flatten()
        patch = raw.view(torch.int32).flatten().index_select(0, bad)
        table = torch.zeros((256, 4), dtype=torch.uint8)
        table[:, 1].copy_(frequent & 255)
        table[:, 3].copy_(frequent >> 8)
        n = keys.numel()
        payload = torch.empty(3 * n, dtype=torch.uint8)
        payload[:n].copy_(codes.clamp_min_(0))
        payload[n:].view(-1, 2).copy_(raw[:, ::2])
        return payload, table.view(torch.int32).flatten(), bad, patch

    def _stage_weight(self, i):
        slot = i % 2
        self.consumed[slot].record()
        self.transfer.wait_event(self.consumed[slot])
        with torch.cuda.stream(self.transfer):
            self.buffers[slot].copy_(self.host[i], non_blocking=True)
            self.ready[slot].record()

    def _unpack_weight(self, module, args):
        i, source, table, bad, patch, dst, indices = self.blocks[module]
        if i >= 0:
            self.ready[i % 2].wait()
            source = self.buffers[i % 2]
        n = indices.numel()
        indices.copy_(source[:n])
        torch.index_select(table, 0, indices, out=dst)
        dst.view(torch.uint8)[::2].copy_(source[n:])
        if i >= 0 and i + 2 < len(self.host):
            self._stage_weight(i + 2)
        if bad.numel():
            dst.index_copy_(0, bad, patch)

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        for i in range(min(2, len(self.host))):
            self._stage_weight(i)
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
            self.groups.extend(([r["rid"]], None, None) for r in new)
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
