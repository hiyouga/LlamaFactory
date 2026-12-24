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
        limit = budget * 100 // 76 - 1568 * 2**20
        total = sum(p.numel() * p.element_size() for p in model.parameters())
        layers = model.model.layers
        sample = layers[0].mlp.down_proj.weight
        size = sample.numel() * sample.element_size()
        excess = total + size + 3 * size // 8 - limit
        mlps = [p for layer in layers for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
        attention = [p for layer in layers for p in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj)]
        packet = 3 * size // 4
        overlap = max(0, excess // (3 * packet)) * packet
        plans = {}
        order = mlps[::3] + mlps[1::3] + mlps[2::3]
        for proj in order + attention:
            if excess <= overlap:
                break
            packed, index, values = self._pack(proj.weight, sample.numel() // 2)
            excess -= proj.weight.nbytes - packed.nbytes - index.nbytes - values.nbytes
            plans[proj] = (packed, index, values)
            proj.weight = None
        count = 1 + (excess + packet - 1) // packet if excess > 0 else 0
        eligible = [p for p in mlps if p in plans]
        selected = [p for i, p in enumerate(eligible) if (i + 1) * count // len(eligible) != i * count // len(eligible)]
        self.host = [plans[p][0].pin_memory() for p in selected]
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        model.model.to(device)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
        else:
            model.lm_head.to(device)
        if self.host:
            self.slot = torch.empty(self.host[0].shape, dtype=torch.int32, device=device)
            self.buffers = self.slot.unbind(0)
            self.host = [part for weight in self.host for part in weight.unbind(0)]
            self.transfer = torch.cuda.Stream(device=device)
            self.consumed = [torch.cuda.Event() for _ in self.buffers]
            self.ready = [torch.cuda.Event() for _ in self.buffers]
        if plans:
            self.decoded = torch.empty(sample.numel() // 2, dtype=torch.int32, device=device)
            self.temp = torch.empty(sample.numel() * 3 // 16, dtype=torch.int32, device=device)
            streamed = set(selected)
            words = sum(v[0].numel() for p, v in plans.items() if p not in streamed)
            patches = sum(v[1].numel() for v in plans.values())
            storage_words = torch.empty(words, dtype=torch.int32, device=device)
            positions = torch.empty(patches, dtype=torch.long, device=device)
            corrections = torch.empty(patches, dtype=torch.int16, device=device)
            for proj, (encoded, index, values) in plans.items():
                on_host = proj in streamed
                if on_host:
                    source = self.slot.view_as(encoded)
                else:
                    n = encoded.numel()
                    source = storage_words[:n].view_as(encoded)
                    source.copy_(encoded)
                    storage_words = storage_words[n:]
                n = index.numel()
                pos = positions[:n].copy_(index)
                val = corrections[:n].copy_(values)
                positions = positions[n:]
                corrections = corrections[n:]
                dest = self.decoded[:proj.in_features * proj.out_features // 2]
                weight = dest.view(sample.dtype).view(proj.out_features, proj.in_features)
                proj.weight = torch.nn.Parameter(weight, requires_grad=False)
                proj.register_forward_pre_hook(self._decode_hook(source, dest, pos, val, on_host))
        self.reset()

    def _stage_weight(self):
        if self.cursor >= len(self.host):
            return
        i = self.cursor % len(self.buffers)
        self.consumed[i].record()
        self.transfer.wait_event(self.consumed[i])
        with torch.cuda.stream(self.transfer):
            self.buffers[i].copy_(self.host[self.cursor], non_blocking=True)
            self.ready[i].record()
        self.cursor += 1

    @staticmethod
    def _pack(weight, block):
        bits = weight.detach().contiguous().view(torch.int16).reshape(-1)
        index = ((bits & 0x7800) != 0x3800).nonzero().flatten()
        values = bits.index_select(0, index)
        parts = 2 if bits.numel() > block else 1
        lanes = bits.view(parts, 4, -1)
        packed = (lanes[:, :3] & ~0x7800).contiguous()
        fourth = lanes[:, 3]
        code = (fourth & 0x07ff) | ((fourth >> 4) & 0x0800)
        for i in range(3):
            packed[:, i].bitwise_or_(((code >> (4 * i)) & 15) << 11)
        return packed.view(torch.int32), index, values

    def _decode_hook(self, source, dest, index, values, streamed):
        parts = source.shape[0]
        aux = self.temp[:source.numel() // parts].view(3, -1)
        a, b, c = aux.unbind(0)
        target = dest.view(parts, 4, -1)
        chunks = tuple((x, y[:3], y[3], y) for x, y in zip(source.unbind(0), target.unbind(0), strict=True))
        raw = dest.view(torch.int16)
        has_patches = index.numel() > 0

        def restore(module, args):
            for i, (src, head, tail, out) in enumerate(chunks):
                if streamed:
                    self.ready[i].wait()
                torch.bitwise_right_shift(src, 11, out=aux)
                torch.bitwise_and(src, ~0x78007800, out=head)
                if streamed:
                    self._stage_weight()
                aux.bitwise_and_(0x000f000f)
                torch.add(a, b, alpha=16, out=tail)
                tail.add_(c, alpha=256)
                torch.bitwise_and(c, 0x00080008, out=a)
                a.bitwise_left_shift_(12)
                tail.bitwise_or_(a)
                out.bitwise_or_(0x38003800)
            if has_patches:
                raw.index_copy_(0, index, values)

        return restore

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        if self.host:
            self.cursor = 0
            for _ in self.buffers:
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
        for row in new:
            self.groups.append(([row["rid"]], None, None))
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
