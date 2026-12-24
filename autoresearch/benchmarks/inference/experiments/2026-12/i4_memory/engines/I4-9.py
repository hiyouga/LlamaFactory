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
        scratch = 0
        excess = total + size - limit
        mlps = [p for layer in layers for p in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)]
        attention = [p for layer in layers for p in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj)]
        plans = {}
        for proj in mlps + attention:
            if excess <= 0:
                break
            packed, codes, bias = self._pack(proj.weight, sample.numel() // 2)
            need = max(scratch, 10 * packed.shape[-1], (3 * codes.numel() + 1) // 2)
            excess += 4 * (need - scratch)
            scratch = need
            excess -= proj.weight.nbytes - packed.nbytes - codes.nbytes
            plans[proj] = (packed, codes, bias)
            proj.weight = None
        packet = 11 * size // 16
        count = 1 + (excess + packet - 1) // packet if excess > 0 else 0
        selected = [p for i, p in enumerate(mlps) if (i + 1) * count // len(mlps) != i * count // len(mlps)]
        self.host = [plans[p][0].reshape(-1).pin_memory() for p in selected]
        tied = model.lm_head.weight is model.model.embed_tokens.weight
        model.model.to(device)
        if tied:
            model.lm_head.weight = model.model.embed_tokens.weight
        else:
            model.lm_head.to(device)
        if self.host:
            self.slot = torch.empty(self.host[0].numel(), dtype=torch.int32, device=device)
            self.transfer = torch.cuda.Stream(device=device)
            self.consumed = torch.cuda.Event()
            self.ready = torch.cuda.Event()
        if plans:
            self.decoded = torch.empty(sample.numel() // 2, dtype=torch.int32, device=device)
            self.temp = torch.empty(scratch, dtype=torch.int32, device=device)
            self.shifts = torch.tensor([5, 4, 3, 2, 1], dtype=torch.int32, device=device).view(5, 1)
            streamed = set(selected)
            words = sum(v[0].numel() for p, v in plans.items() if p not in streamed)
            patches = sum(v[1].numel() for v in plans.values())
            storage_words = torch.empty(words, dtype=torch.int32, device=device)
            corrections = torch.empty(patches, dtype=torch.int32, device=device)
            for proj, (encoded, codes, bias) in plans.items():
                on_host = proj in streamed
                if on_host:
                    source = self.slot.view_as(encoded)
                else:
                    n = encoded.numel()
                    source = storage_words[:n].view_as(encoded)
                    source.copy_(encoded)
                    storage_words = storage_words[n:]
                n = codes.numel()
                patch = corrections[:n].copy_(codes)
                corrections = corrections[n:]
                dest = self.decoded[:proj.in_features * proj.out_features // 2]
                weight = dest.view(sample.dtype).view(proj.out_features, proj.in_features)
                proj.weight = torch.nn.Parameter(weight, requires_grad=False)
                proj.register_forward_pre_hook(self._decode_hook(source, dest, patch, bias, on_host))
        self.reset()

    def _stage_weight(self):
        self.consumed.record()
        self.transfer.wait_event(self.consumed)
        with torch.cuda.stream(self.transfer):
            self.slot.copy_(self.host[self.cursor].view(-1), non_blocking=True)
            self.ready.record()

    @staticmethod
    def _pack(weight, block):
        bits = weight.detach().contiguous().view(torch.int16).reshape(-1)
        if bits.numel() > (1 << 26):
            raise ValueError("projection exceeds patch address range")
        mag = bits & 0x7fff
        counts = torch.bincount(mag >> 7, minlength=256)
        bias = int(counts.unfold(0, 8, 1).sum(1).argmax()) << 7
        mag.sub_(bias)
        delta = mag & -1024
        index = delta.nonzero().flatten()
        codes = index.int() | (delta.index_select(0, index).int() * 65536)
        parts = 2 if bits.numel() > block else 1
        lanes = ((bits & -32768) | (mag & 1023)).view(parts, 16, -1)
        packed = lanes[:, :11].contiguous()
        tail = lanes[:, 11:]
        packed[:, :5].bitwise_or_((tail & 31) << 10)
        packed[:, 5:10].bitwise_or_((tail & 0x03e0) << 5)
        for i in range(5):
            packed[:, 10].bitwise_or_((tail[:, i] >> 15) & (1 << (10 + i)))
        return packed.view(torch.int32), codes, bias

    def _decode_hook(self, source, dest, codes, bias, streamed):
        parts = source.shape[0]
        aux = self.temp[:10 * source.shape[-1]].view(10, -1)
        low, high = aux.chunk(2, dim=0)
        target = dest.view(parts, 16, -1)
        chunks = tuple((x, x[:10], x[10], y[:11], y[11:], y)
                       for x, y in zip(source.unbind(0), target.unbind(0), strict=True))
        raw = dest.view(torch.int16)
        base = bias * 0x00010001
        n = codes.numel()
        positions = self.temp[:n]
        corrections = self.temp[n:].view(torch.int16)[:n]
        upper = codes.view(torch.int16)[1::2]

        def restore(module, args):
            if streamed:
                self.ready.wait()
            for src, fields, signs, head, tail, out in chunks:
                torch.bitwise_right_shift(fields, 10, out=aux)
                aux.bitwise_and_(0x001f001f)
                torch.add(low, high, alpha=32, out=tail)
                torch.bitwise_left_shift(signs, self.shifts, out=low)
                low.bitwise_and_(~0x7fff7fff)
                tail.bitwise_or_(low)
                torch.bitwise_and(src, ~0x7c007c00, out=head)
                out.add_(base)
            if streamed:
                self._advance_weight()
            if n:
                torch.bitwise_and(codes, 0x03ffffff, out=positions)
                torch.bitwise_and(upper, -1024, out=corrections)
                raw.index_add_(0, positions, corrections)

        return restore

    def _advance_weight(self):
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
