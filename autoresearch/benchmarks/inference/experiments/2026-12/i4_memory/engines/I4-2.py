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
    @torch.no_grad()
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
        mlps = [layer.mlp for layer in model.model.layers]
        self.host_pairs = []
        for mlp in mlps:
            gate = mlp.gate_proj
            up = mlp.up_proj
            pair = torch.empty((2, *gate.weight.shape), dtype=gate.weight.dtype,
                               device="cpu", pin_memory=True)
            pair[0].copy_(gate.weight)
            pair[1].copy_(up.weight)
            self.host_pairs.append(pair)
            gate.weight = None
            up.weight = None

        embedding = model.get_input_embeddings()
        head = model.get_output_embeddings()
        tied = embedding.weight is head.weight
        if tied:
            head.weight = None
        model.to(device)
        if tied:
            head.weight = embedding.weight

        pair = self.host_pairs[0]
        self.gpu_pairs = [torch.empty(pair.shape, dtype=pair.dtype, device=device)
                          for _ in range(2)]
        self.transfer = torch.cuda.Stream(device=device)
        self.transfer.wait_stream(torch.cuda.current_stream(device))
        for i, mlp in enumerate(mlps):
            slot = self.gpu_pairs[i % 2]
            mlp.gate_proj.weight = torch.nn.Parameter(slot[0], requires_grad=False)
            mlp.up_proj.weight = torch.nn.Parameter(slot[1], requires_grad=False)
            mlp.register_forward_pre_hook(self._before_mlp(i))
            mlp.register_forward_hook(self._after_mlp)
        self.reset()

    def _prefetch(self, i):
        with torch.cuda.stream(self.transfer):
            self.gpu_pairs[i % 2].copy_(self.host_pairs[i], non_blocking=True)

    def _before_mlp(self, i):
        def prepare(module, args):
            torch.cuda.current_stream(self.device).wait_stream(self.transfer)
            if i + 1 < len(self.host_pairs):
                self._prefetch(i + 1)
        return prepare

    def _after_mlp(self, module, args, output):
        # The next queued copy may reuse this layer's buffer only after its reads finish.
        self.transfer.wait_stream(torch.cuda.current_stream(self.device))

    def reset(self):
        self.history = {}
        self.groups = []

    def forward(self, ids, mask, cache):
        self._prefetch(0)
        args = {}
        if mask is not None:
            args["attention_mask"] = mask
            args["position_ids"] = (mask.cumsum(-1) - 1).clamp(min=0)[:, -ids.shape[1]:]
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True,
                         logits_to_keep=1, **args)
        return out.logits[:, -1], out.past_key_values

    @torch.inference_mode()
    def step(self, rows):
        # Keep each request's cache and BF16 matrix shapes independent.
        active = {r["rid"]: r for r in rows}
        result = {}
        for row in rows:
            if row["step"] == 0:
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
