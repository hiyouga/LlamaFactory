"""Qwen4 text decoding, BF16 weights, one CUDA device + resident host RAM.
Load safetensors in shard order. No model code from the repo or disk paging.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

os.environ["USE_HUB_KERNELS"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from torch import nn
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForMultimodalLM

LOCK = Path("/task/model.json")
LOCK_HASH = "c156766cc28c084ce75b277717c14a8a8d4f1761c0cdd5291250ed386176c212"
NGRAM = ".ple.ple_embedding.ngram_embedding."
LARGE = re.compile(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.")


def ensure(ok, what):
    if not ok:
        raise ValueError(what)


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(file, spec):
    ensure(file.is_file() and not file.is_symlink() and file.stat().st_size == spec["size"], file.name)
    if "sha256" in spec:
        ensure(digest(file) == spec["sha256"], "SHA256 mismatch: " + file.name)
    else:
        raw = file.read_bytes()
        ensure(
            hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == spec["git_blob_sha1"],
            "Git blob mismatch: " + file.name,
        )


def manifest(folder):
    ensure(digest(LOCK) == LOCK_HASH, "manifest digest")
    lock = json.loads(LOCK.read_text())
    expected = {f for f in lock["files"] if f.endswith(".safetensors")}
    ensure({f.name for f in folder.glob("*.safetensors")} == expected, "incomplete or extra shards")
    for name, spec in lock["files"].items():
        p = folder / name
        ensure(p.resolve() == p and p.is_file() and p.stat().st_size == spec["size"], "snapshot " + name)
        if name not in expected:
            verify(p, spec)
    return lock


class ExpertBuffers:
    """Two reusable GPU banks shared by all host expert layers."""

    def __init__(self, original):
        self.stream = torch.cuda.Stream()
        self.ready = [torch.cuda.Event() for _ in range(2)]
        self.arrived = [torch.cuda.Event() for _ in range(8)]
        self.free = [torch.cuda.Event() for _ in range(2)]
        self.banks = []
        for slot in range(2):
            gate, down = (
                torch.empty((8, *w.shape[1:]), dtype=w.dtype, device="cuda").unbind(0)
                for w in (original.gate_up_proj, original.down_proj)
            )
            self.banks.append(tuple(zip(gate, down)))
            self.free[slot].record()

    def fill(self, slot, current, weights, ids, cached, additions):
        bank = list(self.banks[slot])
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(self.free[slot])
            for j, expert in enumerate(ids):
                pair = cached.get(expert)
                if pair is not None:
                    bank[j] = pair
                    continue
                if expert in additions:
                    bank[j] = additions[expert]
                    cached[expert] = bank[j]
                dst_gate, dst_down = bank[j]
                src_gate, src_down = weights[expert]
                dst_gate.copy_(src_gate, non_blocking=True)
                dst_down.copy_(src_down, non_blocking=True)
            self.ready[slot].record(self.stream)
        current.wait_event(self.ready[slot])
        return bank


class DecodeExperts:
    """Fixed expert buffers and capture resources shared by decode layers."""

    def __init__(self, original):
        self.gate, self.down = (
            torch.empty((8, *w.shape[1:]), dtype=w.dtype, device="cuda")
            for w in (original.gate_up_proj, original.down_proj)
        )
        self.pairs = tuple(zip(self.gate.unbind(0), self.down.unbind(0)))
        self.capture_stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()

    def compute(self, x, scores, act):
        result = torch.zeros_like(x)
        linear = nn.functional.linear
        parts = scores.split(1, dim=1)
        for i, (gate_up, down) in enumerate(self.pairs):
            gate, up = linear(x, gate_up).chunk(2, dim=-1)
            hidden = linear(act(gate) * up, down)
            result.add_((hidden * parts[i]).to(result.dtype))
        return result

    def capture(self, fn):
        current = torch.cuda.current_stream(self.gate.device)
        stream = self.capture_stream
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            fn()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=self.pool)
            output = fn()
            graph.capture_end()
        current.wait_stream(stream)
        return graph, output


class DecodeMoE(nn.Module):
    """Capture each layer's fixed weights and single-token computation."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        self.x = None
        self.route_graph = None
        self.graph = None

    @property
    def experts(self):
        return self.block.experts

    def _route(self):
        block = self.block
        x = self.x
        shared = block.shared_expert(x)
        _, weights, indices = block.gate(x)
        ordered, perm = indices[0].sort()
        scores = weights.index_select(1, perm)
        shared = nn.functional.sigmoid(block.shared_expert_gate(x)) * shared
        return ordered, scores, shared

    def _project(self):
        experts = self.experts
        decode = experts.decode
        if experts.staging is None:
            ordered, scores, shared = self._route()
            torch.index_select(experts.blocks[0], 0, ordered, out=decode.gate)
            torch.index_select(experts.blocks[1], 0, ordered, out=decode.down)
        else:
            scores = self.scores
            shared = self.shared
        return decode.compute(self.x, scores, experts.act_fn) + shared

    def forward(self, hidden_states):
        batch, length, dim = hidden_states.shape
        if batch != 1 or length != 1:
            return self.block(hidden_states)
        x = hidden_states.view(1, dim)
        if self.x is None:
            self.x = torch.empty_like(x)
        self.x.copy_(x)
        experts = self.experts
        decode = experts.decode
        if experts.staging is not None:
            if self.route_graph is None:
                self.route_graph, outputs = decode.capture(self._route)
                self.ordered, self.scores, self.shared = outputs
            self.route_graph.replay()
            experts.stage(self.x, self.ordered.tolist())
        if self.graph is None:
            self.graph, self.output = decode.capture(self._project)
        self.graph.replay()
        return self.output.view(batch, length, dim)


class RoutedExperts(nn.Module):
    """Preserve eager expert order while overlapping host transfers with GPU work."""

    def __init__(self, original, decode, staging=None):
        super().__init__()
        self.decode = decode
        self.staging = staging
        self.act_fn = original.act_fn
        self.blocks = nn.ParameterList()
        gate = self._expert_views(original.gate_up_proj)
        down = self._expert_views(original.down_proj)
        self.weights = tuple(zip(gate, down))
        self.heat = None
        if staging is not None:
            # Only immutable parameter replicas persist between requests.
            gate_slots, down_slots = (
                torch.empty((22, *w.shape), dtype=w.dtype, device="cuda").unbind(0)
                for w in self.weights[0]
            )
            self.spare = list(zip(gate_slots, down_slots))
            self.cached = {}

    def _plan_prompt(self, ids, sizes, n):
        counts = dict(zip(ids, sizes))
        self.heat = [0.0] * len(self.weights)
        for expert, count in counts.items():
            self.heat[expert] = 8.0 * count / n
        cached = self.cached
        spare = self.spare
        for expert in tuple(cached):
            if expert not in counts:
                spare.append(cached.pop(expert))
        additions = {}
        for expert in sorted(ids, key=counts.__getitem__, reverse=True):
            if not spare:
                break
            if expert not in cached:
                additions[expert] = spare.pop()
        return additions

    def stage(self, x, ids):
        cached = self.cached
        spare = self.spare
        staging = self.staging
        current = torch.cuda.current_stream(x.device)
        hits = []
        misses = []
        heat = self.heat
        if heat is None:
            heat = [0.0] * len(self.weights)
        else:
            heat = [value * 0.875 for value in heat]
        self.heat = heat
        for i, expert in enumerate(ids):
            heat[expert] += 1.0
            if expert in cached:
                hits.append(i)
            else:
                misses.append(i)

        if misses:
            needed = len(misses) - len(spare)
            if needed > 0:
                active = set(ids)
                victims = sorted((e for e in cached if e not in active), key=heat.__getitem__)
                for expert in victims[:needed]:
                    spare.append(cached.pop(expert))
            stream = staging.stream
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for i in misses:
                    expert = ids[i]
                    pair = spare.pop()
                    cached[expert] = pair
                    src_gate, src_down = self.weights[expert]
                    pair[0].copy_(src_gate, non_blocking=True)
                    pair[1].copy_(src_down, non_blocking=True)
                    staging.arrived[i].record(stream)

        # Populate fixed graph addresses while the copy stream fetches misses.
        pairs = self.decode.pairs
        for i in hits:
            src_gate, src_down = cached[ids[i]]
            dst_gate, dst_down = pairs[i]
            dst_gate.copy_(src_gate, non_blocking=True)
            dst_down.copy_(src_down, non_blocking=True)
        for i in misses:
            current.wait_event(staging.arrived[i])
            src_gate, src_down = cached[ids[i]]
            dst_gate, dst_down = pairs[i]
            dst_gate.copy_(src_gate, non_blocking=True)
            dst_down.copy_(src_down, non_blocking=True)

    def _expert_views(self, weight):
        if self.staging is None:
            self.blocks.append(weight)
            return weight.unbind(0)
        rows = []
        # Bound individual pinned allocations to 8 MiB for gate/up and 4 MiB for down.
        for group in weight.detach().split(2, dim=0):
            block = nn.Parameter(group.pin_memory(), requires_grad=False)
            self.blocks.append(block)
            rows.extend(block.unbind(0))
        return rows

    def forward(self, x, indices, scores):
        n = x.shape[0]
        route = indices.cpu()
        # Match torch.where on the eager [expert, top_k, token] mask.
        ordered, perm = route.transpose(0, 1).reshape(-1).sort(stable=True)
        unique, counts = torch.unique_consecutive(ordered, return_counts=True)
        ids = unique.tolist()
        sizes = counts.tolist()
        perm = perm.to(x.device, non_blocking=True)
        tokens = perm.remainder(n)
        positions = torch.div(perm, n, rounding_mode="floor")
        inputs = x.index_select(0, tokens).split(sizes, dim=0)
        weights = scores[tokens, positions, None].split(sizes, dim=0)
        rows = tokens.split(sizes, dim=0)

        result = torch.zeros_like(x)
        staging = self.staging
        source = self.weights
        act = self.act_fn
        linear = nn.functional.linear
        if staging is None:
            width = max(1, len(ids))
        else:
            width = 8
            current = torch.cuda.current_stream(x.device)
            additions = self._plan_prompt(ids, sizes, n)
            staging.stream.wait_stream(current)

        for start in range(0, len(ids), width):
            batch = ids[start:start + width]
            if staging is not None:
                slot = (start // width) & 1
                bank = staging.fill(slot, current, source, batch, self.cached, additions)
            for j, expert in enumerate(batch):
                i = start + j
                gate_up, down = source[expert] if staging is None else bank[j]
                gate, up = linear(inputs[i], gate_up).chunk(2, dim=-1)
                hidden = linear(act(gate) * up, down)
                hidden = (hidden * weights[i]).to(result.dtype)
                result.index_add_(0, rows[i], hidden)
            if staging is not None:
                staging.free[slot].record(current)
        return result


def device_for(key, resident):
    m = LARGE.match(key)
    if key.startswith("model.visual.") or NGRAM in key or (m and int(m[1]) >= resident):
        return "cpu"
    return "cuda"


def place(model, key, value):
    parent, name = key.rsplit(".", 1)
    module = model.get_submodule(parent)
    old = getattr(module, name)
    ensure(value.shape == old.shape and value.dtype == old.dtype, f"wrong state for {key}")
    if name in module._parameters:
        setattr(module, name, nn.Parameter(value, requires_grad=False))
    else:
        ensure(name in module._buffers, "unregistered " + key)
        setattr(module, name, value)


@torch.no_grad()
def materialize(model, folder, index, files, resident):
    state = model.state_dict()
    pieces = {}
    targets = {}
    pending = set(state)
    skipped = []
    for key in index:
        if key.startswith("mtp."):
            skipped.append(key)
            continue
        if NGRAM + "shard_" in key:
            left, num = key.split("shard_")
            number = int(num.split(".")[0])
            target = left + "weight"
            pieces.setdefault(target, []).append(number)
            targets[key] = (target, number)
        else:
            targets[key] = (key, None)
    ensure(set(target for target, n in targets.values()) == pending, "missing or extra base model tensors")
    merged = {}
    for key, ids in pieces.items():
        parts = model.config.text_config.split_ngram_parts
        ensure(sorted(ids) == list(range(parts)) and state[key].shape[0] % parts == 0, "ngram shards")
        merged[key] = torch.empty(state[key].shape, dtype=state[key].dtype, device="cpu")
    shards = sorted(set(index.values()))
    ensure(set(shards) == {k for k in files if k.endswith(".safetensors")}, "index/manifest disagreement")
    for i, file in enumerate(shards):
        path = folder / file
        verify(path, files[file])
        with safe_open(path, framework="pt", device="cpu") as fh:
            ensure(set(fh.keys()) == {k for k, x in index.items() if x == file}, "shard index " + file)
            for key in fh.keys():
                if key in skipped:
                    continue
                target, part = targets[key]
                raw = fh.get_tensor(key)
                want = state[target]
                if part is not None:
                    matrix = merged[target]
                    step = matrix.shape[0] // len(pieces[target])
                    ensure(raw.shape == (step, matrix.shape[1]) and raw.dtype == want.dtype, "ngram dimensions")
                    matrix.narrow(0, step * part, step).copy_(raw)
                else:
                    ensure(raw.shape == want.shape, "shape mismatch " + key)
                    ensure(
                        raw.dtype == want.dtype or (raw.is_floating_point() and want.is_floating_point()),
                        "dtype mismatch " + key,
                    )
                    # An independent copy prevents back-and-forth reads from the USB drive.
                    place(model, target, raw.to(device_for(target, resident), dtype=want.dtype, copy=True))
                    pending.remove(target)
                del raw
        print("VERIFIED_LOADED", i + 1, len(shards), file, flush=True)
    for key, value in merged.items():
        place(model, key, value)
        pending.remove(key)
    ensure(not pending, "uninitialized weights")
    for key, x in list(model.named_buffers()):
        if key not in state:
            ensure(not x.is_meta, "missing buffer " + key)
            place(model, key, x.to(device_for(key, resident)))
    ensure(all(not x.is_meta for x in list(model.parameters()) + list(model.buffers())), "meta tensors remain")
    staging = None
    decode = DecodeExperts(model.model.language_model.layers[0].mlp.experts)
    for i, layer in enumerate(model.model.language_model.layers):
        if i >= resident and staging is None:
            staging = ExpertBuffers(layer.mlp.experts)
        layer.mlp.experts = RoutedExperts(layer.mlp.experts, decode, staging if i >= resident else None)
        layer.mlp = DecodeMoE(layer.mlp)
    return {
        "loaded_keys": len(state),
        "ngram_pieces": sum(len(v) for v in pieces.values()),
        "skipped_mtp_keys": len(skipped),
        "verified_shards": len(shards),
    }


class Engine:
    def __init__(self, path, resident=12):
        start = time.perf_counter()
        ensure(torch.cuda.device_count() == 1, "expected one GPU")
        folder = Path(path).resolve(strict=True)
        lock = manifest(folder)
        config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
        ensure(config.model_type == "qwen4_moe" and 0 <= resident <= 12, "architecture or memory plan")
        with init_empty_weights(include_buffers=False):
            self.model = AutoModelForMultimodalLM.from_config(
                config, attn_implementation="eager", dtype=torch.bfloat16
            ).eval()
        self.model.set_experts_implementation("eager")
        idx = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        self.info = materialize(self.model, folder, idx, lock["files"], resident)
        self.model.eval()
        self.reset()
        torch.cuda.synchronize()
        self.info.update(
            repo=lock["repo"],
            revision=lock["revision"],
            manifest_sha256=LOCK_HASH,
            total_bytes=sum(x["size"] for x in lock["files"].values()),
            verified_files=len(lock["files"]),
            resident_expert_layers=resident,
            loaded_s=time.perf_counter() - start,
            parameter_bytes={
                d: sum(x.numel() * x.element_size() for x in self.model.parameters() if x.device.type == d)
                for d in ("cpu", "cuda")
            },
        )
        print("MODEL_READY", json.dumps(self.info), flush=True)

    def reset(self):
        self.cache = None
        for layer in self.model.model.language_model.layers:
            layer.mlp.experts.heat = None

    @torch.inference_mode()
    def step(self, ids, new_request):
        if new_request:
            self.reset()
        out = self.model(input_ids=ids, cache=self.cache, use_cache=True, logits_to_keep=1)
        self.cache = out.cache
        ensure(self.cache is not None, "missing cache")
        return out.logits[0, -1].float()
