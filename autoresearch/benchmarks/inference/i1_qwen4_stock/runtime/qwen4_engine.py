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


class RoutedExperts(nn.Module):
    """Keep experts in RAM and run exactly the selected ones with native GPU eager."""

    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, x, indices, scores):
        ids, inverse = torch.unique(indices.cpu(), sorted=True, return_inverse=True)
        selected = {
            name: torch.index_select(param, 0, ids).to(x.device) for name, param in self.original.named_parameters()
        }
        return torch.func.functional_call(self.original, selected, (x, inverse.to(x.device), scores))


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
    for i, layer in enumerate(model.model.language_model.layers):
        if i >= resident:
            layer.mlp.experts = RoutedExperts(layer.mlp.experts)
    return {
        "loaded_keys": len(state),
        "ngram_pieces": sum(len(v) for v in pieces.values()),
        "skipped_mtp_keys": len(skipped),
        "verified_shards": len(shards),
    }


class Engine:
    def __init__(self, path, resident=11):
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

    @torch.inference_mode()
    def step(self, ids, new_request):
        if new_request:
            self.reset()
        out = self.model(input_ids=ids, cache=self.cache, use_cache=True, logits_to_keep=1)
        self.cache = out.cache
        ensure(self.cache is not None, "missing cache")
        return out.logits[0, -1].float()
