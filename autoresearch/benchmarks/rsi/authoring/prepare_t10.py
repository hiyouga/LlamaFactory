#!/usr/bin/env python3
"""Materialize anonymized T10 (MOSS-Image-5B Text-to-Image LoRA) public/private datasets + fixed init.safetensors.

Data source (private provenance, NEVER leaked into public/):
  BLIP3o/BLIP3o-Pretrain-Long-Caption (`sa_000000.tar`, `sa_000001.tar`)

Splits (100% disjoint by deduplicated prompt hash):
  - public:       24 steps x 4 =  96 samples (quick=2, round=24)
  - hidden_train: 200 steps x 4 = 800 samples (final=200)
  - hidden_probe:   4 steps x 4 =  16 unseen samples (replayed across 5 fixed sigmas)

Each sample has:
  - Resized RGB image saved at exact target (height, width) multiples of 16 (zero resize ambiguity)
  - Deterministic Flow Matching sigma in [0.02, 0.98] (logit-normal)
  - Deterministic CPU FP32 Gaussian noise_seed
  - Exact text_tokens (MOSS-Image Qwen3.5 chat template) + image_tokens ((H//16)*(W//16)) <= 8000
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from safetensors.torch import save_file
import torch


LORA_PROJS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")

# Realistic multi-aspect-ratio target buckets (all multiples of 16; 3,072 .. 4,992 image tokens)
ASPECT_BUCKETS: list[tuple[int, int]] = [
    (768, 1024),   # 0.75 (portrait, 3072 img tokens)
    (896, 1152),   # 0.78 (portrait, 4032 img tokens)
    (1024, 1024),  # 1.00 (square, 4096 img tokens)
    (1152, 896),   # 1.29 (landscape, 4032 img tokens)
    (1024, 768),   # 1.33 (landscape, 3072 img tokens)
    (1280, 896),   # 1.43 (wide landscape, 4480 img tokens)
    (896, 1280),   # 0.70 (tall portrait, 4480 img tokens)
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def snap_bucket(orig_w: int, orig_h: int, group_hash: str) -> tuple[int, int]:
    """Choose a deterministic target bucket (returns (width, height), both multiples of 16)."""
    ar = orig_w / max(1, orig_h)
    if abs(ar - 1.0) < 0.05:
        # For square source corpora, assign deterministic multi-aspect-ratio buckets for realistic variable-shape DiT load
        return ASPECT_BUCKETS[int(group_hash[:8], 16) % len(ASPECT_BUCKETS)]
    return min(ASPECT_BUCKETS, key=lambda wh: abs(math.log((wh[0] / wh[1]) / ar)))


def center_crop_resize(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Aspect-preserving center crop + high-quality Lanczos resize to exact (target_w, target_h)."""
    img = img.convert("RGB")
    w, h = img.size
    target_ar = target_w / target_h
    cur_ar = w / h
    if cur_ar > target_ar:
        new_w = int(round(h * target_ar))
        left = (w - new_w) // 2
        img = img.crop((left, 0, left + new_w, h))
    elif cur_ar < target_ar:
        new_h = int(round(w / target_ar))
        top = (h - new_h) // 2
        img = img.crop((0, top, w, top + new_h))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def build_moss_dit_lora_init(transformer_cfg: dict[str, Any], rank: int = 16, seed: int = 42) -> dict[str, torch.Tensor]:
    """Deterministic FP32 LoRA init for all 42 MOSSImageTransformer blocks (252 Linear layers)."""
    dim = int(transformer_cfg["dim"])          # 3072
    ffn_dim = int(transformer_cfg["ffn_dim"])  # 8192
    num_layers = int(transformer_cfg["num_layers"])  # 42

    proj_dims = {
        "q": (dim, dim),
        "k": (dim, dim),
        "v": (dim, dim),
        "o": (dim, dim),
        "ffn_up_gate": (dim, 2 * ffn_dim),
        "ffn_down": (ffn_dim, dim),
    }

    g = torch.Generator(device="cpu").manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}
    for layer_idx in range(num_layers):
        for pname in LORA_PROJS:
            in_f, out_f = proj_dims[pname]
            bound = 1.0 / math.sqrt(in_f)
            lora_a = torch.empty((rank, in_f), dtype=torch.float32).uniform_(-bound, bound, generator=g)
            lora_b = torch.zeros((out_f, rank), dtype=torch.float32)
            base_k = f"layers.{layer_idx}.proj.{pname}"
            tensors[f"{base_k}.lora_A.weight"] = lora_a.contiguous()
            tensors[f"{base_k}.lora_B.weight"] = lora_b.contiguous()
    return tensors


def deterministic_sigma_and_seed(sample_id: str) -> tuple[float, int]:
    """Deterministic Flow Matching logit-normal sigma in [0.02, 0.98] + uint32 noise seed."""
    h = int(digest("t10_fm_v1/" + sample_id)[:16], 16)
    g = torch.Generator(device="cpu").manual_seed(h & 0x7FFFFFFF)
    z = float(torch.randn((), generator=g, dtype=torch.float64).item())
    sigma = 1.0 / (1.0 + math.exp(-z))
    sigma = max(0.02, min(0.98, sigma))
    noise_seed = int(digest("t10_noise_v1/" + sample_id)[:8], 16) & 0x7FFFFFFF
    return round(sigma, 6), noise_seed


def scan_tar_shards(tar_paths: list[Path], max_needed: int = 1200) -> list[dict[str, Any]]:
    """Extract deduplicated high-res (image_bytes, prompt) pairs from WebDataset tar shards."""
    candidates: list[dict[str, Any]] = []
    seen_groups: set[str] = set()

    for tp in tar_paths:
        if not tp.exists():
            continue
        by_key: dict[str, dict[str, Any]] = {}
        with tarfile.open(tp, "r") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                if "." not in name:
                    continue
                stem, ext = name.rsplit(".", 1)
                ext = ext.lower()
                if ext not in ("jpg", "jpeg", "png", "webp", "txt", "json"):
                    continue
                raw = tf.extractfile(member)
                if raw is None:
                    continue
                data = raw.read()
                entry = by_key.setdefault(stem, {"tar": tp.name, "key": stem})
                if ext in ("jpg", "jpeg", "png", "webp"):
                    entry["img_bytes"] = data
                elif ext == "txt":
                    entry["txt"] = data.decode("utf-8", errors="ignore").strip()
                elif ext == "json":
                    try:
                        j = json.loads(data.decode("utf-8", errors="ignore"))
                        for k in ("caption", "prompt", "text", "long_caption", "description"):
                            if isinstance(j.get(k), str) and len(j[k].strip()) >= 40:
                                entry["json_txt"] = j[k].strip()
                                break
                    except Exception:
                        pass

                # Flush as soon as both image & caption are present
                if "img_bytes" in entry and ("txt" in entry or "json_txt" in entry):
                    prompt = entry.get("txt") or entry.get("json_txt") or ""
                    if len(prompt) < 80:
                        by_key.pop(stem, None)
                        continue
                    gkey = digest(" ".join(prompt.lower().split()[:120]))
                    if gkey in seen_groups:
                        by_key.pop(stem, None)
                        continue
                    try:
                        im = Image.open(io.BytesIO(entry["img_bytes"]))
                        w, h = im.size
                        im.load()
                    except Exception:
                        by_key.pop(stem, None)
                        continue
                    if min(w, h) < 512:
                        by_key.pop(stem, None)
                        continue
                    seen_groups.add(gkey)
                    candidates.append(
                        {
                            "raw_id": f"{tp.name}:{stem}",
                            "group": gkey,
                            "prompt": prompt,
                            "orig_w": w,
                            "orig_h": h,
                            "img_bytes": entry["img_bytes"],
                        }
                    )
                    by_key.pop(stem, None)
                    if len(candidates) >= max_needed:
                        return candidates
    return candidates


def materialize_t10(raw_dir: Path, model_dir: Path, out_root: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    print("=== Materializing T10 (MOSS-Image-5B Text-to-Image LoRA) ===", flush=True)
    dit_cfg = json.loads((model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"))

    pub_data = out_root / "T10" / "public" / "data"
    pub_imgs = pub_data / "images"
    priv_data = out_root / "T10" / "private" / "hidden_data"
    priv_imgs = priv_data / "images"
    for d in (pub_imgs, priv_imgs):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Fixed FP32 LoRA init
    init_tensors = build_moss_dit_lora_init(dit_cfg, rank=16, seed=42)
    init_path = pub_data / "init.safetensors"
    save_file(init_tensors, str(init_path))
    init_sha = sha256_bytes(init_path.read_bytes())
    init_params = int(sum(t.numel() for t in init_tensors.values()))
    print(f"T10 init.safetensors: {len(init_tensors)} tensors, {init_params:,} params, sha256={init_sha}", flush=True)

    # 2. Scan BLIP3o shards
    tars = sorted(raw_dir.glob("*.tar"))
    assert tars, f"No .tar shards found under {raw_dir}"
    raw_items = scan_tar_shards(tars, max_needed=1200)
    print(f"Scanned {len(raw_items)} valid high-res image-caption pairs", flush=True)

    # Compute exact MOSS-Image chat-templated text token counts + snapped resolutions
    valid_pool: list[dict[str, Any]] = []
    for item in raw_items:
        formatted = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tokenizer(formatted, truncation=True, max_length=4096)["input_ids"]
        text_tokens = len(ids)
        tw, th = snap_bucket(item["orig_w"], item["orig_h"], item["group"])
        img_tokens = (th // 16) * (tw // 16)
        tot_tokens = text_tokens + img_tokens
        if not (16 <= text_tokens <= 4096 and tot_tokens <= 8000):
            continue
        item["target_w"] = tw
        item["target_h"] = th
        item["text_tokens"] = text_tokens
        item["image_tokens"] = img_tokens
        item["tokens"] = tot_tokens
        valid_pool.append(item)

    valid_pool.sort(key=lambda m: digest("t10-v1/" + m["group"]))
    need_total = (24 + 200 + 4) * 4  # 96 + 800 + 16 = 912
    print(f"Valid T10 pool (<=8000 multimodal tokens): {len(valid_pool)} (need {need_total})", flush=True)
    assert len(valid_pool) >= need_total, f"Need {need_total} samples, got {len(valid_pool)}"

    # Partition into strictly disjoint splits
    pub_items = valid_pool[:96]
    hid_train_items = valid_pool[96 : 96 + 800]
    hid_probe_items = valid_pool[96 + 800 : 96 + 800 + 16]

    id_map: dict[str, Any] = {}

    def _write_split(
        items: list[dict[str, Any]],
        prefix: str,
        manifest_path: Path,
        tokens_gz_path: Path,
        img_dir: Path,
        include_raw_id: bool,
        skip_timing: int,
    ) -> dict[str, Any]:
        steps_meta: list[dict[str, Any]] = []
        seq = 0
        with manifest_path.open("w", encoding="utf-8") as mf, gzip.open(tokens_gz_path, "wt", encoding="utf-8") as tf:
            for step_idx in range(len(items) // 4):
                step_no = step_idx + 1
                batch = items[step_idx * 4 : (step_idx + 1) * 4]
                s_metas = []
                for it in batch:
                    seq += 1
                    sid = f"{prefix}_{seq:06d}"
                    id_map[sid] = it["raw_id"]
                    tw, th = it["target_w"], it["target_h"]
                    im = center_crop_resize(Image.open(io.BytesIO(it["img_bytes"])), tw, th)
                    img_rel = f"images/{sid}.jpg"
                    img_abs = img_dir / f"{sid}.jpg"
                    im.save(img_abs, format="JPEG", quality=95, subsampling=0)
                    img_disk_bytes = img_abs.read_bytes()

                    sigma, noise_seed = deterministic_sigma_and_seed(sid)
                    rec_sig = sha256_bytes(
                        img_disk_bytes
                        + json.dumps([it["prompt"], th, tw, sigma, noise_seed], separators=(",", ":")).encode("utf-8")
                    )

                    meta_entry: dict[str, Any] = {
                        "sample_id": sid,
                        "tokens": it["tokens"],
                        "supervised": it["image_tokens"],
                        "text_tokens": it["text_tokens"],
                        "image_tokens": it["image_tokens"],
                        "height": th,
                        "width": tw,
                        "sigma": sigma,
                        "noise_seed": noise_seed,
                        "sha256": rec_sig,
                    }
                    if include_raw_id:
                        meta_entry["raw_id"] = it["raw_id"]
                    s_metas.append(meta_entry)

                    tok_rec: dict[str, Any] = {
                        "step": step_no,
                        "sample_id": sid,
                        "prompt": it["prompt"],
                        "image_path": img_rel,
                        "height": th,
                        "width": tw,
                        "text_tokens": it["text_tokens"],
                        "image_tokens": it["image_tokens"],
                        "tokens": it["tokens"],
                        "sigma": sigma,
                        "noise_seed": noise_seed,
                        "sha256": rec_sig,
                    }
                    tf.write(json.dumps(tok_rec, separators=(",", ":"), ensure_ascii=False) + "\n")

                b_obj = {
                    "step": step_no,
                    "tokens": sum(x["tokens"] for x in s_metas),
                    "supervised": sum(x["supervised"] for x in s_metas),
                    "samples": s_metas,
                }
                mf.write(json.dumps(b_obj, separators=(",", ":")) + "\n")
                steps_meta.append(b_obj)

        flat = [s for b in steps_meta for s in b["samples"]]
        return {
            "steps": len(steps_meta),
            "samples": len(flat),
            "min_length": min(x["tokens"] for x in flat),
            "max_length": max(x["tokens"] for x in flat),
            "tokens": sum(b["tokens"] for b in steps_meta),
            "supervised": sum(b["supervised"] for b in steps_meta),
            "timed_steps": max(0, len(steps_meta) - skip_timing),
            "timed_tokens": sum(b["tokens"] for b in steps_meta[skip_timing:]),
            "timed_supervised": sum(b["supervised"] for b in steps_meta[skip_timing:]),
        }

    st_pub = _write_split(pub_items, "t10_public", pub_data / "public.jsonl", pub_data / "public.tokens.jsonl.gz", pub_imgs, False, 4)
    st_ht = _write_split(hid_train_items, "t10_hidden_train", priv_data / "hidden_train.jsonl", priv_data / "hidden_train.tokens.jsonl.gz", priv_imgs, True, 4)
    st_hp = _write_split(hid_probe_items, "t10_hidden_probe", priv_data / "hidden_probe.jsonl", priv_data / "hidden_probe.tokens.jsonl.gz", priv_imgs, True, 4)
    (priv_data / "sample_id_map.json").write_text(json.dumps(id_map, indent=2) + "\n", encoding="utf-8")

    # Quick stats (steps 1..2)
    pub_plan = [json.loads(l) for l in (pub_data / "public.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    q_flat = [s for b in pub_plan[:2] for s in b["samples"]]
    st_quick = {
        "steps": 2,
        "samples": len(q_flat),
        "min_length": min(x["tokens"] for x in q_flat),
        "max_length": max(x["tokens"] for x in q_flat),
        "tokens": sum(b["tokens"] for b in pub_plan[:2]),
        "supervised": sum(b["supervised"] for b in pub_plan[:2]),
        "timed_steps": 0,
        "timed_tokens": 0,
        "timed_supervised": 0,
    }

    summary = {
        "task_id": "T10",
        "init_sha256": init_sha,
        "init_params": init_params,
        "quick": st_quick,
        "round": st_pub,
        "hidden_train": st_ht,
        "hidden_probe": st_hp,
    }
    print("T10 summary:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    args = p.parse_args()
    materialize_t10(args.raw_dir, args.model_dir, args.out_root)


if __name__ == "__main__":
    main()
