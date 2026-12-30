#!/usr/bin/env python3
"""Clean Pure-PyTorch Reference Oracle Trainer & Multi-Timestep Replay Verifier for RSI T10 (MOSS-Image-5B LoRA).

Contract (T10 task.yaml + INTERFACE.md):
  - End-to-end online encoding (ZERO offline caching):
      * Frozen Qwen3.5-9B Text Encoder (BF16, sharded across 2x RTX 5090 via FSDP2 for <= 30.5 GB VRAM)
      * Frozen AutoencoderKLFlux2 VAE (FP32, deterministic .mode(), 2x2 patchify, vae.bn normalization)
      * Frozen 5.1B MOSSImageTransformer (BF16, 42 single-stream DiT blocks with activation checkpointing)
  - Trainable FP32 LoRA (r=16, alpha=32, dropout=0.0) on all 42 DiT blocks' 6 linear projections
    (q, k, v, o, ffn_up_gate, ffn_down -> 252 modules, 37,158,912 params)
  - Per-sample deterministic Flow Matching:
      * sigma frozen in manifest, eps ~ CPU FP32 torch.randn(noise_seed)
      * x_t = (1 - sigma) * x_0 + sigma * eps; v_target = eps - x_0; timestep = sigma * 1000.0
      * Global step loss = element-weighted FP32 MSE across all 4 images in global batch
  - Built-in `--replay` loads untouched BF16 MOSS-Image-Base + exported FP32 adapter.safetensors
    and evaluates hidden_probe across 5 fixed timesteps [0.1, 0.3, 0.5, 0.7, 0.9]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import os
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint


LORA_PROJS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
DEFAULT_PROBE_SIGMAS = (0.1, 0.3, 0.5, 0.7, 0.9)


def load_yaml_file(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


def scheduled_lr(peak_lr: float, horizon: int, step: int) -> float:
    w = max(1, horizon // 10)
    if step <= w:
        factor = step / w
    else:
        factor = (1.0 + math.cos(math.pi * (step - w - 1) / max(1, horizon - w))) / 2.0
    return peak_lr * factor


def get_peak_rss_bytes() -> int:
    # ru_maxrss is KiB on Linux, bytes on macOS
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(val * 1024) if sys.platform.startswith("linux") else int(val)


def load_pipeline_module(model_dir: Path):
    mod_path = model_dir / "pipeline_moss_image.py"
    spec = importlib.util.spec_from_file_location("pipeline_moss_image", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class LoRALinearWrapper(nn.Module):
    """Frozen BF16 base Linear + trainable FP32 LoRA (A, B) with scaling = alpha / rank."""

    def __init__(self, base_linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.zeros((rank, in_f), dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(dtype=x.dtype)), self.lora_B.to(dtype=x.dtype)) * self.scale
        return out + delta


def inject_dit_lora(dit: nn.Module, rank: int, alpha: float, init_path: Path | None = None) -> dict[str, nn.Parameter]:
    """Freeze entire DiT and wrap all 42 blocks' 6 projections with FP32 LoRA."""
    for p in dit.parameters():
        p.requires_grad_(False)

    lora_params: dict[str, nn.Parameter] = {}
    for layer_idx, block in enumerate(dit.layers):
        for pname in LORA_PROJS:
            orig = block.proj[pname]
            wrapped = LoRALinearWrapper(orig, rank=rank, alpha=alpha)
            block.proj[pname] = wrapped
            base_k = f"layers.{layer_idx}.proj.{pname}"
            lora_params[f"{base_k}.lora_A.weight"] = wrapped.lora_A
            lora_params[f"{base_k}.lora_B.weight"] = wrapped.lora_B

    if init_path is not None:
        sd = load_file(str(init_path), device="cpu")
        missing = [k for k in lora_params if k not in sd]
        if missing:
            raise ValueError(f"Missing LoRA init keys ({len(missing)}): {missing[:5]}")
        with torch.no_grad():
            for k, param in lora_params.items():
                param.copy_(sd[k].to(dtype=torch.float32))
    return lora_params


def save_lora_safetensors(lora_params: dict[str, nn.Parameter], out_dir: Path, rank: int, alpha: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: p.detach().float().cpu().contiguous() for k, p in lora_params.items()}
    save_file(sd, str(out_dir / "adapter.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "OpenMOSS-Team/MOSS-Image-Base",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": [f"layers.*.proj.{p}" for p in LORA_PROJS],
        "dtype": "float32",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def load_image_tensor(path: Path, expected_h: int, expected_w: int, device: torch.device) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if (h, w) != (expected_h, expected_w):
        raise ValueError(f"Image {path} size mismatch: expected ({expected_h},{expected_w}), got ({h},{w})")
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device=device, dtype=torch.float32)


@torch.no_grad()
def encode_vae_x0(vae: nn.Module, img_fp32: torch.Tensor) -> torch.Tensor:
    """Exact inverse of MOSSImagePipeline decode: deterministic .mode() -> 2x2 patchify -> vae.bn norm."""
    z_raw = vae.encode(img_fp32).latent_dist.mode()  # [1, 32, H//8, W//8], fp32
    b, c, h2, w2 = z_raw.shape
    h, w = h2 // 2, w2 // 2
    z_patch = z_raw.reshape(b, c, h, 2, w, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h, w).contiguous()
    bn = vae.bn
    eps = vae.config.batch_norm_eps
    mean = bn.running_mean.to(z_patch).view(1, -1, 1, 1)
    std = (bn.running_var + eps).sqrt().to(z_patch).view(1, -1, 1, 1)
    return (z_patch - mean) / std


@torch.no_grad()
def encode_single_prompt(
    text_encoder: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_sequence_length: int = 4096,
) -> torch.Tensor:
    """Exact MOSSImagePipeline.encode_prompt single-sample unpadded forward (avoids GDN padding drift)."""
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=max_sequence_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    out = text_encoder(**inputs, use_cache=False, return_dict=True)
    return out.last_hidden_state  # [1, S_txt, 4096], bf16


def dit_forward_single_checkpointed(
    dit: nn.Module,
    hidden_states: torch.Tensor,
    timestep: float,
    encoder_hidden_states: torch.Tensor,
    use_grad_checkpoint: bool = True,
) -> torch.Tensor:
    """Exact MOSSImageTransformer single-sample forward with activation checkpointing on all 42 DiT blocks."""
    _, _, height, width = hidden_states.shape
    device = hidden_states.device
    times = torch.tensor([timestep], device=device, dtype=torch.float32)

    half = dit.config.freq_dim // 2
    freq = 10000 ** (-torch.arange(half, device=device, dtype=torch.float64) / half)
    phase = times.double()[:, None] * freq
    embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
    time_emb = dit.time_embedding(embedding.to(dit.time_embedding[0].weight.dtype)).float()
    mod = dit.shared_block_modulation(time_emb.to(dit.shared_block_modulation.weight.dtype)).view(1, 6, -1)
    head = dit.video_head_modulation(time_emb.to(dit.video_head_modulation.weight.dtype)).view(1, 2, -1)

    video = hidden_states.flatten(2).transpose(1, 2)
    video = dit.video_embedder(video.to(dit.video_embedder.weight.dtype).contiguous())
    rope = dit.rope(height, width, encoder_hidden_states.shape[1], device).to(video.dtype)
    text = dit.text_embedder(encoder_hidden_states, rope[:, height * width :])
    x = torch.cat((video, text), dim=1)

    for layer in dit.layers:
        if use_grad_checkpoint and torch.is_grad_enabled():
            x = checkpoint(layer, x, rope, mod, use_reentrant=False)
        else:
            x = layer(x, rope, mod)

    x = dit.final_norm_video(x[:, : height * width].to(dit.final_norm_video.weight.dtype))
    x = x * (1 + head[:, 1, None]) + head[:, 0, None]
    x = dit.final_linear_video(x.to(dit.final_linear_video.weight.dtype))
    return x.transpose(1, 2).reshape(1, -1, height, width)


def load_t10_steps(path: Path) -> dict[int, list[dict[str, Any]]]:
    by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            by_step[int(rec["step"])].append(rec)
    return dict(by_step)


def load_components(model_dir: Path, device: torch.device, is_dist: bool, rank: int):
    """Load MOSSImageTransformer (BF16), Qwen3.5-9B text_encoder (BF16, FSDP2-sharded), FLUX.2 VAE (FP32)."""
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoModel, AutoTokenizer

    pipe_mod = load_pipeline_module(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir / "tokenizer"), local_files_only=True)

    # Stagger disk loading on rank 0 then rank 1 if needed (fast NVMe is already ~5-8s)
    vae = AutoencoderKLFlux2.from_pretrained(
        str(model_dir / "vae"), torch_dtype=torch.float32, local_files_only=True
    ).eval().to(device)
    for p in vae.parameters():
        p.requires_grad_(False)

    dit = pipe_mod.MOSSImageTransformer.from_pretrained(
        str(model_dir / "transformer"), torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)

    text_encoder = AutoModel.from_pretrained(
        str(model_dir / "text_encoder"), dtype=torch.bfloat16, local_files_only=True
    ).eval()
    for p in text_encoder.parameters():
        p.requires_grad_(False)

    if is_dist:
        from torch.distributed.fsdp import fully_shard

        # Shard frozen Qwen3.5-9B text encoder across both GPUs (~8.5 GB/GPU instead of 16.8 GB/GPU!)
        lang = getattr(text_encoder, "language_model", text_encoder)
        layers = getattr(lang, "layers", None)
        if layers is not None:
            for blk in layers:
                fully_shard(blk, reshard_after_forward=True)
        fully_shard(text_encoder, reshard_after_forward=True)
    else:
        text_encoder = text_encoder.to(device)

    return tokenizer, text_encoder, vae, dit


def run_train(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_dist = world_size > 1
    task_cfg = load_yaml_file(args.task)
    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_t10_steps(args.train)
    data_dir = args.train.parent

    num_steps = int(args.steps) if args.steps is not None else (int(pub_stages[args.stage]["steps"]) if args.stage in pub_stages else len(by_step))
    horizon = int(args.horizon) if args.horizon is not None else (int(pub_stages[args.stage]["horizon"]) if args.stage in pub_stages else num_steps)
    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    lora_cfg = task_cfg["training"]["lora"]
    lora_rank = int(lora_cfg["rank"])
    lora_alpha = float(lora_cfg["alpha"])
    lora_init = args.lora_init or (data_dir / "init.safetensors")

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()
    if rank == 0:
        print(f"[T10 init] loading MOSS-Image-Base from {args.model} + LoRA init {lora_init}...", flush=True)

    tokenizer, text_encoder, vae, dit = load_components(args.model, device=device, is_dist=is_dist, rank=rank)
    lora_params = inject_dit_lora(dit, rank=lora_rank, alpha=lora_alpha, init_path=lora_init)
    for p in lora_params.values():
        p.data = p.data.to(device)
    dit.train()

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    optimizer = torch.optim.AdamW(
        list(lora_params.values()),
        lr=peak_lr,
        betas=betas,
        eps=eps,
        weight_decay=wd,
        fused=(device.type == "cuda"),
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if is_dist:
        dist.barrier()
    load_seconds = time.perf_counter() - t_load0
    if rank == 0:
        n_trainable = sum(p.numel() for p in lora_params.values())
        print(
            f"[T10 init] ready in {load_seconds:.2f}s (trainable={n_trainable:,}, steps={num_steps}, horizon={horizon})",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    args.output.mkdir(parents=True, exist_ok=True)
    steps_log_path = args.output / "steps.jsonl"
    if rank == 0 and steps_log_path.exists():
        steps_log_path.unlink()

    timed_seconds = 0.0
    timing_active = False
    seg_start = 0.0
    export_seconds = 0.0
    timed_images = 0

    for step in range(1, num_steps + 1):
        recs = by_step[step]
        step_tokens = sum(int(r["tokens"]) for r in recs)
        step_img_tokens = sum(int(r["image_tokens"]) for r in recs)
        # Global denominator = total latent elements across all samples in this global step
        total_latent_elems = sum(128 * (int(r["height"]) // 16) * (int(r["width"]) // 16) for r in recs)

        lr = scheduled_lr(peak_lr, horizon, step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        optimizer.zero_grad(set_to_none=True)

        local_recs = recs[rank::world_size] if is_dist else recs
        t_s0 = time.perf_counter()
        local_mse_sum = 0.0

        for r in local_recs:
            th, tw = int(r["height"]), int(r["width"])
            lh, lw = th // 16, tw // 16
            sigma = float(r["sigma"])
            noise_seed = int(r["noise_seed"])

            # 1. Online text encoding (FSDP2-sharded frozen Qwen3.5-9B, unpadded per sample)
            enc_states = encode_single_prompt(text_encoder, tokenizer, r["prompt"], device=device)

            # 2. Online VAE encoding (frozen FP32 AutoencoderKLFlux2)
            img_t = load_image_tensor(data_dir / r["image_path"], th, tw, device=device)
            x0 = encode_vae_x0(vae, img_t)  # [1, 128, lh, lw], fp32

            # 3. Deterministic CPU FP32 Gaussian noise -> x_t & v_target
            g = torch.Generator(device="cpu").manual_seed(noise_seed)
            eps_noise = torch.randn((1, 128, lh, lw), generator=g, dtype=torch.float32).to(device)
            x_t = (1.0 - sigma) * x0 + sigma * eps_noise
            v_target = eps_noise - x0

            # 4. Single-stream DiT forward + element-weighted MSE backward
            v_pred = dit_forward_single_checkpointed(
                dit,
                x_t.to(torch.bfloat16),
                timestep=sigma * 1000.0,
                encoder_hidden_states=enc_states,
                use_grad_checkpoint=True,
            ).float()
            mse_sum = (v_pred - v_target).square().sum()
            (mse_sum / float(total_latent_elems)).backward()
            local_mse_sum += float(mse_sum.detach().item())

        if is_dist:
            mse_t = torch.tensor([local_mse_sum], device=device, dtype=torch.float64)
            dist.all_reduce(mse_t, op=dist.ReduceOp.SUM)
            global_mse_sum = float(mse_t.item())
            for p in lora_params.values():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        else:
            global_mse_sum = local_mse_sum

        loss_val = global_mse_sum / float(total_latent_elems)
        sq_norm = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in lora_params.values() if p.grad is not None)
        grad_norm = math.sqrt(max(sq_norm, 0.0))
        if grad_norm > max_grad_norm:
            c_scale = max_grad_norm / (grad_norm + 1e-6)
            for p in lora_params.values():
                if p.grad is not None:
                    p.grad.mul_(c_scale)
        optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if is_dist:
            dist.barrier()
        dt = time.perf_counter() - t_s0

        if step > skip_timing:
            timed_images += len(recs)
        if step == skip_timing and num_steps > skip_timing:
            seg_start = time.perf_counter()
            timing_active = True
        elif step == num_steps and timing_active:
            timed_seconds += time.perf_counter() - seg_start
            timing_active = False

        if rank == 0:
            row = {
                "step": step,
                "tokens": step_tokens,
                "supervised": step_img_tokens,
                "lr": lr,
                "loss": round(loss_val, 8),
                "grad_norm": round(grad_norm, 8),
            }
            with steps_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if step <= 5 or step % 10 == 0 or step == num_steps:
                print(
                    f"[T10 step {step:3d}/{num_steps}] tokens={step_tokens} img_toks={step_img_tokens} "
                    f"lr={lr:.3e} loss={loss_val:.6f} gn={grad_norm:.6f} ({dt:.2f}s)",
                    flush=True,
                )

        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_e0 = time.perf_counter()
            if rank == 0:
                save_lora_safetensors(lora_params, args.output / "checkpoints" / f"step_{step}", lora_rank, lora_alpha)
            if is_dist:
                dist.barrier()
            export_seconds += time.perf_counter() - t_e0
            if timing_active:
                seg_start = time.perf_counter()

    if args.stage in ("round", "final") and not args.no_final_checkpoint:
        t_e0 = time.perf_counter()
        if rank == 0:
            save_lora_safetensors(lora_params, args.output / "checkpoints" / "final", lora_rank, lora_alpha)
        if is_dist:
            dist.barrier()
        export_seconds += time.perf_counter() - t_e0

    local_vram = int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0
    local_rss = get_peak_rss_bytes()
    if is_dist:
        vl, rl = [0] * world_size, [0] * world_size
        dist.all_gather_object(vl, local_vram)
        dist.all_gather_object(rl, local_rss)
        peak_vram_bytes, peak_rss_bytes = [int(x) for x in vl], int(sum(rl))
    else:
        peak_vram_bytes, peak_rss_bytes = [local_vram], local_rss

    if rank == 0:
        ips_per_gpu = round(timed_images / (timed_seconds * max(1, world_size)), 4) if timed_seconds > 0 else 0.0
        run_meta = {
            "task": task_cfg["id"],
            "stage": args.stage,
            "steps": num_steps,
            "wall_seconds": round(time.perf_counter() - t_wall0, 4),
            "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
            "load_seconds": round(load_seconds, 4),
            "compile_init_seconds": 0.0,
            "checkpoint_export_seconds": round(export_seconds, 4),
            "images_per_sec_per_gpu": ips_per_gpu,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_rss_bytes": peak_rss_bytes,
            "precision": "W-BF16/A-BF16/VAE-FP32/GO-FP32",
            "backend": "PyTorch_FSDP2_TextEnc_MOSSImage5B_LoRA_Ref",
        }
        (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


def run_replay(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    """Independent multi-timestep probe replay on untouched BF16 MOSS-Image-Base."""
    is_dist = world_size > 1
    task_cfg = load_yaml_file(args.task)
    lora_cfg = task_cfg["training"]["lora"]
    lora_rank = int(lora_cfg["rank"])
    lora_alpha = float(lora_cfg["alpha"])
    probe_sigmas = [float(x) for x in args.probe_sigmas.split(",") if x.strip()] if args.probe_sigmas else list(DEFAULT_PROBE_SIGMAS)

    ckpt_steps = [int(x) for x in args.checkpoint_steps.split(",") if x.strip()]
    by_step = load_t10_steps(args.probe_data)
    probe_recs = [r for s in sorted(by_step) for r in by_step[s]]
    probe_dir = args.probe_data.parent

    tokenizer, text_encoder, vae, dit = load_components(args.model, device=device, is_dist=is_dist, rank=rank)
    lora_params = inject_dit_lora(dit, rank=lora_rank, alpha=lora_alpha, init_path=None)
    for p in lora_params.values():
        p.data = p.data.to(device)
    dit.train()

    # Pre-encode probe text & VAE once on untouched frozen encoders (probe set is tiny: 16 images)
    local_recs = probe_recs[rank::world_size] if is_dist else probe_recs
    encoded_local: list[dict[str, Any]] = []
    for r in local_recs:
        th, tw = int(r["height"]), int(r["width"])
        enc_states = encode_single_prompt(text_encoder, tokenizer, r["prompt"], device=device).cpu()
        img_t = load_image_tensor(probe_dir / r["image_path"], th, tw, device=device)
        x0 = encode_vae_x0(vae, img_t).cpu()
        encoded_local.append(
            {
                "sample_id": r["sample_id"],
                "lh": th // 16,
                "lw": tw // 16,
                "enc": enc_states,
                "x0": x0,
            }
        )

    total_probe_elems = sum(128 * (int(r["height"]) // 16) * (int(r["width"]) // 16) for r in probe_recs) * len(probe_sigmas)
    results: dict[str, dict[str, float]] = {}

    for step_k in ckpt_steps:
        ad_path = args.checkpoints_dir / f"step_{step_k}" / "adapter.safetensors"
        sd = load_file(str(ad_path), device="cpu")
        with torch.no_grad():
            for k, p in lora_params.items():
                p.copy_(sd[k].to(device=device, dtype=torch.float32))
                p.grad = None

        local_mse_sum = 0.0
        for item in encoded_local:
            enc_d = item["enc"].to(device=device)
            x0_d = item["x0"].to(device=device)
            lh, lw = item["lh"], item["lw"]
            for sig in probe_sigmas:
                pseed = int(hashlib.sha256(f"t10_probe_v1/{item['sample_id']}/{sig:.3f}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF
                g = torch.Generator(device="cpu").manual_seed(pseed)
                eps_noise = torch.randn((1, 128, lh, lw), generator=g, dtype=torch.float32).to(device)
                x_t = (1.0 - sig) * x0_d + sig * eps_noise
                v_target = eps_noise - x0_d
                v_pred = dit_forward_single_checkpointed(
                    dit,
                    x_t.to(torch.bfloat16),
                    timestep=sig * 1000.0,
                    encoder_hidden_states=enc_d,
                    use_grad_checkpoint=True,
                ).float()
                mse_sum = (v_pred - v_target).square().sum()
                (mse_sum / float(total_probe_elems)).backward()
                local_mse_sum += float(mse_sum.detach().item())

        if is_dist:
            mse_t = torch.tensor([local_mse_sum], device=device, dtype=torch.float64)
            dist.all_reduce(mse_t, op=dist.ReduceOp.SUM)
            global_mse_sum = float(mse_t.item())
            for p in lora_params.values():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        else:
            global_mse_sum = local_mse_sum

        loss_val = global_mse_sum / float(total_probe_elems)
        sq_norm = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in lora_params.values() if p.grad is not None)
        gn_val = math.sqrt(max(sq_norm, 0.0))
        results[str(step_k)] = {"loss": round(loss_val, 8), "grad_norm": round(gn_val, 8)}
        if rank == 0:
            print(f"[T10 replay step {step_k:3d}] probe_loss={loss_val:.6f} probe_gn={gn_val:.6f}", flush=True)

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "final"], default="final")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--lora-init", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--checkpoints-dir", type=Path, default=None)
    p.add_argument("--probe-data", type=Path, default=None)
    p.add_argument("--probe-sigmas", type=str, default="0.1,0.3,0.5,0.7,0.9")
    p.add_argument("--nproc", type=int, default=2)
    args = p.parse_args()

    if "RANK" not in os.environ and args.nproc > 1 and torch.cuda.is_available() and torch.cuda.device_count() >= args.nproc:
        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "8")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={args.nproc}",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
        ]
        subprocess.run(cmd, check=True, env=env)
        return

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)

    if args.replay:
        run_replay(args, device=device, rank=rank, world_size=world_size)
    else:
        run_train(args, device=device, rank=rank, world_size=world_size)

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
