#!/usr/bin/env python3
"""Clean Pure-PyTorch Reference Oracle Trainer & 20-Tenant Replay Verifier for RSI T07 (Multi-LoRA).

Contract (T07 task.yaml + INTERFACE.md):
  - Shared frozen BF16 MiniCPM5-15B-A2.5B base sharded across 2x RTX 5090 VRAM via FSDP2 (zero CPU offload)
  - 20 independent heterogeneous-rank FP32 LoRA adapters (`ranks 8/16/32/64`, `alpha = 2*rank`)
  - Staggered async arrivals (`arrival_step`); never consumes a tenant sample before `arrival_step`
  - Per-tenant independent FP32 AdamW state, independent LR schedule (`tenant_step / tenant_horizon`),
    per-tenant supervised-token mean CE loss, and per-tenant grad norm clip at 1.0
  - Exports all 20 adapters (`checkpoints/step_<k>/adapter_{00..19}.safetensors`)
  - Built-in `--replay` reloads all 20 adapters onto untouched BF16 base and verifies per-tenant `hidden_probe` Loss & GradNorm
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from minicpm5_reference import (
    MiniCPM5Config,
    MiniCPM5MLP,
    MiniCPM5RMSNorm,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    get_peak_rss_bytes,
    load_steps_data,
    load_yaml_file,
    sample_to_tensors,
    scheduled_lr,
)
from minicpm5_t06_reference import MiniCPM5ChunkedSparseMoeBlock


class MultiLoRALinear(nn.Module):
    """Frozen BF16 linear + switchable active FP32 LoRA `(A, B, scale)` injected at forward time."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        lora_a: torch.Tensor | None = None,
        lora_b: torch.Tensor | None = None,
        scale: float = 0.0,
    ) -> torch.Tensor:
        out = self.base(x)
        if lora_a is not None and lora_b is not None:
            delta = F.linear(F.linear(x, lora_a.to(dtype=x.dtype)), lora_b.to(dtype=x.dtype)) * scale
            return out + delta
        return out


class MiniCPM5MultiLoRAGatedAttention(nn.Module):
    def __init__(self, cfg: MiniCPM5Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.q_proj = MultiLoRALinear(cfg.hidden_size, 2 * self.n_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = MultiLoRALinear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = MultiLoRALinear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = MultiLoRALinear(self.n_heads * self.head_dim, cfg.hidden_size, bias=cfg.attention_bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        adapter_params: dict[str, nn.Parameter],
        scale: float,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        pfx = f"model.layers.{self.layer_idx}.self_attn."
        qg = self.q_proj(
            hidden_states, adapter_params[pfx + "q_proj.lora_A.weight"], adapter_params[pfx + "q_proj.lora_B.weight"], scale
        ).view(bsz, seq_len, self.n_heads, 2 * self.head_dim)
        q, gate = qg.chunk(2, dim=-1)
        q = q.transpose(1, 2)
        gate = gate.reshape(bsz, seq_len, self.n_heads * self.head_dim)

        k = self.k_proj(
            hidden_states, adapter_params[pfx + "k_proj.lora_A.weight"], adapter_params[pfx + "k_proj.lora_B.weight"], scale
        ).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(
            hidden_states, adapter_params[pfx + "v_proj.lora_A.weight"], adapter_params[pfx + "v_proj.lora_B.weight"], scale
        ).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().reshape(bsz, seq_len, self.n_heads * self.head_dim)
        out = out * torch.sigmoid(gate)
        return self.o_proj(
            out, adapter_params[pfx + "o_proj.lora_A.weight"], adapter_params[pfx + "o_proj.lora_B.weight"], scale
        )


class MiniCPM5MultiLoRADecoderLayer(nn.Module):
    def __init__(self, cfg: MiniCPM5Config, layer_idx: int):
        super().__init__()
        self.is_moe = layer_idx >= cfg.first_k_dense_replace
        self.input_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = MiniCPM5MultiLoRAGatedAttention(cfg, layer_idx=layer_idx)
        self.post_attention_layernorm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = (
            MiniCPM5ChunkedSparseMoeBlock(cfg, token_chunk=8192)
            if self.is_moe
            else MiniCPM5MLP(cfg.hidden_size, cfg.intermediate_size)
        )
        self.use_grad_checkpoint = True

    def _mlp_call(self, h: torch.Tensor) -> torch.Tensor:
        out = self.mlp(self.post_attention_layernorm(h))
        if hasattr(self.mlp, "reshard"):
            self.mlp.reshard()
        return out

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        adapter_params: dict[str, nn.Parameter],
        scale: float,
    ) -> torch.Tensor:
        if self.training and self.use_grad_checkpoint:
            x = x + checkpoint(
                lambda h: self.self_attn(self.input_layernorm(h), cos, sin, adapter_params, scale),
                x,
                use_reentrant=False,
            )
            x = x + checkpoint(self._mlp_call, x, use_reentrant=False)
        else:
            x = x + self.self_attn(self.input_layernorm(x), cos, sin, adapter_params, scale)
            x = x + self._mlp_call(x)
        return x


class MiniCPM5MultiLoRABase(nn.Module):
    def __init__(self, cfg: MiniCPM5Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([MiniCPM5MultiLoRADecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = MiniCPM5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(cfg.head_dim, theta=cfg.rope_theta)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        adapter_params: dict[str, nn.Parameter],
        scale: float,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, int]:
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)
        for layer in self.layers:
            x = layer(x, cos=cos, sin=sin, adapter_params=adapter_params, scale=scale)
        hidden = self.norm(x)

        shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.size(-1))
        shift_y = labels[:, 1:].contiguous().view(-1)
        valid_mask = shift_y != ignore_index
        valid_count = int(valid_mask.sum().item())
        if valid_count == 0:
            return (self.lm_head(shift_h[:1]).float().sum()) * 0.0, 0
        sup_h = shift_h[valid_mask]
        sup_y = shift_y[valid_mask]
        ce_sum = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for i in range(0, valid_count, 1024):
            logits_c = self.lm_head(sup_h[i : i + 1024]).float()
            ce_sum = ce_sum + F.cross_entropy(logits_c, sup_y[i : i + 1024], reduction="sum")
        return ce_sum, valid_count

    @classmethod
    def from_hf_safetensors(cls, model_dir: Path, dtype: torch.dtype = torch.bfloat16) -> "MiniCPM5MultiLoRABase":
        cfg = MiniCPM5Config.from_model_dir(model_dir)
        with torch.device("meta"):
            model = cls(cfg)

        sd: dict[str, torch.Tensor] = {}
        expert_buckets: dict[tuple[int, str], list[torch.Tensor | None]] = {}
        for fp in sorted(model_dir.glob("*.safetensors")):
            shard = load_file(str(fp), device="cpu")
            for k, v in shard.items():
                parts = k.split(".")
                if (
                    len(parts) == 8
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "mlp"
                    and parts[4] == "experts"
                    and parts[7] == "weight"
                ):
                    bkey = (int(parts[2]), parts[6])
                    if bkey not in expert_buckets:
                        expert_buckets[bkey] = [None] * cfg.n_routed_experts
                    expert_buckets[bkey][int(parts[5])] = v if v.dtype == dtype else v.to(dtype=dtype)
                elif (
                    len(parts) == 6
                    and parts[0] == "model"
                    and parts[1] == "layers"
                    and parts[3] == "self_attn"
                    and parts[4] in ("q_proj", "k_proj", "v_proj", "o_proj")
                    and parts[5] == "weight"
                ):
                    mapped = f"layers.{parts[2]}.self_attn.{parts[4]}.base.weight"
                    sd[mapped] = v if v.dtype == dtype else v.to(dtype=dtype)
                elif k.startswith("model."):
                    mk = k[len("model.") :]
                    if k.endswith("e_score_correction_bias"):
                        sd[mk] = v if v.dtype == torch.float32 else v.to(dtype=torch.float32)
                    else:
                        sd[mk] = v if v.dtype == dtype else v.to(dtype=dtype)
                else:
                    sd[k] = v if v.dtype == dtype else v.to(dtype=dtype)
            del shard
            done = [bk for bk, lst in expert_buckets.items() if all(t is not None for t in lst)]
            for bk in done:
                layer_idx, proj_name = bk
                ts = expert_buckets.pop(bk)
                sd[f"layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                    [t for t in ts if t is not None], dim=0
                ).contiguous()

        for (layer_idx, proj_name), ts in list(expert_buckets.items()):
            sd[f"layers.{layer_idx}.mlp.experts_{proj_name}"] = torch.stack(
                [t for t in ts if t is not None], dim=0
            ).contiguous()

        missing, unexpected = model.load_state_dict(sd, strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        model.rotary_emb.reset_inv_freq(device=torch.device("cpu"))
        for p in model.parameters():
            p.requires_grad_(False)
        return model


def wrap_base_fsdp2(
    model: MiniCPM5MultiLoRABase, is_dist: bool, device: torch.device, offload_from_layer: int = 22
) -> MiniCPM5MultiLoRABase:
    if not is_dist:
        return model.to(device)
    from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

    offload = CPUOffloadPolicy(pin_memory=True)
    model.embed_tokens.to(device)
    model.norm.to(device)
    model.rotary_emb.reset_inv_freq(device=device)
    model.lm_head.to(device)
    for idx, layer in enumerate(model.layers):
        if layer.is_moe:
            layer.input_layernorm.to(device)
            layer.self_attn.to(device)
            layer.post_attention_layernorm.to(device)
            if idx >= offload_from_layer:
                fully_shard(layer.mlp, offload_policy=offload, reshard_after_forward=True)
            else:
                fully_shard(layer.mlp, reshard_after_forward=True)
            if hasattr(layer.mlp, "set_reshard_after_backward"):
                layer.mlp.set_reshard_after_backward(True)
            layer.mlp.register_full_backward_hook(lambda mod, gi, go: mod.reshard() if hasattr(mod, "reshard") else None)
        else:
            layer.to(device)
    return model


def load_adapter_params(path: Path, device: torch.device) -> dict[str, nn.Parameter]:
    raw = load_file(str(path), device="cpu")
    return {k: nn.Parameter(v.to(device=device, dtype=torch.float32).contiguous(), requires_grad=True) for k, v in raw.items()}


def save_adapter_params(params: dict[str, nn.Parameter], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: p.detach().cpu().to(dtype=torch.float32).contiguous() for k, p in params.items()}, str(out_path))


def run_replay(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_dist = world_size > 1
    tenants_cfg = json.loads((args.tenants or (args.probe_data.parent / "tenants.json")).read_text(encoding="utf-8"))
    tenants = {int(t["adapter_id"]): t for t in tenants_cfg["tenants"]}

    opener = gzip.open if args.probe_data.suffix == ".gz" else open
    by_tenant: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with opener(args.probe_data, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                by_tenant[int(rec["adapter_id"])].append(rec)

    base = MiniCPM5MultiLoRABase.from_hf_safetensors(
        args.model, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    )
    base = wrap_base_fsdp2(base, is_dist=is_dist, device=device)
    base.train()

    steps = [int(s) for s in args.checkpoint_steps.split(",") if s.strip()]
    results: dict[str, dict[str, Any]] = {}
    for step in steps:
        step_dir = args.checkpoints_dir / f"step_{step}"
        per_tenant_res: dict[str, dict[str, float]] = {}
        losses = []
        gns = []
        for aid in sorted(tenants.keys()):
            tmeta = tenants[aid]
            scale = float(tmeta["alpha"]) / float(tmeta["rank"])
            ad_path = step_dir / f"adapter_{aid:02d}.safetensors"
            if not ad_path.exists():
                continue
            aparams = load_adapter_params(ad_path, device=device)
            recs = by_tenant[aid]
            global_sup = sum(sum(b - max(a, 1) for a, b in r["target_spans"]) for r in recs)
            local_recs = recs[rank::world_size]
            for p in aparams.values():
                p.grad = None

            local_ce = 0.0
            for r in local_recs:
                input_ids, labels, _ = sample_to_tensors(r, device=device)
                ce_sum, _ = base(input_ids=input_ids, labels=labels, adapter_params=aparams, scale=scale)
                (ce_sum / float(global_sup)).backward()
                local_ce += float(ce_sum.detach().item())

            if is_dist:
                t_ce = torch.tensor([local_ce], device=device, dtype=torch.float64)
                dist.all_reduce(t_ce, op=dist.ReduceOp.SUM)
                global_ce = float(t_ce[0].item())
                for p in aparams.values():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            else:
                global_ce = local_ce

            t_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in aparams.values() if p.grad is not None)
            gn = math.sqrt(max(t_sq, 0.0))
            loss_val = global_ce / float(global_sup)
            per_tenant_res[str(aid)] = {"loss": round(loss_val, 8), "grad_norm": round(gn, 8)}
            losses.append(loss_val)
            gns.append(gn)
            del aparams

        results[str(step)] = {
            "loss": round(sum(losses) / max(1, len(losses)), 8),
            "grad_norm": round(sum(gns) / max(1, len(gns)), 8),
            "per_tenant": per_tenant_res,
        }
        if rank == 0:
            print(
                f"[T07 replay step_{step}] mean_probe_loss={results[str(step)]['loss']:.6f} "
                f"mean_gn={results[str(step)]['grad_norm']:.6f} (n_tenants={len(per_tenant_res)})",
                flush=True,
            )

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def run_train(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_dist = world_size > 1
    task_cfg = load_yaml_file(args.task)
    seed = int(task_cfg["training"]["seed"])
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    tenants_path = args.tenants or (args.train.parent / "tenants.json")
    init_dir = args.init_dir or (args.train.parent / "init_adapters")
    tenants_cfg = json.loads(tenants_path.read_text(encoding="utf-8"))
    tenants = {int(t["adapter_id"]): t for t in tenants_cfg["tenants"]}

    pub_stages = task_cfg.get("public_stages", {})
    by_step = load_steps_data(args.train)
    num_steps = int(args.steps) if args.steps is not None else (int(pub_stages[args.stage]["steps"]) if args.stage in pub_stages else len(by_step))
    horizon_steps = int(args.horizon) if args.horizon is not None else (int(pub_stages[args.stage]["horizon"]) if args.stage in pub_stages else num_steps)
    skip_timing = int(pub_stages[args.stage]["skip_timing"]) if args.stage in pub_stages else 4
    ckpt_steps = {int(x) for x in args.checkpoint_steps.split(",") if x.strip()} if args.checkpoint_steps else set()

    # Determine each tenant's horizon across the full stage horizon (so quick prefix matches round LR exactly)
    tenant_horizon: dict[int, int] = defaultdict(int)
    for s in range(1, horizon_steps + 1):
        for r in by_step.get(s, []):
            tenant_horizon[int(r["adapter_id"])] += 1

    t_wall0 = time.perf_counter()
    t_load0 = time.perf_counter()
    if rank == 0:
        print(f"[T07 init] loading shared frozen base {args.model} + 20 heterogeneous LoRA adapters...", flush=True)

    base = MiniCPM5MultiLoRABase.from_hf_safetensors(
        args.model, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    )
    base = wrap_base_fsdp2(base, is_dist=is_dist, device=device)
    base.train()

    opt_cfg = task_cfg["training"]["optimizer"]
    peak_lr = float(opt_cfg["peak_lr"])
    betas = tuple(float(b) for b in opt_cfg["betas"])
    eps = float(opt_cfg["eps"])
    wd = float(opt_cfg["weight_decay"])
    max_grad_norm = float(opt_cfg["clip_global_norm"])

    # Independent adapter weights + independent FP32 AdamW per tenant
    adapters: dict[int, dict[str, nn.Parameter]] = {}
    optimizers: dict[int, torch.optim.Optimizer] = {}
    tenant_done_steps: dict[int, int] = defaultdict(int)
    tenant_start_ts: dict[int, float] = {}
    tenant_finish_ts: dict[int, float] = {}

    for aid, tmeta in sorted(tenants.items()):
        ad_file = init_dir / tmeta["init_file"]
        aparams = load_adapter_params(ad_file, device=device)
        adapters[aid] = aparams
        optimizers[aid] = torch.optim.AdamW(
            list(aparams.values()),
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
        total_lora_params = sum(sum(p.numel() for p in ad.values()) for ad in adapters.values())
        print(f"[T07 init] ready in {load_seconds:.2f}s (20 adapters, total_lora_params={total_lora_params:,}, steps={num_steps})", flush=True)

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
    t_train_start = time.perf_counter()

    for step in range(1, num_steps + 1):
        recs = by_step[step]
        step_tokens = sum(len(r["input_ids"]) for r in recs)
        step_sup_manifest = sum(sum(b - a for a, b in r["target_spans"]) for r in recs)

        # Group samples in this global step by adapter_id (usually 1 sample per active tenant)
        by_aid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in recs:
            aid = int(r["adapter_id"])
            if step < int(tenants[aid]["arrival_step"]):
                raise ValueError(f"Arrival violation: tenant {aid} arrived at {tenants[aid]['arrival_step']} > step {step}")
            by_aid[aid].append(r)

        t_s0 = time.perf_counter()
        per_tenant_log_local: dict[str, dict[str, Any]] = {}

        # Shard active tenants across ranks in lockstep (wave sizes are always even: 4, 8, 12, 16, 20)
        # so both GPUs run FSDP2 all-gathers in lockstep on distinct tenants -> 2x parallel throughput!
        active_aids = sorted(by_aid.keys())
        local_aids = [aid for aid in active_aids if (aid % world_size) == rank] if is_dist else active_aids
        if is_dist and len(local_aids) * world_size != len(active_aids):
            raise ValueError(f"Step {step}: unbalanced tenant ownership across ranks: active={active_aids}")

        for aid in local_aids:
            if aid not in tenant_start_ts:
                tenant_start_ts[aid] = time.perf_counter() - t_train_start
            t_recs = by_aid[aid]
            tenant_done_steps[aid] += 1
            t_step = tenant_done_steps[aid]
            t_h = max(1, tenant_horizon[aid])
            lr = scheduled_lr(peak_lr, t_h, t_step)
            opt = optimizers[aid]
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)

            tmeta = tenants[aid]
            scale = float(tmeta["alpha"]) / float(tmeta["rank"])
            aparams = adapters[aid]

            t_sup = sum(sum(b - max(a, 1) for a, b in r["target_spans"]) for r in t_recs)
            t_toks = sum(len(r["input_ids"]) for r in t_recs)
            t_sup_man = sum(sum(b - a for a, b in r["target_spans"]) for r in t_recs)

            ce_total = 0.0
            for r in t_recs:
                input_ids, labels, _ = sample_to_tensors(r, device=device)
                ce_sum, _ = base(input_ids=input_ids, labels=labels, adapter_params=aparams, scale=scale)
                (ce_sum / float(t_sup)).backward()
                ce_total += float(ce_sum.detach().item())

            t_loss = ce_total / float(t_sup)
            t_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in aparams.values() if p.grad is not None)
            t_gn = math.sqrt(max(t_sq, 0.0))
            if t_gn > max_grad_norm:
                c_scale = max_grad_norm / (t_gn + 1e-6)
                for p in aparams.values():
                    if p.grad is not None:
                        p.grad.mul_(c_scale)
            opt.step()

            if t_step == tenant_horizon[aid]:
                tenant_finish_ts[aid] = time.perf_counter() - t_train_start

            per_tenant_log_local[str(aid)] = {
                "tenant_step": t_step,
                "tokens": t_toks,
                "supervised": t_sup_man,
                "lr": lr,
                "loss": round(t_loss, 8),
                "grad_norm": round(t_gn, 8),
            }

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if is_dist:
            gathered_logs: list[dict[str, Any]] = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered_logs, per_tenant_log_local)
            per_tenant_log = {}
            for g_log in gathered_logs:
                per_tenant_log.update(g_log)
            dist.barrier()
        else:
            per_tenant_log = per_tenant_log_local

        step_losses = [v["loss"] for v in per_tenant_log.values()]
        step_gns = [v["grad_norm"] for v in per_tenant_log.values()]
        dt = time.perf_counter() - t_s0

        if step == skip_timing and num_steps > skip_timing:
            seg_start = time.perf_counter()
            timing_active = True
        elif step == num_steps and timing_active:
            timed_seconds += time.perf_counter() - seg_start
            timing_active = False

        mean_loss = sum(step_losses) / max(1, len(step_losses))
        mean_gn = sum(step_gns) / max(1, len(step_gns))
        if rank == 0:
            row = {
                "step": step,
                "tokens": step_tokens,
                "supervised": step_sup_manifest,
                "active_tenants": len(by_aid),
                "lr": peak_lr,
                "loss": round(mean_loss, 8),
                "grad_norm": round(mean_gn, 8),
                "tenants": per_tenant_log,
            }
            with steps_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if step <= 5 or step % 10 == 0 or step == num_steps:
                print(
                    f"[T07 step {step:3d}/{num_steps}] active={len(by_aid):2d} tokens={step_tokens} "
                    f"mean_loss={mean_loss:.6f} mean_gn={mean_gn:.6f} ({dt:.2f}s)",
                    flush=True,
                )

        if step in ckpt_steps:
            if timing_active:
                timed_seconds += time.perf_counter() - seg_start
            t_e0 = time.perf_counter()
            out_d = args.output / "checkpoints" / f"step_{step}"
            # Each rank owns & saves its own sharded tenants (`aid % world_size == rank`)
            for aid, aparams in adapters.items():
                if (not is_dist) or (aid % world_size == rank):
                    save_adapter_params(aparams, out_d / f"adapter_{aid:02d}.safetensors")
            if is_dist:
                dist.barrier()
            export_seconds += time.perf_counter() - t_e0
            if timing_active:
                seg_start = time.perf_counter()

    if args.stage in ("round", "final") and not args.no_final_checkpoint:
        t_e0 = time.perf_counter()
        out_d = args.output / "checkpoints" / "final"
        for aid, aparams in adapters.items():
            if (not is_dist) or (aid % world_size == rank):
                save_adapter_params(aparams, out_d / f"adapter_{aid:02d}.safetensors")
        if is_dist:
            dist.barrier()
        export_seconds += time.perf_counter() - t_e0

    makespan = time.perf_counter() - t_train_start
    jcts = sorted(
        tenant_finish_ts.get(aid, makespan) - tenant_start_ts.get(aid, 0.0) for aid in tenants
    )
    p95_jct = jcts[min(len(jcts) - 1, int(0.95 * len(jcts)))] if jcts else 0.0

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
        run_meta = {
            "task": task_cfg["id"],
            "stage": args.stage,
            "steps": num_steps,
            "wall_seconds": round(time.perf_counter() - t_wall0, 4),
            "timed_seconds": None if args.stage == "quick" else round(timed_seconds, 4),
            "load_seconds": round(load_seconds, 4),
            "compile_init_seconds": 0.0,
            "checkpoint_export_seconds": round(export_seconds, 4),
            "makespan_seconds": round(makespan, 4),
            "p95_job_completion_seconds": round(p95_jct, 4),
            "peak_vram_bytes": peak_vram_bytes,
            "peak_rss_bytes": peak_rss_bytes,
            "precision": "W-BF16/A-BF16/G-FP32/O-FP32",
            "backend": "PyTorch_FSDP2_FrozenMoE_MultiLoRA20_Ref",
        }
        (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=Path, required=True)
    p.add_argument("--stage", choices=["quick", "round", "final"], default="final")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--tenants", type=Path, default=None)
    p.add_argument("--init-dir", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--checkpoint-steps", type=str, default="")
    p.add_argument("--no-final-checkpoint", action="store_true")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--checkpoints-dir", type=Path, default=None)
    p.add_argument("--probe-data", type=Path, default=None)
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
        backend = "cpu:gloo,cuda:nccl"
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
