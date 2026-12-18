#!/usr/bin/env python3
"""Fast (<5s) synthetic equivalence & HF safetensors roundtrip checker between git HEAD and workspace/model.py.

Auto-discovers the model + config classes in `workspace/model.py`, instantiates a tiny 2–4 layer
synthetic model with identical initial HF weights in both reference (`HEAD`) and candidate (`workspace`),
and verifies:
  1. Forward `loss` & `logits` alignment
  2. `last_aux_loss` alignment (if MoE)
  3. 1-step AdamW `ΔW` alignment after exporting both models via `export_hf_safetensors`
  4. Exact HF checkpoint key-set preservation (catches forgotten 3D-expert / QKV / GateUp unpacking!)
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def _load_module_from_file(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_git_file(repo_root: Path, ref_commit: str, rel_path: str) -> str:
    proc = subprocess.run(
        ["git", "show", f"{ref_commit}:{rel_path}"],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout


def _discover_model_and_config(mod: Any) -> tuple[type[nn.Module], type]:
    model_cls = None
    cfg_cls = None
    for obj in vars(mod).values():
        if isinstance(obj, type):
            has_loader = hasattr(obj, "from_hf_safetensors") or hasattr(obj, "from_pretrained")
            if issubclass(obj, nn.Module) and has_loader and hasattr(obj, "export_hf_safetensors"):
                model_cls = obj
            elif dataclasses.is_dataclass(obj) and any(
                f.name == "hidden_size" for f in dataclasses.fields(obj)
            ):
                cfg_cls = obj
    if model_cls is None or cfg_cls is None:
        raise RuntimeError(
            f"Could not auto-discover CausalLM class + Config dataclass in {getattr(mod, '__file__', mod)}"
        )
    return model_cls, cfg_cls


def _load_model_from_dir(model_cls: type[nn.Module], ckpt_dir: Path, dtype: torch.dtype) -> nn.Module:
    if hasattr(model_cls, "from_hf_safetensors"):
        return model_cls.from_hf_safetensors(ckpt_dir, dtype=dtype)
    return model_cls.from_pretrained(ckpt_dir, dtype=dtype)


def _build_tiny_config(cfg_cls: type) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cfg_cls)}
    kwargs: dict[str, Any] = {}
    if "vocab_size" in fields:
        kwargs["vocab_size"] = 256
    if "hidden_size" in fields:
        kwargs["hidden_size"] = 128
    if "intermediate_size" in fields:
        kwargs["intermediate_size"] = 256
    if "num_hidden_layers" in fields:
        # 4 layers preserves 3:1 hybrid ratios (e.g., Qwen3.5)
        kwargs["num_hidden_layers"] = 4 if "layer_types" in fields else 2
    if "num_attention_heads" in fields:
        kwargs["num_attention_heads"] = 4
    if "num_key_value_heads" in fields:
        kwargs["num_key_value_heads"] = 2
    if "head_dim" in fields:
        kwargs["head_dim"] = 32
    if "max_position_embeddings" in fields:
        kwargs["max_position_embeddings"] = 128
    # Qwen3.5 linear-attention fields
    if "linear_num_key_heads" in fields:
        kwargs["linear_num_key_heads"] = 2
    if "linear_num_value_heads" in fields:
        kwargs["linear_num_value_heads"] = 4
    if "linear_key_head_dim" in fields:
        kwargs["linear_key_head_dim"] = 16
    if "linear_value_head_dim" in fields:
        kwargs["linear_value_head_dim"] = 16
    if "linear_conv_kernel_dim" in fields:
        kwargs["linear_conv_kernel_dim"] = 4
    if "layer_types" in fields:
        kwargs["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    # MoE fields
    if "num_experts" in fields:
        kwargs["num_experts"] = 4
    if "num_experts_per_tok" in fields:
        kwargs["num_experts_per_tok"] = 2
    return cfg_cls(**kwargs)


def _export_hf(model: nn.Module, src_dir: Path, dst_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    model.export_hf_safetensors(src_dir, dst_dir)
    merged: dict[str, torch.Tensor] = {}
    for sf in sorted(dst_dir.glob("*.safetensors")):
        merged.update(load_file(str(sf), device="cpu"))
    return merged


def _run_one_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    labels: torch.Tensor,
    lr: float = 2e-4,
) -> tuple[torch.Tensor | None, float, float | None]:
    # Check logits via no-grad inference forward (supports Chunked-CE models that return logits=None when labels is set)
    model.eval()
    with torch.no_grad():
        eval_logits, _ = model(input_ids=input_ids, attention_mask=attn_mask, labels=None)
    eval_logits_cpu = eval_logits.detach().float().cpu() if eval_logits is not None else None

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    opt.zero_grad(set_to_none=True)
    train_logits, loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
    assert loss is not None, "Model returned loss=None when labels were provided"
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    aux = getattr(model, "last_aux_loss", None)
    out_logits = eval_logits_cpu if eval_logits_cpu is not None else (
        train_logits.detach().float().cpu() if train_logits is not None else None
    )
    return out_logits, float(loss.detach().item()), (float(aux) if aux is not None else None)


def main() -> None:
    p = argparse.ArgumentParser(description="Fast synthetic equivalence + HF export verifier (HEAD vs workspace).")
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    p.add_argument("--workspace", type=Path, default=Path("workspace"))
    p.add_argument("--ref-commit", type=str, default="HEAD")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    p.add_argument("--seq-len", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=2)
    args = p.parse_args()

    repo_root = args.repo_root.resolve()
    ws_dir = args.workspace.resolve() if args.workspace.is_absolute() else (repo_root / args.workspace).resolve()
    rel_model = (ws_dir / "model.py").relative_to(repo_root).as_posix()
    for p_str in (str(ws_dir), str(repo_root)):
        if p_str not in sys.path:
            sys.path.insert(0, p_str)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    if device.type == "cpu" and dtype == torch.bfloat16:
        # CPU supports bfloat16 in PyTorch 2.x, fine to run directly
        pass

    with tempfile.TemporaryDirectory(prefix="autoresearch_equiv_") as tmp:
        tmp_dir = Path(tmp)
        ref_code = _load_git_file(repo_root, args.ref_commit, rel_model)
        ref_path = tmp_dir / "ref_model.py"
        ref_path.write_text(ref_code, encoding="utf-8")

        ref_mod = _load_module_from_file(ref_path, "autoresearch_ref_model")
        cand_mod = _load_module_from_file(ws_dir / "model.py", "autoresearch_cand_model")

        ref_cls, ref_cfg_cls = _discover_model_and_config(ref_mod)
        cand_cls, _ = _discover_model_and_config(cand_mod)

        torch.manual_seed(42)
        tiny_cfg = _build_tiny_config(ref_cfg_cls)
        init_ref = ref_cls(tiny_cfg).to(dtype=dtype)

        # Save initial HF checkpoint so both ref and cand load via their real loader path
        meta_dir = tmp_dir / "ckpt_meta"
        meta_dir.mkdir()
        (meta_dir / "config.json").write_text(json.dumps(dataclasses.asdict(tiny_cfg), indent=2), encoding="utf-8")
        init_dir = tmp_dir / "ckpt_init"
        init_sd = _export_hf(init_ref, meta_dir, init_dir)

        ref_model = _load_model_from_dir(ref_cls, init_dir, dtype=dtype).to(device)
        cand_model = _load_model_from_dir(cand_cls, init_dir, dtype=dtype).to(device)

        torch.manual_seed(123)
        vocab = getattr(tiny_cfg, "vocab_size", 256)
        input_ids = torch.randint(1, vocab, (args.batch_size, args.seq_len), device=device)
        attn_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        labels[:, :4] = -100

        ref_logits, ref_loss, ref_aux = _run_one_step(ref_model, input_ids, attn_mask, labels)
        cand_logits, cand_loss, cand_aux = _run_one_step(cand_model, input_ids, attn_mask, labels)

        ref_step1_sd = _export_hf(ref_model.cpu(), init_dir, tmp_dir / "ckpt_ref_step1")
        cand_step1_sd = _export_hf(cand_model.cpu(), init_dir, tmp_dir / "ckpt_cand_step1")

        # 1. Forward check
        loss_abs = abs(cand_loss - ref_loss)
        loss_rel = loss_abs / max(abs(ref_loss), 1e-8)
        if ref_logits is not None and cand_logits is not None:
            diff = (cand_logits - ref_logits).abs()
            logits_max_abs = float(diff.max().item())
            logits_cos = float(
                torch.nn.functional.cosine_similarity(
                    ref_logits.double().flatten().unsqueeze(0),
                    cand_logits.double().flatten().unsqueeze(0),
                ).item()
            )
        else:
            logits_max_abs = 0.0
            logits_cos = 1.0

        # 2. Key-set & ΔW check
        ref_keys = set(ref_step1_sd.keys())
        cand_keys = set(cand_step1_sd.keys())
        missing_keys = sorted(ref_keys - cand_keys)
        extra_keys = sorted(cand_keys - ref_keys)

        worst_cos = 1.0
        worst_cos_key = ""
        worst_nr_err = 0.0
        worst_nr_key = ""
        for k in sorted(ref_keys & cand_keys):
            if k not in init_sd:
                continue
            dw_ref = (ref_step1_sd[k].double() - init_sd[k].double()).flatten()
            dw_cand = (cand_step1_sd[k].double() - init_sd[k].double()).flatten()
            n_ref = float(dw_ref.norm().item())
            n_cand = float(dw_cand.norm().item())
            if n_ref < 1e-12 and n_cand < 1e-12:
                continue
            cos = float(torch.nn.functional.cosine_similarity(dw_ref.unsqueeze(0), dw_cand.unsqueeze(0)).item())
            nr = n_cand / max(n_ref, 1e-12)
            if cos < worst_cos:
                worst_cos = cos
                worst_cos_key = k
            if abs(nr - 1.0) > worst_nr_err:
                worst_nr_err = abs(nr - 1.0)
                worst_nr_key = f"{k} (ratio={nr:.4f})"

        passed = True
        failures: list[str] = []
        if missing_keys or extra_keys:
            passed = False
            failures.append(f"HF key mismatch: missing={missing_keys[:5]}, extra={extra_keys[:5]}")
        if loss_abs > (0.02 if dtype == torch.bfloat16 else 1e-4):
            passed = False
            failures.append(f"Loss mismatch: ref={ref_loss:.6f}, cand={cand_loss:.6f}, abs={loss_abs:.6f}")
        if logits_cos < 0.999:
            passed = False
            failures.append(f"Logits cosine too low: {logits_cos:.6f}")
        if ref_aux is not None and (cand_aux is None or abs(cand_aux - ref_aux) > 0.05):
            passed = False
            failures.append(f"MoE aux_loss mismatch: ref={ref_aux}, cand={cand_aux}")
        if worst_cos < 0.85 or worst_nr_err > 0.06:
            passed = False
            failures.append(f"ΔW drift: worst_cos={worst_cos:.4f} ({worst_cos_key}), worst_norm_err={worst_nr_err:.4f} ({worst_nr_key})")

        report = {
            "passed": passed,
            "device": str(device),
            "dtype": args.dtype,
            "ref_loss": round(ref_loss, 6),
            "cand_loss": round(cand_loss, 6),
            "loss_abs_diff": round(loss_abs, 6),
            "loss_rel_diff": round(loss_rel, 6),
            "logits_cos_sim": round(logits_cos, 6),
            "logits_max_abs_diff": round(logits_max_abs, 6),
            "ref_aux_loss": ref_aux,
            "cand_aux_loss": cand_aux,
            "hf_keys_count": len(cand_keys),
            "worst_delta_w_cos": round(worst_cos, 4),
            "worst_delta_w_cos_key": worst_cos_key,
            "worst_delta_w_norm_err": round(worst_nr_err, 4),
            "worst_delta_w_norm_key": worst_nr_key,
            "failures": failures,
        }
        print(json.dumps(report, indent=2))
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
