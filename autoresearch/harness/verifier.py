"""Correctness verification: Step-0 Loss, Step-1 ΔW alignment, Frozen Eval Probe, Scenario plugins."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Callable


def verify_step0_loss(
    cand_loss: float,
    ref_loss: float,
    abs_tol: float,
    rel_tol: float,
) -> dict[str, Any]:
    if math.isnan(cand_loss) or math.isinf(cand_loss):
        return {
            "passed": False,
            "cand_loss": cand_loss,
            "ref_loss": ref_loss,
            "reason": f"Step-0 loss is non-finite: {cand_loss}",
        }
    abs_diff = abs(cand_loss - ref_loss)
    rel_diff = abs_diff / max(abs(ref_loss), 1e-8)
    passed = (abs_diff <= abs_tol) and (rel_diff <= rel_tol)
    reason = ""
    if not passed:
        reason = (
            f"Step-0 loss mismatch: cand={cand_loss:.5f}, ref={ref_loss:.5f}, "
            f"abs_diff={abs_diff:.5f} (tol={abs_tol}), rel_diff={rel_diff:.5f} (tol={rel_tol})"
        )
    return {
        "passed": passed,
        "cand_loss": round(cand_loss, 6),
        "ref_loss": round(ref_loss, 6),
        "abs_diff": round(abs_diff, 6),
        "rel_diff": round(rel_diff, 6),
        "reason": reason,
    }


def resolve_probe_keys(
    all_keys: list[str],
    layer_indices: tuple[int, ...],
    suffixes: tuple[str, ...],
) -> list[str]:
    """Select representative keys across Embedding, sampled Transformer blocks, and LM Head."""
    layer_pattern = re.compile(r"layers\.(\d+)\.")
    found_layers = sorted(
        {int(m.group(1)) for k in all_keys if (m := layer_pattern.search(k))}
    )
    selected_layers: set[int] = set()
    if found_layers:
        n_layers = len(found_layers)
        for idx in layer_indices:
            resolved = found_layers[idx] if -n_layers <= idx < n_layers else found_layers[-1]
            selected_layers.add(resolved)
        # Always include middle layer if >= 3 layers
        if n_layers >= 3:
            selected_layers.add(found_layers[n_layers // 2])

    probe: list[str] = []
    for k in sorted(all_keys):
        if not any(k.endswith(s) for s in suffixes):
            continue
        m = layer_pattern.search(k)
        if m is None:
            probe.append(k)
        elif int(m.group(1)) in selected_layers:
            probe.append(k)
    return probe


def _vec_stats_pure_python(
    w0: list[float], w_ref: list[float], w_cand: list[float]
) -> tuple[float, float, float]:
    """Pure-Python fallback for ΔW cosine similarity and norm ratio (used in CPU unit tests)."""
    dot = 0.0
    ref_sq = 0.0
    cand_sq = 0.0
    for a, b, c in zip(w0, w_ref, w_cand):
        dr = b - a
        dc = c - a
        dot += dr * dc
        ref_sq += dr * dr
        cand_sq += dc * dc
    ref_norm = math.sqrt(ref_sq)
    cand_norm = math.sqrt(cand_sq)
    if ref_norm < 1e-12:
        return 1.0 if cand_norm < 1e-12 else 0.0, ref_norm, cand_norm
    if cand_norm < 1e-12:
        return 0.0, ref_norm, cand_norm
    cos = dot / (ref_norm * cand_norm)
    return cos, ref_norm, cand_norm


def verify_weight_delta_tensors(
    w0: dict[str, Any],
    w_ref: dict[str, Any],
    w_cand: dict[str, Any],
    probe_keys: list[str],
    cos_min: float = 0.985,
    norm_ratio_min: float = 0.95,
    norm_ratio_max: float = 1.05,
    frozen_key_substrings: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Compare ΔW = W_1 - W_0 across probe keys. Works with torch.Tensor OR Python float lists."""
    missing = sorted(set(w_ref.keys()) - set(w_cand.keys()))
    if missing:
        return {
            "passed": False,
            "failures": [f"Missing checkpoint keys in candidate: {missing[:5]}"],
            "details": {},
        }

    use_torch = False
    try:
        import torch  # type: ignore

        sample_val = next(iter(w_ref.values()))
        use_torch = isinstance(sample_val, torch.Tensor)
    except (ImportError, StopIteration):
        torch = None  # type: ignore

    failures: list[str] = []
    details: dict[str, Any] = {}

    # 1. Check frozen keys (e.g., base model weights in PEFT LoRA)
    if frozen_key_substrings:
        for k in sorted(w_cand.keys()):
            if any(sub in k for sub in frozen_key_substrings):
                if use_torch:
                    max_diff = float((w_cand[k].float() - w0[k].float()).abs().max().item())
                else:
                    max_diff = max(abs(c - a) for a, c in zip(w0[k], w_cand[k])) if w0[k] else 0.0
                if max_diff > 0.0:
                    failures.append(f"Frozen weight modified: {k} (max_diff={max_diff:.2e})")

    # 2. Check ΔW cosine similarity and norm ratio for each probe key
    for k in probe_keys:
        if k not in w0 or k not in w_ref or k not in w_cand:
            failures.append(f"Probe key missing: {k}")
            continue

        if use_torch:
            import torch.nn.functional as F  # type: ignore

            dw_ref = (w_ref[k].float() - w0[k].float()).reshape(-1)
            dw_cand = (w_cand[k].float() - w0[k].float()).reshape(-1)
            ref_norm = float(dw_ref.norm().item())
            cand_norm = float(dw_cand.norm().item())
            if ref_norm < 1e-12:
                cos = 1.0 if cand_norm < 1e-12 else 0.0
            elif cand_norm < 1e-12:
                cos = 0.0
            else:
                cos = float(F.cosine_similarity(dw_ref.unsqueeze(0), dw_cand.unsqueeze(0)).item())
        else:
            cos, ref_norm, cand_norm = _vec_stats_pure_python(w0[k], w_ref[k], w_cand[k])

        if ref_norm < 1e-12:
            details[k] = {"skipped": True, "ref_norm": ref_norm}
            continue

        ratio = cand_norm / (ref_norm + 1e-12)
        details[k] = {
            "cos_sim": round(cos, 6),
            "norm_ratio": round(ratio, 5),
            "ref_norm": round(ref_norm, 6),
            "cand_norm": round(cand_norm, 6),
        }

        if cos < cos_min or not (norm_ratio_min <= ratio <= norm_ratio_max):
            failures.append(
                f"ΔW mismatch on '{k}': cos={cos:.4f} (min={cos_min}), "
                f"norm_ratio={ratio:.4f} (bounds=[{norm_ratio_min}, {norm_ratio_max}])"
            )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "details": details,
    }


def _list_hf_safetensors_keys(ckpt_dir: Path) -> set[str]:
    """Read ONLY tensor key headers from safetensors shards (zero weight RAM)."""
    from safetensors import safe_open  # type: ignore

    files = sorted(ckpt_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    keys: set[str] = set()
    for fp in files:
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            keys.update(f.keys())
    return keys


def load_hf_safetensors_dir(ckpt_dir: Path, keys_filter: set[str] | None = None) -> dict[str, Any]:
    """Load sharded or single-file safetensors checkpoint onto CPU (optionally only selected keys)."""
    from safetensors import safe_open  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    files = sorted(ckpt_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    if keys_filter is None:
        state_dict: dict[str, Any] = {}
        for fp in files:
            state_dict.update(load_file(str(fp), device="cpu"))
        return state_dict
    state_dict = {}
    for fp in files:
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in keys_filter:
                    state_dict[k] = f.get_tensor(k)
    return state_dict


def verify_weight_delta_checkpoints(
    init_dir: Path,
    ref_step1_dir: Path,
    cand_step1_dir: Path,
    layer_indices: tuple[int, ...],
    suffixes: tuple[str, ...],
    cos_min: float = 0.985,
    norm_ratio_min: float = 0.95,
    norm_ratio_max: float = 1.05,
    frozen_key_substrings: tuple[str, ...] = (),
) -> dict[str, Any]:
    ref_keys = _list_hf_safetensors_keys(ref_step1_dir)
    cand_keys = _list_hf_safetensors_keys(cand_step1_dir)
    missing = sorted(ref_keys - cand_keys)
    if missing:
        return {
            "passed": False,
            "failures": [f"Missing checkpoint keys in candidate: {missing[:5]}"],
            "details": {},
        }
    probe_keys = resolve_probe_keys(sorted(ref_keys), layer_indices, suffixes)
    needed_keys = set(probe_keys)
    if frozen_key_substrings:
        for k in cand_keys:
            if any(sub in k for sub in frozen_key_substrings):
                needed_keys.add(k)
    w0 = load_hf_safetensors_dir(init_dir, keys_filter=needed_keys)
    w_ref = load_hf_safetensors_dir(ref_step1_dir, keys_filter=needed_keys)
    w_cand = load_hf_safetensors_dir(cand_step1_dir, keys_filter=needed_keys)
    return verify_weight_delta_tensors(
        w0=w0,
        w_ref=w_ref,
        w_cand=w_cand,
        probe_keys=probe_keys,
        cos_min=cos_min,
        norm_ratio_min=norm_ratio_min,
        norm_ratio_max=norm_ratio_max,
        frozen_key_substrings=frozen_key_substrings,
    )


def _ckpt_safetensors_bytes(ckpt_dir: Path) -> int:
    return sum(fp.stat().st_size for fp in ckpt_dir.glob("*.safetensors"))


def _load_minicpm5_moe_hf_fast(ckpt_dir: Path, cfg: Any, dtype: Any, device_map: str | None) -> Any:
    """Fast offline loader for official untouched HF MiniCPM5MoeForCausalLM.

    Avoids transformers 5.x hub kernel network calls, slow per-tensor MoE weight conversion,
    and OpenMP spinlock contention across 12,960 tiny expert copies on hybrid P/E-core CPUs.
    """
    import gc

    import torch  # type: ignore
    from safetensors.torch import load_file  # type: ignore
    from transformers import AutoModelForCausalLM  # type: ignore

    with torch.device("meta"):
        hf_model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    raw: dict[str, torch.Tensor] = {}
    for fp in sorted(ckpt_dir.glob("*.safetensors")):
        raw.update(load_file(str(fp), device="cpu"))

    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        hf_sd: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if ".mlp.experts." in k:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                k2 = k[: -len(".self_attn.q_proj.weight")] + ".self_attn.q_gate_proj.weight"
                hf_sd[k2] = v if v.dtype == dtype else v.to(dtype)
            elif k.endswith("e_score_correction_bias") or k.endswith("mlp.gate.weight"):
                hf_sd[k] = v.float()
            else:
                hf_sd[k] = v if v.dtype == dtype else v.to(dtype)

        n_experts = int(getattr(cfg, "n_routed_experts", getattr(cfg, "num_local_experts", 160)))
        inter = int(getattr(cfg, "moe_intermediate_size", 512))
        hidden = int(getattr(cfg, "hidden_size", 2048))
        mlp_types = getattr(cfg, "mlp_layer_types", None)
        if mlp_types is None:
            n_dense = int(getattr(cfg, "first_k_dense_replace", 1))
            mlp_types = ["dense" if i < n_dense else "sparse" for i in range(int(cfg.num_hidden_layers))]

        use_raw_u16 = dtype in (torch.bfloat16, torch.float16)
        for i, ltype in enumerate(mlp_types):
            if ltype != "sparse":
                continue
            pfx = f"model.layers.{i}.mlp.experts"
            gu = torch.empty((n_experts, 2 * inter, hidden), dtype=dtype)
            dn = torch.empty((n_experts, hidden, inter), dtype=dtype)
            if use_raw_u16:
                gu_v = gu.view(torch.int16)
                dn_v = dn.view(torch.int16)
                for e in range(n_experts):
                    g_t = raw[f"{pfx}.{e}.gate_proj.weight"]
                    u_t = raw[f"{pfx}.{e}.up_proj.weight"]
                    d_t = raw[f"{pfx}.{e}.down_proj.weight"]
                    gu_v[e, :inter].copy_((g_t if g_t.dtype == dtype else g_t.to(dtype)).view(torch.int16))
                    gu_v[e, inter:].copy_((u_t if u_t.dtype == dtype else u_t.to(dtype)).view(torch.int16))
                    dn_v[e].copy_((d_t if d_t.dtype == dtype else d_t.to(dtype)).view(torch.int16))
            else:
                for e in range(n_experts):
                    gu[e, :inter].copy_(raw[f"{pfx}.{e}.gate_proj.weight"].to(dtype))
                    gu[e, inter:].copy_(raw[f"{pfx}.{e}.up_proj.weight"].to(dtype))
                    dn[e].copy_(raw[f"{pfx}.{e}.down_proj.weight"].to(dtype))
            hf_sd[f"{pfx}.gate_up_proj"] = gu
            hf_sd[f"{pfx}.down_proj"] = dn
    finally:
        torch.set_num_threads(prev_threads)

    del raw
    gc.collect()
    hf_model.load_state_dict(hf_sd, strict=True, assign=True)
    del hf_sd
    if hasattr(hf_model, "model") and hasattr(hf_model.model, "rotary_emb"):
        hf_model.model.rotary_emb.__init__(cfg)

    if device_map == "auto" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        from accelerate import dispatch_model  # type: ignore

        n_gpus = torch.cuda.device_count()
        n_layers = int(cfg.num_hidden_layers)
        dmap: dict[str, int] = {"model.embed_tokens": 0, "model.rotary_emb": 0}
        for i in range(n_layers):
            dmap[f"model.layers.{i}"] = min(n_gpus - 1, (i * n_gpus) // max(n_layers, 1))
        dmap["model.norm"] = n_gpus - 1
        dmap["lm_head"] = n_gpus - 1
        hf_model = dispatch_model(hf_model, device_map=dmap)
    return hf_model


def load_hf_reference_model(ckpt_dir: Path, dtype: Any, device_map: str | None = None) -> Any:
    """Load untouched HF model for text-only CausalLM forward (supports both CausalLM and Qwen3.5 VLM backbones)."""
    from transformers import AutoConfig, AutoModelForCausalLM  # type: ignore

    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    if getattr(cfg, "model_type", "") == "minicpm5_moe":
        return _load_minicpm5_moe_hf_fast(ckpt_dir, cfg, dtype=dtype, device_map=device_map)

    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    extra_kwargs: dict[str, Any] = {"torch_dtype": dtype, "trust_remote_code": True}
    if device_map is not None:
        extra_kwargs["device_map"] = device_map
    if any("conditionalgeneration" in a or "imagetexttotext" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText  # type: ignore

            return AutoModelForImageTextToText.from_pretrained(str(ckpt_dir), **extra_kwargs)
        except Exception:
            pass
    try:
        return AutoModelForCausalLM.from_pretrained(str(ckpt_dir), use_kernels=False, **extra_kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(str(ckpt_dir), **extra_kwargs)


def run_frozen_eval_probe(
    ckpt_dir: Path,
    eval_probe_jsonl: Path,
    ignore_index: int = -100,
    batch_size: int = 2,
    precision: str = "bf16",
) -> dict[str, float]:
    """Run blind evaluation using the UNTOUCHED HuggingFace reference model on eval_probe.jsonl."""
    import gc

    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    from .device_utils import DeviceBackend

    backend = DeviceBackend()
    device = backend.current_device()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if backend.kind == "cpu":
        dtype = torch.float32

    ckpt_bytes = _ckpt_safetensors_bytes(ckpt_dir)
    use_auto_map = (
        backend.kind == "cuda"
        and torch.cuda.device_count() > 1
        and ckpt_bytes > 18 * (1024**3)
    )
    if use_auto_map:
        model = load_hf_reference_model(ckpt_dir, dtype=dtype, device_map="auto")
        input_device = next(model.parameters()).device
        effective_bs = 1
    else:
        model = load_hf_reference_model(ckpt_dir, dtype=dtype).to(device)
        input_device = device
        effective_bs = 1 if ckpt_bytes > 18 * (1024**3) else batch_size
    model.eval()

    records = [
        json.loads(line)
        for line in eval_probe_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(records), effective_bs):
            batch = records[i : i + effective_bs]
            max_len = max(len(r["input_ids"]) for r in batch)
            input_ids = torch.zeros((len(batch), max_len), dtype=torch.long, device=input_device)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=input_device)
            labels = torch.full((len(batch), max_len), ignore_index, dtype=torch.long, device=input_device)
            for j, r in enumerate(batch):
                seq = r["input_ids"]
                lab = r["labels"]
                L = len(seq)
                input_ids[j, :L] = torch.tensor(seq, dtype=torch.long, device=input_device)
                attention_mask[j, :L] = 1
                labels[j, :L] = torch.tensor(lab, dtype=torch.long, device=input_device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            shift_logits = out.logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous().to(shift_logits.device)
            valid = (shift_labels != ignore_index).sum().item()
            if valid > 0:
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=ignore_index,
                    reduction="sum",
                ).item()
                total_nll += float(loss_sum)
                total_tokens += int(valid)

    del model
    gc.collect()
    if backend.kind == "cuda":
        torch.cuda.empty_cache()

    mean_loss = total_nll / max(total_tokens, 1)
    return {
        "eval_probe_loss": round(mean_loss, 6),
        "eval_probe_ppl": round(math.exp(min(mean_loss, 20.0)), 4),
        "eval_probe_tokens": float(total_tokens),
    }


def verify_eval_probe_alignment(
    cand_eval_loss: float,
    ref_eval_loss: float,
    abs_tol: float,
    rel_tol: float,
) -> dict[str, Any]:
    if math.isnan(cand_eval_loss) or math.isinf(cand_eval_loss):
        return {"passed": False, "reason": f"Eval probe loss is non-finite: {cand_eval_loss}"}
    abs_diff = abs(cand_eval_loss - ref_eval_loss)
    rel_diff = abs_diff / max(abs(ref_eval_loss), 1e-8)
    # Candidate must stay within both absolute and relative tolerance bands of reference convergence
    passed = (abs_diff <= abs_tol) and (rel_diff <= rel_tol)
    reason = ""
    if not passed:
        reason = (
            f"Frozen Eval Probe loss drift: cand={cand_eval_loss:.5f}, ref={ref_eval_loss:.5f}, "
            f"abs_diff={abs_diff:.5f} (tol={abs_tol}), rel_diff={rel_diff:.5f} (tol={rel_tol})"
        )
    return {
        "passed": passed,
        "cand_eval_loss": round(cand_eval_loss, 6),
        "ref_eval_loss": round(ref_eval_loss, 6),
        "abs_diff": round(abs_diff, 6),
        "rel_diff": round(rel_diff, 6),
        "reason": reason,
    }


# --- Extensible Scenario-Specific Validator Registry (S1 ~ S5) ---

ScenarioValidator = Callable[[dict[str, Any], dict[str, Any]], tuple[bool, list[str]]]


def _validate_dense_sft(telemetry: dict[str, Any], golden: dict[str, Any]) -> tuple[bool, list[str]]:
    return True, []


def _validate_peft_lora(telemetry: dict[str, Any], golden: dict[str, Any]) -> tuple[bool, list[str]]:
    """S3 PEFT LoRA extra validator: verify trainable_params count matches frozen LoRA specification."""
    steps = telemetry.get("steps", [])
    if not steps:
        return False, ["PEFT LoRA validator: missing telemetry steps"]
    extra = steps[0].get("extra", {})
    ref_extra = golden.get("step0_extra", {})
    if "trainable_params" not in extra:
        return False, ["PEFT LoRA step 0 missing required extra metric 'trainable_params'"]
    cand_tp = int(extra["trainable_params"])
    if cand_tp <= 0:
        return False, [f"PEFT LoRA trainable_params must be > 0, got {cand_tp}"]
    if "trainable_params" in ref_extra:
        ref_tp = int(ref_extra["trainable_params"])
        if cand_tp != ref_tp:
            return False, [
                f"PEFT LoRA trainable_params mismatch: cand={cand_tp}, ref={ref_tp}"
            ]
    return True, []


def _validate_dpo(telemetry: dict[str, Any], golden: dict[str, Any]) -> tuple[bool, list[str]]:
    """S5 DPO extra validator: verify chosen_logps, rejected_logps, reward_margin on Step 0."""
    steps = telemetry.get("steps", [])
    if not steps:
        return False, ["DPO validator: missing telemetry steps"]
    extra = steps[0].get("extra", {})
    ref_extra = golden.get("step0_extra", {})
    errors: list[str] = []
    for key in ("chosen_logps", "rejected_logps", "reward_margin"):
        if key not in extra:
            errors.append(f"DPO step 0 missing required extra metric '{key}'")
            continue
        if key in ref_extra:
            cand_v, ref_v = float(extra[key]), float(ref_extra[key])
            if abs(cand_v - ref_v) > max(0.05, 0.02 * abs(ref_v)):
                errors.append(f"DPO metric '{key}' mismatch: cand={cand_v:.4f}, ref={ref_v:.4f}")
    return len(errors) == 0, errors


def _validate_moe_sft(telemetry: dict[str, Any], golden: dict[str, Any]) -> tuple[bool, list[str]]:
    """S2.1/S2.2 MoE extra validator: verify router aux_loss (or router_entropy for aux-loss-free MoE)."""
    steps = telemetry.get("steps", [])
    if not steps:
        return False, ["MoE validator: missing telemetry steps"]
    extra = steps[0].get("extra", {})
    ref_extra = golden.get("step0_extra", {})

    # Determine required routing diagnostics: aux-loss-free MoE (e.g., MiniCPM5 / DeepSeek-V3) uses router_entropy
    if "router_entropy" in ref_extra and "aux_loss" not in ref_extra:
        check_keys = ("router_entropy",)
    else:
        check_keys = ("aux_loss",)

    errors: list[str] = []
    for key in check_keys:
        if key not in extra:
            errors.append(f"MoE step 0 missing required extra metric '{key}'")
            continue
        cand_v = float(extra[key])
        if math.isnan(cand_v) or math.isinf(cand_v):
            errors.append(f"MoE step 0 {key} is non-finite: {cand_v}")
            continue
        if key in ref_extra:
            ref_v = float(ref_extra[key])
            rel = abs(cand_v - ref_v) / max(abs(ref_v), 1e-6)
            if rel > 0.05 and abs(cand_v - ref_v) > 0.01:
                errors.append(
                    f"MoE step 0 {key} mismatch: cand={cand_v:.5f}, ref={ref_v:.5f}, rel_diff={rel:.4f}"
                )
    return len(errors) == 0, errors


SCENARIO_VALIDATORS: dict[str, ScenarioValidator] = {
    "dense_sft": _validate_dense_sft,
    "hybrid_dense_sft": _validate_dense_sft,
    "peft_lora": _validate_peft_lora,
    "long_context_sft": _validate_dense_sft,
    "moe_sft": _validate_moe_sft,
    "dpo": _validate_dpo,
}


def run_scenario_validator(
    scenario_type: str, telemetry: dict[str, Any], golden: dict[str, Any]
) -> tuple[bool, list[str]]:
    fn = SCENARIO_VALIDATORS.get(scenario_type, _validate_dense_sft)
    return fn(telemetry, golden)
