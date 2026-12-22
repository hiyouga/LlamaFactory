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


def load_hf_safetensors_dir(ckpt_dir: Path) -> dict[str, Any]:
    """Load sharded or single-file safetensors checkpoint onto CPU."""
    from safetensors.torch import load_file  # type: ignore

    files = sorted(ckpt_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {ckpt_dir}")
    state_dict: dict[str, Any] = {}
    for fp in files:
        state_dict.update(load_file(str(fp), device="cpu"))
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
    w0 = load_hf_safetensors_dir(init_dir)
    w_ref = load_hf_safetensors_dir(ref_step1_dir)
    w_cand = load_hf_safetensors_dir(cand_step1_dir)
    probe_keys = resolve_probe_keys(list(w_ref.keys()), layer_indices, suffixes)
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


def load_hf_reference_model(ckpt_dir: Path, dtype: Any) -> Any:
    """Load untouched HF model for text-only CausalLM forward (supports both CausalLM and Qwen3.5 VLM backbones)."""
    from transformers import AutoConfig, AutoModelForCausalLM  # type: ignore

    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)
    archs = [a.lower() for a in (getattr(cfg, "architectures", None) or [])]
    if any("conditionalgeneration" in a or "imagetexttotext" in a for a in archs):
        try:
            from transformers import AutoModelForImageTextToText  # type: ignore

            return AutoModelForImageTextToText.from_pretrained(
                str(ckpt_dir), torch_dtype=dtype, trust_remote_code=True
            )
        except Exception:
            pass
    return AutoModelForCausalLM.from_pretrained(
        str(ckpt_dir), torch_dtype=dtype, trust_remote_code=True
    )


def run_frozen_eval_probe(
    ckpt_dir: Path,
    eval_probe_jsonl: Path,
    ignore_index: int = -100,
    batch_size: int = 2,
    precision: str = "bf16",
) -> dict[str, float]:
    """Run blind evaluation using the UNTOUCHED HuggingFace reference model on eval_probe.jsonl."""
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    from .device_utils import DeviceBackend

    backend = DeviceBackend()
    device = backend.current_device()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if backend.kind == "cpu":
        dtype = torch.float32

    model = load_hf_reference_model(ckpt_dir, dtype=dtype).to(device)
    model.eval()

    records = [
        json.loads(line)
        for line in eval_probe_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            max_len = max(len(r["input_ids"]) for r in batch)
            input_ids = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
            labels = torch.full((len(batch), max_len), ignore_index, dtype=torch.long, device=device)
            for j, r in enumerate(batch):
                seq = r["input_ids"]
                lab = r["labels"]
                L = len(seq)
                input_ids[j, :L] = torch.tensor(seq, dtype=torch.long, device=device)
                attention_mask[j, :L] = 1
                labels[j, :L] = torch.tensor(lab, dtype=torch.long, device=device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            shift_logits = out.logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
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
