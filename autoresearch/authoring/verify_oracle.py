"""Oracle sanity verification for Stage 1 Trivial Pure-PyTorch Baselines.

Ensures an agent-authored (or template) `trivial_v0/` implementation is mathematically
bug-free BEFORE freezing its outputs as the Harbor Hidden Verifier's Golden Truth:
  1. Forward Logits Zero-Order Alignment vs Official HF `AutoModelForCausalLM`
     (uses ONLY reference forward inference — zero dependency on LLaMA-Factory training!)
  2. Convergence Proof: Eval Probe loss decreases after training (`final < init`) with zero NaN/Inf
  3. Lossless HF Roundtrip: Exported `ckpt_final` loads cleanly in standard `AutoModelForCausalLM`
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def check_logits_alignment_arrays(
    trivial_logits: list[float],
    ref_logits: list[float],
    max_abs_tol: float = 0.05,
    cos_min: float = 0.999,
) -> dict[str, Any]:
    """Pure-Python numeric comparison usable in zero-GPU unit tests."""
    if len(trivial_logits) != len(ref_logits) or not trivial_logits:
        return {"passed": False, "reason": "Logits length mismatch or empty."}
    max_abs = 0.0
    dot = 0.0
    sq_a = 0.0
    sq_b = 0.0
    for a, b in zip(trivial_logits, ref_logits):
        if math.isnan(a) or math.isinf(a) or math.isnan(b) or math.isinf(b):
            return {"passed": False, "reason": "Non-finite logit detected."}
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        dot += a * b
        sq_a += a * a
        sq_b += b * b
    cos = dot / max(math.sqrt(sq_a) * math.sqrt(sq_b), 1e-12)
    passed = (max_abs <= max_abs_tol) and (cos >= cos_min)
    return {
        "passed": passed,
        "max_abs_diff": round(max_abs, 6),
        "cos_sim": round(cos, 6),
        "reason": "" if passed else f"Logits mismatch: max_abs={max_abs:.4f}, cos={cos:.5f}",
    }


def verify_forward_logits_vs_hf(
    trivial_workspace_dir: Path,
    model_dir: Path,
    sample_input_ids: list[int],
    precision: str = "bf16",
    max_abs_tol: float = 2.5,
    mean_abs_tol: float = 0.10,
    cos_min: float = 0.999,
) -> dict[str, Any]:
    """Compare single-sample forward logits of `trivial_workspace/model.py` vs official HF model."""
    import gc
    import importlib.util
    import sys

    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    from autoresearch.harness.device_utils import DeviceBackend
    from autoresearch.harness.verifier import _ckpt_safetensors_bytes, load_hf_reference_model

    backend = DeviceBackend()
    device = backend.current_device()
    dtype = torch.bfloat16 if (precision == "bf16" and backend.kind != "cpu") else torch.float32

    input_ids = torch.tensor([sample_input_ids[:256]], dtype=torch.long, device=device)
    ckpt_bytes = _ckpt_safetensors_bytes(model_dir)
    use_auto_map = (
        backend.kind == "cuda"
        and torch.cuda.device_count() > 1
        and ckpt_bytes > 18 * (1024**3)
    )

    # 1. Official HF reference forward
    if use_auto_map:
        hf_model = load_hf_reference_model(model_dir, dtype=dtype, device_map="auto")
        hf_in_dev = next(hf_model.parameters()).device
    else:
        hf_model = load_hf_reference_model(model_dir, dtype=dtype).to(device)
        hf_in_dev = device
    hf_model.eval()
    with torch.no_grad():
        ref_logits = hf_model(input_ids=input_ids.to(hf_in_dev)).logits.float().cpu()
    del hf_model
    gc.collect()
    if backend.kind == "cuda":
        torch.cuda.empty_cache()

    # 2. Load candidate trivial_v0/model.py dynamically
    model_py = trivial_workspace_dir / "model.py"
    if not model_py.exists():
        return {"passed": False, "reason": f"Missing {model_py}"}

    sys.path.insert(0, str(trivial_workspace_dir))
    try:
        spec = importlib.util.spec_from_file_location("trivial_model_mod", str(model_py))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules["trivial_model_mod"] = mod
        spec.loader.exec_module(mod)

        # Support standard factory function `load_trivial_model(model_dir, dtype)` or `DenseCausalLM.from_hf_safetensors`
        if hasattr(mod, "load_trivial_model"):
            triv_model = mod.load_trivial_model(model_dir, dtype=dtype).to(device)
        elif hasattr(mod, "DenseCausalLM"):
            triv_model = mod.DenseCausalLM.from_hf_safetensors(model_dir, dtype=dtype).to(device)
        else:
            return {
                "passed": False,
                "reason": "model.py must expose `load_trivial_model(model_dir, dtype)` or `DenseCausalLM`.",
            }
        triv_model.eval()
        with torch.no_grad():
            out = triv_model(input_ids=input_ids)
            triv_logits = (out[0] if isinstance(out, tuple) else out).float().cpu()
        del triv_model
    finally:
        sys.modules.pop("trivial_model_mod", None)
        sys.path.remove(str(trivial_workspace_dir))
        if backend.kind == "cuda":
            torch.cuda.empty_cache()

    if triv_logits.shape != ref_logits.shape:
        return {
            "passed": False,
            "reason": f"Logits shape mismatch: trivial={tuple(triv_logits.shape)}, ref={tuple(ref_logits.shape)}",
        }
    if not torch.isfinite(triv_logits).all():
        return {"passed": False, "reason": "Non-finite values in trivial_v0 forward logits."}

    diff = (triv_logits - ref_logits).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    # Compute cosine similarity in FP64 to avoid float32 accumulation drift over 50M+ elements
    a64 = triv_logits.reshape(-1).double()
    b64 = ref_logits.reshape(-1).double()
    cos = float(torch.dot(a64, b64).item() / max((a64.norm() * b64.norm()).item(), 1e-12))
    passed = (max_abs <= max_abs_tol) and (mean_abs <= mean_abs_tol) and (cos >= cos_min)
    return {
        "passed": passed,
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(mean_abs, 6),
        "cos_sim": round(cos, 6),
        "reason": ""
        if passed
        else f"Forward logits mismatch: max_abs={max_abs:.4f}, mean_abs={mean_abs:.4f}, cos={cos:.6f}",
    }


def verify_convergence_sanity(
    init_eval_loss: float,
    final_eval_loss: float,
    step_losses: list[float],
) -> dict[str, Any]:
    """Ensure trivial baseline training actually reduces held-out eval loss without NaN/Inf."""
    if not step_losses:
        return {"passed": False, "reason": "Empty step_losses."}
    for idx, v in enumerate(step_losses):
        if math.isnan(v) or math.isinf(v):
            return {"passed": False, "reason": f"Non-finite training loss at step {idx}: {v}"}
    if math.isnan(init_eval_loss) or math.isnan(final_eval_loss):
        return {"passed": False, "reason": "Non-finite eval probe loss."}

    delta = init_eval_loss - final_eval_loss
    passed = delta > 0.0
    return {
        "passed": passed,
        "init_eval_loss": round(init_eval_loss, 6),
        "final_eval_loss": round(final_eval_loss, 6),
        "eval_loss_drop": round(delta, 6),
        "reason": "" if passed else f"Eval loss did not improve: init={init_eval_loss:.4f}, final={final_eval_loss:.4f}",
    }
