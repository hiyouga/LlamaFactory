"""Hidden Downstream MATH-500 Evaluator (Stratified 100/200/500, Multi-GPU HF or vLLM).

Evaluates any standard HuggingFace checkpoint exported by an AutoResearch training
workspace on `HuggingFaceH4/MATH-500` using deterministic greedy decoding (`temperature=0`),
brace-balanced `\\boxed{...}` extraction, and algebraic (`sympy`) + normalized equivalence.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any


def extract_boxed_answer(text: str) -> str:
    """Extract the LAST brace-balanced `\\boxed{...}` expression from model output."""
    idx = text.rfind("\\boxed{")
    if idx != -1:
        start = idx + len("\\boxed{")
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()

    # Fallback: `\\boxed x` single token or final "answer is ..." line
    m_short = re.findall(r"\\boxed\s+([^\s\$,.]+)", text)
    if m_short:
        return m_short[-1].strip()
    m_ans = re.findall(r"(?:final answer is|answer is|答案[是为：:]+)\s*[:：]?\s*\$?([^\n\$]+)\$?", text, flags=re.I)
    if m_ans:
        return m_ans[-1].strip().rstrip(".")
    return ""


def normalize_math_answer(ans: str) -> str:
    """Canonicalize LaTeX formatting for fair string / symbolic comparison."""
    s = str(ans).strip()
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "%").replace("\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"^\((.+)\)$", r"\1", s.strip()) if s.count("(") == 1 and s.count(")") == 1 and "," not in s else s
    s = s.strip().rstrip(".")
    # Remove thousands commas inside numbers like 1,234
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Collapse whitespace
    s = re.sub(r"\s+", "", s)
    # Convert simple \frac{a}{b} -> (a)/(b) for fallback parsing
    return s


def _latex_to_sympy_expr(norm: str) -> Any | None:
    try:
        import sympy as sp  # type: ignore
    except ImportError:
        return None
    expr_s = norm
    # Iteratively convert simple \frac{a}{b} and \sqrt{a}
    for _ in range(5):
        new_s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", expr_s)
        new_s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", new_s)
        if new_s == expr_s:
            break
        expr_s = new_s
    expr_s = expr_s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    expr_s = expr_s.replace("^", "**")
    # Insert implicit multiplication like 2pi or 3sqrt(2)
    expr_s = re.sub(r"(\d)(pi|sqrt\()", r"\1*\2", expr_s)
    try:
        return sp.sympify(expr_s, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})
    except Exception:
        return None


def _try_parse_numeric(norm: str) -> float | None:
    s = norm.rstrip("%")
    try:
        return float(s)
    except ValueError:
        pass
    m = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        if den != 0.0:
            return sign * float(m.group(2)) / den
    return None


def is_math_equivalent(pred_raw: str, gold_raw: str) -> bool:
    """Check whether predicted answer matches gold MATH-500 answer."""
    p = normalize_math_answer(pred_raw)
    g = normalize_math_answer(gold_raw)
    if not p or not g:
        return False
    if p.lower() == g.lower():
        return True

    # Handle integer / float / simple \frac{a}{b} comparison without external deps
    pf = _try_parse_numeric(p)
    gf = _try_parse_numeric(g)
    if pf is not None and gf is not None and abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)):
        return True

    # Algebraic equivalence via sympy
    pe = _latex_to_sympy_expr(p)
    ge = _latex_to_sympy_expr(g)
    if pe is not None and ge is not None:
        try:
            import sympy as sp  # type: ignore

            diff = sp.simplify(pe - ge)
            if diff == 0:
                return True
            if abs(complex(diff.evalf())) < 1e-6:
                return True
        except Exception:
            pass
    return False


def stratified_sample_math(rows: list[dict[str, Any]], num_samples: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample `num_samples` problems stratified across difficulty levels."""
    if num_samples <= 0 or num_samples >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[r.get("level", "unknown")].append(r)
    for key in sorted(buckets.keys(), key=str):
        rng.shuffle(buckets[key])

    keys = sorted(buckets.keys(), key=str)
    selected: list[dict[str, Any]] = []
    # Proportional allocation with round-robin remainder
    per_bucket = num_samples // len(keys)
    for k in keys:
        take = min(per_bucket, len(buckets[k]))
        selected.extend(buckets[k][:take])
        buckets[k] = buckets[k][take:]
    idx = 0
    while len(selected) < num_samples:
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop(0))
        idx += 1
        if idx > num_samples * 4 and all(not buckets[kk] for kk in keys):
            break
    return selected[:num_samples]


def build_math_prompt(problem: str) -> str:
    return (
        "Solve the following math problem step by step, and put your final answer inside \\boxed{}.\n\n"
        f"Problem:\n{problem.strip()}\n\nSolution:\n"
    )


def _hf_worker_generate(args: tuple[int, str, list[str], int, int, str]) -> list[str]:
    """Run batched greedy HF generation on a single assigned GPU."""
    gpu_id, model_dir, prompts, batch_size, max_new_tokens, precision = args
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch  # type: ignore
    from transformers import AutoTokenizer  # type: ignore
    from autoresearch.harness.verifier import load_hf_reference_model

    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    model = load_hf_reference_model(Path(model_dir), dtype=dtype).to("cuda:0")
    model.eval()

    outputs: list[str] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to("cuda:0")
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for seq in gen:
                text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
                outputs.append(text)
    del model
    torch.cuda.empty_cache()
    return outputs


def evaluate_math_checkpoint(
    model_dir: Path,
    output_json: Path,
    dataset_name: str = "HuggingFaceH4/MATH-500",
    num_samples: int = 200,
    seed: int = 42,
    backend: str = "auto",
    batch_size: int = 16,
    max_new_tokens: int = 1536,
    num_gpus: int = 2,
    precision: str = "bf16",
) -> dict[str, Any]:
    from datasets import load_dataset  # type: ignore

    t0 = time.perf_counter()
    ds = load_dataset(dataset_name, split="test")
    all_rows = [dict(r) for r in ds]
    rows = stratified_sample_math(all_rows, num_samples=num_samples, seed=seed)
    prompts = [build_math_prompt(str(r["problem"])) for r in rows]

    use_vllm = False
    if backend in ("auto", "vllm"):
        try:
            import vllm  # type: ignore  # noqa: F401

            use_vllm = True
        except ImportError:
            if backend == "vllm":
                raise RuntimeError("Requested backend=vllm but vllm is not installed.")

    if use_vllm:
        from vllm import LLM, SamplingParams  # type: ignore

        llm = LLM(model=str(model_dir), dtype="bfloat16", tensor_parallel_size=max(1, num_gpus), trust_remote_code=True)
        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
        v_out = llm.generate(prompts, params)
        generations = [o.outputs[0].text for o in v_out]
    else:
        import torch  # type: ignore

        avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
        workers = max(1, min(num_gpus, avail))
        if workers == 1:
            generations = _hf_worker_generate((0, str(model_dir), prompts, batch_size, max_new_tokens, precision))
        else:
            # Split prompts across GPUs evenly
            shards = [prompts[i::workers] for i in range(workers)]
            worker_args = [
                (gpu_id, str(model_dir), shards[gpu_id], batch_size, max_new_tokens, precision)
                for gpu_id in range(workers)
            ]
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
                shard_outs = list(ex.map(_hf_worker_generate, worker_args))
            generations = [""] * len(prompts)
            for gpu_id, outs in enumerate(shard_outs):
                for local_i, txt in enumerate(outs):
                    generations[gpu_id + local_i * workers] = txt

    correct = 0
    level_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
    details: list[dict[str, Any]] = []
    for idx, (row, gen_text) in enumerate(zip(rows, generations)):
        gold = str(row.get("answer") or extract_boxed_answer(str(row.get("solution", ""))))
        pred = extract_boxed_answer(gen_text)
        ok = is_math_equivalent(pred, gold)
        if ok:
            correct += 1
        lvl = str(row.get("level", "unknown"))
        level_stats[lvl]["total"] += 1
        if ok:
            level_stats[lvl]["correct"] += 1
        details.append(
            {
                "idx": idx,
                "level": lvl,
                "subject": row.get("subject", ""),
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "gen_chars": len(gen_text),
            }
        )

    elapsed = time.perf_counter() - t0
    acc = 100.0 * correct / max(1, len(rows))
    per_level = {
        k: {
            "correct": v["correct"],
            "total": v["total"],
            "accuracy_pct": round(100.0 * v["correct"] / max(1, v["total"]), 2),
        }
        for k, v in sorted(level_stats.items())
    }
    report = {
        "model_dir": str(model_dir),
        "dataset": dataset_name,
        "num_samples": len(rows),
        "seed": seed,
        "backend": "vllm" if use_vllm else "hf_multi_gpu",
        "max_new_tokens": max_new_tokens,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "eval_wall_sec": round(elapsed, 2),
        "per_level": per_level,
        "samples": details,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Hidden MATH-500 stratified greedy evaluator.")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output-json", type=Path, required=True)
    p.add_argument("--dataset", type=str, default="HuggingFaceH4/MATH-500")
    p.add_argument("--num-samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--num-gpus", type=int, default=2)
    args = p.parse_args()

    rep = evaluate_math_checkpoint(
        model_dir=args.model_dir,
        output_json=args.output_json,
        dataset_name=args.dataset,
        num_samples=args.num_samples,
        seed=args.seed,
        backend=args.backend,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        num_gpus=args.num_gpus,
    )
    summary = {k: v for k, v in rep.items() if k != "samples"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
