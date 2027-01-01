#!/usr/bin/env python3
"""Deterministic mathematical answer extraction and equivalence verifier for RSI T09.

Pure local verifier (zero network calls, deterministic string + numeric + SymPy equivalence).
Shipped identically to both the public candidate environment (`environment/verifier.py`)
and the private black-box evaluator (`tests/verifier.py`).
"""

from __future__ import annotations

import math
import re
from typing import Any


def extract_boxed(text: str) -> str | None:
    """Extract the content of the last balanced `\\boxed{...}` expression."""
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx < 0:
        idx = text.rfind("\\fbox{")
        if idx < 0:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")

    depth = 0
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
        i += 1
    return None


def _normalize_latex(expr: str) -> str:
    s = expr.strip()
    # Strip surrounding dollar signs and trailing periods
    s = s.strip("$").strip()
    if s.endswith("."):
        s = s[:-1].strip()
    # Common LaTeX formatting noise
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\displaystyle", "\\textstyle"):
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "%").replace("\\$", "")
    # Remove simple \text{...} / \mathrm{...} wrappers
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    # Remove thousands commas between digits (e.g. 1,000 -> 1000) without breaking tuples (1, 2)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    # Normalize \frac{a}{b} with single digits like \frac12 -> \frac{1}{2}
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    # Strip spaces
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_sympy_str(s: str) -> str:
    # Convert \frac{a}{b} iteratively (handles nested braces)
    out = s
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", out)
        if not m:
            break
        out = out[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + out[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", out)
        if not m:
            break
        out = out[: m.start()] + f"sqrt({m.group(1)})" + out[m.end() :]
    out = out.replace("\\pi", "pi").replace("^", "**")
    return out


def _try_parse_sympy(expr: str) -> Any | None:
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        s = _latex_to_sympy_str(_normalize_latex(expr))
        if not s or len(s) > 200:
            return None
        # Reject complex LaTeX environments that aren't scalar algebraic expressions
        if "\\" in s or "{" in s or "}" in s or "=" in s:
            return None
        trans = standard_transformations + (implicit_multiplication_application,)
        return parse_expr(s, transformations=trans, evaluate=True)
    except Exception:
        return None


def answers_equivalent(pred: str | None, gold: str | None) -> bool:
    """Return True iff `pred` and `gold` are mathematically equivalent."""
    if pred is None or gold is None:
        return False
    p_norm = _normalize_latex(pred)
    g_norm = _normalize_latex(gold)
    if not p_norm or not g_norm:
        return False
    if p_norm == g_norm:
        return True
    # Case-insensitive match for simple text answers (e.g. "Yes"/"yes", "A"/"a")
    if p_norm.lower() == g_norm.lower():
        return True

    # Handle tuple / interval / comma-separated lists component-wise
    if (
        len(p_norm) >= 3
        and len(g_norm) >= 3
        and p_norm[0] == g_norm[0]
        and p_norm[-1] == g_norm[-1]
        and p_norm[0] in "([{"
        and p_norm[-1] in ")]}"
    ):
        p_parts = p_norm[1:-1].split(",")
        g_parts = g_norm[1:-1].split(",")
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(answers_equivalent(a, b) for a, b in zip(p_parts, g_parts))

    # Symbolic / numeric SymPy check
    sp_p = _try_parse_sympy(pred)
    sp_g = _try_parse_sympy(gold)
    if sp_p is not None and sp_g is not None:
        try:
            import sympy as sp

            if sp.simplify(sp_p - sp_g) == 0:
                return True
            fp = complex(sp_p.evalf())
            fg = complex(sp_g.evalf())
            if abs(fp.imag) < 1e-9 and abs(fg.imag) < 1e-9:
                if math.isclose(fp.real, fg.real, rel_tol=1e-6, abs_tol=1e-9):
                    return True
        except Exception:
            pass
    return False


def verify_response(response_text: str, gold_answer: str) -> dict[str, Any]:
    """Verify a model response text against the reference ground-truth answer."""
    extracted = extract_boxed(response_text)
    passed = answers_equivalent(extracted, gold_answer)
    return {
        "passed": bool(passed),
        "extracted": extracted,
    }
