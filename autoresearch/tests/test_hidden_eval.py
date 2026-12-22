"""Zero-GPU unit tests for Stage 3 Hidden Generalization Eval (OpenThoughts -> MATH-500)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.eval_hidden.eval_math import (
    extract_boxed_answer,
    is_math_equivalent,
    stratified_sample_math,
)
from autoresearch.eval_hidden.prepare_openthoughts import extract_prompt_and_response


class TestHiddenGeneralizationEval(unittest.TestCase):
    def test_boxed_extraction_with_nested_braces(self):
        text = "First try \\boxed{12}, wait let me check again... So the final answer is \\boxed{\\frac{3}{4}}."
        self.assertEqual(extract_boxed_answer(text), "\\frac{3}{4}")
        self.assertEqual(extract_boxed_answer("Therefore $\\boxed{2\\sqrt{5}}$."), "2\\sqrt{5}")

    def test_math_equivalence_formats(self):
        self.assertTrue(is_math_equivalent("\\dfrac{1}{2}", "0.5"))
        self.assertTrue(is_math_equivalent("1,234", "1234"))
        self.assertTrue(is_math_equivalent("\\text{42}", "42"))
        self.assertTrue(is_math_equivalent("-\\frac{6}{8}", "-0.75"))
        self.assertFalse(is_math_equivalent("41", "42"))
        self.assertFalse(is_math_equivalent("", "42"))

    def test_stratified_sampling_balances_levels(self):
        rows = [{"problem": f"p{i}", "level": f"Level {(i % 5) + 1}"} for i in range(500)]
        sub = stratified_sample_math(rows, num_samples=100, seed=42)
        self.assertEqual(len(sub), 100)
        counts = {}
        for r in sub:
            counts[r["level"]] = counts.get(r["level"], 0) + 1
        self.assertEqual(set(counts.values()), {20})

    def test_openthoughts_schema_extraction(self):
        meta_row = {
            "problem": "Compute 2+2.",
            "deepseek_reasoning": "2 plus 2 equals 4.",
            "deepseek_solution": "The answer is \\boxed{4}.",
        }
        res = extract_prompt_and_response(meta_row)
        self.assertIsNotNone(res)
        prompt, resp = res
        self.assertIn("Compute 2+2.", prompt)
        self.assertIn("<think>", resp)
        self.assertIn("\\boxed{4}", resp)

    def test_hidden_eval_is_never_leaked_to_optimization_prompts(self):
        ar_dir = ROOT / "autoresearch"
        for p in [
            ar_dir / "AGENTS.md",
            *(ar_dir / "benchmarks" / "training").rglob("PROBLEM.md"),
            *(ar_dir / "skills").rglob("*.md"),
        ]:
            txt = p.read_text(encoding="utf-8").lower()
            self.assertNotIn("openthoughts", txt, f"Hidden eval leaked into {p}")
            self.assertNotIn("math-500", txt, f"Hidden eval leaked into {p}")
            self.assertNotIn("eval_hidden", txt, f"Hidden eval leaked into {p}")


if __name__ == "__main__":
    unittest.main()
