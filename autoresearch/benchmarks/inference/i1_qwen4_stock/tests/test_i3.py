"""Check both I3 variants and rejection of incomplete outputs without a GPU."""
import unittest
from copy import deepcopy

from runner.core import plans
from runner.service import Sim, run, score


class LongContext(unittest.TestCase):
    def test_both_profiles(self):
        work = plans("I3")
        self.assertEqual(len(work), 2)
        for plan, length in zip(work, (32768, 131072), strict=True):
            with self.subTest(length=length):
                job, = plan["jobs"]
                self.assertEqual((job["input_tokens"], job["output_tokens"]), (length, 32))
                result = run(plan, Sim(), "fifo")
                metrics = result["metrics"]
                self.assertEqual((metrics["gate"], metrics["objective"]), ("pass", "makespan_ms"))
                self.assertEqual(metrics["official"], 0)
                rows = deepcopy(result["requests"])
                rows[0]["ids"].pop()
                rows[0]["tokens_ms"].pop()
                with self.assertRaisesRegex(ValueError, "short response"):
                    score(plan, rows)
