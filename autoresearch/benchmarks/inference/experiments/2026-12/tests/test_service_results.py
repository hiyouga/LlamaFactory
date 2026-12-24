"""Check the offline evidence on temporary copies. No GPUs, model code or network."""

import contextlib
import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import service_results as verify


class Evidence(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        (self.path / "i5").mkdir()
        shutil.copyfile(HERE / "i5/starter.py", self.path / "i5/starter.py")
        self.documents = {}
        self.rows = []
        for name in verify.TASKS.values():
            shutil.copytree(HERE / name, self.path / name)
            doc = verify.read(self.path / name / "runs.json")
            self.documents[name] = doc
            self.rows.extend(doc["rows"])

    def write(self, name, data):
        (self.path / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))

    def check_copy(self, sync_csv=True):
        for name, doc in self.documents.items():
            self.write(Path(name) / "runs.json", doc)
            if sync_csv:
                with (self.path / name / "runs.csv").open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=verify.FIELDS, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(doc["rows"])
        with patch.object(verify, "ROOT", self.path), contextlib.redirect_stdout(io.StringIO()):
            return verify.verify()

    def test_csv_disagreement(self):
        self.select(engine="I0-12", phase="validation")["value"] *= 0.5
        with self.assertRaisesRegex(ValueError, "CSV"):
            self.check_copy(sync_csv=False)

    def select(self, **criteria):
        return next(r for r in self.rows if all(r.get(k) == v for k, v in criteria.items()))

    def test_original(self):
        stats = {(s["engine"], s["variant"]): s for s in verify.summarize(self.check_copy(sync_csv=False))}
        self.assertEqual(
            {key: round(r["median_ratio"], 2) for key, r in stats.items() if r["pairs"]},
            {
                ("I0-12", 0): 1.63,
                ("I6-9", 0): 1.50,
                ("I7-12", 0): 9.59,
                ("I8-8", 0): 1.80,
                ("I3-7", 0): 1.13,
                ("I4-9", 0): 7.06,
                ("I4-9", 1): 5.10,
            },
        )
        self.assertAlmostEqual(stats["I2-9", 0]["candidate"]["value"] / 1000, 33.18, places=2)
        self.assertAlmostEqual(stats["I7-12", 0]["candidate"]["makespan_ms"] / 1000, 5.16, places=2)
        self.assertEqual(stats["I2-9", 0]["pairs"], 0)
        self.assertIsNone(stats["I2-9", 0]["median_ratio"])
        self.assertEqual(stats["I8-8", 0]["pairs"], 5)
        self.assertEqual(stats["I8-8", 0]["qualified"], 8)
        self.assertEqual(stats["I7-12", 0]["pairs"], 13)
        self.assertEqual(stats["I4-9", 1]["validation_attempts"], 6)
        self.assertEqual(stats["I4-9", 1]["qualified"], 5)

    def test_decode_time_disagrees_with_rate(self):
        self.select(engine="I6-9", phase="validation")["windows"][1]["medians"]["tpot_ms"] *= 1.1
        with self.assertRaisesRegex(ValueError, "decode speed"):
            self.check_copy()

    def test_edited_document_is_counted(self):
        self.select(engine="I7-12", phase="validation")["windows"][1]["edited_ttft_ms"] *= 0.8
        with self.assertRaisesRegex(ValueError, "edited document"):
            self.check_copy()

    def test_generated_token_count(self):
        self.select(engine="I6-9", phase="validation")["windows"][2]["system_tps"] *= 0.99
        with self.assertRaisesRegex(ValueError, "generated tokens"):
            self.check_copy()

    def test_missing_audit(self):
        self.documents["i7_prefix_cache"]["audit"]["I7"]["validation"] = "per-run only"
        with self.assertRaisesRegex(ValueError, "post-run"):
            self.check_copy()

    def test_cross_batch_rejected_even_with_recomputed_ratio(self):
        a = self.select(engine="I8-8", phase="validation", comparison="pass")
        b = next(
            r
            for r in self.rows
            if r["engine"] == "starter"
            and r["task"] == "I8"
            and r["phase"] == "validation"
            and r["passed"]
            and r["id"] != a["control"]
        )
        a["control"] = b["id"]
        a["ratio"] = b["value"] / a["value"]
        with self.assertRaisesRegex(ValueError, "held batch"):
            self.check_copy()

    def test_failed_control(self):
        a = self.select(engine="I8-8", phase="validation", comparison="pass")
        a["control"] = self.select(engine="starter", task="I8", phase="validation", gate="fail")["id"]
        with self.assertRaisesRegex(ValueError, "partner"):
            self.check_copy()

    def test_diagnostic_never_ranks(self):
        self.select(phase="diagnostic", engine="B-I8-2")["ratio"] = 1.22
        with self.assertRaisesRegex(ValueError, "cannot be ranked"):
            self.check_copy()

    def test_limit_is_strict(self):
        self.select(engine="I4-9", variant=1, passed=True)["peak_B"] = 6 * 2**30
        with self.assertRaisesRegex(ValueError, "resources"):
            self.check_copy()

    def test_sampler_gap(self):
        self.select(engine="I7-12", passed=True)["gap_ms"] = 100.01
        with self.assertRaisesRegex(ValueError, "resources"):
            self.check_copy()

    def test_edited_engine(self):
        with (self.path / "i0_single/engines/I0-12.py").open("a") as f:
            f.write("\n# changed test fixture\n")
        with self.assertRaisesRegex(ValueError, "source"):
            self.check_copy()

    def test_128k_output(self):
        diag = verify.read(self.path / "i3_long_context/long-context.json")
        next(r for r in diag["diagnostics"] if r["engine"] == "I3-7")["mismatches"][0][0] = 1
        self.write("i3_long_context/long-context.json", diag)
        with self.assertRaisesRegex(ValueError, "token drift"):
            self.check_copy()

    def test_ragged_original_failure(self):
        info = verify.read(self.path / "i8_ragged/i8_cpu.json")
        info["strict_fixture"]["starter"] = "pass"
        self.write("i8_ragged/i8_cpu.json", info)
        with self.assertRaisesRegex(ValueError, "fixture mismatch"):
            self.check_copy()


if __name__ == "__main__":
    unittest.main()
