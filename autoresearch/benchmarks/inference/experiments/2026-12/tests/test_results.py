"""The numerical report and the public lab are testable without a GPU."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare
import verify


class SummaryTests(unittest.TestCase):
    def test_published_summaries(self):
        with contextlib.redirect_stdout(io.StringIO()):
            verify.i1()
            verify.i5()
            verify.i9()
            verify.night()

    def test_missing_pair_is_rejected(self):
        doc = verify.read(ROOT / "i9_quant/night.json")
        records = verify.table(ROOT / "i9_quant/night.csv")
        pos = next(i for i, r in enumerate(doc["runs"]) if r["engine"] == "I9-11" and r["ok"])
        doc["runs"][pos]["starter"] = records[pos]["control"] = "unavailable"
        with (
            patch.object(verify, "read", return_value=doc),
            patch.object(verify, "table", return_value=records),
        ):
            with self.assertRaisesRegex(ValueError, "missing qualified starter"):
                verify.night()

    def test_drop_or_change_request(self):
        group = verify.table(ROOT / "i1/requests.csv")[:8]
        with self.assertRaises(ValueError):
            verify.replay([group[:-1]])
        group[0]["peak_kl"] = "0.01"
        with self.assertRaises(ValueError):
            verify.replay([group])

    def test_control_with_bad_monitor(self):
        runs = verify.read(ROOT / "i1/trials.json")["trials"]
        base = next(r for r in runs if r["name"] == "v004-c4")
        self.assertTrue(verify.eligible(base))
        self.assertFalse(verify.eligible(dict(base, gap=101)))
        self.assertFalse(verify.eligible(dict(base, peak=32_000_000_000)))

    def test_reject_tampered_quant_summary(self):
        for key, bad in (("mean_option_kl", 0.0501), ("value", 999), ("status", "fail")):
            pilot = verify.pilot("i9_quant")
            trial = next(iter(pilot["runs"].values()))
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify.quantized(dict(trial, **{key: bad}))
        trial["artifact"]["bytes"] = 5_363_321_334
        with self.assertRaises(ValueError):
            verify.quantized(trial)

    def test_reject_insufficient_class_accuracy(self):
        trial = next(iter(verify.pilot("i9_quant")["runs"].values()))
        counts = trial["quantized"]["per_class"]
        counts[next(iter(counts))] = 8
        with self.assertRaises(ValueError):
            verify.quantized(trial)

    def test_reports_only_pinned_sources(self):
        manifest = prepare.checked(ROOT, ROOT / "public.sha256")
        self.assertEqual(
            set(k for k in manifest if k.endswith("starter.py")), {"i9_quant/starter.py", "i5/starter.py"}
        )

    def test_rehearsal(self):
        with tempfile.TemporaryDirectory() as home, contextlib.redirect_stdout(io.StringIO()):
            dest = Path(home) / "inference"
            app = prepare.build(dest)
            with self.assertRaises(ValueError):
                prepare.build(dest)

            def lab(*args):
                raw = subprocess.check_output([sys.executable, "-B", "lab.py", *args], cwd=app)
                return json.loads(raw)

            self.assertEqual(lab("validate")["status"], "contracts_checked")
            self.assertEqual(len(lab("simulate", "I5")["simulations"]), 4)
            plan = lab("plan", "I9")
            self.assertEqual((plan["timed"], plan["min_correct"]), (48, 44))
            self.assertEqual(plan["protocol"], "0.4.0-public-rehearsal")
            self.assertEqual(
                verify.digest(app / "candidate/quant.py"), verify.digest(ROOT / "i9_quant/starter.py")
            )

    def test_driver_keeps_reference_off_gpu_submission_mounts(self):
        from i1 import run

        with tempfile.TemporaryDirectory() as td:
            base = Path(td).resolve()
            for name in ("envs/i1", "models", "runs/test", "runs/ref"):
                (base / name).mkdir(parents=True)
            values = dict(
                R=base,
                D=base / "runs/test",
                WEIGHTS=base / "models",
                GPU=0,
                REF=base / "runs/ref",
                freeze="a" * 64,
                output=lambda *a: "anonymized",
            )
            with patch.multiple(run, create=True, **values):
                p = run.Pipe("device", None, run.D, run.T / "engines/v011.py")
                ref = run.Pipe("ref", None, run.D)
                self.assertNotIn("/ref", " ".join(p.flags))
                self.assertNotIn("/author", " ".join(p.flags))
                self.assertIn("--network=none", p.flags)
                self.assertIn("dst=/ref,readonly", " ".join(ref.flags))
                self.assertNotIn("--gpus", ref.flags)
