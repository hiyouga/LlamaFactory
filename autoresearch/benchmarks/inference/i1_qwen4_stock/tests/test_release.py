"""CPU-only packaging and agent tests. Never contact the model service."""

import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))
import agent
from verify_bundle import check


class PackageTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len(check()), 64)
        with self.assertRaises(ValueError):
            check("0" * 64)

    def test_agent_preview(self):
        for profile in ("I1", "I3"):
            out = subprocess.check_output([sys.executable, "-B", "runtime/agent.py", profile], cwd=ROOT)
            result = json.loads(out)
            self.assertTrue(result["dry_run"])
            self.assertIn("gpt-6.3-astra", result["command"])
            self.assertIn("model_reasoning_effort=xhigh", result["command"])
            self.assertEqual(result["official"], 0)

    def test_one_file_and_timeout(self):
        cases = ("ok", "extra", "timeout")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as d:
                out = Path(d) / "iteration"

                def fake(cmd, **kw):
                    self.assertEqual(kw["timeout"], 10)
                    if case == "timeout":
                        raise subprocess.TimeoutExpired(cmd, 10)
                    filename = "extra.py" if case == "extra" else "engine.py"
                    (kw["cwd"] / filename).write_text("# test candidate\n")
                    return subprocess.CompletedProcess(cmd, 0)

                args = ["agent.py", "I3", "--run", "--elapsed", "3590", "--out", str(out)]
                with (
                    patch.object(sys, "argv", args),
                    patch.object(agent.shutil, "which", return_value="mock"),
                    patch.object(agent.subprocess, "run", side_effect=fake),
                    redirect_stdout(StringIO()),
                ):
                    if case == "ok":
                        agent.main()
                    else:
                        with self.assertRaises(ValueError if case == "extra" else subprocess.TimeoutExpired):
                            agent.main()
                info = json.loads((out / "iteration.json").read_text())
                self.assertEqual(info["status"], "pending_evaluation" if case == "ok" else "failed")
