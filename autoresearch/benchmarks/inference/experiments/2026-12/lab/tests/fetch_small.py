"""Exercise model staging with byte fixtures only. No model downloads."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from runtime import fetch_small as fetch


def response(body, status=200, content_range=None):
    result = io.BytesIO(body)
    result.url = "https://example.invalid/file"
    result.headers = {"Content-Range": content_range}
    result.status = status
    return result


class ModelStaging(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cache = self.root / "cache"
        self.model = self.root / "model"
        self.cache.mkdir()
        self.model.mkdir()
        self.name = "model.safetensors"
        self.expected = b"abc123"
        self.snapshot = dict(repo="Qwen/test", revision="0" * 40, files={
            self.name: dict(size=len(self.expected), sha256=hashlib.sha256(self.expected).hexdigest())
        })
        self.target = self.model / self.name
        self.partial = self.cache / (self.name + ".part")
        network = patch.object(fetch.urllib.request, "urlopen", side_effect=AssertionError("network disabled"))
        self.urlopen = network.start()
        self.addCleanup(network.stop)

    def transfer(self):
        fetch.fetch_file(self.snapshot, self.name, self.cache, self.model)

    def test_plan_no_external_mount_or_network(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), patch.object(fetch, "external_root") as root:
            fetch.main(["--base", str(self.root)])
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["status"], "plan")
        self.assertEqual(plan["repo"], "Qwen/Qwen3-4B-Instruct-2507")
        self.assertEqual(plan["bytes"], 8060896487)
        self.assertEqual(plan["files"], 10)
        root.assert_not_called()
        self.urlopen.assert_not_called()

    def test_explicit_download_checks_base_before_use(self):
        old = os.environ.get("I1_BASE")
        def reject_mount():
            self.assertEqual(os.environ["I1_BASE"], str(self.root))
            raise RuntimeError("invalid mount")
        with patch.object(fetch, "external_root", side_effect=reject_mount):
            with self.assertRaisesRegex(RuntimeError, "invalid mount"):
                fetch.main(["--download", "--base", str(self.root)])
        self.assertEqual(os.environ.get("I1_BASE"), old)
        self.urlopen.assert_not_called()

    def test_resume_and_reuse_verified_snapshot(self):
        self.partial.write_bytes(b"abc")
        self.urlopen.side_effect = [response(b"123", 206, "bytes 3-5/6")]
        self.transfer()
        req = self.urlopen.call_args.args[0]
        self.assertEqual(req.get_header("Range"), "bytes=3-5")
        self.assertEqual(req.full_url, "https://huggingface.co/Qwen/test/resolve/" + "0"*40 + "/" + self.name)
        self.assertEqual(self.target.read_bytes(), self.expected)
        self.assertFalse(self.partial.exists())
        self.transfer()
        self.assertEqual(self.urlopen.call_count, 1)

    def test_reject_range_without_mutation(self):
        self.partial.write_bytes(b"abc")
        self.urlopen.side_effect = [response(b"123", 206, "bytes 1-3/6"), response(self.expected)]
        for _ in range(2):
            with self.assertRaises(ValueError):
                self.transfer()
            self.assertFalse(self.target.exists())
            self.assertEqual(self.partial.read_bytes(), b"abc")

    def test_bad_checksum_never_published_or_overwritten(self):
        self.urlopen.side_effect = [response(b"abcdef")]
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.transfer()
        self.assertFalse(self.target.exists())
        self.target.write_bytes(b"xxxxxx")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.transfer()
        self.assertEqual(self.target.read_bytes(), b"xxxxxx")
        self.assertEqual(self.urlopen.call_count, 1)

    def test_resume_after_interrupted_stream(self):
        self.urlopen.side_effect = [response(b"ab"), response(b"c123", 206, "bytes 2-5/6")]
        with patch.object(fetch.time, "sleep"):
            self.transfer()
        self.assertEqual(self.urlopen.call_args.args[0].get_header("Range"), "bytes=2-5")
        self.assertEqual(self.target.read_bytes(), self.expected)

    def test_git_metadata_and_allowlist(self):
        p = self.root / "config.json"
        p.write_bytes(b"{}")
        spec = dict(size=2, git_blob_sha1=hashlib.sha1(b"blob 2\0{}").hexdigest())
        fetch.verify(p, spec)
        with self.assertRaises(ValueError):
            fetch.verify(p, dict(spec, git_blob_sha1="0"*40))
        with self.assertRaisesRegex(ValueError, "unlisted"):
            fetch.fetch_file(self.snapshot, "extra.json", self.cache, self.model)
        self.partial.symlink_to(p)
        with self.assertRaisesRegex(ValueError, "unsafe"):
            self.transfer()
        self.urlopen.assert_not_called()
