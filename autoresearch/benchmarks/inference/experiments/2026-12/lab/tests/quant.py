"""I9 tests. Fake workers exercise orchestration only and never supply benchmark evidence."""
from copy import deepcopy
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import struct
import tempfile
import time
import unittest
from unittest.mock import patch

from runner import quant, quant_checks as checks
from runner.core import RESOURCE, read, sha
from runner.quant_cases import cases, COUNT, WARM, PUBLIC


def example():
    work = cases(842)
    tokens = []
    rows = []
    for i, case in enumerate(work):
        token = {"ids": [100, 0, 432 + i], "choices": [1, 2, 3, 4]}
        tokens.append(token)
        values = [-1.0] * 4
        values[case["target"]] = 1.0
        tag = f"{i:032x}"
        rows.append(dict(input=token, tag=tag, start_ns=i * 1_000_000 + 1,
                         end_ns=(i + 1) * 1_000_000,
                         response=dict(tag=tag, logits=values)))
    return work, tokens, rows


def mock_tensor(folder):
    config = b"{}"
    (folder / "config.json").write_bytes(config)
    header = json.dumps(dict(weight=dict(dtype="I8", shape=[4], data_offsets=[0, 4]))).encode()
    (folder / "weights.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"1234")


CONFIG = {"size": 2, "git_blob_sha1": hashlib.sha1(b"blob 2\0{}").hexdigest()}


class Attempt:
    """A protocol stub only. Profile time and score are never written to the suite."""
    phases = []

    def __init__(self, index, base, kind, cap, submission, *, mount_weights, entry_args, extra_mounts):
        self.phase = entry_args[0]
        self.digest = sha(submission)
        self.phases.append((self.phase, mount_weights, [x[2] for x in extra_mounts]))
        if self.phase == "pack":
            self.folder = extra_mounts[0][0]
        self.count = 0

    def __enter__(self):
        self.t0 = time.monotonic_ns()
        return self

    def __exit__(self, *args):
        t = time.monotonic_ns()
        self.record = dict(image=quant.IMAGE, candidate_sha256=self.digest, gpu_peak_bytes=2,
                           reported_reserved_bytes=1, gpu_uuid="fake", gpu_name=RESOURCE["gpu"],
                           device_count=1, network="none", root_readonly=True, cpu_quota=8,
                           memory_limit=RESOURCE["memory_bytes"], swap_limit=0, host_peak_bytes=1,
                           samples=2, samples_ns_bytes=[[self.t0, 1], [t, 2]], foreign_compute=False,
                           max_gap_ms=(t - self.t0) / 1e6, monitor_complete=True, oom_kill=0,
                           driver="fixture", torch="2.8.0+cu128", power_limit_w="fixture")

    def step(self, msg):
        if msg["op"] == "pack":
            if len(msg["calibration"]) != len(read(quant.CALIBRATION)):
                raise RuntimeError("wrong calibration count")
            mock_tensor(self.folder)
            return {"packed": True}
        if msg["op"] == "tokenize":
            self.count += 1
            return {"ids": [self.count], "choices": [1, 2, 3, 4]}
        if set(msg) != {"op", "tag", "ids", "choices"}:
            raise RuntimeError("private data sent")
        i = msg["ids"][0] - len(read(quant.CALIBRATION)) - 1
        target = CASES[i]["target"]
        scores = [0] * 4
        scores[target] = 1
        return {"logits": scores, "tag": msg["tag"]}


CASES = cases(842)


class QuantJudge(unittest.TestCase):
    def test_plan_and_heldout_cases(self):
        self.assertEqual(quant.plan()["timed"], 48)
        self.assertNotEqual(cases(54), cases(55))
        for row in cases(54):
            self.assertFalse(any(word in row["prompt"] for v in PUBLIC.values() for word in v))

    def test_valid_and_warmup(self):
        cases_, tokens, raw = example()
        proposal = deepcopy(raw)
        for row in proposal[:WARM]:
            row["response"]["logits"] = [0.0] * 4
        result = checks.score(cases_, tokens, raw, proposal)
        self.assertEqual(result["status"], "dev_pass")
        self.assertEqual(result["quantized"]["correct"], COUNT)
        self.assertEqual(result["speedup"], 1.0)

    def test_bad_results(self):
        work, tokens, raw = example()
        altered = deepcopy(raw)
        for item in altered[WARM:]:
            item["response"]["logits"] = [5., 0., 0., 0.]
        result = checks.score(work, tokens, raw, altered)
        self.assertEqual(result["status"], "fail")
        self.assertIn("accuracy_loss", result["reasons"])
        self.assertIn("option_kl", result["reasons"])
        self.assertIsNone(result["value"])
        self.assertEqual(checks.score(work, tokens, altered, raw)["status"], "blocked")

    def test_bad_evidence(self):
        work, tokens, raw = example()
        for update in [{"start_ns": 1}, {"tag": raw[0]["tag"]}, {"input": tokens[1]},
                       {"response": {"tag": raw[-1]["tag"], "logits": [float("inf")] * 4}}]:
            with self.subTest(update=update):
                changed = deepcopy(raw)
                changed[-1].update(update)
                with self.assertRaises(ValueError):
                    checks.score(work, tokens, raw, changed)
        with self.assertRaises(ValueError):
            checks.score(work, tokens, raw, raw[:-1])

    @patch.dict(checks.SMALL, {"config.json": CONFIG})
    def test_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mock_tensor(root)
            self.assertEqual(checks.inspect_artifact(root)["low_bit_bytes"], 4)
            with patch.object(checks, "MAX_BYTES", 1), self.assertRaises(ValueError):
                checks.inspect_artifact(root)
            p = root / "weights.safetensors"
            p.write_bytes(p.read_bytes() + b"!")  # trailing bytes
            with self.assertRaises(ValueError):
                checks.inspect_artifact(root)
            p.unlink()
            p.symlink_to("config.json")
            with self.assertRaises(ValueError):
                checks.inspect_artifact(root)

    @patch.dict(checks.SMALL, {"config.json": CONFIG})
    @patch.object(quant, "Worker", Attempt)
    @patch.object(quant.secrets, "randbits", lambda _: 842)
    def test_end_to_end_orchestration(self):
        Attempt.phases = []
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "fixture"
            result = quant.run(root, 0, out, quant.STARTER)
            self.assertEqual(result["status"], "dev_pass", result)
            self.assertEqual(Attempt.phases, [("bf16", True, []), ("pack", True, [False]),
                                              ("serve", False, [True])])
            self.assertEqual(quant.audit(out, result["report_sha256"]), result)
            with self.assertRaises(ValueError):
                quant.audit(out, "untrusted")
            with self.assertRaises(ValueError):
                quant.run(root, 0, root / "bad", quant.STARTER, out, None)
            trial = root / "trial"
            again = quant.run(root, 0, trial, quant.STARTER, out, result["report_sha256"])
            self.assertEqual(again["vs_starter"], quant.compare(trial, out, result["report_sha256"]))
            self.assertGreater(again["vs_starter"]["speedup"], 0)
            with self.assertRaises(FileExistsError):
                quant.run(root, 0, out, quant.STARTER)
            (out / "serve.json").write_text("[]")
            with self.assertRaises(ValueError):
                quant.audit(out)


@unittest.skipUnless(all(find_spec(x) for x in ("torch", "safetensors", "transformers")),
                     "optional tiny Qwen3 CPU test requires the model environment")
class QuantCPU(unittest.TestCase):
    def test_real_tiny_pack_without_original_model(self):
        import torch
        from transformers import Qwen3Config, AutoModelForCausalLM
        from candidate.quant import pack, restore, route, RowLinear
        from runner.quant_reference import forward

        torch.manual_seed(4)
        for tied in (True, False):
            with self.subTest(tied=tied), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                art = root / "artifact"
                art.mkdir()
                cfg = Qwen3Config(vocab_size=128, hidden_size=32, num_attention_heads=4,
                                  num_key_value_heads=2, num_hidden_layers=2, head_dim=8,
                                  intermediate_size=64, tie_word_embeddings=tied)
                model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16).eval()
                with tempfile.TemporaryDirectory() as raw:
                    model.save_pretrained(raw)
                    pack(Path(raw), art, "cpu")
                meta = checks.verify_tensors(art / "weights.safetensors")
                self.assertGreater(meta["low_bit_bytes"], 0)
                loaded = restore(art, "cpu")
                self.assertIsInstance(loaded.model.layers[0].self_attn.q_proj, RowLinear)
                msg = dict(ids=[1, 2, 3, 4, 5], choices=[6, 7, 8, 9], tag="x")
                a, b = route(loaded, msg, "cpu"), forward(model, msg, "cpu")
                self.assertLess(max(abs(u - v) for u, v in zip(a["logits"], b["logits"])), 0.02)
