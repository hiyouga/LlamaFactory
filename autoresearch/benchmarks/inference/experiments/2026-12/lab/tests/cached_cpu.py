"""Offline CPU smoke tests with real, tiny Qwen3 forwards and shortened workloads.

No checkpoints, GPU, network or approval files. A pass only checks execution paths.
"""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from runner import profiles, service


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires torch and transformers")
class TinyCachedEngine(unittest.TestCase):
    CHUNK = 8

    @classmethod
    def setUpClass(cls):
        from copy import deepcopy
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from candidate import cached
        from runner import oracle

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.cached, cls.oracle = cached, oracle
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1234)
            config = Qwen3Config(
                vocab_size=20000, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                # An untied random output head avoids trivial last-token echoes.
                max_position_embeddings=256, tie_word_embeddings=False,
                attn_implementation="sdpa",
            )
            cls.model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
            cls.reference = deepcopy(cls.model)

    def setUp(self):
        self.enterContext(patch.object(self.cached, "CHUNK", self.CHUNK))
        self.engine = self.cached.Engine(self.model, device="cpu")

    def execute(self, plan):
        """The serial oracle computes expected tokens before the scheduled run."""
        answers, history = {}, {}
        for job in plan["jobs"]:
            self.assertEqual(self.cached.prompt(job, history), self.oracle.render(job, history))
            answers[job["rid"]] = self.oracle.generate(
                self.reference, job, history, device="cpu", chunk=self.CHUNK,
            )
        engine = self.engine

        class CPU(service.Sim):
            real_weights = True

            def step(self, items):
                # Only the scheduling clock is artificial. Candidate tokens come
                # from actual model calls on the requested batch of live rows.
                self.clock += 1
                return engine.step(items)

        record = service.run(plan, CPU(), references=answers)
        self.assertEqual(record["metrics"]["gate"], "pass")
        self.assertEqual(engine.history, history)
        self.assertEqual(engine.groups, [])
        return record

    def test_online_new_and_active_requests_share_a_step(self):
        plan = profiles.select("I5", 0)
        plan["jobs"] = plan["jobs"][:4]
        for j, arrival in zip(plan["jobs"], (0, 1, 1, 4), strict=True):
            j.update(input_tokens=8 if j["bucket"] == "short" else 16,
                     output_tokens=4, arrival_ms=arrival)
        record = self.execute(plan)
        self.assertEqual(record["mixed_prefill_decode_steps"], 2)
        self.assertEqual(record["batch_histogram"], {1: 4, 3: 4})
