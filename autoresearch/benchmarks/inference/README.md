# Inference AutoResearch

[December 2026 experiments](experiments/2026-12/README.md) cover I0–I9, with measured engines, development results and offline checks.

| Task | Model | Submission | Evaluation |
|---|---|---|---|
| [I1 · Multi-turn market queries](i1_qwen4_stock/PROBLEM.md) | Qwen4-35B-A3B | Engine.step in engine.py | PH tool use, replay KL, TTFT, decode and wall time |
| [I3 · Long context](i3_long_context/PROBLEM.md) | Qwen3-4B-Instruct-2507 | JSON Lines worker in engine.py | 32K and 128K completion time, token agreement and memory |

The [v0.3.0 suite](i1_qwen4_stock/README.md) contains a shared driver and locked I0–I5 profiles. I3 uses the service protocol. The stock task uses PH and the frozen v0.2.1 replay judge. Keep the two model manifests and scores separate. The training CLI does not parse inference tasks.

Run from this directory with Python 3.11+ in UTF-8 mode.

```bash
cd i1_qwen4_stock
python -B bench.py validate
python -B -m unittest discover -s tests
python -B bench.py plan I1
python -B bench.py simulate I3
```

All scores are developmental. Public CUDA fixtures use an anonymized device ID. The 22 original replay files remain byte-for-byte locked. Weights, real transcripts, private challenges and approvals stay outside Git.
