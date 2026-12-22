# Inference evaluation contract

The [inference suite](../benchmarks/inference/README.md) uses a single candidate file, `engine.py`. Model revisions, workloads and resource budgets are fixed by [suite.json](../benchmarks/inference/i1_qwen4_stock/spec/suite.json) and the two model manifests.

- **I1** uses Engine(path), reset() and step(ids, new_request) returning full on-device logits. The public and hidden PH sessions and device replay must use the same candidate, weights and quantization. See the [evidence contract](../benchmarks/inference/i1_qwen4_stock/EVIDENCE.md).
- **I3** uses the [JSON Lines batch-step protocol](../benchmarks/inference/i1_qwen4_stock/AGENTS.md) with one request per batch. Keep both input lengths separate. Check every generated token against the corresponding independent BF16 reference. See [I3](../benchmarks/inference/i3_long_context/PROBLEM.md).

The two development commands are `bench.py compare` and `bench.py service-compare`. Both return official=0. Do not substitute training checkpoints for locked inference weights or interpret the training runner’s KEEP decision as an inference score.
