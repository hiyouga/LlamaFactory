# AutoResearch Progress — `s1_qwen35_4b_sft` (`dev_5090_2gpu`)

- **Best Commit**: `9ac9be4cd9`
- **Best `effective_tps_per_device`**: `3333.78`

| Iter | Decision | Commit | Primary TPS | Speedup | MFU (%) | Peak VRAM (GB) | Eval Loss | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 000 | **V0_FAILED_GATES** | `86654c20` | 383.59 | 1.0789 | 4.68 | 30.357 | 1.143013 | Peak reserved VRAM 30.36 GB exceeded budget 29.00 GB; Gate failed: vram_budget_ok |
| 001 | **DISCARD** | `86654c20` | - | - | - | - | - | Agent exited with return code 124 |
| 002 | **KEEP** | `7d8a0aea` | 1396.31 | 3.9273 | 17.05 | 25.301 | 1.142815 | **Hypothesis** — Two-stage pipeline parallelism eliminates repeated FSDP weight transfers. Opti |
| 003 | **KEEP** | `a2046047` | 1831.44 | 5.1511 | 22.36 | 25.951 | 1.142665 | **Hypothesis** — Compact padded projections, fuse RMSNorm and DeltaNet kernels, and reduce proj |
| 004 | **KEEP** | `884840ea` | 2084.47 | 5.8628 | 25.45 | 25.971 | 1.14279 | **Hypothesis** — Fuse BF16 gradient clipping and AdamW, and batch DeltaNet recurrence products  |
| 005 | **KEEP** | `531ed8c4` | 2354.93 | 6.6235 | 28.76 | 24.502 | 1.143015 | **Hypothesis** — Reduce DeltaNet GEMM launches and pipeline stalls through chunk-major batching |
| 006 | **KEEP** | `25c687f2` | 2594.48 | 7.2973 | 31.68 | 24.365 | 1.142824 | **Hypothesis** — Fuse DeltaNet’s FP32 triangular solves, batch reverse recurrence products, and |
| 007 | **KEEP** | `5a1c2d48` | 2811.78 | 7.9085 | 34.33 | 24.186 | 1.142736 | **Hypothesis** — Compact DeltaNet chunks and fuse causal convolution and gates to eliminate 20% |
| 008 | **KEEP** | `7b68ed29` | 3078.41 | 8.6584 | 37.59 | 25.709 | 1.143024 | **Hypothesis** — Fuse vocabulary cross-entropy and gradient accumulation, overlap deferred weig |
| 009 | **KEEP** | `9ac9be4c` | 3333.78 | 9.3767 | 40.71 | 26.355 | 1.142892 | **Hypothesis** — Packed causal GQA eliminates 22.5% of padded projection work. Fused GateUp, Sw |
