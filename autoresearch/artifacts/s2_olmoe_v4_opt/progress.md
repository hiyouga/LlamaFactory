# AutoResearch Progress — `s2_moe_sft` (`dev_5090_2gpu`)

- **Best Commit**: `e64ede962f`
- **Best `effective_tps_per_device`**: `13046.33`

| Iter | Decision | Commit | Primary TPS | Speedup | MFU (%) | Peak VRAM (GB) | Eval Loss | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 000 | **KEEP_V0** | `69919f12` | 37.34 | 1.0046 | 0.74 | 8.012 | 1.138015 | Primary metric 'effective_tps_per_device' did not improve enough: cand=37.34, ref=37.17, rel_ga |
| 001 | **KEEP** | `136a4972` | 2312.04 | 62.2018 | 45.91 | 28.145 | 1.137579 | **Hypothesis** — GPU 常驻双段流水线、3D 专家分组 GEMM 和无填充打包，消除主要 CPU 卸载与调度瓶颈。 |
| 002 | **KEEP** | `73831df8` | 3703.71 | 99.6424 | 73.55 | 28.359 | 1.137115 | **Hypothesis** — Triton grouped GEMMs, direct BF16 gradient accumulation, and selective recompu |
| 003 | **KEEP** | `93bdf90c` | 5428.98 | 146.0582 | 107.81 | 28.361 | 1.136413 | **Hypothesis** — Fuse clipping and AdamW while preserving BF16 rounding, and eliminate redundan |
| 004 | **KEEP** | `773367aa` | 6823.15 | 183.5662 | 135.5 | 28.479 | 1.13689 | **Hypothesis** — Balance packed batches, overlap expert weight gradients across GPUs, and fuse  |
| 005 | **KEEP** | `3c9db3ed` | 7502.72 | 201.8487 | 148.99 | 28.4 | 1.136986 | **Hypothesis** — Reduce pipeline stalls through deferred dense gradients, paired expert GEMMs,  |
| 006 | **DISCARD** | `reverted` | 7026.63 | 189.0405 | 139.54 | 28.424 | 1.136664 | Primary metric 'effective_tps_per_device' did not improve enough: cand=7026.63, ref=7502.72, re |
| 007 | **KEEP** | `4a9a735c` | 8787.17 | 236.4049 | 174.5 | 28.969 | 1.136461 | **Hypothesis** — A 5–8–3 folded pipeline, paired deferred gradients and single-byte expert rout |
| 008 | **DISCARD** | `reverted` | - | - | - | - | - | Stage B produced no telemetry. |
| 009 | **KEEP** | `2ad970bc` | 9507.61 | 255.7871 | 188.8 | 28.285 | 1.137087 | **Hypothesis** — Overlap AdamW updates, fuse paired attention gradients, and reuse expert gradi |
| 010 | **KEEP** | `e8219a9b` | 9712.42 | 261.2972 | 192.87 | 28.207 | 1.137014 | **Hypothesis** — Overlap pipeline communication with AdamW and weight gradients, fuse expert pr |
| 011 | **KEEP** | `f2416cfc` | 10131.96 | 272.5843 | 201.2 | 28.207 | 1.137167 | **Hypothesis** — Warmup autotuning of expert GEMMs and AdamW, plus fused paired vocabulary grad |
| 012 | **KEEP** | `22823b0e` | 10781.52 | 290.0598 | 214.1 | 28.188 | 1.136838 | **Hypothesis** — Autotuned fused QKV projections, staggered pipeline receives, and stable Trito |
| 013 | **KEEP** | `d09feb5f` | 11358.93 | 305.5939 | 225.57 | 28.193 | 1.137494 | **Hypothesis** — Lossless BF16 moment packing and history-aware embedding updates reduce AdamW  |
| 014 | **KEEP** | `a5a3b3ac` | 11729.48 | 315.5632 | 232.93 | 28.199 | 1.136965 | **Hypothesis** — Skip bitwise-unchanged BF16 AdamW stores and fuse expert input gradients, with |
| 015 | **KEEP** | `1d5bd645` | 12006.37 | 323.0125 | 238.42 | 28.238 | 1.136846 | **Hypothesis** — Extend lossless AdamW packing, overlap two suffix layers’ updates, autotune ra |
| 016 | **KEEP** | `1c0c19c2` | 12251.11 | 329.5967 | 243.28 | 28.238 | 1.137452 | **Hypothesis** — Lossless expert-gradient packing, sparse embedding updates, and autotuned atte |
| 017 | **KEEP** | `1b0dbcfd` | 12395.37 | 333.4777 | 246.15 | 28.193 | 1.136734 | **Hypothesis** — Warp-local AdamW packing, stable counting-sort routing, direct expert-gradient |
| 018 | **DISCARD** | `reverted` | 12445.31 | 334.8214 | 247.14 | 28.193 | 1.137643 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12445.31, ref=12395.37,  |
| 019 | **KEEP** | `2332cebc` | 12582.58 | 338.5143 | 249.87 | 28.191 | 1.137009 | **Hypothesis** — Fuse routing, auxiliary loss, residual RMSNorm and QK-RoPE kernels, with autot |
| 020 | **DISCARD** | `reverted` | 12591.02 | 338.7414 | 250.03 | 28.191 | 1.137457 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12591.02, ref=12582.58,  |
| 021 | **DISCARD** | `reverted` | 12610.95 | 339.2775 | 250.43 | 28.191 | 1.137226 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12610.95, ref=12582.58,  |
| 022 | **DISCARD** | `reverted` | 12530.42 | 337.1111 | 248.83 | 28.375 | 1.137629 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12530.42, ref=12582.58,  |
| 023 | **KEEP** | `3a67ca0b` | 12771.82 | 343.6057 | 253.63 | 28.18 | 1.137846 | **Hypothesis** — Joint FP32 weight-gradient accumulation across both packs reduces register pre |
| 024 | **DISCARD** | `reverted` | 12800.97 | 344.3899 | 254.2 | 28.215 | 1.136487 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12800.97, ref=12771.82,  |
| 025 | **DISCARD** | `reverted` | 12768.45 | 343.515 | 253.56 | 28.141 | 1.137409 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12768.45, ref=12771.82,  |
| 026 | **DISCARD** | `reverted` | 12826.11 | 345.0661 | 254.7 | 28.551 | 1.136332 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12826.11, ref=12771.82,  |
| 027 | **DISCARD** | `reverted` | 12782.67 | 343.8974 | 253.84 | 28.408 | 1.137475 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12782.67, ref=12771.82,  |
| 028 | **DISCARD** | `reverted` | 12843.86 | 345.5437 | 255.06 | 28.104 | 1.137868 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12843.86, ref=12771.82,  |
| 029 | **KEEP** | `e64ede96` | 13046.33 | 350.9909 | 259.08 | 28.043 | 1.136837 | **Hypothesis** — Rebalance pipeline attention, compress BF16 gradients losslessly, fuse clippin |
| 030 | **DISCARD** | `reverted` | 13044.42 | 350.9396 | 259.04 | 28.068 | 1.137182 | Primary metric 'effective_tps_per_device' did not improve enough: cand=13044.42, ref=13046.33,  |
| 031 | **DISCARD** | `reverted` | 12978.58 | 349.1681 | 257.73 | 28.029 | 1.136913 | Primary metric 'effective_tps_per_device' did not improve enough: cand=12978.58, ref=13046.33,  |
| 032 | **DISCARD** | `reverted` | - | - | - | - | - | Stage B produced no telemetry. |
