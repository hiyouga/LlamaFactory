# AutoResearch Progress — `s2_moe_sft` (`dev_5090_2gpu`)

- **Best Commit**: `805dad264e`
- **Best `effective_tps_per_device`**: `37.88`

| Iter | Decision | Commit | Primary TPS | Speedup | MFU (%) | Peak VRAM (GB) | Eval Loss | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 000 | **KEEP_V0** | `d089fb66` | 37.18 | 1.0003 | 0.74 | 8.012 | 1.137132 | Primary metric 'effective_tps_per_device' did not improve enough: cand=37.18, re |
| 001 | **KEEP** | `805dad26` | 37.88 | 1.0192 | 0.75 | 19.725 | 1.137232 | workspace/parallel.py / 6 +++--- /  1 file changed, 3 insertions(+), 3 deletions |
| 002 | **DISCARD** | `reverted` | 30.47 | 0.8198 | 0.61 | 21.217 | 1.137341 | Primary metric 'effective_tps_per_device' did not improve enough: cand=30.47, re |
