# AutoResearch Progress — `s1_qwen35_4b_sft` (`dev_5090_2gpu`)

- **Best Commit**: `ec6056f6dc`
- **Best `effective_tps_per_device`**: `470.32`

| Iter | Decision | Commit | Primary TPS | Speedup | MFU (%) | Peak VRAM (GB) | Eval Loss | Notes |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 000 | **KEEP_V0** | `63097afd` | 346.62 | 0.9749 | 4.23 | 25.053 | 1.143179 | Primary metric 'effective_tps_per_device' did not improve enough: cand=346.62, r |
| 001 | **KEEP** | `afc45354` | 388.41 | 1.0924 | 4.74 | 26.814 | 1.143024 | workspace/parallel.py / 8 ++++++-- /  1 file changed, 6 insertions(+), 2 deletio |
| 002 | **KEEP** | `74b080e5` | 449.95 | 1.2655 | 5.49 | 26.828 | 1.142731 | workspace/train.py / 10 ++++++++++ /  1 file changed, 10 insertions(+) |
| 003 | **KEEP** | `ec6056f6` | 470.32 | 1.3228 | 5.74 | 26.814 | 1.142821 | workspace/model.py / 20 +++++++++++++------- /  workspace/train.py / 26 ++++++++ |
