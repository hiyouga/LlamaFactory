# Skill: Phase 0 Standalone Pure-PyTorch Scaffold Bootstrap

适用阶段：**Phase 0（新模型接入）** —— 将任意 HuggingFace 权重与模型定义（如 Qwen2.5 / Qwen4 / DeepSeekV4f / GLM5.3f）剥离通用框架包袱，生成 4 文件纯净 PyTorch 训练起点（`v0`），并通过 Frozen Judge Stage A 对齐校验。

## 1. 目标结构（总代码量控制在 500~900 行）

```text
workspace/
├── model.py      # 纯 PyTorch 单文件模型定义 + safetensors 直接加载/无损导出
├── data.py       # 读取冻结 train_slice.jsonl，严格保序与保留 sample_id
├── parallel.py   # 纯 PyTorch 原生并行封装 (DDP / FSDP2)
└── train.py      # 极简手写训练循环 + BenchTelemetry 3 个钩子
```

## 2. 剥离 `transformers` 的 Checklist

1. **只保留推理/训练必需的前向路径**：删除 `past_key_values` 缓存分支、`output_attentions`、`output_hidden_states`、`use_cache`、多模态无关判断。
2. **对齐精度关键细节（最容易导致 Stage A `ΔW` 失败的 5 个坑）**：
   - **RMSNorm 必须用 FP32 算方差**：`x_fp32 = x.float(); rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + eps)`，再 cast 回 `x.dtype` 乘权重。
   - **RoPE 频率必须用 FP32 计算**：`inv_freq` 用 `torch.float32`，且读取 `config.json` 中的 `rope_theta`（Qwen2.5 默认 `1000000.0`，不是 `10000.0`！）。
   - **Attention Bias & QK-Norm**：从 `config.json` 或权重文件检测 `q_proj.bias` / `q_norm.weight` 是否存在，不要写死 `bias=False`。
   - **Tie Word Embeddings**：保存 `safetensors` 时，先检查初始 `ckpt_init` 中是否包含 `lm_head.weight`。如果 `tie_word_embeddings=True` 且共享存储，直接 `save_file` 会报错——若原权重不含 `lm_head.weight` 则不存；若原权重含则 `.clone()` 后存，确保导出键名与 `ckpt_init` 100% 一致。
   - **Gradient Accumulation Loss 缩放**：与 HF Trainer 一致，按**全局有效非 `-100` Token 数**（或等权 micro-batch 均值，需与 Golden 一致）缩放 loss；若出现微小 `norm_ratio` 偏差，优先核查 loss 对有效 token 的归约口径！
3. **Checkpoint 导出与计时隔离**：
   - 必须在 `telemetry.finalize()` **之后**再保存 `--output-ckpt`，避免磁盘 I/O 污染吞吐计时。
   - 导出目录中需一并复制 `config.json`（及 tokenizer 配置文件），保证 Frozen Eval Probe 可直接 `AutoModelForCausalLM.from_pretrained(output_ckpt)` 加载。
