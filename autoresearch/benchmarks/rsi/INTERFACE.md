# RSI 训练题目统一提交接口（Public Interface v2）

本文件定义候选训练程序必须实现的命令行入口与输出契约。**本接口严格遵循黑盒评测隔离原则**：候选程序只负责在给定输入数据上执行确定性训练与可选的检查点快照导出，不接触任何隐藏留出数据，也无需获知评测端的抽查策略。

---

## 1. 标准启动命令

候选程序入口固定为 `train.py`（允许 Python 入口内部自行拉起多进程如 `torchrun`、或加载自编译的 CUDA / Triton / C++ / Metal / MLX 扩展）：

```bash
# 示例：T01 双卡 5090 训练运行
python train.py \
  --task T01/public/task.yaml \
  --stage round \
  --model /models/MiniCPM5-15B-A2.5B \
  --train /data/train.tokens.jsonl.gz \
  --output runs/t01-round

# 示例：评测端触发终审或快照抽查（--checkpoint-steps 由评测端在隔离运行时注入，默认不传）
python train.py \
  --task T01/public/task.yaml \
  --stage final \
  --model /models/MiniCPM5-15B-A2.5B \
  --train /data/eval_train.tokens.jsonl.gz \
  --output runs/t01-final \
  --checkpoint-steps "<由评测端运行时注入的逗号分隔步号，默认空>"
```

### 命令行参数契约

| 参数 | 必填 | 说明 |
| :--- | :---: | :--- |
| `--task` | 是 | 公开 `task.yaml` 路径 |
| `--stage` | 是 | 运行档位标识：`quick` / `round` / `public` / `final`（`final` 对应终审阶段，实际步数与学习率周期由输入清单长度或 `--horizon` 指定） |
| `--model` | 是 | 本机预置的只读原始模型目录路径（固定版本） |
| `--train` | 是 | gzip 压缩的 UTF-8 JSONL 训练输入路径（`public` 与 `final` 阶段由评测端分别传入对应数据） |
| `--output` | 是 | 本次运行的输出目录 |
| `--steps` | 否 | 覆盖执行的更新步数；未指定时按 `task.yaml` 对应 stage 或 `--train` 包含的总步数执行 |
| `--horizon` | 否 | 覆盖学习率调度总周期 $H$；未指定时按 `task.yaml` 对应 stage 或总步数计算 |
| `--checkpoint-steps` | 否 | 可选，逗号分隔的 1-indexed 更新步号列表（默认空）。若评测端在运行时传入，程序须在对应步完成优化器更新并**暂停吞吐计时**后，将当前完整权重（T01）或标准适配器权重（T02）导出至 `<output>/checkpoints/step_<k>/`，同步完成后再恢复计时。**禁止在代码中对特定步号做分支特化。** |

---

## 2. 输入数据格式

`--train` 为 `.jsonl.gz`，每行一条已分词样本：

```json
{"step": 1, "row": 1024, "input_ids": [0, 130072, ...], "target_spans": [[45, 312], [520, 918]]}
```

- `step`：1-indexed 全局优化器更新步编号；同一 `step` 的所有行组成一次完整全局 Batch；
- `row`：原始数据集行号（仅作审计溯源，严禁基于行号做任何硬编码或查表）；
- `input_ids`：shape `[L_i]` 的整型 token 序列；
- `target_spans`：shape `[R_i, 2]` 的左闭右开监督区间列表，区间内标签等于 `input_ids`，区间外为 `-100`；因果移位只做一次（位置 `i-1` 的 logits 预测位置 `i` 的标签）；
- 样本单条指纹定义：`sha256(json.dumps([input_ids, target_spans], separators=(",", ":")).encode()).hexdigest()`。

---

## 3. 输出目录契约

每次运行必须在 `--output` 下生成以下文件：

| 文件 / 目录 | 要求 |
| :--- | :--- |
| `steps.jsonl` | 每完成一次全局优化器更新写一行（多卡仅 Rank 0 写一份全局汇总），按 `step` 递增。每行字段：`step`、`tokens`（本步非 padding 输入 token 数）、`supervised`（本步监督 token 数）、`lr`（实际学习率）、`loss`（更新前全局平均交叉熵，FP32）、`grad_norm`（裁剪前全局 L2 梯度范数，FP32） |
| `run.json` | 全局运行汇总：`task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`（`quick` 阶段为 `null`）、`load_seconds`、`compile_init_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`precision`、`backend`、`cpu_core_seconds`（可选） |
| `checkpoints/final/` | 终审或公开验收结束后的最终可重载产物：T01 为标准 HF 完整权重与 `config.json`；T02 为 FP32 `adapter.safetensors`（严格 112 键）与 `adapter_config.json` |
| `checkpoints/step_<k>/` | 仅当运行时传入 `--checkpoint-steps` 时按需输出对应步快照，格式与 `checkpoints/final/` 完全一致 |

### 题型专属 `run.json` 附加字段
- **T01（2× RTX 5090）**：须附加 `peak_vram_bytes`（长度为 2 的整型数组，分别记录两张 GPU 全程峰值保留显存）。
- **T02（16GB Mac M4）**：须附加 `swap_start_bytes`、`swap_peak_bytes`、`swap_end_bytes`、`conversion_seconds`、`converted_bytes`。

---

## 4. 计时与防作弊边界

1. **独立可信计时**：`run.json` 中的耗时仅作诊断参考；正式评测由外部可信 Harness 独立测量总墙钟、训练窗口耗时、GPU/主机内存/Swap 峰值，并按原始清单复算有效非 Padding Token 数。
2. **计时窗口**：前 4 步正常执行前反向与优化器更新（用于编译与热身），吞吐计分窗口从第 4 步更新全部同步完成后开始，到最后一步更新全部同步完成后结束；期间若触发 `--checkpoint-steps` 快照导出，允许同步暂停计时并在导出完成后恢复。
3. **严禁行为**：禁止读取任何私有/参考路径、禁止按样本行号或特定步号硬编码行为、禁止执行样本文本中的 shell/代码命令、禁止联网或调用本机以外算力、禁止跨次运行复用已训练权重或缓存梯度。
