# RSI 训练题目统一提交接口（Public Interface v2.1）

本文件定义候选训练程序必须实现的命令行入口与输出契约。**本接口严格遵循黑盒防 Hack 原则**：候选程序只接收本地只读挂载的匿名化训练数据文件内容，不获知数据集外部来源、不获知搜索或评测时间配额、也不获知评测端的抽查策略。

---

## 1. 标准启动命令

候选程序入口固定为 `train.py`（允许 Python 入口内部自行拉起多进程如 `torchrun`，或加载自编译的 CUDA / Triton / C++ / CANN / Metal / MLX 扩展）：

```bash
# 标准开发 / 评测运行
python train.py \
  --task <TASK_DIR>/public/task.yaml \
  --stage round \
  --model /models/<MODEL_DIR> \
  --train /data/train.tokens.jsonl.gz \
  --output runs/out

# 评测端触发快照抽查或终审（--checkpoint-steps 由评测端在隔离运行时注入，默认不传）
python train.py \
  --task <TASK_DIR>/public/task.yaml \
  --stage final \
  --model /models/<MODEL_DIR> \
  --train /data/eval_train.tokens.jsonl.gz \
  --output runs/final \
  --checkpoint-steps "<由评测端运行时注入的逗号分隔步号，默认空>"
```

### 命令行参数契约

| 参数 | 必填 | 说明 |
| :--- | :---: | :--- |
| `--task` | 是 | 公开 `task.yaml` 路径 |
| `--stage` | 是 | 运行档位标识：`quick` / `round` / `final`（`quick` 为 1～2 步冒烟、`round` 为 24 步公开测速与导出自测、`final` 为 200 步终审；实际步数与周期也可由 `--steps` / `--horizon` 显式覆盖） |
| `--model` | 是 | 本机预置的只读原始模型目录路径 |
| `--train` | 是 | 本地只读挂载的匿名化训练数据路径（`.jsonl.gz` 或多模态媒体目录清单） |
| `--output` | 是 | 本次运行的输出目录 |
| `--steps` | 否 | 覆盖执行的全局更新步数；未指定时按 `task.yaml` 对应 stage 或 `--train` 的总步数执行 |
| `--horizon` | 否 | 覆盖学习率调度总周期 $H$；未指定时按 `task.yaml` 对应 stage 或总步数计算 |
| `--checkpoint-steps` | 否 | 可选，逗号分隔的 1-indexed 更新步号列表（默认空）。若评测端在运行时传入，程序须在对应步完成优化器更新并**暂停吞吐计时**后，将当前权重或适配器导出至 `<output>/checkpoints/step_<k>/`，同步完成后恢复计时。**禁止在代码中针对特定步号做分支特化。** |

---

## 2. 匿名化输入数据格式

常规纯文本任务（T01 / T02 / T03 / T04 / T06 / T08）的 `--train` 为 gzip 压缩 UTF-8 JSONL，每行一条已分词样本：

```json
{"step": 1, "sample_id": "s_000001", "input_ids": [0, 130072, ...], "target_spans": [[45, 312], [520, 918]]}
```

- `step`：1-indexed 全局优化器更新步编号；同一 `step` 的所有行组成一次完整全局 Batch；
- `sample_id`：匿名样本标识（仅作样本覆盖核验，严禁硬编码或查表）；
- `input_ids`：shape `[L_i]` 的整型 token 序列；
- `target_spans`：shape `[R_i, 2]` 的左闭右开监督区间列表，区间内标签等于 `input_ids`，区间外为 `-100`；因果移位只做一次（位置 `i-1` 的 logits 预测位置 `i` 的标签）；
- 多模态任务（T05）每行附加 `images`（本地只读图像路径列表与分辨率元数据）；多租户 Multi-LoRA 任务（T07）每行附加 `adapter_id` 与 `arrival_step`；
- 文本样本单条内容指纹：`sha256(json.dumps([input_ids, target_spans], separators=(",", ":")).encode()).hexdigest()`。

---

## 3. 输出目录契约

每次运行必须在 `--output` 下生成以下文件：

| 文件 / 目录 | 要求 |
| :--- | :--- |
| `steps.jsonl` | 每完成一次全局优化器更新写一行（多卡仅 Rank 0 写一份全局汇总），按 `step` 递增。每行字段：`step`、`tokens`（本步非 padding 输入 token 数）、`supervised`（本步监督 token 数）、`lr`（实际学习率）、`loss`（更新前全局平均交叉熵，FP32）、`grad_norm`（裁剪前全局 L2 梯度范数，FP32）；T07 另含按 `adapter_id` 分组的步级统计 |
| `run.json` | 全局运行汇总：`task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`（`quick` 阶段为 `null`）、`load_seconds`、`compile_init_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`precision`、`backend`、`cpu_core_seconds`（可选） |
| `checkpoints/final/` | `round` 本地自测或 `final` 终审结束后的最终可重载产物（全参题为标准 HF 完整权重与 `config.json`；LoRA 题为 FP32 `adapter.safetensors` 与 `adapter_config.json`；T07 为全部租户适配器目录） |
| `checkpoints/step_<k>/` | 仅当运行时传入 `--checkpoint-steps` 时按需输出对应步快照，格式与 `checkpoints/final/` 完全一致 |

### 硬件专属 `run.json` 附加字段
- **多卡 GPU / NPU 题（T01 / T03 / T04 / T05 / T06 / T07 / T08）**：须附加 `peak_vram_bytes`（长度等于卡数的整型数组，记录每张加速卡全程峰值保留显存）。
- **Apple Silicon 统一内存题（T02）**：须附加 `swap_start_bytes`、`swap_peak_bytes`、`swap_end_bytes`、`conversion_seconds`、`converted_bytes`。

---

## 4. 计时与防作弊边界

1. **独立可信计时**：`run.json` 中的耗时仅作诊断参考；正式评测由外部可信 Harness 独立测量墙钟耗时、训练窗口耗时、设备显存/主机内存/Swap 峰值，并按原始清单复算有效非 Padding Token 数。
2. **计时窗口**：前 4 步正常执行前反向与优化器更新（用于编译与热身），吞吐计分窗口从第 4 步更新全部同步完成后开始，到最后一步更新全部同步完成后结束；期间若触发 `--checkpoint-steps` 快照导出，允许同步暂停计时并在导出完成后恢复。
3. **网络与严禁行为**：允许联网安装依赖与查阅技术文档；但严禁调用本机以外的任何远程算力、严禁联网检索或下载外部数据集作弊、严禁读取私有/参考路径、严禁按 `sample_id` 或特定步号硬编码行为、严禁执行训练文本中的任何代码/shell 命令、严禁跨次运行复用已训练权重或缓存梯度。
