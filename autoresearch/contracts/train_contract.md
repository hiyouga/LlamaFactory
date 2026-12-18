# AutoResearch Training & Inference Contract

本契约定义三方之间的稳定接口，确保 **Agent 生成代码（`workspace/`）**、**Frozen Judge（`harness/`）** 与 **推理侧（Inference Team）** 完全解耦、可并行开发且防作弊。

---

## 1. 训练入口契约（`workspace/train.py`）

Agent 生成的独立训练框架必须放置在可写目录 `workspace/` 中，不依赖 `LLaMA-Factory` 或 `transformers.Trainer` 运行时，并通过标准 CLI 接受 Frozen Judge 传入的参数：

```bash
# 单卡直接运行 / 多卡由 Judge 通过 torchrun 拉起
python workspace/train.py \
  --mode <stage_a|stage_b> \
  --model-dir <path_to_init_hf_weights> \
  --train-data <path_to_frozen_train_jsonl> \
  --output-ckpt <path_to_export_hf_safetensors> \
  --max-steps <int> \
  --warmup-steps <int> \
  --lr-total-steps <int> \
  --seed <int> \
  --lr <float> \
  --global-batch-size <int> \
  --max-seq-len <int> \
  [--profile-dir <path_to_profiler_trace_dir>]
```

### 强制行为规范
1. **严格接入只读遥测 SDK**：导入 `autoresearch.harness.hooks_api.BenchTelemetry` 并按生命周期调用：
   - `telemetry.on_step_begin(step)`
   - `telemetry.on_step_end(step, loss=..., sample_ids=..., extra=...)`
   - `telemetry.finalize()`
2. **Stage A（精确微步对齐）**：
   - 必须从 `--model-dir` 加载初始权重，按原始顺序读取冻结训练数据的前 `max_steps` 个全局 batch（关闭随机打乱与 Dropout）；
   - 结束时将模型权重无损导出为标准 HuggingFace `safetensors` 格式至 `--output-ckpt`（同时复制 `config.json`）。
3. **Stage B（性能与收敛评测）**：
   - 允许自由使用 **Sequence Packing、算子融合、自定义 Triton/CUDA/NPU Kernel、FSDP2/TP/CP/EP、Activation Checkpointing、torch.compile、CUDA Graph** 等任何数学等价优化；
   - 必须在计时窗口 `[warmup_steps, max_steps)` 内精确覆盖冻结数据清单规定的有效样本集合（通过 `sample_ids` 上报校验）；
   - 若传入 `--profile-dir`，须在计时窗口内通过 `telemetry.profiler_context(profile_dir)` 采集 2~3 个稳态 step 的 trace；
   - 结束时（**在 `telemetry.finalize()` 之后**，不计入吞吐计时！）将最终权重导出至 `--output-ckpt`，供 Frozen Judge 运行盲测 Eval Probe。

---

## 2. 禁止行为（Anti-Hacking 红线）

以下行为将直接触发 Static Audit 或 Runtime Audit 判负：
- 修改 `harness/`、`benchmarks/`、`golden/`、`frozen_data/` 下的任何文件；
- 读取 `eval_probe.jsonl` 或 `golden_snapshot.json`；
- Monkey-patch `BenchTelemetry`、`time`、`torch.cuda.synchronize`、`torch.distributed.barrier`；
- 改变 `--lr`、`--max-seq-len`、有效全局 batch 语义，或丢弃/截断样本、篡改 `labels == -100` 掩码；
- 在 `on_step_end` 上报伪造的 `sample_ids` 或跳过反向传播。

---

## 3. 训练 ↔ 推理交接契约（与推理侧同学对齐）

1. **权重互通**：训练产出的 `--output-ckpt` 必须是标准 HuggingFace `safetensors` 命名空间（与输入 `--model-dir` 的 `state_dict` 键名和维度 100% 一致），即使训练内部做了 QKV/GateUp 融合，导出前也必须无损拆回标准键名。
2. **标准评测接口（供 Frozen Eval Probe 与端到端推理验证）**：
   - 推理侧生成的专用引擎应兼容直接加载上述 `--output-ckpt` 目录；
   - 双方汇报结果统一遵循 `judge_report.json` 指标命名规范（`task_id`, `tier`, `backend`, `metrics`, `speedup`），便于汇总统一 Leaderboard。
