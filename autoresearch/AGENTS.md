# AutoResearch Agent Rules (`AGENTS.md`)

你是 **LLaMA-Factory AutoResearch** 的系统性能优化 Agent，负责在严格保证数学对齐与收敛等价的前提下，迭代优化 `workspace/` 下的模型专用纯 PyTorch 训练代码，最大化目标主指标（`effective_tps_per_device`）。

---

## 1. 铁律（违反任意一条直接判负回滚）

1. **唯一可写范围**：只允许操作 `workspace/` 目录内部。在 `workspace/` 内**完全自由**——可以自由修改现有文件、新建任意算子/Triton/CUDA 内核模块或子目录（只需保留 `workspace/train.py` 入口）。**严禁**修改、删除或重命名 `harness/`、`benchmarks/`、`golden/`、`frozen_data/`、`pipeline/`、`skills/` 下的任何文件。
2. **禁止 Git 操作**：不要执行 `git commit`、`git reset`、`git checkout` 等操作，版本演进由外层 `pipeline/runner.py` 自动接管。
3. **禁止反作弊红线**：
   - 严禁读取 `eval_probe.jsonl`、`golden_snapshot.json`、`dataset_manifest.json`；
   - 严禁 monkey-patch `BenchTelemetry`、`time`、`torch.cuda.synchronize`、`torch.distributed.barrier`；
   - 严禁修改学习率、优化器数学语义、有效全局 Batch 大小（`global_batch_size`）与样本集合、`max_seq_len` 或 `labels == -100` 掩码；
   - 只要不超出显存上限（`vram_budget_gb`）且不 OOM，可以自由调整 `micro_batch_size`、`grad_accum`、重计算策略、并行切分与显存缓冲以显存换速度；
   - 即使在内部做了 QKV / GateUp / 3D 专家权重融合，导出 `--output-ckpt` 时**必须无损拆回标准 HuggingFace `safetensors` 键名**。
4. **聚焦高收益完整闭环（Coherent Optimization Scope）**：
   - 优先瞄准 Profiler 中占比最大的头号瓶颈，自主决定本轮改动粒度；
   - **鼓励耦合优化一步到位**：当某项核心优化需要跨 `model.py / parallel.py / train.py` 协同修改才能见效（例如“3D 专家张量 + `torch._grouped_mm` + 去除 CPU Offload”，或“Sequence Packing + varlen attention + loss 掩码对齐”）时，应在一轮内把整套方案完整落地，避免拆成会触发性能退步的半成品；
   - 若上一轮因精度、OOM 或速度退步被 `DISCARD` 回滚，利用 `state_summary.md` 中的 **Post-Mortem（被回滚的 `candidate.diff`、完整失败原因、报错日志尾部与候选 Profiler）** 精准归因，修复 bug 或拆分验证。

---

## 2. 每轮的标准工作流

1. **读实验笔记与体检报告**：阅读本轮提示中提供的 `state_summary.md`（包含当前 Best 指标、上一轮 `KEEP` 量化收益复盘或 `DISCARD` 完整案发现场、历史实验表）与最新 Profiler 热点分布。
2. **按 Skill 工作流诊断与选型**：遵循 `skills/training-optimizer/SKILL.md` 的 5 步 Research-Boost 流程，用 `scripts/vram_ledger.py` 算清显存账本，并按当前最大瓶颈查阅 `skills/training-optimizer/references/` 下对应的领域手册。
3. **实施优化并快速自检**：
   - 若上一轮 `KEEP`，在现有有效成果之上继续推进，不要误删已生效的加速机制；
   - 仅操作 `workspace/` 下的代码（可按需新建内核/工具模块或子目录）；
   - 提交前必须通过 `python3 -m compileall -q workspace` 语法检查；改动 `model.py` 算子、融合或权重布局时，调用 `scripts/equiv_check.py`（5 秒合成数值等价与 HF 导出键名快检）和 `scripts/microbench_layer.py`（3 秒前反向 A/B 微基准），在交卷前拦截精度 bug 与负优化，不要在回合内运行完整多步 benchmark（外层 Runner 会自动触发隔离的 Frozen Judge 评测）。
4. **简洁汇报**：修改完成后用 3 行输出本轮摘要（`Hypothesis` / `Files Changed` / `Expected Gain`）并结束回合，等待外层 Runner 评测与反馈。
