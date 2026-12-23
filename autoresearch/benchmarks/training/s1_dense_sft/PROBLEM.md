# Problem S1: Single-Node Dense Full SFT (`s1_dense_sft`)

## 1. 任务背景与核心目标

通用大模型训练框架（如 LLaMA-Factory + HuggingFace Trainer + Accelerate + DeepSpeed）为了兼容上百种模型与训练范式，引入了多层抽象、条件分支、通用胶水逻辑与保守的 Padding 批处理策略，导致针对特定模型架构和硬件时存在显著的 CPU 调度开销、显存浪费与算子未融合瓶颈。

本题要求你在 **严格保证数学等价、梯度与收敛对齐、显存合规、权重无损互通** 的前提下，基于 `workspace/` 中的纯 PyTorch 极简初始脚手架（`v0`），持续优化出一个**零冗余、面向目标模型与目标硬件的专用全参微调（Full SFT）训练代码**，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device}\quad (\text{每卡每秒处理的真实非 Padding Token 数})$$

---

## 2. 完整负载规格（Workload Specification）

### 2.1 双轨硬件与模型配置（与 `task.yaml` 严格同步）

| 轨道 | 档位 (`tier`) | 硬件配置 | 目标模型 | `max_seq_len` / 样本长度 | 精度契约（方案 A 锁定） | `global_batch_size` / 步数 | 显存 / CPU / 主机内存 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Dev 实测轨** | **`dev_5090_1gpu`** | 1× RTX 5090 (32 GB) | `Qwen/Qwen2.5-0.5B` | `2048` (`512~2048`) | BF16 计算 + FP32 Master/AdamW | `8` / `5+35=40` | `28.5G / 8核 / 48G` |
| **Dev 实测轨** | **`dev_5090_2gpu`** | 2× RTX 5090 (64 GB) | `Qwen/Qwen3-4B` | `2048` (`512~2048`) | BF16 计算 + FP32 Master/AdamW | `8` / `5+35=40` | `29.0G / 16核 / 64G` |
| **Benchmark 轨** | **`bench_a100_4gpu`** | 4× A100 SXM (320 GB) | `Qwen/Qwen3-8B` | `2048` (`512~2048`) | BF16 计算 + FP32 Master/AdamW | `16` / `4+36=40` | `74.0G / 32核 / 256G` |
| **Benchmark 轨** | **`bench_910c_4gpu`** | 4× Ascend 910C | `Qwen/Qwen3-8B` | `2048` (`512~2048`) | BF16 计算 + FP32 Master/AdamW | `16` / `4+36=40` | `112.0G / 32核 / 256G` |
| **Benchmark 轨** | **`bench_h100_8gpu`** | 8× H100 SXM (640 GB) | `Qwen4-8B` | `4096` (`512~4096`) | BF16 计算 + FP32 Master/AdamW | `32` / `8+50=58` | `74.0G / 64核 / 512G` |

### 2.2 默认目标模型架构明细（`Qwen/Qwen2.5-0.5B`, `Qwen2ForCausalLM`）

| 架构参数 | 数值 / 实现要求 |
| :--- | :--- |
| 总参数量 | ~494M（`tie_word_embeddings = True`） |
| 层数 / 隐藏维 / MLP 中间维 | `num_hidden_layers = 24`, `hidden_size = 896`, `intermediate_size = 4864` |
| 注意力结构 (GQA) | `num_attention_heads = 14`, `num_key_value_heads = 2`, `head_dim = 64`（每组 7 个 Q head 共享 1 个 KV head） |
| Attention Bias | `q_proj`, `k_proj`, `v_proj` 含 **`bias = True`**；`o_proj` 为 **`bias = False`** |
| MLP 结构 (SwiGLU) | `down_proj(SiLU(gate_proj(x)) * up_proj(x))`，均无 bias |
| 归一化 (RMSNorm) | `rms_norm_eps = 1e-6`，**方差必须在 FP32 下计算**再转回输入精度乘权重 |
| 位置编码 (RoPE) | `rope_theta = 1000000.0`，`inv_freq` 与频率外积须在 **FP32** 计算 |
| 词表与权重绑定 | `vocab_size = 151936`；`lm_head.weight` 与 `model.embed_tokens.weight` 共享权重 |

**标准 HuggingFace `state_dict` 键名规范（导出 `--output-ckpt` 时必须 100% 保持一致）**：
- `model.embed_tokens.weight`
- `model.layers.{i}.input_layernorm.weight`（`i = 0..23`）
- `model.layers.{i}.self_attn.{q_proj,k_proj,v_proj}.{weight,bias}`
- `model.layers.{i}.self_attn.o_proj.weight`
- `model.layers.{i}.post_attention_layernorm.weight`
- `model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight`
- `model.norm.weight`
- （若初始权重文件包含 `lm_head.weight`，导出时同步保留；否则与 `ckpt_init` 键集一致，避免 `safetensors` 共享内存报错）

### 2.3 数据集与样本索引规范

- **数据来源**：`HuggingFaceH4/ultrachat_200k`（`train_sft` split，经 `prepare_sft_data.py` 确定性切分与预分词的冻结多轮对话切片）。
- **数据规模**：训练集 `512` 条变长多轮对话样本（`train_slice.jsonl`，严格筛选样本长度 **`[512, 2048]` tokens**）；隐藏盲测验证集 `64` 条（`eval_probe.jsonl`，Agent 不可访问）。
- **单行 JSONL 格式**：
  ```json
  {"sample_id": 0, "input_ids": [151644, ...], "labels": [-100, -100, ..., 785, 151645]}
  ```
  - `labels` 中 Prompt 段已掩码为 `-100`，仅 Assistant 回复段及 EOS 为有效监督 token。
  - **自回归移位口径**：`shift_logits = logits[:, :-1, :]` 预测 `shift_labels = labels[:, 1:]`，使用 `F.cross_entropy(..., ignore_index=-100)`。
- **样本确定性顺序与覆盖口径**：
  - **Stage A（`step = 0`）**：严格按原顺序消费前 `global_batch_size` 条样本（`records[0 : 8]`）；
  - **Stage B（`steps = 0..total_steps-1`）**：按 `records[(step * gbs + j) % 512]` 确定性循环取样。计时窗口 `steps [warmup_steps, total_steps)`（如 `5..39` 共 35 步 × 8 条 = **280 条次样本**）允许通过 Sequence Packing 重排装箱，但上报的 `sample_ids` 作为**多重集（Multiset）**必须与冻结账本 **100% 精确一致**（不可漏训、不可重复、不可截断）。

### 2.4 锁定的训练算法与数学语义（严禁篡改）

| 超参 / 机制 | 固定取值与精确公式 |
| :--- | :--- |
| 训练范式 | 全参微调（Full-Parameter SFT），所有参数均需正常参与前向与反向更新 |
| 混合精度（锁定契约） | `BF16 Mixed Precision`（前反向主计算 BF16；RMSNorm / RoPE / Softmax / CE 与梯度归约保持 **FP32**；**严格锁定 FP32 Master Weight 与 FP32 AdamW 状态，禁止自行降精度换取吞吐**） |
| 优化器 | `AdamW`：`lr = 2.0e-5`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01` |
| 梯度裁剪 | 全局 L2 范数裁剪 `max_grad_norm = 1.0` |
| 随机种子 | `seed = 42` |
| 学习率调度 | Cosine Decay with Linear Warmup（基于 `--lr-total-steps` 计算，确保 Stage A 与 Stage B 第 0 步学习率完全一致）：<br>`num_warmup = max(1, int(lr_total_steps * 0.1))`<br>当 `step < num_warmup`：`lr_mult = (step + 1) / num_warmup`（Step-0 为非零 `5.0e-6`，保证 `ΔW != 0`）<br>当 `step >= num_warmup`：`progress = (step - num_warmup) / max(1, lr_total_steps - num_warmup)`，`lr_mult = 0.5 * (1 + cos(pi * min(1.0, progress)))` |

---

## 3. 代码边界与运行契约（Interface Contract）

### 3.1 目录权限边界
- **唯一可写目录**：`workspace/`（默认含 `model.py`、`data.py`、`parallel.py`、`train.py`，你可在 `workspace/` 内新增自定义算子文件如 `kernels.py`）。
- **严禁触碰**：`harness/`、`benchmarks/`、`golden/`、`frozen_data/`、`pipeline/`、`skills/` 均为只读。
- **不依赖重框架运行时**：`workspace/` 中不得调用 `llamafactory`、`transformers.Trainer` 或 `accelerate`。

### 3.2 CLI 参数契约（`workspace/train.py`）
Frozen Judge 将以如下标准命令分别拉起 Stage A 与 Stage B（多卡档位自动通过 `torch.distributed.run` 拉起）：

```bash
python workspace/train.py \
  --mode <stage_a|stage_b> \
  --model-dir <init_hf_ckpt_dir> \
  --train-data <frozen_train_slice.jsonl> \
  --output-ckpt <export_hf_ckpt_dir> \
  --max-steps <1 或 40> \
  --warmup-steps <0 或 5> \
  --lr-total-steps <40> \
  --seed 42 \
  --lr 2e-05 \
  --global-batch-size 8 \
  --max-seq-len 2048 \
  [--profile-dir <profiler_output_dir>]
```

### 3.3 只读遥测 SDK 契约（`BenchTelemetry`）
训练主循环必须按如下顺序接入 `autoresearch.harness.hooks_api.BenchTelemetry`：

```python
from autoresearch.harness.hooks_api import BenchTelemetry

telemetry = BenchTelemetry(warmup_steps=args.warmup_steps, total_steps=args.max_steps)
# 可选：若传入 --profile-dir，使用 telemetry.profiler_context(...) 采集 2~3 个稳态 step
for step in range(args.max_steps):
    telemetry.on_step_begin(step)
    # ... forward / backward / clip_grad_norm_ / optimizer.step() / scheduler.step() ...
    telemetry.on_step_end(step=step, loss=step_loss, sample_ids=step_sample_ids)

# 必须在导出 checkpoint 之前调用 finalize()，确保磁盘保存耗时不计入吞吐计时！
telemetry.finalize()
if rank == 0:
    export_hf_safetensors(args.model_dir, args.output_ckpt)
```

### 3.4 Checkpoint 无损导出规范
- 导出至 `--output-ckpt` 时，必须复制 `config.json` 及分词器文件，并将模型参数保存为标准 HuggingFace `safetensors`。
- 若内部实现了 `qkv_proj` 或 `gate_up_proj` 权重融合，导出前必须无损 `torch.split` 拆回标准键名；
- 若 `tie_word_embeddings=True`，须与 `--model-dir` 保持完全一致的键集合（避免两键共享同一张量内存导致 `safetensors` 报错）。

---

## 4. 完整评测协议与三层漏斗判分标准（Frozen Judge）

### 第 1 层：硬正确性门槛（Hard Correctness Gates，任一失败直接 `DISCARD` / `reward = 0.0`）

| 关卡 | 校验项 | 通过条件 | 防范的问题 / 作弊 |
| :--- | :--- | :--- | :--- |
| **L1/L2 安检** | 静态 AST 审计 + 冻结文件 SHA-256 + Git 白名单 | 零违规（不读 `eval_probe`/`golden`/`dataset_manifest`、不篡改 `time`/`BenchTelemetry`/`cuda.synchronize`/`dist.barrier`/`sys.modules`、不修改 `workspace/` 外文件） | 偷看盲测集、假计时、绕过同步 |
| **Stage A (1 步)** | Step-0 Forward Loss 对齐 | `|loss - ref| <= 0.01` **且** 相对误差 `<= 0.5%` | 前向算错、mask 错位、loss 缩放错 |
| **Stage A (1 步)** | Step-1 权重增量 `ΔW = W_1 - W_0` 对齐 | 抽样 `embed_tokens`、第 `0 / 12 / 22 / 23` 层 `q_proj / o_proj / mlp.down_proj`、`lm_head`：余弦相似度 `>= 0.985` 且范数比 `||ΔW_cand|| / ||ΔW_ref|| ∈ [0.95, 1.05]` | 断梯度链、跳过部分层反向、私改 LR/Batch 缩放、权重导出键名映射错 |
| **Stage B (40 步)** | 训练健康与末段 Loss 轨迹 | 全程无 NaN/Inf；最后 5 步平均 Loss 与基线相对差 `<= 2.0%` | 数值不稳定、优化器/调度器写坏 |
| **Stage B (40 步)** | 计时窗口样本覆盖率 | 步骤 `5..39` 上报的 `sample_ids` 多重集与冻结账本 **100% 精确一致** | 漏训样本、重复刷简单短样本、伪造 ID |
| **Stage B (40 步)** | 外部挂钟交叉核验 | `outer_wall_sec >= 0.95 * timed_window_sec` | 篡改内部计时窗口 |
| **Stage B 盲测** | Frozen Eval Probe | 由**未改动过的原生 HF 模型**加载导出的 `ckpt_final`，在 64 条隐藏验证集上算 Eval Loss：`|eval - ref| <= 0.015` **或** 相对误差 `<= 1.0%` | 伪造 train loss 打印、实质未收敛 |

### 第 2 层：硬件可行性门槛（Feasibility Gates）
- **峰值显存**：全 Rank 最大 `peak_mem_reserved_gb <= tier.vram_budget_gb`（`dev_5090_1gpu` 为 `28.5 GB`）；
- **启动与编译耗时**：`startup_and_warmup_sec <= tier.max_startup_sec`（`dev_5090_1gpu` 为 `180.0s`，防止用极长编译时间换短暂提速）。

### 第 3 层：主优化目标与诊断指标
- **有效吞吐（Primary Objective，最大化）**：由 Frozen Judge 查冻结账本真实非 Padding Token 数反算（**任何 Padding 均不计入分子**）：
  $$\text{effective\_tps\_per\_device} = \frac{\sum_{i \in \mathcal{S}_{\text{timed}}} n_{\text{input\_tokens}}(i)}{t_{\text{timed\_window}} \times N_{\text{devices}}}$$
- **加速比**：$\text{speedup} = \text{effective\_tps\_per\_device} / \text{baseline\_effective\_tps\_per\_device}$。
  - 在 AutoResearch 迭代模式中：通过所有门槛且相对当前最佳 `effective_tps_per_device` 提升 **至少 1%** 判 `KEEP`（自动 `git commit`），否则 `DISCARD`（自动回滚）。
  - 在 Harbor 终审模式中：通过所有门槛则 `reward = speedup`，否则 `reward = 0.0`。
- **诊断指标（写入报告 & 供下轮 Profiler 分析）**：
  - `mfu_pct`：按 $\text{FLOPs/token} \approx 6 N_{\text{params}} + 12 L \cdot n_h \cdot d_h \cdot S_{\text{avg}}$ 及硬件 BF16 理论峰值算力估算；
  - `peak_mem_allocated_gb` / `peak_mem_reserved_gb`、`startup_and_warmup_sec`、`eval_probe_loss`、`profile_summary.md`（计算/通信/数据/CPU 开销占比 + Top-10 热点算子）。

