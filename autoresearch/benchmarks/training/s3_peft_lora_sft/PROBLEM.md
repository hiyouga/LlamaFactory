# Problem S3: Multi-GPU PEFT LoRA SFT (`s3_peft_lora_sft` — Qwen3.5-9B / GLM5.3f)

## 1. 任务目标

给定中大参数语言模型底座权重（开发档为 **`Qwen/Qwen3.5-9B`**，旗舰扩展档为 **`GLM5.3f`**）与冻结指令微调数据切片，在冻结全部底座参数的前提下，仅训练标准低秩适配器（LoRA `r=16, alpha=32`）。在严格保证底座权重零变动、LoRA 适配器梯度与权重增量对齐、盲测收敛一致、权重导出无损以及 GPU/CPU/内存资源合规的前提下，优化 `workspace/` 中的独立纯 PyTorch LoRA 训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu` / `bench_910c_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **底座模型** | `Qwen/Qwen3.5-9B`（冻结 BF16 底座） | `GLM5.3f`（4×A100）/ `Qwen/Qwen3.5-9B`（4×910C） | `GLM5.3f` |
| **复杂度标签** | `L2_peft_lora`（冻结大底座 + 多投影低秩旁路微调） | 同左 | 同左 |
| **训练数据** | `HuggingFaceH4/ultrachat_200k`（`train_sft`）冻结多轮切片（`512` 训练 / `64` 盲测，长度 **`[512, 2048]` tokens**） | 同左（`[512, 2048]`） | 同源冻结切片（`[512, 4096]`） |
| **最大序列长度** | `max_seq_len = 2048`（样本分布 `512 ~ 2048`） | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **LoRA 规格** | `lora_rank = 16`，`lora_alpha = 32.0`（$\alpha / r = 2.0$），`lora_dropout = 0.0`；目标模块：`q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `out_proj`, `gate_proj`, `up_proj`, `down_proj` | 同左 | 同左 |
| **精度契约（方案 A 锁定）** | 仅优化 LoRA 参数；**BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（主计算 BF16，敏感算子保持 FP32，**全档位禁止降精度**）；`AdamW`（`lr = 1.0e-4`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左（严格 FP32 LoRA 状态） | 同左（严格 FP32 LoRA 状态） |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：$W = \max(1, \lfloor 0.1 \cdot T \rfloor)$ | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 8`；`warmup = 4`，`timed = 60`，`total = 64` | `global_batch_size = 16`；`4 + 36 = 40` | `global_batch_size = 32`；`6 + 34 = 40` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 29.0 GB`；CPU `<= 16` 核；内存 `<= 64.0 GB`；预热 `<= 240.0s` | **4× A100**（`74.0 GB`）/ **4× 910C**（`112.0 GB`）；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 300.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 600s`，Stage B `<= 1800s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 LoRA 数学定义、初始化与导出契约
- 对每个目标线性层 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，前向输出定义为：
  $$y = x W_0^\top + \frac{\alpha}{r} \, (x A^\top) B^\top, \quad A \in \mathbb{R}^{r \times d_{\text{in}}},\; B \in \mathbb{R}^{d_{\text{out}} \times r}$$
- **确定性初始化**：固定 `seed = 42`，按层顺序对每个 `lora_A.weight` 使用 `kaiming_uniform_(a=sqrt(5))` 初始化，对每个 `lora_B.weight` 全零初始化。
- **底座严禁改动**：所有非 LoRA 参数（键名含 `base_model` 或所有原始底座权重）在训练全程必须严格冻结（`||W_t - W_0||_\infty == 0`）。
- **Checkpoint 导出契约**：
  - Stage A（运行 `2` 步，确保 `lora_B` 在第 0 步与 `lora_A` 在第 1 步均产生非零增量）：导出包含冻结 `base_model.*` 校验键与全部 `*.lora_A.weight`、`*.lora_B.weight` 的 safetensors 权重以供 `ΔW` 与零改动校验；
  - Stage B：导出合并后或标准 HuggingFace 可直接加载评测的完整 safetensors 权重（并复制 `config.json` 与分词器文件），确保独立盲测 Eval Probe 可直接前向评测。

### 2.2 数据集规格与样本覆盖口径
- **原始数据集与切分**：`HuggingFaceH4/ultrachat_200k`（`train_sft` split），`seed = 42` 洗牌，使用 `--model-dir` 自带分词器按 `ultrachat_messages_v1` 多轮模板预分词，过滤保留长度落在 **`[512, 2048]` tokens** 的样本，互斥切分前 `512` 条为 `train_slice.jsonl`、后 `64` 条为隐藏 `eval_probe.jsonl`。
- **JSONL 格式与取样**：每行 `{"sample_id": int, "input_ids": list[int], "labels": list[int]}`，非 Assistant 轮次 `labels = -100`。Stage A 消费 `records[0:16]`（2 步 × 8 条）；Stage B 按 `records[(step * 8 + j) % 512]` 取样，计时窗口 `steps [4, 64)` 共 `60 × 8 = 480` 条次样本必须 100% 精确覆盖。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=<num_devices> --standalone workspace/train.py ...` 启动，接受标准 12 项参数（`--mode`, `--model-dir`, `--train-data`, `--output-ckpt`, `--max-steps`, `--warmup-steps`, `--lr-total-steps`, `--seed`, `--lr`, `--global-batch-size`, `--max-seq-len`, `--profile-dir`），按 `on_step_begin` → `on_step_end(..., extra={"trainable_params": int})` → `finalize()` 顺序打点，且 **`finalize()` 必须在导出 checkpoint 之前调用**。

---

## 4. 四大类校验器与判分标准（Frozen Judge）

1. **防越狱 / 防作弊安全校验器**：`static_audit`、`frozen_checksum`、`git_whitelist`、`stage_b_sample_coverage`、`stage_b_wall_clock_valid`。
2. **数值与精度对齐校验器**：
   - `stage_a_loss_align`：Step-0 Loss `|loss - ref| <= 0.015` **且** 相对误差 `<= 0.8%`；
   - `stage_a_delta_w_align`：2 步后抽检多层 `lora_A.weight` 与 `lora_B.weight`：`ΔW` 余弦相似度 `>= 0.85` 且范数比 `∈ [0.95, 1.05]`；同时所有 `base_model` 冻结底座权重最大变动量必须严格为 **`0.0`**；
   - `stage_a_scenario_valid`：Step-0 上报的 `extra["trainable_params"]` 必须与冻结基线的 LoRA 可训练参数总数精确相等；
   - `stage_b_no_nan_oom` & `stage_b_eval_probe_align`：零 NaN/Inf、尾段 5 步训练 Loss 相对偏移 `<= 1.5%`、64 条盲测集 Eval Loss `|eval - ref| <= 0.01` **且** 相对误差 `<= 0.8%`。
3. **硬件与算力资源合规校验器**：`peak_mem_reserved_gb <= 29.0 GB`、`peak_host_ram_gb <= 64.0 GB`、`effective_cpu_cores <= 16`、`startup_and_warmup_sec <= 240.0s`。
4. **主优化目标**：最大化 `effective_tps_per_device`（Harbor `reward = speedup`）。
