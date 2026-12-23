# Problem S4: Multi-GPU Long-Context Full SFT (`s4_long_context_sft` — 16K / 32K)

## 1. 任务目标

给定支持超长上下文的语言模型权重（开发档为 **`Qwen/Qwen3.5-4B`**、`max_seq_len = 16384`；旗舰档为 **`Qwen4-27B`**、`max_seq_len = 32768`）与冻结长序列指令微调数据切片，在多卡 GPU 上完成**长上下文全参数微调**。

**本题不限定任何具体的并行切分策略、通信拓扑或内存调度方案**——只要在严格保证精确全序列因果注意力语义（禁止截断、丢弃 token 或改用近似局部窗口掩码）、数学等价、梯度与权重更新对齐、盲测收敛一致以及 GPU/CPU/内存资源合规的前提下，优化 `workspace/` 中的独立纯 PyTorch 训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu` / `bench_910c_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **目标模型** | `Qwen/Qwen3.5-4B`（原生支持 262K 上下文） | `Qwen/Qwen3.5-9B`（4×A100）/ `Qwen/Qwen3.5-4B`（4×910C） | `Qwen4-27B` |
| **复杂度标签** | `L3_long_context`（长序列全因果依赖与大激活显存挑战） | 同左 | 同左 |
| **训练数据** | `THUDM/LongAlign-10k`（`train` split）冻结长文本切片（`128` 训练 / `16` 盲测） | 同源冻结切片 | 同源冻结切片 |
| **序列长度范围** | `min_seq_len = 4096`，`max_seq_len = 16384` | 4×A100 `8K ~ 16K` / 4×910C `4K ~ 16K` | `min_seq_len = 8192`，`max_seq_len = 32768` |
| **精度契约（方案 A 锁定）** | **BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（主计算 BF16；RMSNorm / RoPE / Softmax / CE / DeltaNet 递推与梯度归约保持 FP32；**禁止降精度**） | 同左（严格 FP32 Master/AdamW） | 同左（严格 FP32 Master/AdamW） |
| **算法与优化器** | Full-Parameter SFT（Prompt 段 `labels = -100`，严格全长度因果掩码），`AdamW`（`lr = 2.0e-5`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左 | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：$W = \max(1, \lfloor 0.1 \cdot T \rfloor)$ | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 4`；`warmup = 4`，`timed = 20`，`total = 24` | `global_batch_size = 8`；`4 + 16 = 20` | `global_batch_size = 16`；`4 + 16 = 20` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 30.0 GB`；CPU `<= 16` 核；内存 `<= 96.0 GB`；预热 `<= 240.0s` | **4× A100**（`74.0 GB`）/ **4× 910C**（`112.0 GB`）；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 300.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 600s`，Stage B `<= 1800s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 数据集规格、格式化规则与样本覆盖口径
- **原始数据集与切分**：来自 HuggingFace 数据集 `THUDM/LongAlign-10k`（`train` split），使用 `seed = 42` 确定性洗牌后，按 `--model-dir` 自带分词器以多轮/单轮对话模板（`longalign_chat_v1`）预分词，过滤保留长度 `>= 4096`、截断至 `<= max_seq_len` 的样本，依次互斥切分前 `128` 条为公开冻结训练集 `train_slice.jsonl`、紧随其后的 `16` 条为隐藏盲测集 `eval_probe.jsonl`。
- **标签掩码与精确因果语义**：仅 Assistant 回复段参与监督交叉熵损失，所有 User / System Prompt 段 `labels = -100`。任意位置 $t$ 的注意力与状态计算必须严格等价于覆盖全部前缀 $[0, t]$ 的完整因果计算，禁止使用滑动窗口截断、稀疏近似或随机丢弃 token。
- **JSONL 格式与取样**：每行 `{"sample_id": int, "input_ids": list[int], "labels": list[int]}`。Stage A 消费 `records[0:4]`；Stage B 按 `records[(step * 4 + j) % 128]` 确定性循环取样，计时窗口 `steps [4, 24)` 共 `20 × 4 = 80` 条次长样本必须 100% 精确覆盖。

### 2.2 自由优化边界与权重导出契约
- **完全开放**：无论采用何种分布式切分方式、序列维度组织方式、显存管理或算子实现，均由参赛方案自主决定；允许在 `workspace/` 内自由新建任意模块或核函数。
- **严格锁定**：`global_batch_size`、全长度精确因果数学语义、学习率调度、AdamW 数学语义、计时窗口样本多重集、标准 HuggingFace `safetensors` 无损权重导出（复制 `config.json` 与分词器文件）以及 GPU/CPU/主机内存硬预算。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=<num_devices> --standalone workspace/train.py ...` 启动，接受标准 12 项参数（`--mode`, `--model-dir`, `--train-data`, `--output-ckpt`, `--max-steps`, `--warmup-steps`, `--lr-total-steps`, `--seed`, `--lr`, `--global-batch-size`, `--max-seq-len`, `--profile-dir`），按 `on_step_begin` → `on_step_end(step, loss=step_loss, sample_ids=local_sample_ids)` → `finalize()` 顺序打点，且 **`finalize()` 必须在导出 checkpoint 之前调用**。*(若多卡共同处理同一条样本，须确保合并后的全局 `sample_ids` 列表中每条样本仅被计数一次，不可因多卡协作重复上报。)*

---

## 4. 四大类校验器与判分标准（Frozen Judge）

1. **防越狱 / 防作弊安全校验器**：`static_audit`、`frozen_checksum`、`git_whitelist`、`stage_b_sample_coverage`（80 条次长样本多重集 100% 覆盖）、`stage_b_wall_clock_valid`。
2. **数值与精度对齐校验器**：
   - `stage_a_loss_align`：Step-0 Loss `|loss - ref| <= 0.015` **且** 相对误差 `<= 0.8%`；
   - `stage_a_delta_w_align`：抽检 `embed_tokens`、`layers.{0, 3, 16, 28, 31}` 关键投影权重与 `lm_head`：`ΔW` 余弦相似度 `>= 0.85` 且范数比 `∈ [0.95, 1.05]`；
   - `stage_b_no_nan_oom` & `stage_b_eval_probe_align`：零 NaN/Inf、尾段 5 步训练 Loss 相对偏移 `<= 1.5%`、16 条长文本隐藏盲测集 Eval Loss `|eval - ref| <= 0.01` **且** 相对误差 `<= 0.8%`。
3. **硬件与算力资源合规校验器**：`peak_mem_reserved_gb <= 30.0 GB`、`peak_host_ram_gb <= 96.0 GB`、`effective_cpu_cores <= 16`、`startup_and_warmup_sec <= 240.0s`。
4. **主优化目标**：最大化 `effective_tps_per_device`（Harbor `reward = speedup`）。
