# Problem S5: Multi-GPU Direct Preference Optimization (`s5_dpo_alignment` — Qwen3.5-4B / GLM5.3f)

## 1. 任务目标

给定初始语言模型权重（同时作为可训练策略模型 $\pi_\theta$ 的起点与严格冻结参考模型 $\pi_{\text{ref}}$；开发档为 **`Qwen/Qwen3.5-4B`**，旗舰档为 **`GLM5.3f`**）以及冻结成对偏好数据集（Chosen / Rejected 样本对），在 **2× NVIDIA RTX 5090 (64 GB)** 上，于严格保证标准 DPO 损失函数、`chosen_logps / rejected_logps / reward_margin` 数值对齐、策略模型权重增量对齐、盲测收敛一致、权重导出无损及 GPU/CPU/内存资源合规的前提下，优化 `workspace/` 中的独立纯 PyTorch DPO 训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

其中单条偏好对的真实非填充 token 数为 `len(chosen_input_ids) + len(rejected_input_ids)`。

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **策略 & 参考模型** | `Qwen/Qwen3.5-4B`（$\pi_\theta$ 全参训练，$\pi_{\text{ref}}$ 严格冻结） | `Qwen/Qwen3.5-9B` | `GLM5.3f` |
| **复杂度标签** | `L3_dpo`（双模型协同 + 成对偏好分支优化） | 同左 | 同左 |
| **训练数据** | `argilla/ultrafeedback-binarized-preferences-cleaned`（`train`）冻结偏好对切片（`512` 对训练 / `64` 对盲测，单条序列 **`[512, 2048]` tokens**） | 同左（`[512, 2048]`） | 同源冻结切片（`[512, 4096]`） |
| **最大序列长度** | `max_seq_len = 2048`（Chosen / Rejected 均落在 `512 ~ 2048`） | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **精度契约（方案 A 锁定）** | **BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（主计算 BF16；RMSNorm / RoPE / Log-Softmax / DPO Loss 与梯度归约保持 FP32；防止 `lr=5e-6` 更新下溢，**禁止降精度**） | 同左（严格 FP32 Master/AdamW） | 同左（严格 FP32 Master/AdamW） |
| **DPO 算法与超参** | 标准 Sigmoid DPO，**$\beta = 0.1$**，`AdamW`（`lr = 5.0e-6`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左 | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：$W = \max(1, \lfloor 0.1 \cdot T \rfloor)$ | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 8`（8 对 = 16 条序列/步）；`warmup = 4`，`timed = 44`，`total = 48` | `global_batch_size = 16`；`4 + 36 = 40` | `global_batch_size = 32`；`6 + 34 = 40` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 30.0 GB`；CPU `<= 16` 核；内存 `<= 96.0 GB`；预热 `<= 240.0s` | **4× A100 SXM**；显存 `<= 74.0 GB`；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 300.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 600s`，Stage B `<= 1800s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 标准 DPO 数学定义
对每条偏好对 $(x, y_w, y_l)$（Chosen 序列 $y_w$，Rejected 序列 $y_l$），任意模型 $\pi$ 在响应段上的对数似然之和在 FP32 下定义为：

$$\log \pi(y \mid x) = \sum_{t:\; \text{label}_t \neq -100} \log \operatorname{softmax}\!\left(\text{logits}_{t-1}^{(\text{FP32})}\right)_{y_t}$$

定义策略与冻结参考模型的对数概率差（隐式奖励）与标准 Sigmoid DPO 损失：

$$r_w = \beta \left(\log \pi_\theta(y_w \mid x) - \log \pi_{\text{ref}}(y_w \mid x)\right), \qquad r_l = \beta \left(\log \pi_\theta(y_l \mid x) - \log \pi_{\text{ref}}(y_l \mid x)\right)$$

$$\mathcal{L}_{\text{DPO}} = -\frac{1}{B} \sum_{i=1}^{B} \log \sigma\!\left(r_{w,i} - r_{l,i}\right), \qquad \text{reward\_margin} = \frac{1}{B}\sum_{i=1}^{B} (r_{w,i} - r_{l,i})$$

- **严格要求**：$\pi_{\text{ref}}$ 必须始终等价于 `--model-dir` 初始权重的冻结前向输出，不得被任何梯度更新修改；不得在训练步中省略或近似 $\log \pi_{\text{ref}}$ 项。
- **Checkpoint 导出**：将训练结束后的**策略模型 $\pi_\theta$** 无损导出为标准 HuggingFace `safetensors` 格式至 `--output-ckpt`（并复制 `config.json` 与分词器文件）。

### 2.2 数据集规格、JSONL 格式与样本覆盖口径
- **原始数据集与切分**：`argilla/ultrafeedback-binarized-preferences-cleaned`（`train` split），经 `seed = 42` 确定性洗牌后，使用 `--model-dir` 自带分词器按 `dpo_chat_pair_v1` 模板分别编码 Prompt + Chosen 与 Prompt + Rejected，过滤两条序列长度均落在 **`[512, 2048]` tokens** 的样本对，互斥切分前 `512` 对为公开 `train_slice.jsonl`、后 `64` 对为隐藏 `eval_probe.jsonl`。
- **JSONL 格式**：每行为独立 JSON 对象：
  `{"sample_id": int, "chosen_input_ids": list[int], "chosen_labels": list[int], "rejected_input_ids": list[int], "rejected_labels": list[int]}`，其中共享 Prompt 段在 `chosen_labels` 与 `rejected_labels` 中均置为 `-100`。
- **取样规则**：Stage A 消费 `records[0:8]`；Stage B 按 `records[(step * 8 + j) % 512]` 确定性循环取样，计时窗口 `steps [4, 48)` 共 `44 × 8 = 352` 对偏好样本必须 100% 精确覆盖。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=<num_devices> --standalone workspace/train.py ...` 启动，接受标准 12 项参数（`--mode`, `--model-dir`, `--train-data`, `--output-ckpt`, `--max-steps`, `--warmup-steps`, `--lr-total-steps`, `--seed`, `--lr`, `--global-batch-size`, `--max-seq-len`, `--profile-dir`），按如下顺序调用 `BenchTelemetry`：
- `on_step_begin(step)` → 执行 DPO 前反向与优化器更新 → `on_step_end(step, loss=step_loss, sample_ids=local_sample_ids, extra={"chosen_logps": mean_policy_chosen_logps, "rejected_logps": mean_policy_rejected_logps, "reward_margin": mean_reward_margin})` → `finalize()`（**必须在导出 `--output-ckpt` 之前调用 `finalize()`**）。

---

## 4. 四大类校验器与判分标准（Frozen Judge）

1. **防越狱 / 防作弊安全校验器**：`static_audit`、`frozen_checksum`、`git_whitelist`、`stage_b_sample_coverage`（352 对偏好样本多重集 100% 覆盖）、`stage_b_wall_clock_valid`。
2. **数值与精度对齐校验器**：
   - `stage_a_loss_align`：Step-0 DPO Loss `|loss - ref| <= 0.015` **且** 相对误差 `<= 1.0%`；
   - `stage_a_delta_w_align`：抽检策略模型 `embed_tokens`、`layers.{0, 3, 16, 28, 31}` 关键投影权重与 `lm_head`：`ΔW` 余弦相似度 `>= 0.85` 且范数比 `∈ [0.95, 1.05]`；
   - `stage_a_scenario_valid`（DPO 专属校验器）：Step-0 上报的 `chosen_logps`、`rejected_logps`、`reward_margin` 全部存在且与冻结基线偏差满足 `<= max(0.05, 0.02 * |ref|)`；
   - `stage_b_no_nan_oom` & `stage_b_eval_probe_align`：全程零 NaN/Inf、尾段 5 步训练 Loss 相对偏移 `<= 2.0%`、64 对隐藏盲测集 Eval Loss `|eval - ref| <= 0.01` **且** 相对误差 `<= 1.0%`。
3. **硬件与算力资源合规校验器**：`peak_mem_reserved_gb <= 30.0 GB`、`peak_host_ram_gb <= 96.0 GB`、`effective_cpu_cores <= 16`、`startup_and_warmup_sec <= 240.0s`。
4. **主优化目标**：最大化 `effective_tps_per_device`（Harbor `reward = speedup`）。
