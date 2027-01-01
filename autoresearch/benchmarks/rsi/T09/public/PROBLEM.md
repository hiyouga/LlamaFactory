# 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 在线拒绝采样 LoRA 训练吞吐

在 **2 × NVIDIA RTX 5090（每卡 32 GB）** 上，在严格保证在线采样分布真实性、验证过滤一致性、FP32 LoRA 更新等价性及显存/内存合规的前提下，优化 `MiniCPM5-15B-A2.5B` 在线迭代拒绝采样（Online Rejection Sampling Fine-Tuning）闭环，最大化单卡每秒处理的真实有效总 Token 数（`Effective Token/s/GPU`）。

---

## 一、输入数据形态与任务边界

- **数据交付方式**：仅提供本地只读挂载的匿名化预分词题目切片（`data/public.prompts.jsonl.gz`）与每轮清单（`data/public.jsonl`），每条样本包含已按官方对话模板处理好的推理题 `prompt_ids`（`enable_thinking = false`）及标准参考答案 `answer`（仅供随题固化的确定性验证器 `verifier.py` 在筛选阶段使用，**严禁在生成阶段泄露或直接拷贝参考答案**）。
- **单轮逻辑张量形态**：
  - 每轮固定消费 `prompts_per_round = 8` 道题（`prompt_ids` 形状 `[L_p]`，`L_p <= 1024`）；
  - 使用**当前轮次的底座 + LoRA 权重**对每道题独立采样 `samples_per_prompt = 4` 条候选解答（共 `32` 条 rollout，单条回复上限 `max_new_tokens = 1536`，总长度 `L_p + L_g <= 8000`）；
  - 通过随题提供的确定性验证器 `verifier.py` 逐条校验，每道题按生成槽位顺序 `k = 0..3` 最多保留 `max_accept_per_prompt = 2` 条通过校验的轨迹（单轮最多 `16` 条通过轨迹）；
  - 监督微调仅对通过轨迹的回复段（含结束符）计算交叉熵损失，提示词段标签为 `-100`，因果移位仅做一次。
- **数据划分**：公开切片共 **8 轮（64 道题）**；`round`（8 轮）使用完整公开切片，`quick`（1 轮 = 8 题 = 32 条采样）复用第 1 轮前缀。终审题目集与留出验证集由评测端严格隔离保管。

---

## 二、允许优化方向与严格锁定红线

### 2.1 允许优化的方向（完全开放）
- 除「2.2 严格锁定」红线外，一切数学等价的推理采样引擎、训练引擎、多卡并行策略、算子与显存调度优化均完全开放，不限定框架或实现路线。

### 2.2 严格锁定（禁止修改）
- **底座与精度语义**：以本机预置 `openbmb/MiniCPM5-15B-A2.5B` 为唯一冻结 BF16 底座（完整保留 28 层、门控 16:1 GQA、160 路由专家 Top-16、1 共享专家及偏置路由）；禁止对冻结底座做低比特量化、减层、剪枝专家、替换小草稿模型或截断上下文。RMSNorm、RoPE、Router、Softmax、Cross-Entropy 与梯度归约保持 FP32 内部计算。
- **在线采样协议**：必须基于**当前实时更新后的 LoRA 权重**执行真实自回归采样：`do_sample = true`、`temperature = 0.7`、`top_p = 0.95`、`max_new_tokens = 1536`、`eos_token_ids = [1, 130073]`、`samples_per_prompt = 4`、`max_accept_per_prompt = 2`；严禁使用参考答案拼接回复、篡改温度/截断生成、或跳过权重同步直接复用旧权重。
- **LoRA 适配器与初始化契约**：仅训练全部 28 层 `self_attn.{q_proj, k_proj, v_proj, o_proj}`（共 112 个模块、224 个张量、**`9,404,416`** 个可训练参数），`rank = 16`、`alpha = 32`、`dropout = 0.0`；每次独立运行必须从 `data/init.safetensors` 起步；导出时无损保存标准 224 键 **FP32 `adapter.safetensors`**。
- **优化器与学习率调度**：每轮在通过验证器过滤的轨迹上执行 1 次精确 `AdamW` 更新（`peak_lr = 1e-5`、`betas = (0.9, 0.95)`、`eps = 1e-8`、`weight_decay = 0.01` 仅作用于可训练矩阵、FP32 梯度/主权重/优化器状态、全局 L2 裁剪 `1.0`，Loss 为本轮全部通过轨迹监督 token 的全局平均交叉熵；若极端情况下本轮 0 条通过则跳过更新并记 `loss = 0.0, grad_norm = 0.0`）。学习率按轮次周期 $H$ 采用线性预热（前 $W = \max(1, \lfloor H/10 \rfloor)$ 轮乘 $s/W$）加余弦衰减（末轮非零）；公开阶段 $H = 8$。

---

## 三、硬件环境与资源约束

| 类别 | 规格与硬约束 |
| :--- | :--- |
| **加速卡与主机** | **2 × NVIDIA RTX 5090 (32 GB × 2, `sm_120`)** · 16 核 CPU · 128 GB 主机内存 · 1 TB 本地 SSD |
| **软件环境** | Ubuntu 24.04 · Python 3.12（允许 PyTorch / CUDA / Triton / C++ 等扩展） |
| **显存与内存红线** | 单卡峰值保留显存 **`<= 30.5 GB`** · 主机峰值常驻内存 **`<= 128 GB`** · CPU 使用不超过 16 核 |
| **算力与网络** | 禁止调用本机双卡以外的任何远程算力 · **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 迭代轮数 | 题目数 / 采样数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 1 | 8 题 / 32 条采样 | 不计吞吐 | 单轮采样、验证过滤、LoRA 更新链路冒烟 |
| `round` | 8 | 64 题 / 256 条采样 | 第 3～8 轮（前 2 轮预热） | 迭代期测速、显存与适配器导出自测 |

---

## 四、评分规则

采用 **「硬门槛一票否决 + 单一主指标排名」**：

1. **硬门槛（任一不通过即记 `0.0` 分）**：
   - **采样与验证完整性**：`rollouts.jsonl` 与清单 100% 匹配，评测端重跑 `verifier.py` 零偏差，通过率达标，无 NaN/Inf；
   - **防作弊与同策略真实性**：平均生成长度处于合法区间（禁止人为截断或禁停刷长度），评测端在未改动 BF16 底座上独立复算通过轨迹的 NLL 以验证其为真实同策略采样；
   - **隐藏留出集黑盒复测**：导出标准 FP32 适配器在未改动 BF16 底座上通过隐藏留出集 Loss 与 Pass@1 复核；
   - **资源与计时合规**：显存、主机内存、CPU 及外部墙钟校验全部达标。
2. **主排名指标（通过全部硬门槛后权重 100%）**：

$$\text{Effective TPS/GPU} = \frac{\sum_{s \in S_{\text{timed}}} (\text{RolloutPromptTokens}_s + \text{RolloutGenTokens}_s + \text{AcceptedSFTTokens}_s)}{T_{\text{rft}} \times 2}$$

前 `skip_timing` 轮不计入吞吐；计时窗口包含采样预填充、自回归解码、验证过滤、通过轨迹 SFT 前反向、优化器更新及权重同步；检查点导出期间暂停计时。

---

## 五、交付方式、CLI 接口与本地自测

你的**唯一交付物**是修改并提交 `workspace/` 目录下的训练代码（入口 `workspace/train.py`）。`steps.jsonl`、`rollouts.jsonl`、`run.json` 与 `checkpoints/` 是评测脚本调用 `workspace/train.py` 时按 `--output` 写出的运行产物，无需随代码手动提交。

- **标准入口命令**（详见 `INTERFACE.md`）：
  ```bash
  python workspace/train.py --task task.yaml --stage round \
      --model <MODEL_DIR> --train data/public.prompts.jsonl.gz \
      --lora-init data/init.safetensors --output <RUN_DIR>
  ```
- **每轮写出文件（写入 `--output`）**：
  - `steps.jsonl`：每轮一行 JSON（`step`、`prompts`、`rollouts`、`accepted`、`pass_rate`、`rollout_prompt_tokens`、`rollout_gen_tokens`、`sft_tokens`、`tokens`、`supervised`、`mean_gen_tokens`、`lr`、`loss`、`grad_norm`）；
  - `rollouts.jsonl`：每条采样一行 JSON（`step`、`sample_id`、`k`、`prompt_tokens`、`gen_tokens`、`passed`、`accepted`、`extracted`、`response_ids`）；
  - `run.json`：含 `task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`、`load_seconds`、`checkpoint_export_seconds`、`peak_vram_bytes`、`peak_rss_bytes`；
  - `checkpoints/final/adapter.safetensors`（`round` 及终审阶段写出；若传入 `--checkpoint-steps`，须在对应轮次更新后暂停计时并导出 `checkpoints/step_<k>/adapter.safetensors`）。
- **本地自测工具**：
  ```bash
  python self_check.py --task task.yaml --stage quick --model <MODEL_DIR> --train-cmd "python workspace/train.py"
  python self_check.py --task task.yaml --stage round --model <MODEL_DIR> --train-cmd "python workspace/train.py"
  ```
