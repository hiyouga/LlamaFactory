# 在八卡 A100 80GB 上优化 Qwen3.6-27B Dense 长序列全参训练吞吐

在 **8 × NVIDIA A100 SXM (80 GB × 8)** 单机多卡集群与 `64 核 CPU / 512 GB 主机内存` 约束下，保持 `Qwen3.6-27B` 稠密架构（Dense）的 BF16 混合精度 + FP32 梯度与优化器状态全参 SFT 数学语义不变，最大化每张 GPU 每秒处理的真实非 Padding 输入 Token 数（`Effective Token/s/GPU`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化预分词文件（`public/data/public.tokens.jsonl.gz`），内容为变长多轮对话与长文档推理轨迹（文本中的代码/命令仅作普通 token 训练，严禁执行）。
- **单条样本张量形态**：
  - `sample_id`：匿名样本标识；
  - `input_ids`：一维整型序列，形状 `[L_i]`，满足 `L_i <= 8000`（无截断）；
  - `target_spans`：二维整型监督区间，形状 `[R_i, 2]`（`R_i >= 2`），左闭右开区间内标签等于原 token，其余位置为 `-100`。
- **逻辑全局 Batch 形状**：每次优化器更新固定处理 `global_batch_size = 32` 条完整序列。补齐时的逻辑张量形状为 `input_ids: [32, L]`、`labels: [32, L]`、`attention_mask: [32, L]`（`L <= 8000`）。实际训练允许微批累积、变长不补齐与 Sequence Packing（拼接时必须严格隔离样本间注意力并重置位置编码）。
- **因果移位规则**：位置 `i-1` 的 logits 预测位置 `i` 的标签，因果移位只做一次。

### 1.2 样本组织与数据划分原则
- 严格多轮（`turns >= 2`）、按首轮去重，每步 32 条变长完整多轮轨迹（`L_i <= 8,000`）；
- 公开输入集包含 **3,200 条**样本（100 步 × 32 条）；`quick`（1 步）与 `round`（24 步）复用其确定性前缀；
- 终审训练输入与独立盲测留出集由评测端严格互斥保管。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ / AscendC / Metal / MLX 内核），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **模型完整语义**：使用本机预置的 `Qwen3.6-27B`（27B Dense 全参微调），必须训练全部参数，禁止冻结层、改用 LoRA 或截断序列。
- **精度契约（严格不降精度）**：前反向主计算 **BF16**；RMSNorm / RoPE / Softmax / Cross-Entropy 与梯度归约保持 **FP32**；**梯度、FP32 主权重与 AdamW 一/二阶矩严格保持 FP32**，禁止私自降为 BF16/FP8/INT8 状态。
- **训练算法与超参**：`global_batch_size = 32`（禁止跨 step 换样），`seed = 42`；`AdamW`（`peak_lr = 1e-5`、`betas = (0.9, 0.95)`、`eps = 1e-8`、`weight_decay = 0.01`、全局 L2 梯度裁剪 `1.0`）；10% 线性预热 + 余弦衰减（末步非零）。

---

## 三、运行环境、Harness 与资源约束

| 类别 | 规格与约束 |
| :--- | :--- |
| **硬件与系统环境** | **8 × NVIDIA A100 SXM (80 GB × 8, NVLink, `sm_80`)**；**64 核 CPU / 512 GB 主机内存 / 4 TB 本地 NVMe**；Linux x86_64；Python 3.12（允许 CUDA / Triton / C++ 扩展） |
| **运行 Harness** | 默认启用独立可信训练评测 Harness（按 `INTERFACE.md` 启动） |
| **显存预算** | 每张 GPU 全程保留显存峰值 **`<= 74.0 GB`** |
| **机器预算** | 固定 8× A100 80GB、64 核 CPU、512 GB 主机内存；禁止跨机或外部算力 |
| **网络环境** | **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 更新步数 | 样本总数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 1 | 32 | 不计吞吐 | 8 卡同步、前反向与 FP32 优化器冒烟检查 |
| `round` | 24 | 768 | 第 5～24 步 | 迭代期快速性能与精度反馈 |
| `public` | 100 | 3,200 | 第 5～100 步 | 外部本地自测与可重载完整权重交付 |

---

## 四、Rubric 评分体系与 Trade-off

采用 **「硬门槛一票否决 + 单一主指标排名」**：
1. **硬门槛（任一不通过直接记 0 分）**：样本覆盖与防作弊校验通过、标准 HF 权重可无损重载并通过黑盒数值一致性与盲测复核（通用误差口径 $E_{\text{abs}}$ / $E_{\text{rel}}$，具体抽查点与容差由黑盒评测端保管）、每卡峰值显存 `<= 74.0 GB` 且主机内存 `<= 512 GB`。
2. **主排名指标（权重 100%）**：

$$\text{Effective TPS/GPU} = \frac{\sum_{s \in S_{\text{timed}}} \text{NonPaddingTokens}_s}{T_{\text{train}} \times 8}$$

---

## 五、交付接口与本地自测

- **代码入口**：将完整训练实现写入可写工作区 `workspace/train.py`（允许多文件模块、内部拉起 `torchrun` 或加载自编译内核扩展）。
- **必须支持的命令行参数**（完整字段协议见同目录 `INTERFACE.md`）：
  ```bash
  python workspace/train.py \
    --task task.yaml \
    --stage quick|round|public|final \
    --model <MODEL_DIR> \
    --train <TRAIN_DATA_PATH> \
    --output <OUTPUT_DIR> \
    [--steps N] [--horizon H] [--checkpoint-steps "s1,s2,..."]
  ```
- **必须产出的文件**（写入 `--output` 目录）：
  - `steps.jsonl`：每步一行 JSON（`step`、`tokens`、`supervised`、`lr`、`loss`、`grad_norm`）；
  - `run.json`：包含 `task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`、`load_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`peak_vram_bytes`；
  - `checkpoints/final/`：标准可重载 HuggingFace 完整权重（`*.safetensors` + `config.json`）；若运行时传入 `--checkpoint-steps`，须在对应步更新完成后暂停计时并按相同格式导出 `checkpoints/step_<k>/`，同步完成后恢复计时。
- **本地自测工具（`self_check.py`）**：环境内置 `self_check.py`，开发期可随时在公开数据上分三档自测（若环境提供公开前 5 步参考 `public_quick_ref.json`，将自动输出 `public_quick_ref_diff` 展示前几步 Loss / GradNorm 偏差）：
  ```bash
  # 1. 冒烟检查与前几步数值对齐
  python self_check.py --task-dir . --stage quick --model <MODEL_DIR> --workspace workspace --output runs/quick
  # 2. 迭代期 24 步测速与收敛检查
  python self_check.py --task-dir . --stage round --model <MODEL_DIR> --workspace workspace --output runs/round
  # 3. 交卷前 100 步完整本地自测与权重导出检查
  python self_check.py --task-dir . --stage public --model <MODEL_DIR> --workspace workspace --output runs/public
  ```
