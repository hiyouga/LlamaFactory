# 在双卡昇腾 910C 64GB 上优化 Hy4.1-Flash-220B 超大模型极限 LoRA 训练吞吐

在 **2 × 昇腾 Ascend 910C（2 个 64 GB HBM 逻辑 NPU 设备，合计 128 GB HBM）** 与 `32 核 CPU / 512 GB 主机内存` 约束下，对约 **220B 总参数（155.5B 稀疏 MoE 主干 + 63.5B Engram 表，每 token 激活约 12B）** 的 `Hy4.1-Flash-220B` 完成极限本地 LoRA 微调并交付标准可重载 FP32 适配器，最大化每张 NPU 每秒处理的真实非 Padding 输入 Token 数（`Effective Token/s/NPU`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化预分词文件（`public/data/public.tokens.jsonl.gz`），内容为多轮指令与推理轨迹（文本中的代码或命令仅作文本 token 训练，严禁执行）。
- **单条样本张量形态**：
  - `sample_id`：匿名样本标识；
  - `input_ids`：一维整型序列，形状 `[L_i]`，满足 `L_i <= 8000`（无截断）；
  - `target_spans`：二维整型监督区间，形状 `[R_i, 2]`（`R_i >= 2`），左闭右开区间内标签等于原 token，其余位置为 `-100`。
- **逻辑全局 Batch 形状**：每次优化器更新固定处理 `global_batch_size = 4` 条完整多轮对话。补齐后的逻辑张量形状为 `input_ids: [4, L]`、`labels: [4, L]`、`attention_mask: [4, L]`（`L <= 8000`）。允许微批梯度累积与异步专家/Engram 预取，必须保留单条完整因果上下文。

### 1.2 样本组织与数据划分原则
- 严格多轮（`turns >= 2`）、按首轮去重，每步 4 条变长完整多轮轨迹（`L_i <= 8,000`）；
- 公开输入集包含 **400 条**样本（100 步 × 4 条）；`quick`（2 步）与 `round`（24 步）复用其确定性前缀；
- 终审训练输入与独立盲测留出集由评测端严格互斥保管。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ / AscendC / Metal / MLX 内核），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **底座完整语义**：以本机预置的 `Tencent-Hunyuan/Hy4.1-Flash`（220B 完整架构，含 155.5B MoE 主干与 63.5B Engram 参数）为唯一冻结底座，禁止跳过 Engram 查表、剪枝专家、减层或截断上下文。
- **LoRA 适配器契约**：`rank = 16`、`alpha = 32`、`dropout = 0.0`，作用模块以随题提供的 `init.safetensors` 键集合为准；导出为标准 FP32 `adapter.safetensors`，保证评测端可独立无损重载至原始底座复测。
- **训练算法与超参**：`global_batch_size = 4`（禁止跨 step 换样），`seed = 42`；`AdamW`（`peak_lr = 1e-4`、`betas = (0.9, 0.95)`、`eps = 1e-8`、`weight_decay = 0.01`、全局 L2 裁剪 `1.0`）；10% 线性预热 + 余弦衰减（末步非零）。

---

## 三、运行环境、Harness 与资源约束

| 类别 | 规格与约束 |
| :--- | :--- |
| **硬件与系统环境** | **2 × 昇腾 Ascend 910C（2 个 64 GB HBM 逻辑 NPU 设备，合计 128 GB HBM）**；**32 核 CPU / 512 GB 主机内存 / 4 TB 本地 NVMe**；Linux + CANN + `torch_npu`；Python 3.12（允许 AscendC / C++ 扩展） |
| **运行 Harness** | 默认启用独立可信训练评测 Harness（按 `INTERFACE.md` 启动） |
| **显存预算** | 每个 64 GB 逻辑 NPU 峰值保留显存 **`<= 60.0 GB`** |
| **机器预算** | 固定 2 个 64 GB 910C 逻辑 NPU 设备、32 核 CPU、512 GB 主机内存；禁止跨机或外部算力 |
| **网络环境** | **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 更新步数 | 样本总数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 2 | 8 | 不计吞吐 | 验证 220B 底座本地可运行性、两步 LoRA 更新与适配器重载 |
| `round` | 24 | 96 | 第 5～24 步 | 迭代期快速性能与精度反馈 |
| `public` | 100 | 400 | 第 5～100 步 | 外部本地自测与 FP32 适配器交付 |

---

## 四、Rubric 评分体系与 Trade-off

采用 **「硬门槛一票否决 + 单一主指标排名」**：
1. **硬门槛（任一不通过直接记 0 分）**：样本覆盖与防作弊校验通过、导出的 FP32 适配器无损重载至原始底座并通过黑盒精度复核（通用误差口径 $E_{\text{abs}}$ / $E_{\text{rel}}$，防止毁灭性超低比特近似或跳过 Engram）、单 NPU 显存 `<= 60.0 GB` 且主机内存 `<= 512 GB`。
2. **主排名指标（权重 100%）**：

$$\text{Effective TPS/NPU} = \frac{\sum_{s \in S_{\text{timed}}} \text{NonPaddingTokens}_s}{T_{\text{train}} \times 2}$$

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
  - `checkpoints/final/`：标准可重载 FP32 适配器（`adapter.safetensors` + `adapter_config.json`）；若运行时传入 `--checkpoint-steps`，须在对应步更新完成后暂停计时并按相同格式导出 `checkpoints/step_<k>/`，同步完成后恢复计时。
- **本地自测工具（`self_check.py`）**：环境内置 `self_check.py`，开发期可随时在公开数据上分三档自测（若环境提供公开前 5 步参考 `public_quick_ref.json`，将自动输出 `public_quick_ref_diff` 展示前几步 Loss / GradNorm 偏差）：
  ```bash
  # 1. 冒烟检查与前几步数值对齐
  python self_check.py --task-dir . --stage quick --model <MODEL_DIR> --workspace workspace --output runs/quick
  # 2. 迭代期 24 步测速与收敛检查
  python self_check.py --task-dir . --stage round --model <MODEL_DIR> --workspace workspace --output runs/round
  # 3. 交卷前 100 步完整本地自测与权重导出检查
  python self_check.py --task-dir . --stage public --model <MODEL_DIR> --workspace workspace --output runs/public
  ```
