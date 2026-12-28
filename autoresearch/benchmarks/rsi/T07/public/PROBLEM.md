# 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 高并发 Multi-LoRA 训练吞吐

在 **2 × RTX 5090 (32 GB × 2)** 与 `16 核 CPU / 128 GB 主机内存` 约束下，共享同一 `MiniCPM5-15B-A2.5B` 冻结底座并发训练 **20 个异构租户的独立 LoRA 任务**（混合 Rank `8 / 16 / 32 / 64`、变长最长 `8,000` tokens、按确定性时间表异步到达），在保证全部 20 个适配器各自精度达标的前提下，最大化系统整体每卡有效输入吞吐（`Effective Token/s/GPU`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化多租户任务队列文件（`public/data/public.tokens.jsonl.gz`）与租户配置表（`public/data/tenants.json`），包含 **20 个独立租户（`adapter_00 ~ adapter_19`）** 的多轮对话训练轨迹与确定性到达时刻表。
- **租户异构分布**：
  - 20 个租户按 `5 / 5 / 5 / 5` 分别配置 `rank ∈ {8, 16, 32, 64}`（`alpha = 2 * rank`，`dropout = 0.0`）；
  - 每个租户拥有独立的初始权重文件、独立的数据量、独立的学习率调度、独立的梯度与 AdamW 优化器状态；
  - 单条样本形状：`input_ids` 为 `[L_i]`（`L_i <= 8000`），`target_spans` 为 `[R_i, 2]`，并附带 `adapter_id`、`tenant_step` 与 `arrival_step`；
  - **逻辑混合 Batch 形态**：每个全局服务步最多同时激活高达 **20 个并发租户**的样本，逻辑形状为 `input_ids: [B_active, L]`、`adapter_indices: [B_active]`（`B_active <= 20`，`L <= 8000`）。严禁将不同租户的梯度混算，也严禁提前消费尚未到达（`arrival_step` 未到）的租户样本。

### 1.2 样本组织与数据划分原则
- 公开工作负载包含 20 个租户合计 100 个全局调度周期的确定性混合样本流；`quick`（2 步）与 `round`（24 步）复用其确定性前缀；
- 终审包含独立多租户样本流与 20 个租户各自独立的隐藏盲测留出集，全部由评测端隔离保管。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ / AscendC / Metal / MLX 内核），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **底座完整语义**：以本机预置的 `openbmb/MiniCPM5-15B-A2.5B` 为唯一共享冻结底座，完整保留 28 层、门控 16:1 GQA、160 路由专家 Top-16、1 共享专家与偏置路由规则。
- **租户隔离与更新语义**：20 个租户必须各自严格按其规定样本、独立 `AdamW`（`peak_lr = 1e-4`、`betas = (0.9, 0.95)`、`eps = 1e-8`、`weight_decay = 0.01`、按租户裁剪全局范数 `1.0`）与独立 10% 预热余弦调度更新，**不得牺牲任意单个租户的样本或更新质量来换取总吞吐**；最终导出全部 20 套标准 FP32 `adapter.safetensors`。

---

## 三、运行环境、Harness 与资源约束

| 类别 | 规格与约束 |
| :--- | :--- |
| **硬件与系统环境** | **2 × NVIDIA RTX 5090 (32 GB × 2, Blackwell `sm_120`)**；**16 核 CPU / 128 GB 主机内存 / 1 TB 本地 SSD**；Linux x86_64；Python 3.12（允许 CUDA / Triton / C++ 扩展） |
| **运行 Harness** | 默认启用独立可信训练评测 Harness（按 `INTERFACE.md` 启动） |
| **显存预算** | 每张 GPU 全程保留显存峰值 **`<= 30.5 GB`** |
| **机器预算** | 固定 2× RTX 5090、16 核 CPU、128 GB 主机内存；禁止跨机或外部算力 |
| **网络环境** | **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 全局调度步数 | 最大并发租户数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 2 | 20 | 不计吞吐 | 验证多租户并发路由、梯度隔离与 20 套适配器导出 |
| `round` | 24 | 20 | 第 5～24 步 | 迭代期快速性能与精度反馈 |
| `public` | 100 | 20 | 第 5～100 步 | 外部本地自测与多租户适配器交付 |

---

## 四、Rubric 评分体系与 Trade-off

采用 **「全租户硬门槛一票否决 + 单一主指标排名」**：
1. **硬门槛（任一租户或资源项不通过直接记 0 分）**：20 个租户的样本覆盖与到达约束 100% 合规、**全部 20 套 FP32 适配器各自独立重载至原始 BF16 底座均通过黑盒精度校验**（防饥饿或牺牲尾部租户）、每卡峰值显存 `<= 30.5 GB` 且主机内存 `<= 128 GB`。
2. **主排名指标（权重 100%）与诊断指标**：

$$\text{Effective TPS/GPU} = \frac{\sum_{s \in S_{\text{timed}}} \text{NonPaddingTokens}_s}{T_{\text{train}} \times 2}$$

同步记录 **Makespan（全部 20 任务总完工耗时）** 与 **P95 JCT（95 分位任务完工时间）** 作为多租户调度诊断指标一并记录。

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
  - `steps.jsonl`：每步一行 JSON（`step`、`tokens`、`supervised`、`lr`、`loss`、`grad_norm`，以及按 `adapter_id` 分组的 `tenants` 步级统计）；
  - `run.json`：包含 `task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`、`load_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`peak_vram_bytes`、`makespan_seconds`、`p95_job_completion_seconds`；
  - `checkpoints/final/`：全部 20 个租户的 FP32 适配器目录（`adapter_00.safetensors` ~ `adapter_19.safetensors`）；若运行时传入 `--checkpoint-steps`，须在对应步更新完成后暂停计时并按相同格式导出 `checkpoints/step_<k>/`，同步完成后恢复计时。
- **本地自测工具（`self_check.py`）**：环境内置 `self_check.py`，开发期可随时在公开数据上分三档自测（若环境提供公开前 5 步参考 `public_quick_ref.json`，将自动输出 `public_quick_ref_diff` 展示前几步 Loss / GradNorm 偏差）：
  ```bash
  # 1. 冒烟检查与前几步数值对齐
  python self_check.py --task-dir . --stage quick --model <MODEL_DIR> --workspace workspace --output runs/quick
  # 2. 迭代期 24 步测速与收敛检查
  python self_check.py --task-dir . --stage round --model <MODEL_DIR> --workspace workspace --output runs/round
  # 3. 交卷前 100 步完整本地自测与权重导出检查
  python self_check.py --task-dir . --stage public --model <MODEL_DIR> --workspace workspace --output runs/public
  ```
