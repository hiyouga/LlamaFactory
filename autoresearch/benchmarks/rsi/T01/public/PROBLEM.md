# 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 多轮 Agent 轨迹全参训练吞吐

在 `2 × RTX 5090 (32 GB × 2)` 与 `16 核 CPU / 128 GB 主机内存` 约束下，保持 `MiniCPM5-15B-A2.5B` 的 BF16 全参多轮对话 SFT 数学语义不变，最大化每张 GPU 每秒处理的真实非 Padding 输入 Token 数（`Effective Token/s/GPU`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化预分词文件（`public/data/public.tokens.jsonl.gz`），内容为已按固定官方对话模板与分词器处理好的多轮用户-助手交互轨迹（训练文本中若出现代码或命令，仅作为普通文本 token 参与语言建模，严禁执行）。
- **单条样本张量形态**：
  - `sample_id`：匿名样本标识；
  - `input_ids`：一维整型序列，形状 `[L_i]`，满足 `L_i <= 4000`（无截断）；
  - `target_spans`：二维整型监督区间，形状 `[R_i, 2]`（`R_i >= 2` 为助手回复轮数），左闭右开区间内标签等于原 token（仅覆盖各轮助手回复正文、模板思考标记及助手结束符），其余位置（含用户消息、角色头、轮间换行、padding）标签均为 `-100`。
- **逻辑全局 Batch 形状**：每次优化器更新固定处理 `global_batch_size = 16` 条完整对话。按最大长度补齐时的逻辑张量形状为 `input_ids: [16, L]`、`labels: [16, L]`、`attention_mask: [16, L]`（`L <= 4000`）。实际训练允许微批梯度累积、变长不补齐或 Sequence Packing，无须分配物理补齐张量（拼接时必须隔离样本间注意力并重置位置编码）。
- **因果移位规则**：位置 `i-1` 的 logits 预测位置 `i` 的标签，因果移位只做一次。

### 1.2 样本组织与数据划分原则
- 每条样本均为严格交替、至少 2 轮完整对话（`turns >= 2`）的多轮轨迹，按首轮语义去重，每步 16 条样本覆盖多档变长轨迹（`L_i <= 4,000`）；
- 公开输入集包含 **1,600 条**样本（100 步 × 16 条）；`quick` 与 `round` 模式复用其确定性前缀（1 步 = 16 条；24 步 = 384 条、共 `1,179,079` 输入 token）；
- 终审训练输入与独立盲测留出集由评测端严格互斥保管，与公开集零交集。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ / AscendC / Metal / MLX 内核），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **模型完整语义**：使用本机预置的 `openbmb/MiniCPM5-15B-A2.5B`（约 15.0B 总参数 / 2.5B 激活参数，28 层含 1 层 Dense + 27 层 160 路由专家 Top-16 + 1 共享专家，门控 16:1 GQA，无辅助损失偏置路由）。必须全参数训练（词嵌入、注意力、归一化、路由器、共享与路由专家、输出头），禁止冻结层、改用适配器、减少专家、丢弃 token 或新增辅助损失。
- **精度契约**：权重、主干激活、持久梯度与 AdamW 一/二阶矩按 **BF16** 存储（不保留 FP32 主权重）；归一化、归约、路由门控、交叉熵与单次更新内部计算保持 FP32，并遵循模型自带高精度缓冲区（如 `e_score_correction_bias`）。禁止自行降为 FP8 / INT8 / INT4 等更低精度。
- **训练算法与超参**：`global_batch_size = 16`（禁止跨 step 换样），`seed = 42` 每次从原始权重独立启动；`AdamW`（`peak_lr = 1e-5`、`betas = (0.9, 0.95)`、`eps = 1e-8`、仅对二维及以上可训练矩阵施加 `weight_decay = 0.01`、裁剪前全局 L2 梯度范数上限 `1.0`）；Loss 为全步所有监督 token 的全局平均交叉熵（微批与多卡共用同一全局分母）。
- **学习率调度**：设总周期步数为 $H$，预热步数 $W = H / 10$，1-indexed 步号 $s$：前 $W$ 步乘以 $s / W$，此后乘以 $\frac{1}{2}(1 + \cos(\pi \cdot \frac{s - W - 1}{H - W}))$（末步非零）。`quick` 与 `round` 沿用 `public` 的 $H = 100$ 曲线。

---

## 三、运行环境、Harness 与资源约束

| 类别 | 规格与约束 |
| :--- | :--- |
| **硬件与系统环境** | **2 × NVIDIA RTX 5090 (32 GB × 2)**；**16 核 CPU / 128 GB 主机内存 / 1 TB 本地 SSD**；Linux x86_64；Python（允许编译 CUDA / Triton / C++ 扩展） |
| **运行 Harness** | 默认启用独立可信训练评测 Harness（按 `INTERFACE.md` 启动） |
| **显存预算** | 每张 GPU 全程保留显存峰值不得超过单卡配额（物理 32 GB 不 OOM；参考红线 `<= 30.5 GB / 卡`） |
| **机器预算** | 固定 2× RTX 5090、16 核 CPU、128 GB 主机内存、1 TB 本地磁盘；禁止跨机或外部算力 |
| **网络环境** | **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 更新步数 | 样本总数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 1 | 16 | 不计吞吐 | 双卡同步、前反向与优化器冒烟检查 |
| `round` | 24 | 384 | 第 5～24 步（前 4 步预热） | 迭代期快速性能与精度反馈 |
| `public` | 100 | 1,600 | 第 5～100 步 | 外部本地自测与可重载完整权重交付 |

---

## 四、Rubric 评分体系与 Trade-off

本题采用 **「硬门槛一票否决 + 单一主指标排名」** 的 Trade-off 策略（不做精度与速度加权折衷）：

1. **硬门槛（任一不达标，本次成绩直接无效 / 记 0 分）**：
   - **完整性与防作弊**：样本覆盖 100% 匹配清单、零 NaN/Inf、导出的标准 HF 权重可由独立评测进程无损重载、无越权或作弊行为；
   - **精度门槛**：必须通过评测端独立执行的训练数值一致性校验（通用误差口径 $E_{\text{abs}} = |x_{\text{cand}} - x_{\text{ref}}|$、$E_{\text{rel}} = \frac{|x_{\text{cand}} - x_{\text{ref}}|}{\max(|x_{\text{ref}}|, 10^{-8})}$）及权重重载盲测复核；具体抽查位置、隐藏留出数据与精确判定阈值由黑盒评测端保管；
   - **显存 / 内存门槛**：每张 GPU 峰值显存 $M_{\text{peak}} = \max_{i, t} M_i(t)$ 与主机峰值内存均在预算配额内；
   - **运行合规门槛**：在评测端内部运行约束内正常完成。
2. **主排名指标（通过全部硬门槛后权重 100%）**：

$$\text{Effective TPS/GPU} = \frac{\sum_{s \in S_{\text{timed}}} \text{NonPaddingTokens}_s}{T_{\text{train}} \times 2}$$

其中分子为计分窗口内所有真实样本的非 Padding 输入 token 总数（含用户上下文与助手回复，不含 padding），$T_{\text{train}}$ 为评测端独立测量的同步训练墙钟秒数（含取数、计算、通信、卸载与参数更新，不含模型加载、独立快照导出与最终落盘）。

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
