# 在单台 16GB Mac M4 上优化 MiniCPM5-15B-A2.5B 长对话 LoRA 训练吞吐

在单台 **Apple M4（16 GB 统一内存）** 上，冻结 `MiniCPM5-15B-A2.5B` 底座并保留完整长上下文因果语义，交付标准可重载 FP32 LoRA 适配器，最大化整台 Mac 每秒处理的真实非 Padding 输入 Token 数（`Effective Token/s/Mac`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化预分词文件（`public/data/public.tokens.jsonl.gz`），内容为已按固定官方对话模板与分词器处理好的长程多轮交互轨迹（文本中若出现代码或命令，仅作为普通文本 token 参与训练，严禁执行）。
- **单条样本张量形态**：
  - `sample_id`：匿名样本标识；
  - `input_ids`：一维整型序列，形状 `[L_i]`，满足 `L_i <= 8000`（无截断）；
  - `target_spans`：二维整型监督区间，形状 `[R_i, 2]`（`R_i >= 2` 为助手回复轮数），左闭右开区间内标签等于原 token（仅覆盖助手回复正文、模板思考标记及助手结束符），其余位置均为 `-100`。
- **逻辑全局 Batch 形状**：每次优化器更新固定处理 `global_batch_size = 2` 条完整长对话（单条最大长度 `8,000` tokens）。按最大长度补齐时的逻辑张量形状为 `input_ids: [2, L]`、`labels: [2, L]`、`attention_mask: [2, L]`（`L <= 8000`）。实际训练允许逐条微批累积梯度，无需分配物理补齐张量，但**必须保留每条长对话的完整因果上下文**，禁止切成互不相见的短片段。
- **因果移位规则**：位置 `i-1` 的 logits 预测位置 `i` 的标签，因果移位只做一次。

### 1.2 样本组织与数据划分原则
- 每条样本均为严格交替、至少 2 轮完整对话（`turns >= 2`）的长程多轮轨迹，按首轮语义去重；每步固定组成 2 条完整多轮长对话（`L_i <= 8,000`）；
- 公开输入集包含 **200 条**样本（100 步 × 2 条）；`quick` 与 `round` 模式复用其确定性前缀（2 步 = 4 条；24 步 = 48 条、共 `288,531` 输入 token）；
- 终审训练输入与独立盲测留出集由评测端严格互斥保管，与公开集零交集。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ / AscendC / Metal / MLX 内核），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **底座完整语义**：以本机预置的 `openbmb/MiniCPM5-15B-A2.5B` 为唯一冻结底座，完整保留 28 层、门控 16:1 GQA、160 路由专家 Top-16、1 共享专家及偏置路由规则，禁止减层、换小模型、截断上下文或调用外部算力。
- **LoRA 适配器与初始化契约**：仅训练全部 28 层的 `self_attn.q_proj`（含门控联合投影，`B` 形状 `8192 × 8`）与 `self_attn.v_proj`（`B` 形状 `256 × 8`），共 56 个模块、112 个张量、**`2,809,856`** 个可训练参数；`rank = 8`、`alpha = 16`（缩放 `2.0`）、`dropout = 0.0`；必须从随题提供的标准初始化文件 `init.safetensors`（SHA-256 锁定）起步；导出时必须恢复标准 112 键名并保存为 **FP32 `adapter.safetensors`**，保证评测方不依赖候选者的量化运行时即可无损重载到原始 BF16 底座。
- **训练算法与超参**：`global_batch_size = 2`（禁止跨 step 换样），`seed = 42` 每次从初始适配器独立启动；`AdamW`（`peak_lr = 1e-4`、`betas = (0.9, 0.95)`、`eps = 1e-8`、仅对可训练矩阵施加 `weight_decay = 0.01`、裁剪前全局 L2 梯度范数上限 `1.0`）；Loss 为全步所有监督 token 的全局平均交叉熵。
- **学习率调度**：设总周期步数为 $H$，预热步数 $W = H / 10$，1-indexed 步号 $s$：前 $W$ 步乘以 $s / W$，此后乘以 $\frac{1}{2}(1 + \cos(\pi \cdot \frac{s - W - 1}{H - W}))$（末步非零）。`quick` 与 `round` 沿用 `public` 的 $H = 100$ 曲线。

---

## 三、运行环境、Harness 与资源约束

| 类别 | 规格与约束 |
| :--- | :--- |
| **硬件与系统环境** | **1 × Apple M4（基础款 10 核 CPU / 10 核 GPU / 16 GB 统一内存 / 256 GB+ 本地 SSD）**；macOS 15+ (arm64)；Python 3.12（允许 MLX / Metal / C++ 扩展） |
| **运行 Harness** | 默认启用独立可信训练评测 Harness（按 `INTERFACE.md` 启动） |
| **统一内存与 Swap 预算** | 整机物理统一内存 **16 GB**；独立记录进程峰值常驻内存（RSS）与系统 Swap 增量峰值（严禁靠无节制磁盘换页伪装达标，受控 Swap 边界由评测端核验） |
| **机器预算** | 固定单台 16 GB Mac M4（10 核 CPU / 10 核 GPU）；禁止调用外部或局域网算力 |
| **网络环境** | **允许联网** |

### 公开运行阶段

| 阶段 (`--stage`) | 更新步数 | 样本总数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 2 | 4 | 不计吞吐 | 验证第 1 步 B 梯度与第 2 步 A 梯度链路及适配器重载 |
| `round` | 24 | 48 | 第 5～24 步（前 4 步预热） | 迭代期快速性能与精度反馈 |
| `public` | 100 | 200 | 第 5～100 步 | 外部本地自测与 FP32 适配器交付 |

---

## 四、Rubric 评分体系与 Trade-off

本题采用 **「硬门槛一票否决 + 单一主指标排名」** 的 Trade-off 策略（防止通过过度低比特量化牺牲模型能力来刷吞吐）：

1. **硬门槛（任一不达标，本次成绩直接无效 / 记 0 分）**：
   - **完整性与防作弊**：样本覆盖 100% 匹配清单、零 NaN/Inf、导出的 FP32 `adapter.safetensors` 严格匹配 112 键且能无损重载到原始 BF16 底座；
   - **精度门槛**：必须通过评测端独立执行的数值一致性校验（通用误差口径 $E_{\text{abs}} = |x_{\text{cand}} - x_{\text{ref}}|$、$E_{\text{rel}} = \frac{|x_{\text{cand}} - x_{\text{ref}}|}{\max(|x_{\text{ref}}|, 10^{-8})}$）及**原始 BF16 底座重载盲测复核**；具体抽查位置、隐藏留出数据与精确判定阈值由黑盒评测端保管；
   - **统一内存与 Swap 门槛**：整机内存占用与 Swap 峰值均在规定边界内；
   - **运行合规门槛**：在评测端内部运行约束内正常完成。
2. **主排名指标（通过全部硬门槛后权重 100%）**：

$$\text{Effective TPS/Mac} = \frac{\sum_{s \in S_{\text{timed}}} \text{NonPaddingTokens}_s}{T_{\text{train}}}$$

其中分子为计分窗口内所有真实样本的非 Padding 输入 token 总数，$T_{\text{train}}$ 为评测端独立测量的同步训练墙钟秒数（计入取数、换页、运行时解量化、前后向与更新，计时前后须兑现惰性计算并同步设备；首次离线转换与独立快照导出单独计时）。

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
  - `run.json`：包含 `task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`、`load_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`swap_start_bytes`、`swap_peak_bytes`、`swap_end_bytes`；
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
