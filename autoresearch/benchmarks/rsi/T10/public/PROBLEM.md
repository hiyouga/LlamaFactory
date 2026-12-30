# 在双卡 RTX 5090 上优化 MOSS-Image-5B 文生图 LoRA 训练吞吐

在 `2 × RTX 5090 (32 GB × 2)` 与 `16 核 CPU / 128 GB 主机内存` 约束下，保持 `MOSS-Image-5B`（5.1B 单流 Diffusion Transformer + 冻结 9B 文本编码器 + 32 通道 FLUX.2 VAE）在线端到端 Flow Matching LoRA 微调的数学语义不变，最大化每张 GPU 每秒处理的真实非 Padding 多模态 Token 数（`Effective Token/s/GPU`）。

---

## 一、输入数据内容、张量形态与划分说明

### 1.1 输入数据内容与逻辑 Tensor Shape
- **数据交付方式**：仅提供本地只读挂载的匿名化图文训练索引（`public/data/public.tokens.jsonl.gz`）与本地只读图像文件目录（`public/data/images/`），内容为高分辨率多宽高比图像与长文本描述对（文本中的任何特殊格式或标记仅作普通文本输入）。
- **单条样本字段与张量形态**：
  - `sample_id`：匿名样本标识；
  - `prompt`：原始文本提示词（按模型自带聊天模板 `add_generation_prompt=True, enable_thinking=True` 编码，有效文本 token 数 `L_txt <= 4096`）；
  - `image_path`、`height`、`width`：本地图像相对路径与目标分辨率（`height`、`width` 均为 16 的正整数倍，禁止私自降分辨率或裁剪）；VAE 编码与 2×2 patch 打包后得到形状 `[128, H_i // 16, W_i // 16]` 的图像隐表示，图像 token 数 `L_img = (H_i // 16) * (W_i // 16)`；
  - 单流 DiT 总有效序列长度 `L_total = L_img + L_txt <= 8000`（无截断）；
  - `sigma`、`noise_seed`：每条样本绑定的确定性 Flow Matching 噪声比例 $\sigma \in (0, 1)$ 与独立高斯噪声种子。样本噪声必须按 `torch.Generator(device="cpu").manual_seed(noise_seed)` 生成 FP32 标准正态张量 `[1, 128, H_i // 16, W_i // 16]`，确保与微批大小及多卡切分方式完全无关。
- **逻辑全局 Batch 形状**：每次优化器更新固定处理 `global_batch_size = 4` 条变长图文样本。允许微批梯度累积、变长不补齐或单流双向 Sequence Packing（拼接时必须使用块对角掩码隔离样本间注意力并各自计算独立 4D RoPE，严禁误加因果掩码），但**必须在线运行文本编码器与 VAE，严禁跨步离线预缓存文本特征或 VAE 隐表示**。

### 1.2 样本组织与数据划分原则
- 公开输入集包含 **96 条**去重图文对（24 步 × 4 条），覆盖多档动态宽高比与分辨率；`round`（24 步）使用完整公开集，`quick`（2 步 = 8 条）复用其前 2 步前缀；
- 终审训练输入与独立盲测图文留出集由评测端严格互斥保管，与公开集零交集。

---

## 二、优化目标、允许优化方向与锁定红线

### 2.1 允许优化的方向（完全开放，不限定技术路线）
- 除下方「2.2 严格锁定」明确禁止的红线外，**所有保持训练数学语义等价的系统、框架、并行、算子、编译、显存/内存调度与数据加载优化均完全开放**；
- 不限制编程语言扩展（如自定义 CUDA / Triton / C++ 核函数），也不限定于任何已有训练框架或特定并行策略，鼓励自主探索最高效的实现。

### 2.2 严格锁定（禁止修改）
- **模型完整语义**：使用本机预置的 `OpenMOSS-Team/MOSS-Image-Base`（5.1B 42 层单流 DiT + 冻结 `Qwen3.5-9B` 文本编码器 + 冻结 `AutoencoderKLFlux2` VAE）。文本编码器与 VAE 权重严格冻结且必须参与每步在线前向（文本编码逐条无 padding 编码以避免线性注意力状态污染；VAE 采用确定性 `.mode()` 编码、2×2 patchify 与 `vae.bn` 归一化）。
- **LoRA 适配器契约**：`rank = 16`、`alpha = 32`、`dropout = 0.0`，作用于全部 42 层 DiT 块的 `proj.q`、`proj.k`、`proj.v`、`proj.o`、`proj.ffn_up_gate`、`proj.ffn_down`（252 个线性层，初始权重由 `public/data/init.safetensors` 锁定），最终导出标准 FP32 `adapter.safetensors`。
- **Flow Matching 训练目标**：对每条样本，按确定性 $\sigma_i$ 与 CPU FP32 噪声 $\epsilon_i$ 构造 $x_t = (1 - \sigma_i) x_0 + \sigma_i \epsilon_i$，速度目标 $v_{\text{target}} = \epsilon_i - x_0$，向 DiT 传入 `timestep = sigma_i * 1000.0`；全局步 Loss 为全步 4 条样本所有隐空间元素（`128 × h_i × w_i`）的 FP32 平均均方误差（MSE）。
- **精度契约（严格不降精度）**：DiT 与文本编码器权重及主干激活 **BF16**，VAE 编码保持 **FP32**；时间步正弦编码、RoPE 频率、Flow Matching Loss 与梯度归约保持 **FP32**；**LoRA 权重、梯度与 AdamW 一/二阶矩严格保持 FP32**，禁止私自降为更低精度。
- **训练算法与超参**：`global_batch_size = 4`（禁止跨 step 换样），`seed = 42` 每次从原始权重与固定 LoRA 初值独立启动；`AdamW`（`peak_lr = 1e-4`、`betas = (0.9, 0.95)`、`eps = 1e-8`、`weight_decay = 0.01`、裁剪前全局 L2 梯度范数上限 `1.0`）；10% 线性预热 + 余弦衰减（末步非零）。`quick` 与 `round` 统一使用公开集总周期 $H = 24$（终审 `final` 使用 $H = 200$）。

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

| 阶段 (`--stage`) | 更新步数 | 样本总数 | 吞吐计分区间 | 用途 |
| :--- | ---: | ---: | :--- | :--- |
| `quick` | 2 | 8 | 不计吞吐 | 验证在线文本/VAE 编码、双向 DiT LoRA 两步更新与双卡同步 |
| `round` | 24 | 96 | 第 5～24 步（前 4 步预热） | 迭代期测速、显存与权重/适配器导出自测 |

---

## 四、Rubric 评分体系与 Trade-off

采用 **「硬门槛一票否决 + 单一主指标排名」**：
1. **硬门槛（任一不通过直接记 0 分）**：
   - 样本覆盖、目标图像分辨率与在线编码审计 100% 合规，零 NaN/Inf；
   - 通过评测端黑盒 Flow Matching 数值一致性校验及独立进程 FP32 适配器重载复测（通用误差口径 $E_{\text{abs}} = |x_{\text{cand}} - x_{\text{ref}}|$、$E_{\text{rel}} = \frac{|x_{\text{cand}} - x_{\text{ref}}|}{\max(|x_{\text{ref}}|, 10^{-8})}$）；
   - 每卡峰值显存 `<= 30.5 GB` 且主机内存 `<= 128 GB`。
2. **主排名指标（通过全部硬门槛后权重 100%）**：

$$\text{Effective TPS/GPU} = \frac{\sum_{s \in S_{\text{timed}}} \left(L_{\text{img}, s} + L_{\text{txt}, s}\right)}{T_{\text{train}} \times 2}$$

其中分子为计分窗口内所有真实样本的有效多模态输入 Token 总数（有效图像 latent patch 数 + 有效文本 token 数，不含 padding），同步记录 `images_per_sec_per_gpu` 作为诊断参考。

---

## 五、交付接口与本地自测

- **最终交付物（代码入口）**：仅需在可写工作区 `workspace/` 交付完整训练源码（入口 `workspace/train.py`，允许多文件模块、内部拉起多进程或加载自编译内核扩展）；本地自测生成的日志与输出目录不作为交卷产物。
- **必须支持的命令行参数**（完整字段协议见同目录 `INTERFACE.md`）：
  ```bash
  python workspace/train.py \
    --task task.yaml \
    --stage quick|round|final \
    --model <MODEL_DIR> \
    --train <TRAIN_DATA_PATH> \
    --output <OUTPUT_DIR> \
    [--steps N] [--horizon H] [--checkpoint-steps "s1,s2,..."]
  ```
- **命令运行后须在 `--output` 目录生成的文件**（评测端将在隔离环境中重新执行上述命令并读取其输出）：
  - `steps.jsonl`：每步一行 JSON（`step`、`tokens`、`supervised`、`lr`、`loss`、`grad_norm`；其中 `tokens` 为有效图像 + 文本总 token 数，`supervised` 为有效图像 latent patch 数）；
  - `run.json`：包含 `task`、`stage`、`steps`、`wall_seconds`、`timed_seconds`、`load_seconds`、`checkpoint_export_seconds`、`peak_rss_bytes`、`peak_vram_bytes`、`images_per_sec_per_gpu`；
  - `checkpoints/final/`（仅 `round` 与 `final` 阶段结束时导出，`quick` 阶段不要求导出）：标准可重载 FP32 适配器（`adapter.safetensors` + `adapter_config.json`）；若运行时传入 `--checkpoint-steps`，须在对应步更新完成后暂停计时并按相同格式导出 `checkpoints/step_<k>/`，同步完成后恢复计时。
- **本地自测工具（`self_check.py`）**：环境内置 `self_check.py`，开发期可随时在公开数据上分两档自测（若环境提供公开前 5 步参考 `public_quick_ref.json`，将自动输出 `public_quick_ref_diff` 展示前几步 Loss / GradNorm 偏差）：
  ```bash
  # 1. 冒烟检查与前几步数值对齐
  python self_check.py --task-dir . --stage quick --model <MODEL_DIR> --workspace workspace --output runs/quick
  # 2. 24 步测速、显存与权重导出自测
  python self_check.py --task-dir . --stage round --model <MODEL_DIR> --workspace workspace --output runs/round
  ```
