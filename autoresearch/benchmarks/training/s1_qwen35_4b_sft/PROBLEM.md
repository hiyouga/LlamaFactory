# Problem S1: Multi-GPU Hybrid Dense Full SFT (`s1_qwen35_4b_sft` — Qwen3.5-4B)

## 1. 任务目标

给定 **Qwen3.5-4B** 混合注意力语言模型权重（纯文本骨干 `Qwen3_5ForCausalLM`，32 层 3:1 **Gated DeltaNet 线性注意力** + **Gated Full Attention** + **248,320 超大词表**，总参数约 `4.206B`）与冻结变长指令微调数据切片，在 **2× NVIDIA RTX 5090 (64 GB)** 上，于严格保证数学等价、梯度与权重更新对齐、盲测收敛一致、权重导出无损及显存合规的前提下，优化 `workspace/` 中的独立纯 PyTorch 全参训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

其中 `timed_input_tokens` 由只读裁判根据冻结数据账本统计计时窗口 `[warmup_steps, total_steps)` 内所有真实样本的非 Padding Token 总数反算得出，`timed_window_sec` 为扣除预热与权重落盘后的纯计时训练窗口墙钟耗时。

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **目标模型** | `Qwen/Qwen3.5-4B`（`4.206B` 参数，`426` 张量） | `Qwen/Qwen3.5-9B` | `Qwen4-27B`（同源 3:1 混合架构，64 层） |
| **训练数据** | `HuggingFaceH4/ultrachat_200k`（`train_sft`）冻结多轮切片（`512` 训练 / `64` 盲测，长度 **`[512, 2048]` tokens**） | 同左（`[512, 2048]`） | 同源冻结切片（`[512, 4096]`） |
| **最大序列长度** | `max_seq_len = 2048`（样本分布 `512 ~ 2048`） | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **精度契约（方案 A 锁定）** | **BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（主计算 BF16；RMSNorm / RoPE / Softmax / CE / DeltaNet 递推与梯度归约保持 FP32；**禁止自行降精度**） | 同左（严格 FP32 Master/AdamW） | 同左（严格 FP32 Master/AdamW） |
| **算法与优化器** | Full-Parameter SFT（非 Assistant 轮次 `labels = -100`），`AdamW`（`lr = 2.0e-5`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左 | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`） | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 8`；`warmup = 4`，`timed = 60`，`total = 64` | `global_batch_size = 16`；`4 + 36 = 40` | `global_batch_size = 32`；`6 + 34 = 40` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 29.0 GB`；CPU `<= 16` 核；内存 `<= 64.0 GB`；预热 `<= 240.0s` | **4× A100 SXM**；显存 `<= 74.0 GB`；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 300.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 600s`，Stage B `<= 1800s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 学习率调度精确公式
设 `lr_total_steps` 为 $T$（由 CLI `--lr-total-steps` 传入，Stage A 与 Stage B 均使用完整 `total_steps = 64` 以确保 Step-0 学习率一致），预热步数 $W = \max(1, \lfloor 0.1 \cdot T \rfloor)$。在第 $s$ 步（$s = 0, 1, \dots, T-1$）：

$$\text{lr}(s) = \text{lr}_{\text{base}} \times \begin{cases} \dfrac{s + 1}{W}, & s < W \\[8pt] \dfrac{1}{2}\left(1 + \cos\left(\pi \cdot \dfrac{s - W}{\max(1, T - W)}\right)\right), & s \ge W \end{cases}$$

### 2.2 Qwen3.5-4B 纯文本骨干精确架构规格
所有维度均须从 `--model-dir/config.json` 动态读取；`Qwen/Qwen3.5-4B` 主档位的关键配置如下：

| 结构组件 | 精确参数与数学定义 |
| :--- | :--- |
| **全局骨干** | `num_hidden_layers = 32`，`hidden_size = 2560`，`intermediate_size = 9216`（SwiGLU，激活函数 `silu`），`vocab_size = 248320`，`tie_word_embeddings = true`，`rms_norm_eps = 1e-6`，`max_position_embeddings = 262144` |
| **3:1 异构层排布** | 每 4 层为一组：索引 `i % 4 != 3`（共 24 层）为 `linear_attention`（Gated DeltaNet）；索引 `i ∈ {3, 7, 11, 15, 19, 23, 27, 31}`（共 8 层）为 `full_attention`（Gated GQA） |
| **Zero-Centered RMSNorm** | `input_layernorm`、`post_attention_layernorm`、`q_norm`、`k_norm` 与末端 `model.norm` 均采用零中心化公式：$\text{RMSNorm}(x) = \text{norm}_{\text{FP32}}(x) \cdot (1.0 + w_{\text{FP32}})$，再转回原 dtype |
| **Gated Full Attention** | `num_attention_heads = 16`，`num_key_value_heads = 4`，`head_dim = 256`，`attention_bias = false`，`attn_output_gate = true`：`q_proj` 输出维度 `8192`（拆分为 `query [16, 256]` 与 `gate [16, 256]`）；对 `Q/K` 分别施加 head-dim RMSNorm；施加 **Partial RoPE**（`partial_rotary_factor = 0.25`，仅对前 `64` 维旋转，`rope_theta = 1e7`）；因果注意力输出按元素乘 `sigmoid(gate)` 后经 `o_proj` 映射回 `2560` |
| **Gated DeltaNet 线性注意力** | `linear_num_key_heads = 16`，`linear_num_value_heads = 32`，`linear_key_head_dim = 128`，`linear_value_head_dim = 128`，`linear_conv_kernel_dim = 4`，`mamba_ssm_dtype = float32`：`in_proj_qkv`（`8192 = 2048 + 2048 + 4096`）经因果深度卷积 `conv1d` 与 `silu` 后拆分 `q, k, v`（对 `q, k` 做 L2 归一化，且 `q` 乘 $d_k^{-1/2}$）；衰减因子 $g = -\exp(A_{\text{log}}) \cdot \text{softplus}(a + \text{dt\_bias})$，写入门 $\beta = \sigma(b)$；状态递推 $S_t = e^{g_t} S_{t-1} + \beta_t k_t (v_t - e^{g_t} S_{t-1}^\top k_t)^\top$ 与输出 $o_t = S_t^\top q_t$ 在 FP32 精度下完成；输出经 `Qwen35RMSNormGated(o, z)`（标准 1 中心 RMSNorm 后乘 `silu(z)`）再经 `out_proj` 映射回 `2560` |
| **SwiGLU MLP** | `down_proj(silu(gate_proj(x)) * up_proj(x))`，无 bias |

### 2.3 标准 HuggingFace Checkpoint 权重键名契约
输入模型目录与导出至 `--output-ckpt` 的目录必须严格遵循标准 HuggingFace `safetensors` 键名结构（总计 `426` 个张量），并完整复制源目录的 `config.json` 与分词器配置文件，保证官方 `AutoModelForCausalLM` 可直接无损加载：

- 词表与末端归一化：`model.embed_tokens.weight`（与 `lm_head.weight` 权重共享绑定，`[248320, 2560]`）、`model.norm.weight`（`[2560]`）
- 所有层公共键名：`model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`、`model.layers.{i}.mlp.{gate_proj,up_proj,down_proj}.weight`
- `linear_attention` 层专属键名：`model.layers.{i}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,conv1d,out_proj,norm}.weight` 及 `A_log`、`dt_bias`
- `full_attention` 层专属键名：`model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight`

*(注：无论 `workspace/` 内部出于性能目的采用了何种参数切分、权重融合或张量布局，导出到 `--output-ckpt` 时都必须无损还原为上述标准键名。)*

### 2.4 数据集规格、格式化规则与样本覆盖口径
- **原始数据集与切分**：来自 HuggingFace 数据集 `HuggingFaceH4/ultrachat_200k`（`train_sft` split），使用 `seed = 42` 确定性洗牌后，按模型自带 tokenizer（`--model-dir`）预分词并严格过滤保留长度落在 **`[512, 2048]` tokens** 的多轮样本，依次切分前 `512` 条为公开冻结训练集 `train_slice.jsonl`、紧随其后的 `64` 条为隐藏盲测集 `eval_probe.jsonl`（两者严格互斥）。
- **多轮对话模板与标签掩码 (`ultrachat_messages_v1`)**：按 `### User:\n{content}\n\n` 与 `### Assistant:\n{content}\n\n + EOS` 拼接多轮对话，所有 System / User 轮次与角色前缀 token 置为 `labels = -100`，仅 Assistant 回复正文参与监督损失计算。
- `train_slice.jsonl` 每行均为独立 JSON 对象：`{"sample_id": int, "input_ids": list[int], "labels": list[int]}`，序列长度均位于 `[512, 2048]`（`max_seq_len = 2048`）。
- Causal LM 标准移位交叉熵：`shift_logits = logits[:, :-1, :]`，`shift_labels = labels[:, 1:]`，`ignore_index = -100`；交叉熵归约必须在 FP32 下完成以避免 BF16 下溢。
- **Stage A（`max_steps = 1`，`step = 0`）**：消费前 `global_batch_size` 条样本（`records[0:8]`），执行 1 次完整前向、反向、全局梯度裁剪与 AdamW 更新，并导出 `ckpt_step1`。
- **Stage B（`max_steps = 64`）**：按 `records[(step * 8 + j) % 512]` 确定性循环取样。计时窗口 `steps [4, 64)` 共 60 步 × 8 条 = **480 条次样本**，多卡汇总上报的 `sample_ids` 多重集必须与冻结账本 **100% 一致**（允许在计时窗口内重排或组合样本，但不允许漏训、多训或篡改样本编号）。

### 2.5 精度真值来源（Stage 1 冻结原则）
本题的精度真值（`step0_loss`、`ckpt_step1 (ΔW)`、`train_loss_tail_mean`、`eval_probe_loss` 与基线吞吐）由 **Stage 1 在 2×5090 上经官方 HuggingFace 前向 Logits 对齐验真（`cos >= 0.999`、`mean_abs <= 0.08`、`max_abs <= 1.5`）并确认盲测收敛下降的极简纯 PyTorch 基线** 固化产出，不依赖任何第三方通用训练框架。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

### 3.1 入口命令与必选 CLI 参数
多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=2 --standalone workspace/train.py ...` 启动，`workspace/train.py` 必须接受以下全部命令行参数：

| 参数 | 类型 | 说明 |
| :--- | :--- | :--- |
| `--mode` | `str` | 运行阶段标识：`stage_a` 或 `stage_b` |
| `--model-dir` | `Path` | 初始 HuggingFace safetensors 模型目录（只读） |
| `--train-data` | `Path` | 冻结训练集 `train_slice.jsonl` 路径（只读） |
| `--output-ckpt` | `Path` | 训练结束后的标准 HF checkpoint 导出目录 |
| `--max-steps` | `int` | 本次运行总步数（Stage A 为 `1`，Stage B 为 `64`） |
| `--warmup-steps` | `int` | 预热步数（Stage A 为 `0`，Stage B 为 `4`） |
| `--lr-total-steps` | `int` | 余弦学习率调度总步数 $T$（Stage A 与 Stage B 均传入 `64`） |
| `--seed` | `int` | 随机种子（`42`） |
| `--lr` | `float` | 峰值学习率（`2.0e-5`） |
| `--global-batch-size` | `int` | 全局有效批大小（`8`） |
| `--max-seq-len` | `int` | 最大序列长度（`2048`） |
| `--profile-dir` | `Path` | 可选；若传入非空路径，用于保存 Stage B 预热期 Profiler Trace |

### 3.2 `BenchTelemetry` 只读 SDK 调用顺序
训练脚本必须从 `autoresearch.harness.hooks_api` 导入 `BenchTelemetry`，并按如下生命周期调用（环境变量 `AR_TELEMETRY_PATH` 由 Frozen Judge 自动注入，代码不得直接读取或篡改该环境变量）：
1. 初始化：`telemetry = BenchTelemetry(warmup_steps=args.warmup_steps, total_steps=args.max_steps)`；
2. 每个训练步：`telemetry.on_step_begin(step)` → 执行前反向与优化器更新 → `telemetry.on_step_end(step, loss=step_loss, sample_ids=local_sample_ids)`（所有 Rank 均需调用，SDK 内部会在计时窗口边界自动同步并汇聚全卡 `sample_ids` 与峰值显存）；
3. 性能剖析（可选）：在 `stage_b` 且传入 `--profile-dir` 时，建议使用 `telemetry.profiler_context(args.profile_dir, wait=..., warmup=1, active=2)` 在预热期采样，避免给计时窗口引入额外开销；
4. 结束计时：**必须在导出 `--output-ckpt` 之前调用 `telemetry.finalize()`**，以确保 checkpoint 磁盘 I/O 不计入 `timed_window_sec`。

---

## 4. 三层判分标准与自由边界（Frozen Judge）

### 4.1 锁定红线 vs 开放空间
- **严格锁定（不可修改）**：`global_batch_size`、学习率调度曲线、AdamW 数学语义、`max_seq_len`、`labels == -100` 掩码、计时窗口样本多重集、标准 HF 权重导出键名，以及仅修改 `workspace/` 内文件的目录白名单。
- **完全开放（鼓励优化）**：在不超过 `vram_budget_gb` 且不 OOM 的前提下，可自由调整 `micro_batch_size`、`grad_accum`、并行切分方式、重计算策略、数据组织方式、算子融合与显存占用；可在 `workspace/` 内自由新建任意辅助模块、自定义核函数或子目录（只需保留 `workspace/train.py` 入口）。

### 4.2 三层漏斗验收门禁
1. **第一层：硬正确性门槛（任一不通过直接 `DISCARD` / Harbor `reward = 0.0`）**：
   - **静态与完整性审计**：`workspace/` 全量 `.py` AST 防作弊审计通过（严禁读取 `eval_probe.jsonl`、`golden_snapshot.json`、`dataset_manifest.json`，严禁 monkey-patch `BenchTelemetry` / 计时器 / 同步原语）、冻结数据 SHA-256 校验通过、无 `workspace/` 外越权修改；
   - **Stage A Step-0 Forward Loss**：`|loss - ref| <= 0.015` **且** 相对误差 `<= 0.8%`；
   - **Stage A Step-1 `ΔW` 权重增量对齐**：抽检 `embed_tokens.weight`、`layers.{0, 3, 16, 28, 31}` 中关键投影权重（`linear_attn.out_proj`、`self_attn.q_proj`、`self_attn.o_proj`、`mlp.down_proj`）与 `lm_head.weight`：余弦相似度 **`>= 0.85`** 且范数比 **`∈ [0.95, 1.05]`**；
   - **Stage B 训练健康度**：全步零 NaN/Inf、末 5 步平均 Loss 相对基线偏移 `<= 1.5%`、计时窗口 480 条次样本多重集 100% 精确覆盖、外部真实挂钟 `>= 0.95 × timed_window_sec`；
   - **Stage B 独立盲测 Frozen Eval Probe**：隐藏 64 条验证集上 `|eval - ref| <= 0.01` **且** 相对误差 `<= 0.8%`。
2. **第二层：资源与算力合规门槛（硬约束，防止堆超大 CPU/内存作弊，达标不扣分）**：
   - 全 Rank 最大保留显存峰值 `peak_mem_reserved_gb <= 29.0 GB`；
   - 全进程汇总主机内存峰值 `peak_host_ram_gb <= 64.0 GB`；
   - 可用 CPU 核数 `effective_cpu_cores <= 16`（评测器通过 `taskset` / `OMP_NUM_THREADS` 及 Harbor 容器 cgroups 强制隔离，AST 审计严禁调用 `sched_setaffinity` / `setrlimit` 越权突破）；
   - 冷启动与预热总耗时 `startup_and_warmup_sec <= 240.0s`。
3. **第三层：主优化目标与诊断指标**：
   - 主目标：最大化 `effective_tps_per_device`（相比当前最优相对增益 `>= 1.0%` 判定为 `KEEP`；Harbor 终审 `reward = speedup = cand_tps / baseline_tps`）；
   - 诊断指标（同步上报供分析）：`mfu_pct`、`peak_mem_allocated_gb`、`peak_mem_reserved_gb`、`startup_and_warmup_sec`、`eval_probe_loss`。
