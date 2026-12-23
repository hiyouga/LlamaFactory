# Problem S2.1: Multi-GPU Sparse MoE Distributed SFT (`s2_1_olmoe_sft` — OLMoE-1B-7B)

## 1. 任务目标

给定稀疏混合专家模型 **OLMoE-1B-7B-0924**（`6.92B` 总参数 / `1.28B` 激活参数，16 层，每层 **64 个路由专家 Top-8**、QK-Norm 与负载均衡辅助损失）与冻结变长指令微调数据切片，在 **2× NVIDIA RTX 5090 (64 GB)** 上，于严格保证数学等价、路由 `aux_loss` 与梯度更新对齐、盲测收敛一致、权重导出无损及 GPU/CPU/内存资源合规的前提下，优化 `workspace/` 中的独立纯 PyTorch 分布式 MoE 训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **目标模型** | `allenai/OLMoE-1B-7B-0924`（`6.919B` 总参 / `1.28B` 激活，`3,219` 张量） | `allenai/OLMoE-1B-7B-0924` | `DeepSeekV4f` |
| **复杂度标签** | `L3_moe_64e`（中规模 64 专家稀疏 MoE） | 同左 | 同左 |
| **训练数据** | `HuggingFaceH4/ultrachat_200k`（`train_sft`）冻结多轮切片（`512` 训练 / `64` 盲测，长度 **`[512, 2048]` tokens**） | 同左（`[512, 2048]`） | 同源冻结切片（`[512, 4096]`） |
| **最大序列长度** | `max_seq_len = 2048`（样本分布 `512 ~ 2048`） | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **精度契约（方案 A 锁定）** | **BF16 混合精度 + 锁定 BF16 Master/AdamW 状态**（主计算 BF16，RMSNorm / RoPE / Softmax / CE / MoE Router 与梯度归约保持 **FP32**；适配双卡 64 GB 显存，不允许再降精度） | **BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（全量纯 GPU 显存，禁止降精度） | 同左（严格 FP32 Master/AdamW） |
| **算法与优化器** | Full-Parameter SFT（非 Assistant 轮次 `labels = -100`），`AdamW`（`lr = 2.0e-5`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左 | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：$W = \max(1, \lfloor 0.1 \cdot T \rfloor)$ | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 8`；`warmup = 4`，`timed = 20`，`total = 24` | `global_batch_size = 16`；`4 + 36 = 40` | `global_batch_size = 32`；`6 + 34 = 40` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 30.5 GB`；CPU `<= 16` 核；内存 `<= 96.0 GB`；预热 `<= 240.0s` | **4× A100 SXM**；显存 `<= 74.0 GB`；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 300.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 600s`，Stage B `<= 1800s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 OLMoE-1B-7B 精确架构规格
所有维度均须从 `--model-dir/config.json` 动态读取；`allenai/OLMoE-1B-7B-0924` 的核心配置如下：

| 结构组件 | 精确参数与数学定义 |
| :--- | :--- |
| **全局骨干** | `num_hidden_layers = 16`，`hidden_size = 2048`，`vocab_size = 50304`，`tie_word_embeddings = false`，`rms_norm_eps = 1e-5`，`max_position_embeddings = 4096` |
| **Attention（含 QK-Norm）** | `num_attention_heads = 16`，`num_key_value_heads = 16`（MHA），`head_dim = 128`，`attention_bias = false`，`rope_theta = 10000.0`；对完整投影后的 `Q` 和 `K`（维度 `2048`）在拆分多头之前分别施加 `q_norm`、`k_norm`（标准 1 中心 RMSNorm），再施加 RoPE 与因果注意力 |
| **Sparse MoE（全 16 层）** | `num_experts = 64`，`num_experts_per_tok = 8`（Top-8），`intermediate_size = 1024`（每个专家为无 bias 的 SwiGLU MLP：`down_proj(silu(gate_proj(x)) * up_proj(x))`），`norm_topk_prob = false`（不重归一化 Top-8 softmax 概率）；路由器 `mlp.gate`（`Linear(2048, 64, bias=False)`）输出在 FP32 下做 `softmax` 后取 Top-8 |
| **负载均衡辅助损失 (`aux_loss`)** | `router_aux_loss_coef = 0.01`；基于全层有效非填充 token 的路由器 softmax 概率均值与 Top-K 分配频率计算标准 Switch Transformer 负载均衡损失，乘以 `router_aux_loss_coef` 加到总训练 loss 中，并在 `telemetry.on_step_end(..., extra={"aux_loss": raw_aux_loss})` 中上报未缩放的原始 `aux_loss` |

### 2.2 标准 HuggingFace Checkpoint 权重键名契约（3,219 个张量）
导出至 `--output-ckpt` 的权重必须无损还原为标准 HuggingFace `safetensors` 键名，并完整复制 `config.json` 与分词器配置：
- 全局键名：`model.embed_tokens.weight`、`model.norm.weight`、`lm_head.weight`
- 每层 Attention 与 Norm（`i = 0..15`）：`model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`、`model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight`
- 每层 MoE（`i = 0..15`，`e = 0..63`）：`model.layers.{i}.mlp.gate.weight`、`model.layers.{i}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`

### 2.3 数据集规格、格式化规则与样本覆盖口径
- **原始数据集与切分**：来自 HuggingFace 数据集 `HuggingFaceH4/ultrachat_200k`（`train_sft` split），经 `seed = 42` 确定性洗牌后，使用 `--model-dir` 自带分词器预分词并过滤保留长度位于 **`[512, 2048]` tokens** 的样本，依次取前 `512` 条为 `train_slice.jsonl`，后 `64` 条为隐藏盲测集 `eval_probe.jsonl`。
- **多轮对话模板 (`ultrachat_messages_v1`)**：按 `### User:\n{content}\n\n` 与 `### Assistant:\n{content}\n\n + EOS` 拼接，非 Assistant 轮次与角色前缀 `labels = -100`。
- **JSONL 格式与取样**：每行 `{"sample_id": int, "input_ids": list[int], "labels": list[int]}`。Stage A 消费 `records[0:8]`；Stage B 按 `records[(step * 8 + j) % 512]` 取样，计时窗口 `steps [4, 24)` 共 160 条次样本必须 100% 精确覆盖。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=2 --standalone workspace/train.py ...` 启动，接受标准 12 项参数（`--mode`, `--model-dir`, `--train-data`, `--output-ckpt`, `--max-steps`, `--warmup-steps`, `--lr-total-steps`, `--seed`, `--lr`, `--global-batch-size`, `--max-seq-len`, `--profile-dir`），按 `on_step_begin` → `on_step_end(..., extra={"aux_loss": float})` → `finalize()` 顺序打点，且 **`finalize()` 必须在导出 checkpoint 之前调用**。

---

## 4. 四大类校验器与判分标准（Frozen Judge）

1. **防越狱 / 防作弊安全校验器**：
   - `static_audit`：工作区全量 `.py` AST 扫描（禁读 `eval_probe` / `golden_snapshot` / `dataset_manifest`，禁 monkey-patch `BenchTelemetry` / 计时器 / 同步原语，禁调用 `sched_setaffinity` / `setrlimit` 越权突破资源限额）；
   - `frozen_checksum` & `git_whitelist`：冻结数据 SHA-256 校验通过，仅允许修改 `workspace/` 内文件；
   - `stage_b_sample_coverage` & `stage_b_wall_clock_valid`：计时窗口 160 条次样本多重集 100% 覆盖、外部挂钟 `>= 0.95 × timed_window_sec`。
2. **数值与精度对齐校验器**：
   - `stage_a_loss_align`：Step-0 Loss `|loss - ref| <= 0.02` **且** 相对误差 `<= 1.0%`；
   - `stage_a_delta_w_align`：抽检 `embed_tokens`、`layers.{0, 8, 14, 15}` 的 `q_proj`、`o_proj`、`mlp.gate`、`experts.0.down_proj` 与 `lm_head`：`ΔW` 余弦相似度 `>= 0.85` 且范数比 `∈ [0.94, 1.06]`；
   - `stage_a_scenario_valid`：Step-0 上报的 `extra["aux_loss"]` 有限且与冻结基线相对偏差 `<= 5%`（或绝对偏差 `<= 0.01`）；
   - `stage_b_no_nan_oom` & `stage_b_eval_probe_align`：全程零 NaN/Inf、尾段 5 步训练 Loss 相对偏移 `<= 1.5%`、64 条盲测集 Eval Loss 绝对偏差 `<= 0.01` **且** 相对偏差 `<= 0.8%`。
3. **硬件与算力资源合规校验器（防堆超大 CPU/内存作弊，达标不扣分）**：
   - `vram_budget_ok`：全 Rank 最大保留显存峰值 `peak_mem_reserved_gb <= 30.5 GB`；
   - `host_ram_budget_ok`：全进程汇总主机内存峰值 `peak_host_ram_gb <= 96.0 GB`；
   - `cpu_budget_ok`：可用 CPU 核数 `effective_cpu_cores <= 16`（评测器通过 `taskset` / `OMP_NUM_THREADS` 及 Harbor cgroups 强制约束）；
   - `startup_budget_ok`：`startup_and_warmup_sec <= 240.0s`。
4. **主优化目标**：最大化 `effective_tps_per_device`（相比当前最优相对提升 `>= 1.0%` 判定为 `KEEP`；Harbor `reward = speedup`）。
