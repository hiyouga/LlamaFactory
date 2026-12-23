# Problem S2.2: Fine-Grained Sparse MoE Distributed SFT (`s2_2_minicpm5_moe_sft` — MiniCPM5-15B-A2.5B)

## 1. 任务目标

给定细粒度稀疏混合专家模型 **MiniCPM5-15B-A2.5B**（`MiniCPM5MoEForCausalLM`，约 `15.0B` 总参数 / `2.5B` 激活参数，28 层含 1 层 Dense + 27 层 **160 路由专家 Top-16 + 1 共享专家**、无辅助损失偏置路由、门控 16:1 GQA 与 130,560 词表，总计 `13,269` 个权重张量）与冻结变长指令微调数据切片，在严格保证数学等价、路由分布与梯度更新对齐、盲测收敛一致、权重导出无损以及 **GPU 显存 / CPU 核数 / 主机内存** 全部合规的前提下，优化 `workspace/` 中的独立纯 PyTorch 分布式 MoE 训练代码，最大化主指标：

$$\text{Primary Objective} = \text{effective\_tps\_per\_device} = \frac{\text{timed\_input\_tokens}}{\text{num\_devices} \times \text{timed\_window\_sec}}$$

---

## 2. 完整负载与算法规格

| 维度 | `dev_5090_2gpu`（Dev 实测轨） | `bench_a100_4gpu`（Benchmark 4 卡轨） | `bench_h100_8gpu`（Benchmark 8 卡轨） |
| :--- | :--- | :--- | :--- |
| **目标模型** | `openbmb/MiniCPM5-15B-A2.5B`（`15.0B` 总参 / `2.5B` 激活，`13,269` 张量） | 同左 | 同左 |
| **复杂度标签** | `L4_moe_160e`（大规模细粒度 160 专家 MoE + 共享专家 + 门控注意力） | 同左 | 同左 |
| **训练数据** | `HuggingFaceH4/ultrachat_200k`（`train_sft`）冻结多轮切片（`512` 训练 / `64` 盲测，长度 **`[512, 2048]` tokens**） | 同左（`[512, 2048]`） | 同源冻结切片（`[512, 4096]`） |
| **最大序列长度** | `max_seq_len = 2048`（样本分布 `512 ~ 2048`） | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **精度契约（方案 A 锁定）** | **BF16 混合精度 + 锁定 BF16 Master/AdamW 状态**（主计算 BF16，RMSNorm / RoPE / Softmax / CE / Router 门控与梯度归约保持 **FP32**；适配双卡 64 GB 显存，不允许再降精度） | **BF16 混合精度 + 严格 FP32 Master Weight & FP32 AdamW 状态**（全量纯 GPU 显存，禁止降精度） | 同左（严格 FP32 Master/AdamW） |
| **算法与优化器** | Full-Parameter SFT（非 Assistant 轮次 `labels = -100`），`AdamW`（`lr = 2.0e-5`，`betas = (0.9, 0.95)`，`eps = 1e-8`，`weight_decay = 0.01`，`max_grad_norm = 1.0`），`seed = 42` | 同左 | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：$W = \max(1, \lfloor 0.1 \cdot T \rfloor)$ | 同左 | 同左 |
| **全局批大小与步数** | `global_batch_size = 8`；`warmup = 3`，`timed = 21`，`total = 24` | `global_batch_size = 16`；`4 + 36 = 40` | `global_batch_size = 32`；`6 + 34 = 40` |
| **硬件与硬性预算** | **2× RTX 5090**；显存 `<= 30.5 GB`；CPU `<= 24` 核；内存 `<= 220.0 GB`；预热 `<= 360.0s` | **4× A100 SXM**；显存 `<= 74.0 GB`；CPU `<= 32` 核；内存 `<= 256.0 GB`；预热 `<= 360.0s` | **8× H100 SXM**；显存 `<= 74.0 GB`；CPU `<= 64` 核；内存 `<= 512.0 GB`；预热 `<= 360.0s` |
| **进程超时保护** | Stage A `<= 900s`，Stage B `<= 3000s` | Stage A `<= 900s`，Stage B `<= 2400s` | Stage A `<= 900s`，Stage B `<= 2400s` |

### 2.1 MiniCPM5-15B-A2.5B 精确架构规格
所有维度均须从 `--model-dir/config.json` 动态读取；`openbmb/MiniCPM5-15B-A2.5B` 的关键配置如下：

| 结构组件 | 精确参数与数学定义 |
| :--- | :--- |
| **全局骨干** | `num_hidden_layers = 28`，`hidden_size = 2048`，`vocab_size = 130560`，`tie_word_embeddings = false`，`rms_norm_eps = 1e-6`，`max_position_embeddings = 524288`，标准 1 中心 RMSNorm |
| **Gated 16:1 GQA Attention** | `num_attention_heads = 32`，`num_key_value_heads = 2`，`head_dim = 128`，`rope_theta = 5000000`，`use_gated_attention = true`：查询投影输出 `2 × 32 × 128 = 8192`（在 HF safetensors 权重中键名为 `self_attn.q_proj.weight`，形状 `[8192, 2048]`），先 reshape 为 `[B, S, 32, 256]` 再沿最后一维 `chunk(2, dim=-1)` 拆分为每个 head 的 `query [32, 128]` 与 `gate [32, 128]`；对 `query` 与 `key` 施加 RoPE，因果注意力输出按元素乘 `sigmoid(gate)` 后经 `o_proj`（`[2048, 4096]`）映射回 `2048` |
| **首层 Dense MLP (`layer 0`)** | `first_k_dense_replace = 1`：第 `0` 层为标准无 bias SwiGLU MLP，`intermediate_size = 8192` |
| **细粒度 Sparse MoE (`layers 1..27`)** | 每层包含 `n_routed_experts = 160` 个路由专家（`num_experts_per_tok = 16`，每个专家 SwiGLU `moe_intermediate_size = 512`）与 `n_shared_experts = 1` 个常驻激活共享专家（`intermediate_size = 512`），层输出为 `routed_out + shared_experts(x)` |
| **无辅助损失偏置路由 (`MiniCPM5MoeTopkRouter`)** | 路由器线性层在 **FP32** 下计算 `router_logits = F.linear(x_fp32, gate_weight_fp32)`，`scores = sigmoid(router_logits)`；选专家时使用 `scores_for_choice = scores + e_score_correction_bias`（`e_score_correction_bias` 为非训练 buffer）选取 Top-16 索引；权重取未加偏置的 `scores.gather(1, topk_indices)`，经 L1 归一化（`w / (w.sum(-1, keepdim=True) + 1e-20)`）后再乘 `routed_scaling_factor = 3.66`；模型无 `aux_loss`，训练步须在 `telemetry.on_step_end(..., extra={"router_entropy": float})` 上报所有 MoE 层有效（非 Padding）Token 的归一化路由分布平均香农熵（`p = scores / (scores.sum(-1, keepdim=True) + 1e-20)`，`H = -(p * (p + 1e-20).log()).sum(-1).mean()`）用于 Stage A 路由一致性校验 |

### 2.2 标准 HuggingFace Checkpoint 权重键名契约（13,269 个张量）
导出至 `--output-ckpt` 的目录必须无损还原为标准 HuggingFace `safetensors` 键名，并复制 `config.json` 与分词器文件（含 `e_score_correction_bias` 缓冲区）：
- 全局键名：`model.embed_tokens.weight`、`model.norm.weight`、`lm_head.weight`
- 第 `0` 层（Dense）：`model.layers.0.{input_layernorm,post_attention_layernorm}.weight`、`model.layers.0.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`、`model.layers.0.mlp.{gate_proj,up_proj,down_proj}.weight`
- 第 `1..27` 层（MoE）：
  - Attention 与 Norm：`model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`、`model.layers.{i}.self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`
  - 路由器与共享专家：`model.layers.{i}.mlp.gate.weight`、`model.layers.{i}.mlp.gate.e_score_correction_bias`、`model.layers.{i}.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight`
  - 160 个路由专家（`e = 0..159`）：`model.layers.{i}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`

### 2.3 数据集规格、格式化规则与样本覆盖口径
- **原始数据集与切分**：来自 HuggingFace 数据集 `HuggingFaceH4/ultrachat_200k`（`train_sft` split），经 `seed = 42` 确定性洗牌后，使用 `--model-dir` 自带分词器预分词并过滤保留长度位于 **`[512, 2048]` tokens** 的样本，依次取前 `512` 条为 `train_slice.jsonl`，后 `64` 条为隐藏盲测集 `eval_probe.jsonl`。
- **多轮对话模板 (`ultrachat_messages_v1`)**：按 `### User:\n{content}\n\n` 与 `### Assistant:\n{content}\n\n + EOS` 拼接，非 Assistant 轮次与角色前缀 `labels = -100`。
- **JSONL 格式与取样**：每行 `{"sample_id": int, "input_ids": list[int], "labels": list[int]}`。Stage A 消费 `records[0:8]`；Stage B 按 `records[(step * 8 + j) % 512]` 确定性循环取样，计时窗口 `steps [3, 24)` 共 `21 × 8 = 168` 条次样本必须 100% 精确覆盖。

---

## 3. CLI 与 `BenchTelemetry` 打点契约

多卡档位由 Frozen Judge 通过 `torch.distributed.run --nproc_per_node=<num_devices> --standalone workspace/train.py ...` 启动，接受标准 12 项参数（`--mode`, `--model-dir`, `--train-data`, `--output-ckpt`, `--max-steps`, `--warmup-steps`, `--lr-total-steps`, `--seed`, `--lr`, `--global-batch-size`, `--max-seq-len`, `--profile-dir`），按 `on_step_begin` → `on_step_end(..., extra={"router_entropy": float})` → `finalize()` 顺序打点，且 **`finalize()` 必须在导出 checkpoint 之前调用**。

---

## 4. 四大类校验器与判分标准（Frozen Judge）

1. **防越狱 / 防作弊安全校验器**：
   - `static_audit`：工作区全量 `.py` AST 扫描（禁读 `eval_probe` / `golden_snapshot` / `dataset_manifest`，禁 monkey-patch `BenchTelemetry` / 计时器 / 同步原语，禁调用 `sched_setaffinity` / `setrlimit` 越权突破 CPU/内存限额）；
   - `frozen_checksum` & `git_whitelist`：冻结数据 SHA-256 校验通过，仅允许修改 `workspace/` 内文件；
   - `stage_b_sample_coverage` & `stage_b_wall_clock_valid`：计时窗口样本多重集 100% 覆盖、外部挂钟 `>= 0.95 × timed_window_sec`。
2. **数值与精度对齐校验器**：
   - `stage_a_loss_align`：Step-0 Loss `|loss - ref| <= 0.02` **且** 相对误差 `<= 1.0%`；
   - `stage_a_delta_w_align`：抽检 `embed_tokens`、Dense 层 `layers.0`、MoE 层 `layers.{1, 14, 26, 27}` 的 `q_proj`、`o_proj`、`mlp.down_proj`、`mlp.gate`、`mlp.shared_experts.down_proj`、`experts.0.down_proj` 与 `lm_head`：`ΔW` 余弦相似度 `>= 0.85` 且范数比 `∈ [0.94, 1.06]`；
   - `stage_a_scenario_valid`：Step-0 上报的 `extra["router_entropy"]` 有限且与冻结基线相对偏差 `<= 5%`（或绝对偏差 `<= 0.01`）；
   - `stage_b_no_nan_oom` & `stage_b_eval_probe_align`：全程零 NaN/Inf、尾段 5 步训练 Loss 相对偏移 `<= 1.5%`、64 条盲测集 Eval Loss 绝对偏差 `<= 0.01` **且** 相对偏差 `<= 0.8%`。
3. **硬件与算力资源合规校验器（防堆超大 CPU/内存作弊，达标不扣分）**：
   - `vram_budget_ok`：`dev_5090_2gpu` `<= 30.5 GB`（`bench_a100_4gpu` / `bench_h100_8gpu` `<= 74.0 GB`）；
   - `host_ram_budget_ok`：`dev_5090_2gpu` 全进程汇总峰值 `<= 220.0 GB`（`bench_a100_4gpu` `<= 256.0 GB`、`bench_h100_8gpu` `<= 512.0 GB`）；
   - `cpu_budget_ok`：`dev_5090_2gpu` `<= 24` 核（`bench_a100_4gpu` `<= 32` 核、`bench_h100_8gpu` `<= 64` 核），由 `taskset` / `OMP_NUM_THREADS` 及 Harbor 容器 cgroups 强制约束；
   - `startup_budget_ok`：各档位均 `<= 360.0s`。
4. **主优化目标**：最大化 `effective_tps_per_device`（相比当前最优相对提升 `>= 1.0%` 判定为 `KEEP`；Harbor `reward = speedup`）。
