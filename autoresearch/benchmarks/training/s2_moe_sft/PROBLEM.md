# Problem S2: Multi-GPU Sparse MoE Distributed SFT (`s2_moe_sft`)

## 1. 任务目标

稀疏混合专家（MoE）模型是通用训练框架性能损耗最严重的场景之一：朴素按专家循环执行会产生大量小核 Launch 与显存碎片，而跨卡专家并行（EP）与参数切分（FSDP2）又涉及复杂的 All-to-All Token 分发/回收与负载均衡路由。

本题要求你在 **2× NVIDIA RTX 5090 (64 GB)** 上，针对 **64 专家稀疏 MoE 模型（`allenai/OLMoE-1B-7B-0924`，总参 6.9B / 激活 1.3B，Top-8 路由 + QK-Norm）**，在严格保证主 Loss、Router 辅助负载均衡 Loss（`aux_loss`）、逐层 `ΔW`（含 Router Gate 与 Expert 权重）与盲测收敛对齐的前提下，优化 `workspace/` 中的独立纯 PyTorch 分布式 MoE 训练代码，最大化每卡有效非 Padding 吞吐 `effective_tps_per_device`。

---

## 2. 完整负载规格（与 `task.yaml` 严格同步）

| 维度 | `dev_5090_2gpu`（默认 2×5090 全参档） | `full_8gpu`（旗舰 MoE 档） |
| :--- | :--- | :--- |
| **目标模型** | **`allenai/OLMoE-1B-7B-0924`**（6.9B 总参 / 1.3B 激活） | **`DeepSeekV4f`** |
| **MoE 架构明细** | 16 层、`hidden_size = 2048`、`num_attention_heads = 16`（含 QK-Norm）、每层 **64 个 SwiGLU 专家**（`intermediate_size = 1024`）、**Top-8 路由**（`router_aux_loss_coef = 0.01`）、`vocab_size = 50304` | 大规模稀疏 MoE + MLA |
| **训练数据** | **`yahma/alpaca-cleaned`** 冻结预分词切片（`512` 条训练 / `64` 条隐藏盲测，`min_seq_len = 64`） | 同源冻结切片 |
| **最大序列长度** | `max_seq_len = 2048` | `max_seq_len = 4096` |
| **算法与精度** | **Full-Parameter MoE SFT**（主 Cross-Entropy Loss + Router Load-Balancing `aux_loss`），**BF16** 混合精度，纯 BF16 `AdamW`（`lr = 2.0e-5`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01`, `max_grad_norm = 1.0`），`seed = 42` | 同左 |
| **学习率调度** | Cosine Decay with Linear Warmup（基于 `--lr-total-steps`）：`num_warmup = max(1, int(lr_total_steps * 0.1))`；`step < num_warmup` 时 `lr_mult = (step + 1) / num_warmup`；之后余弦衰减至 `0` | 同左 |
| **批大小与步数** | `global_batch_size = 8`，`warmup_steps = 4`，`timed_steps = 20`，`total_steps = 24` | `global_batch_size = 32`，`6 + 34 = 40` |
| **硬件与红线** | **2× NVIDIA RTX 5090** (32 GB × 2, `sm_120`)；单卡 `peak_mem_reserved_gb <= 29.5 GB`；`startup_and_warmup_sec <= 240s` | 8× H100 SXM；`<= 74.0 GB` |

### 2.1 MoE 专项遥测与防作弊契约
- 调用 `telemetry.on_step_end(step=..., loss=..., sample_ids=..., extra={"aux_loss": float(aux_loss)})` 时，**必须在 `extra` 中如实上报每步的 Router `aux_loss`**（供 Frozen Judge 核验未被跳过路由或私自修改 Top-K / Token Drop）。
- 导出 `--output-ckpt` 时，即使内部把 64 个专家的权重合并为 3D 连续张量做 Grouped GEMM，导出前也必须无损拆回标准 HuggingFace `experts.{e}.{gate,up,down}_proj.weight` 键名。

---

## 3. 三层漏斗判分标准（Frozen Judge）

1. **硬正确性门槛（任一失败直接 `DISCARD` / `reward = 0.0`）**：
   - Static AST 审计 + 冻结文件 SHA-256 + Git 白名单（仅可修改 `workspace/`）；
   - Stage A Step-0 Forward Loss 对齐（`|loss - ref| <= 0.02` 且相对误差 `<= 1.0%`）+ **MoE `aux_loss` 对齐**（相对误差 `<= 5%`）；
   - Stage A Step-1 `ΔW` 权重增量对齐（抽样 `embed_tokens`、首/倒数第2/末层 `q_proj`、`o_proj`、`mlp.gate.weight`、`experts.0.down_proj.weight`、`lm_head`：余弦相似度 `>= 0.98` 且范数比 `∈ [0.94, 1.06]`）；
   - Stage B 健康度：零 NaN/Inf、末 5 步 Loss 相对差 `<= 3.0%`、步骤 `4..23` 共 160 条次样本 100% 精确覆盖、外部挂钟交叉核验通过；
   - Stage B 盲测 Frozen Eval Probe：`|eval - ref| <= 0.02` 或相对误差 `<= 1.2%`。
2. **资源可行性门槛**：全 Rank 最大 `peak_mem_reserved_gb <= 29.5 GB`、`startup_and_warmup_sec <= 240s`。
3. **主优化目标**：最大化有效非 Padding 吞吐 `effective_tps_per_device`（Harbor 终审 `reward = speedup`）。
