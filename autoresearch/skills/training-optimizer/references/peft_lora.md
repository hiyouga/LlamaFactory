# Skill: PEFT LoRA Distributed Training Optimization

适用于 **S3 PEFT LoRA SFT（如 Qwen3.5-9B / GLM5.3f）**，核心特征是：**底座参数完全冻结（无梯度、无优化器状态），可训练参数仅占 ~0.5%–2%**。

---

## Priority 1 (L2): 消除冻结底座的冗余通信与梯度图
- **诊断信号**：在普通 FSDP2 下，每步仍对几十 GB 冻结底座权重反复 AllGather，且底座线性层保留了不必要的 autograd 上下文。
- **核心优化**：
  1. 明确冻结底座 `param.requires_grad_(False)`，确保梯度同步与 AdamW 仅覆盖 LoRA `A/B` 参数（仅几十 MB，AllReduce 几乎零耗时！）；
  2. 在多卡无 NVLink 环境下（如 2× RTX 5090），对比 **2-Stage Pipeline Parallel** vs **FSDP2（冻结底座 `reshard_after_forward=False` 或局部常驻）**：9B BF16 底座仅 ~18 GB，拆到 2 张 32GB 卡上每卡仅 ~9 GB，完全可以**零权重通信常驻 GPU**！

## Priority 2 (L3): 合并同输入 LoRA 旁路（QKV / GateUp Fused LoRA）
- 对共享同一输入 $x$ 的多个 LoRA 投影（如 `q_proj / k_proj / v_proj` 或 `gate_proj / up_proj`）：
  - 将各自的 `lora_A` 拼接为一次大 GEMM `x @ cat(A_q, A_k, A_v)^T`，再分别乘 `B` 并写回，减少 3× 的小矩阵 kernel launch 与 `x` 重复读显存。
  - **导出约束**：Stage A 导出时必须拆回独立的 `*.lora_A.weight` / `*.lora_B.weight` 键名，且保持 `base_model` 冻结键零变动！

## Priority 3 (L1/L2): 大词表切块交叉熵 + 去填充压缩
- 冻结底座下激活与 248K 词表 logits 往往成为最大显存与算力瓶颈：
  - 仅对 `shift_labels != -100` 的有效响应行做切块 Linear Cross-Entropy；
  - 对非填充 token 做紧致化（compaction / packing）消除 padding 投影浪费。
