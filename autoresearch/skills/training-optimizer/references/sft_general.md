# Skill: General SFT Training Optimization Playbook (L1 ~ L2, Hardware-Agnostic)

适用于 **S1 Dense Full SFT**（及多数 LLM SFT 场景）的硬件无关系统优化策略。按**收益/风险比从高到低**排序，优先针对 Profiler 最大瓶颈实施完整协同优化。

---

## Priority 1 (L1): Padding-Free Sequence Packing（通常是单卡 SFT 最大收益项）

- **诊断信号**：`avg_seq_len` 远小于 `max_seq_len`（如平均 600 vs 2048），或 batch 内最长样本拉高大量无效 padding 计算。
- **实现策略**：
  1. 在每个全局 step（固定 `global_batch_size` 条样本，不改变优化器步数与收敛动力学）内，将样本首尾拼接成 1D 紧凑张量 `packed_input_ids: [1, total_tokens]`、`packed_labels: [1, total_tokens]`、`position_ids`（每条样本从 `0` 重新计数！）；
  2. 记录 `cu_seqlens`（累计长度数组 `[0, L_1, L_1+L_2, ...]`）与 `max_seqlen`；
  3. **严防跨样本注意力泄漏**：
     - 若有 `flash_attn_varlen_func`，直接传 `cu_seqlens_q=cu_seqlens_k=cu_seqlens, causal=True`；
     - 若用 PyTorch 原生 Attention，可构建 block-diagonal causal mask 或使用 `torch.nn.attention.flex_attention`；
  4. **严防跨样本 Shift Loss 泄漏**：每条子样本的最后一个 token 的 label 不应预测下一条样本的第一个 token！必须将拼接后每条样本末尾对应的 shift label 设为 `-100`（或对每条子样本单独做 `labels[:-1] = labels[1:]; labels[-1] = -100` 再拼接）！
  5. 若拼接总长超过单次前向显存容量，按 token 上限切分成 1~2 个紧凑 micro-batch 做梯度累积，且按**各 micro-batch 有效 label token 数占比**加权 loss，保证与未打包版本**数学完全等价**。

## Priority 2 (L1): 零开销数据流水线（DataLoader & H2D Overlap）

- **诊断信号**：Profiler 中 `dataloader_h2d` 或 `cpu_ops_and_launch` 占比 > 8%。
- **实现策略**：
  1. 预加载冻结 `train_slice.jsonl` 到内存（几百条样本仅占数 MB），消除训练期磁盘 I/O 与 JSON 解析；
  2. 在 `DataLoader` 中开启 `pin_memory=True` + `num_workers=2~4` + `persistent_workers=True`，配合 `tensor.to(device, non_blocking=True)` 实现 H2D 拷贝与计算重叠；
  3. 提前把整轮 `stage_b` 所需样本整理为连续 `torch.Tensor` 列表，减少 Python 循环拼装开销。

## Priority 3 (L2): 消除 `[B, S, Vocab]` 巨型 Logits 显存墙（Chunked / Fused Cross-Entropy）

- **诊断信号**：`peak_mem_allocated_gb` 接近显存预算，或 Profiler 中 `aten::nll_loss` / `log_softmax` 耗时与显存占比高（Qwen 词表高达 ~151,936，`[B, S, 152K]` FP32 logits 轻易吃掉数 GB 显存！）。
- **实现策略**：
  1. **Chunked Linear Cross-Entropy**（纯 PyTorch 即可写，零额外依赖）：不一次性对全序列做 `lm_head(hidden)`，而是将 `hidden_states` 沿 token 维切成 chunk（如 `chunk_size = 1024` 或 `2048`），逐块计算 `lm_head` + `cross_entropy(..., reduction="sum")` 并利用 `torch.utils.checkpoint` 重算前向 logits，峰值显存立降 30%~60%，且数学完全等价；
  2. 若环境装有 `liger_kernel`，可直接替换为 `LigerFusedLinearCrossEntropyLoss`（速度与显存双杀）。

## Priority 4 (L2): 显存与多卡并行编排（FSDP2 + Selective Recompute）

- **单卡显存吃紧时**：优先对 Attention 或整个 TransformerBlock 启用 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`，再换取更大 micro-batch 减少梯度累积次数。
- **多卡（2 卡 5090 / 8 卡）时**：
  1. 用 PyTorch 原生 **FSDP2 (`fully_shard`)** 逐层包裹 `TransformerBlock` 与根模型，开启 `reshard_after_forward=True`（显存紧张）或 `False`（显存宽裕，相当于 ZeRO-2，减少反向 AllGather 通信！）；
  2. 显式预取（FSDP2 `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch`）隐藏 AllGather 与计算。
