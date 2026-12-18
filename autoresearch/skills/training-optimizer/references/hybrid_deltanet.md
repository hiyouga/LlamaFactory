# Skill: Hybrid Linear-Attention (Gated DeltaNet + Full Attention) Training Optimization

适用于 **Qwen3.5-4B / Qwen3.5-9B / Qwen4-27B** 等 3:1 异构混合注意力架构（3 层 Gated DeltaNet + 1 层 Gated Full Attention + 248K 超大词表）。

---

## Priority 1 (L1/L3): Chunkwise Parallel Gated DeltaNet（消除序列长度上的 Python 串行循环！）
- **诊断信号**：Profiler 显示 75% 的层（`linear_attn`）耗时占总 step 时间的 50%+，且存在大量微小 kernel launch。
- **核心优化**：
  1. 朴素 DeltaNet 沿时间维 `for t in range(S):` 逐步递推，GPU 利用率极低；
  2. 改写为 **Chunkwise Parallel DeltaNet（WY 表示分块并行，chunk_size = 64）**：块内完全转化为矩阵乘法（走 Tensor Core BF16/TF32 GEMM），仅在块边界做状态递推，或直接编写轻量 **Triton Chunkwise DeltaNet Kernel**（若环境安装了 `fla` / `flash-linear-attention`，可直接调用其 `chunk_gated_delta_rule`）；
  3. 同步用 `F.conv1d(..., groups=dim)` 或 `causal_conv1d` 融合短卷积与 SiLU 门控。

## Priority 2 (L2): 248,320 超大词表 Chunked / Fused Linear Cross-Entropy
- **诊断信号**：`vocab_size = 248,320` 是普通 Llama (32K) 的近 8 倍！单次 `[B, S, 248320]` FP32 logits 轻易吃掉 4~8 GB 显存和大量 HBM 带宽。
- **核心优化**：沿 token 维分块（`chunk_size = 512~1024`）配合 `torch.utils.checkpoint` 计算 `lm_head + cross_entropy(..., reduction="sum")`，或调用 `LigerFusedLinearCrossEntropyLoss`。

## Priority 3 (L1): 异构 Padding-Free Sequence Packing
- 对 Full Attention 层：使用 `cu_seqlens` 的 `flash_attn_varlen_func` 或 `flex_attention` 隔离跨样本注意力；
- 对 Gated DeltaNet 层 & Causal Conv1d：**严防跨样本状态泄漏！** 在样本边界处必须将 DeltaNet 递归状态 `S` 清零并阻止 Conv1d 跨样本卷积（传 `cu_seqlens` 或按样本边界 mask 衰减门控 `g = 0`）。

## Priority 4 (L2): 2 卡 5090 FSDP2 + 异构差异化 Activation Checkpointing
- 用 `torch.distributed.fsdp.fully_shard` 逐层包裹 32 个 Decoder Layer（`reshard_after_forward=True`）；
- **差异化重计算**：Gated DeltaNet 层显存占用大但块内算力密度低、Full Attention 层显存小；优先只对 DeltaNet 层或 MLP 层做 Selective Checkpointing，可同时压低显存并减少重算耗时！
