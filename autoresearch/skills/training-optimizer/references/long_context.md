# Skill: Long-Context LLM Training Optimization (16K ~ 32K+)

适用于 **S4 Long-Context Full SFT（16K / 32K+ 序列长度）**。长序列下内存与耗时同时受 **$O(L)$ 大词表 Logits / 激活** 与 **$O(L^2)$ Full Attention** 挤压。

---

## Priority 1 (L1/L2): 先算长序列显存账本，立刻消除 `[B, L, V]` Logits 爆炸
- 例如 `L = 16384, V = 248320` 时，单条序列的 BF16+FP32 logits 就高达 **`24.4 GB`**（瞬间 OOM！）。
- **必须第一时间解决**：
  1. 仅抽取 `shift_labels != -100` 的监督位置，并在 token 维度按 `chunk = 1024~2048` 切块做 **Chunked / Fused Linear Cross-Entropy**，把 24 GB logits 峰值直接压到 `< 1.5 GB`；
  2. 对 Full Attention 层与 Linear Attention（DeltaNet）层启用精细化选择性激活重计算，先保证 16K/32K 在预算内稳定不 OOM。

## Priority 2 (L2/L4): 按硬件拓扑自主选择最优并行切分策略
不要盲目套用某一种固定并行，用 `scripts/vram_ledger.py` + Profiler 结合实测选择：
- **2× RTX 5090（PCIe 无 NVLink，4B 级模型）**：
  - 优先评估 **2-Stage Pipeline Parallelism**（每卡常驻一半层，免权重 AllGather，只传激活） vs **序列维度切分（如 Ring Attention / DeepSpeed-Ulysses All-to-All）**；
  - 若单条 16K 序列单卡放不下全层激活，可采用序列并行分摊激活显存，并用 FlashAttention / SDPA 保证精确全因果数学等价（切分序列时务必注意 RoPE 位置偏移与负载均衡切分，例如 Zig-Zag / Striped 因果切分避免前半段和后半段算力倾斜！）。
- **8× H100 SXM（NVLink 高带宽，27B+ 模型）**：
  - 结合 FSDP2 + 序列并行（Ulysses / Ring）在 NVLink 上重叠通信与计算。

## Priority 3 (L3): 消除长序列下的内核启动与内存带宽瓶颈
- 对 Full Attention 始终走 FlashAttention / 内存高效 SDPA，严禁物化 `[B, H, L, L]` 显式注意力矩阵；
- 对混合架构中的线性注意力（如 Gated DeltaNet）采用分块并行（chunkwise）与融合 Triton 核，避免长序列下 $O(L)$ Python 循环成为绝对瓶颈；
- 注意多卡协作处理同一条长样本时，上报给 `BenchTelemetry.on_step_end` 的全局 `sample_ids` 不可重复计数！
