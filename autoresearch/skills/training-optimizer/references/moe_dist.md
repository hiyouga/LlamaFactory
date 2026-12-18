# Skill: Sparse MoE Distributed Training Optimization (EP + Grouped GEMM + FSDP2)

适用于 **OLMoE-1B-7B (64 Experts Top-8)**、**DeepSeek-V2-Lite (MLA + 64 Experts)**、**DeepSeekV4f** 等稀疏 MoE 架构。

---

## Priority 0 (L2): 消除 `CPUOffloadPolicy` + 3,072 碎片张量带来的 CPU AdamW 瓶颈
- **诊断信号**：Profiler 中 `cpu_ops_and_launch` 超过 60%（大量 `aten::to`、`aten::_to_copy`、`aten::copy_`、`aten::add_`、`aten::mul_`），而 GPU 显存远低于上限（如仅 8–20 GB / 30.5 GB）。
- **核心优化**：
  1. **将 64 个专家堆叠为 3D 参数张量**（`[E, I, H]` / `[E, H, I]`）不仅加速计算，还将每层 192 个碎片参数合并为 3 个连续张量（全模型从 ~3,200 个参数降至 ~180 个），让 FSDP2 AllGather/ReduceScatter 与 AdamW（`foreach=True` / `fused=True`）的 CPU Launch 与元数据拷贝开销直降一个数量级；
  2. **按显存预算去除或改为选择性 CPU Offload**：例如 6.9B 模型在 2×32GB 5090 上每卡分片权重仅 ~6.9 GB，若将专家参数保留在 GPU 上（配合激活重计算或仅对部分层启用 offload，并使用 `AdamW(foreach=False)` 或 GPU `fused=True` 避免临时大缓冲区峰值 OOM），可消除每步数秒级的 PCIe H2D/D2H 与 CPU 优化器串行步进；
  3. **导出前无损拆回**：若合并了专家 3D 参数，在 `save_checkpoint` 中务必拆回原始 HF `experts.{e}.{gate,up,down}_proj.weight` 键名以通过 Stage A `ΔW` 与 Stage B 盲测校验。

## Priority 1 (L3): 消除 Python `for expert in range(E):` 循环 → Token Permutation + Grouped GEMM
- **诊断信号**：Profiler 中有 64 × 3 × N_layers 次极小 Linear/GEMM kernel launch，GPU 计算单元大部分时间在空转等 CPU 发射。
- **核心优化**：
  1. 将 64 个专家的 `gate_proj / up_proj / down_proj` 在内存中堆叠为 3D 参数张量 `[E, H, I]`（**导出 checkpoint 前必须无损拆回 `experts.{e}.*` 键名！**）；
  2. Router Top-K 后，用 `torch.argsort(expert_indices)` 一次性将所有 `(token, top_k)` 按目标专家 ID 重排为连续内存块；
  3. 使用 `torch._grouped_mm`（PyTorch 2.6+ 原生支持 Blackwell/Hopper！）或 Triton Grouped GEMM 一次完成全部专家的前向与反向计算，再 `scatter_add_` 乘回路由权重。

## Priority 2 (L2/L4): 2 卡 / 多卡 Expert Parallelism (EP) + All-to-All 通信重叠
- 64 个专家均匀切分到 2 张 5090（每卡 32 个本地专家，静态显存直接减半！）：
  1. Dispatch：按目标卡统计每个 Rank 的 token 计数，调用 `dist.all_to_all_single` 分发 token；
  2. 本地执行 Grouped GEMM；
  3. Combine：再次 `dist.all_to_all_single` 回收输出并加权合并；
  4. **Overlap**：将 Attention / Shared Expert 计算与 MoE All-to-All 通信在独立 CUDA Stream 上重叠执行（或按 Micro-batch 双流交错）。

## Priority 3 (L1/L3): 保持 Router `aux_loss` 数学严格等价
- **防踩坑**：无论怎么重排 Token 或做 EP 切分，Load-Balancing `aux_loss` 必须基于完整的全局（或每步等效）Router 概率与专家分配频率计算，并在 `telemetry.on_step_end(..., extra={"aux_loss": ...})` 中如实上报；不得引入未授权的 Token Dropping 或修改 `top_k`。
