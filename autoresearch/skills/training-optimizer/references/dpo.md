# Skill: Direct Preference Optimization (DPO) Training Optimization

适用于 **S5 DPO Preference Alignment**，核心特征是：**同时涉及可训练策略模型 $\pi_\theta$ 与冻结参考模型 $\pi_{\text{ref}}$，且每条样本包含 `(chosen, rejected)` 两条共享前缀的序列**。

---

## Priority 1 (L1/L2): Chosen + Rejected 合并单次前向与紧凑化
- 朴素实现会分别对 `chosen` 和 `rejected` 调两次 `model()`，引入双倍 kernel launch 与 FSDP 权重通信。
- **核心优化**：
  - 将同一 microbatch 内的 `chosen` 与 `rejected` 沿 batch 维（或变长打包为一条 packed sequence）合并成**单次前向 + 单次反向**，算完每条序列响应段（`labels != -100`）的 FP32 log-prob 之和后，再拆回计算 DPO 损失；
  - **248K 词表切块 Log-Softmax**：不要物化 `[2*B, L, V]` 全词表 log-probs！仅在有效响应 token 上按块计算 `log_softmax(hidden @ W_lm.T)[target_ids]`，可省下数 GB 显存与大量无效投影算力。

## Priority 2 (L2): 高效管理冻结参考模型 $\pi_{\text{ref}}$
- **诊断信号**：在 2×5090 上同时常驻两份 4B BF16 权重（策略 + 参考）会多占 8 GB 显存，或每步重复对参考模型做低效通信。
- **核心优化思路（保持与冻结 $\pi_{\text{ref}}$ 严格数学等价）**：
  1. **严格无梯度模式**：$\pi_{\text{ref}}$ 前向全程包在 `torch.no_grad()` / `inference_mode()` 中，绝不保存激活图；
  2. **评估双卡布局**：在 2×5090（64 GB 总显存）上用 `scripts/vram_ledger.py` 精确算账——策略模型若采用 2-Stage Pipeline（每卡只占 ~4 GB 权重 + 优化器状态 ~16 GB），冻结参考模型按相同切分每卡仅多占 ~4 GB（零梯度零优化器状态！），**总显存完全可在 26–28 GB 内全 GPU 常驻**，免去每步 CPU-GPU 搬运；
  3. **多轮样本复用分析**：若在 Stage B 内冻结参考模型完全不变，注意确保 `startup_and_warmup_sec <= max_startup_sec` 且不违反样本覆盖与计时真实性红线。

## Priority 3 (L1/L3): 严格保持 DPO 数值与上报契约
- 对数似然必须在 FP32 下沿响应段求和（`sum`，非 `mean`，除非题目另有规定），并与 `dpo_beta = 0.1` 严格匹配；
- 务必在 `telemetry.on_step_end(..., extra={"chosen_logps": ..., "rejected_logps": ..., "reward_margin": ...})` 中如实上报批次均值以通过 Stage A DPO 专属校验器；
- 导出 `--output-ckpt` 时仅导出更新后的策略模型 $\pi_\theta$ 标准 HF safetensors 权重。
