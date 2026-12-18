---
name: training-optimizer
description: Research-Boost style optimization workflow, executable diagnostic/verification scripts (VRAM ledger, synthetic equivalence check, layer A/B microbenchmark), and domain playbooks for autonomously optimizing standalone pure-PyTorch LLM training code (Dense, Hybrid DeltaNet, Sparse MoE, CUDA 5090/H100).
---

# Training Optimizer Skill (Research-Boost Workflow)

Use this skill during every AutoResearch optimization turn (or manual standalone training optimization session) to maximize `effective_tps_per_device` under strict mathematical equivalence and VRAM budgets.

## 1. Mandatory 5-Step Research-Boost Loop

### Step 1 — Quantify Before Touching Code (Don't Guess)
1. Read `state_summary.md` thoroughly:
   - If the previous turn was **`KEEP`**: inspect the Before → After delta (`TPS`, `VRAM`, `Eval Loss`) and preserve what made it faster.
   - If the previous turn was **`DISCARD`**: read the **Post-Mortem** (`candidate.diff`, full `failure_reasons`, `error_log_tail`, and candidate profiler) and identify the exact root cause (numerical/key mismatch, OOM, or net slowdown) before planning the next move.
2. Read the **Profiler Hotspots** and identify the single largest time sink (`cpu_ops_and_launch`, `communication`, `device_compute`, or `dataloader_h2d`).
3. Run the **VRAM & Roofline Ledger** before changing parallelism, offload, `micro_batch_size`, or activation checkpointing:
   ```bash
   python3 <skill_dir>/scripts/vram_ledger.py --config-json <model_dir>/config.json --num-gpus 2 --vram-budget-gb 30.0 --mbs 4 --seq-len 512
   ```

### Step 2 — Choose High-Leverage Coherent Scope (Think Big First)
- Consult the matching domain reference(s) under `<skill_dir>/references/`:
  - General SFT (Packing, Chunked CE, FSDP2, Checkpointing): `references/sft_general.md`
  - Hybrid Gated DeltaNet + GQA (Qwen3.5 / Qwen4): `references/hybrid_deltanet.md`
  - Sparse MoE (OLMoE / DeepSeek): `references/moe_dist.md`
  - NVIDIA RTX 5090 / CUDA (Blackwell `sm_120`, Triton, `torch.compile`): `references/cuda_5090.md`
  - New model v0 bootstrap: `references/scaffold_bootstrap.md`
- **Avoid half-step valley traps**: when a major bottleneck (>30% runtime) requires coupled changes across `model.py`, `parallel.py`, and `train.py` (for example: 3D stacked experts + `torch._grouped_mm` + removing `CPUOffloadPolicy`, OR Sequence Packing + varlen SDPA + equivalent loss weighting), implement the **complete coherent optimization** in one turn rather than splitting coupled pieces into regressive half-steps.
- **Hard invariants vs Free trade-offs**:
  - **LOCKED**: `global_batch_size`, LR schedule, AdamW math, exact sample multiset coverage, `labels == -100` masking, and lossless HF `safetensors` checkpoint export keys.
  - **FREE**: `micro_batch_size`, `grad_accum`, selective activation checkpointing, FSDP2 `reshard_after_forward` / prefetch / EP / offload removal, and VRAM usage up to `vram_budget_gb`.

### Step 3 — Implement Cleanly Inside `workspace/`
- Edit ONLY files inside `workspace/`. Never touch `harness/`, `benchmarks/`, `pipeline/`, `skills/`, or run `git` commands.
- If you pack or fuse weights internally (QKV, GateUp, 3D stacked `[E, I, H]` experts), ensure `from_pretrained` loads standard HF weights AND `export_hf_safetensors` splits them back losslessly to exact original HF key names.

### Step 4 — Fast Local Pre-Flight Verification (Catch Bugs & Regressions in <10s!)
Before ending your turn and invoking the expensive Frozen Judge, run these fast local checks:

1. **Syntax Check**:
   ```bash
   python3 -m py_compile workspace/*.py
   ```
2. **Synthetic 1-Step Equivalence + HF Export Roundtrip Check** (for any `model.py` math / fusion / layout refactor):
   ```bash
   python3 <skill_dir>/scripts/equiv_check.py --repo-root . --workspace workspace --ref-commit HEAD
   ```
   Verifies forward `loss` & `logits`, `aux_loss` (if MoE), 1-step AdamW `ΔW` cosine/norm alignment, and exact HF `safetensors` key roundtrip on a tiny 2–4 layer synthetic model in ~3 seconds.
3. **A/B Forward+Backward Microbenchmark** (catches negative-speedup refactors in ~3 seconds!):
   ```bash
   python3 <skill_dir>/scripts/microbench_layer.py --repo-root . --workspace workspace --ref-commit HEAD --dtype bf16
   ```
   If the candidate is slower than `HEAD` on the microbenchmark, diagnose and fix it *before* submitting!

### Step 5 — Concise Handoff Summary
End your turn with exactly 3 concise lines so the outer Lab Notebook records your experiment cleanly:
- `Hypothesis`: What bottleneck you targeted and the mechanism implemented.
- `Files Changed`: List of modified files in `workspace/`.
- `Expected Gain`: Expected speedup / VRAM delta and local pre-flight check outcome.
