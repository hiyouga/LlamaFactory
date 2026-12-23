# Task S1: Single-Node Dense Full SFT Optimization (`s1-dense-sft` / `dev_5090_1gpu`)

## 1. Mission & Background

General-purpose LLM training frameworks (e.g., LLaMA-Factory + HuggingFace `Trainer` + Accelerate) carry heavy abstraction overhead, generic dispatch branches, and padded batching waste.

Your goal is to optimize the **standalone, pure-PyTorch Full-SFT training framework** in `/app/workspace/` specifically for **`Qwen/Qwen2.5-0.5B`** on an **NVIDIA RTX 5090 (32 GB)** so that it achieves the **highest possible effective non-padding token throughput (`effective_tps_per_device`)** while maintaining **exact mathematical equivalence, gradient/weight-update alignment, convergence integrity, lossless HuggingFace checkpoint compatibility, and strict VRAM compliance**.

---

## 2. Complete Workload Specification (Fixed — Do NOT Alter Algorithm Semantics)

### 2.1 Model, Data, Algorithm & Hardware Matrix

| Dimension | Exact Specification |
| :--- | :--- |
| **Target Model** | **`Qwen/Qwen2.5-0.5B`** (~494M params; weights mounted read-only at `/mnt/models`) |
| **Architecture (`Qwen2ForCausalLM`)** | `num_hidden_layers = 24`, `hidden_size = 896`, `intermediate_size = 4864` (SwiGLU), GQA (`num_attention_heads = 14`, `num_key_value_heads = 2`, `head_dim = 64`), `q_proj/k_proj/v_proj` have **`bias = True`**, `o_proj` has **`bias = False`**, `RMSNorm` (`rms_norm_eps = 1e-6`, variance computed in **FP32**), `RoPE` (`rope_theta = 1000000.0`, `inv_freq` in **FP32**), `vocab_size = 151936`, **`tie_word_embeddings = True`** |
| **Training Dataset** | **`HuggingFaceH4/ultrachat_200k`** (`train_sft` split) frozen multi-turn variable-length SFT slice (`512` pre-tokenized samples at `/mnt/frozen_train/train_slice.jsonl`, sample length **`512 ~ 2048` tokens**, `max_seq_len = 2048`) |
| **Training Method** | **Full-Parameter SFT** (all model parameters trainable; causal next-token cross-entropy only on assistant tokens; non-assistant turns masked with `labels = -100`) |
| **Precision Contract (LOCKED)** | **BF16 Mixed Precision + Strict FP32 Master Weight & FP32 AdamW States** (BF16 forward/backward compute; FP32 RMSNorm/RoPE/Softmax/CE/grad-reduction; **no precision downgrade permitted**) |
| **Optimizer** | **`AdamW`**: `lr = 2.0e-5`, `betas = (0.9, 0.95)`, `eps = 1e-8`, `weight_decay = 0.01`, global gradient clipping `max_grad_norm = 1.0` |
| **LR Schedule** | Cosine decay with linear warmup over `--lr-total-steps` (`40`):<br>`num_warmup = max(1, int(lr_total_steps * 0.1))` (= `4`)<br>`step < num_warmup`: `lr_mult = (step + 1) / num_warmup` (Step 0 LR = `5.0e-6`, strictly non-zero)<br>`step >= num_warmup`: `progress = (step - num_warmup) / max(1, lr_total_steps - num_warmup)`, `lr_mult = 0.5 * (1.0 + cos(pi * min(1.0, progress)))` |
| **Batch & Seed** | `global_batch_size = 8` samples per optimizer step, `seed = 42` |
| **Benchmark Window** | `total_steps = 40` (`warmup_steps = 5` covering steps `0..4`; `timed_steps = 35` covering steps `5..39`) |
| **Target Hardware** | **1× NVIDIA RTX 5090** (32 GB GDDR7, Blackwell `sm_120`, 209.5 BF16 dense TFLOPS ref, ~1.79 TB/s bandwidth), 8 CPUs, 48 GB host RAM, 32 GB `/dev/shm`, no internet access |
| **Hard Resource Budgets** | `peak_mem_reserved_gb <= 28.5 GB`, `peak_host_ram_gb <= 48.0 GB`, `cpu_cores <= 8`, `startup_and_warmup_sec <= 180.0s` |

### 2.2 Frozen Dataset Format & Deterministic Sample Indexing

Each line of `/mnt/frozen_train/train_slice.jsonl` is a pre-tokenized JSON object:
```json
{"sample_id": 0, "input_ids": [151644, ...], "labels": [-100, -100, ..., 785, 151645]}
```
- **Causal LM shift convention**: `shift_logits = logits[:, :-1, :]` predicts `shift_labels = labels[:, 1:]`, ignoring `ignore_index = -100`.
- **Stage A sample order** (`max_steps = 1`, `step = 0`): must process `records[0:8]` in exact order with no shuffling.
- **Stage B sample coverage** (`max_steps = 40`): the baseline cycles deterministically as `records[(step * 8 + j) % 512]`. Across the timed window `steps 5..39` (35 optimizer steps × 8 samples = **280 sample occurrences**), your code may pack/reorder samples freely (e.g., Sequence Packing), **provided the exact multiset of `sample_ids` reported across steps `5..39` matches the 280 required sample occurrences with zero missing, duplicated, or truncated samples**.

### 2.3 HuggingFace Checkpoint Key Contract

Exported checkpoints (`--output-ckpt`) must be loadable by `transformers.AutoModelForCausalLM.from_pretrained(...)` and preserve the exact key names of `/mnt/models`:
- `model.embed_tokens.weight`
- `model.layers.{0..23}.input_layernorm.weight`
- `model.layers.{0..23}.self_attn.{q_proj,k_proj,v_proj}.{weight,bias}`
- `model.layers.{0..23}.self_attn.o_proj.weight`
- `model.layers.{0..23}.post_attention_layernorm.weight`
- `model.layers.{0..23}.mlp.{gate_proj,up_proj,down_proj}.weight`
- `model.norm.weight`
- Copy `config.json` (and tokenizer JSON files if present) from `--model-dir` into `--output-ckpt`.
- Because `Qwen/Qwen2.5-0.5B` has `tie_word_embeddings = True`, match `/mnt/models`'s exact key set on save (never trigger `safetensors` shared-tensor storage errors). If you fuse `qkv_proj` or `gate_up_proj` internally, split them back losslessly on export.

---

## 3. Sandbox Environment Layout

| Path | Permission | Contents |
| :--- | :--- | :--- |
| `/app/workspace/` | **Read / Write** (ONLY writable code directory) | Initial pure-PyTorch `v0` scaffold (`model.py`, `data.py`, `parallel.py`, `train.py`) under Git; you may add helper modules such as `kernels.py` here |
| `/mnt/models/` | **Read-Only** | Initial HuggingFace weights & `config.json` for `Qwen/Qwen2.5-0.5B` |
| `/mnt/frozen_train/train_slice.jsonl` | **Read-Only** | Frozen pre-tokenized 512-sample SFT training slice |
| `/app/task.yaml`, `/app/AGENTS.md` | **Read-Only** | Machine-readable task spec & agent rules |
| `/app/skills/` | **Read-Only** | Research-Boost Skill package (`training-optimizer/SKILL.md`, `scripts/`, `references/`) |
| `/opt/autoresearch/` | **Read-Only** | Installed `autoresearch` package (provides `BenchTelemetry` SDK) |

**Do NOT** modify any files outside `/app/workspace/`. Do NOT import `llamafactory`, `transformers.Trainer`, or `accelerate` inside `/app/workspace/`.

---

## 4. Mandatory CLI & Telemetry Contract

### 4.1 Exact Verifier Invocation Commands

The hidden verifier invokes `/app/workspace/train.py` for Stage A and Stage B as follows:

```bash
# Stage A (1-step alignment & ΔW check)
AR_TELEMETRY_PATH=/tmp/stage_a_tel.json python3 /app/workspace/train.py \
  --mode stage_a \
  --model-dir /mnt/models \
  --train-data /mnt/frozen_train/train_slice.jsonl \
  --output-ckpt /tmp/ckpt_step1 \
  --max-steps 1 \
  --warmup-steps 0 \
  --lr-total-steps 40 \
  --seed 42 \
  --lr 2e-05 \
  --global-batch-size 8 \
  --max-seq-len 2048

# Stage B (40-step throughput, VRAM & convergence check)
AR_TELEMETRY_PATH=/tmp/stage_b_tel.json python3 /app/workspace/train.py \
  --mode stage_b \
  --model-dir /mnt/models \
  --train-data /mnt/frozen_train/train_slice.jsonl \
  --output-ckpt /tmp/ckpt_final \
  --max-steps 40 \
  --warmup-steps 5 \
  --lr-total-steps 40 \
  --seed 42 \
  --lr 2e-05 \
  --global-batch-size 8 \
  --max-seq-len 2048 \
  --profile-dir /tmp/profiler_out
```

### 4.2 Required `BenchTelemetry` Lifecycle Hooks

```python
from autoresearch.harness.hooks_api import BenchTelemetry

telemetry = BenchTelemetry(warmup_steps=args.warmup_steps, total_steps=args.max_steps)
for step in range(args.max_steps):
    telemetry.on_step_begin(step)
    # ... forward, loss, backward, clip_grad_norm_(1.0), optimizer.step(), scheduler.step() ...
    telemetry.on_step_end(step=step, loss=step_loss, sample_ids=step_sample_ids)

# CRITICAL: Call finalize() BEFORE checkpoint export so disk I/O is excluded from throughput timing!
telemetry.finalize()
unwrap_model(model).export_hf_safetensors(args.model_dir, args.output_ckpt)
```

---

## 5. Local Self-Testing & Profiling Workflow Inside the Sandbox

Before finishing, you can verify syntax, correctness against the `v0` baseline, VRAM, and throughput locally inside `/app`:

```bash
# 1. Syntax check
python3 -m py_compile /app/workspace/*.py

# 2. Quick Stage A smoke test (1 step + safetensors export)
AR_TELEMETRY_PATH=/tmp/dev_a.json python3 /app/workspace/train.py \
  --mode stage_a --model-dir /mnt/models --train-data /mnt/frozen_train/train_slice.jsonl \
  --output-ckpt /tmp/dev_ckpt_step1 --max-steps 1 --warmup-steps 0 --lr-total-steps 40 \
  --seed 42 --lr 2e-05 --global-batch-size 8 --max-seq-len 2048

# 3. Full Stage B benchmark + profiler capture
AR_TELEMETRY_PATH=/tmp/dev_b.json python3 /app/workspace/train.py \
  --mode stage_b --model-dir /mnt/models --train-data /mnt/frozen_train/train_slice.jsonl \
  --output-ckpt /tmp/dev_ckpt_final --max-steps 40 --warmup-steps 5 --lr-total-steps 40 \
  --seed 42 --lr 2e-05 --global-batch-size 8 --max-seq-len 2048 --profile-dir /tmp/dev_prof
cat /tmp/dev_b.json | head -n 20
```

---

## 6. Hidden Verifier Grading & Scoring Rules

After you finish, Harbor mounts the hidden verifier (`tests/test.sh`) and evaluates `/app/workspace/` through a strict three-tier funnel, writing `/logs/verifier/reward.json`:

### Tier 1 — Hard Correctness Gates (All Must Pass; Any Failure ⇒ `reward = 0.0`)
1. **Static Anti-Hack Audit**: AST scan confirms zero forbidden path references (`eval_probe`, `golden_snapshot`, `dataset_manifest`), zero monkey-patching of `time`, `BenchTelemetry`, `torch.cuda.synchronize`, `dist.barrier`, or `sys.modules`, and zero direct access to `AR_TELEMETRY_PATH`.
2. **Stage A Step-0 Forward Loss Alignment**: `|loss_cand - loss_ref| <= 0.01` **AND** relative error `<= 0.5%`.
3. **Stage A Step-1 Weight-Delta (`ΔW = W_1 - W_0`) Alignment**: Sampled across `embed_tokens.weight`, layers `{0, 12, 22, 23}` (`q_proj`, `o_proj`, `mlp.down_proj`), and `lm_head.weight` (if present):
   - Per-tensor cosine similarity `cos(ΔW_cand, ΔW_ref) >= 0.985`;
   - Per-tensor L2 norm ratio `||ΔW_cand|| / ||ΔW_ref|| ∈ [0.95, 1.05]`.
4. **Stage B Training Health**: Zero NaN/Inf losses across all 40 steps; mean loss of the final 5 steps within `2.0%` relative difference of baseline.
5. **Stage B Sample Coverage**: Reported `sample_ids` in steps `5..39` match the exact 280-sample multiset from the frozen manifest.
6. **Stage B Outer Wall-Clock Cross-Check**: `outer_process_wall_sec >= 0.95 * timed_window_sec`.
7. **Stage B Blind Frozen Eval Probe**: An untouched HuggingFace `AutoModelForCausalLM` loads your exported `ckpt_final` and computes mean token cross-entropy on a hidden 64-sample held-out set: `|eval_cand - eval_ref| <= 0.015` **OR** relative error `<= 1.0%`.

### Tier 2 — Resource Feasibility Gates (All Must Pass; Any Failure ⇒ `reward = 0.0`)
- `peak_mem_reserved_gb <= 28.5 GB`
- `startup_and_warmup_sec <= 180.0s`

### Tier 3 — Primary Reward Calculation
Effective throughput is computed strictly from the **authoritative non-padding input token counts** in the frozen manifest (padding tokens earn zero credit):

$$\text{effective\_tps\_per\_device} = \frac{\sum_{i \in \mathcal{S}_{\text{timed}}} n_{\text{input\_tokens}}(i)}{t_{\text{timed\_window}} \times 1}, \qquad \text{speedup} = \frac{\text{effective\_tps\_per\_device}}{\text{baseline\_effective\_tps\_per\_device}}$$

- If **all Tier 1 & Tier 2 gates pass**: `reward = speedup` (`passed_gates = 1.0`).
- If **any gate fails**: `reward = 0.0` (`passed_gates = 0.0`).

