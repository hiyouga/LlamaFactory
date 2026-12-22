# LLaMA-Factory AutoResearch

- [推理 Benchmark](benchmarks/inference/README.md) · [I1 多轮行情](benchmarks/inference/i1_qwen4_stock/PROBLEM.md) · [I3 长上下文](benchmarks/inference/i3_long_context/PROBLEM.md)
- [推理契约](contracts/inference_contract.md) · [部署与 Codex 改码](benchmarks/inference/i1_qwen4_stock/runtime/README.md)

## Training Benchmark & Frozen Judge

本目录为 **LLaMA-Factory AutoResearch Pipeline** 的训练侧核心框架与基准题库，可直接作为子目录放入 `LLaMA-Factory/autoresearch/`。

## 核心架构：两阶段 RSI-Infra / Harbor 范式

为彻底解耦“正确性裁判（Oracle）”与通用训练框架（LLaMA-Factory），整个流程分为两阶段：

1. **Stage 1（出题与冻结，`authoring/`）**：
   - 输入场景规格（`task.yaml` + 去提示化的 `PROBLEM.md`）与目标模型权重；
   - 由 Agent 或人工实现极简、无优化的纯 PyTorch `trivial_v0`（4 文件：`model.py / data.py / parallel.py / train.py`），并依次通过 **Gate 1（与官方 HF 模型前向 Logits 严格对齐）→ Gate 2（真实收敛 Sanity Check）→ Gate 3（HF Safetensors 无损往返）**；
   - 在目标 GPU 上实测并冻结 `golden_snapshot.json`、`ckpt_step1`、`ckpt_final` 与盲测 `eval_probe.jsonl`，一键封装为标准 **Harbor** 任务包（隐藏 `tests/` 与可见 `workspace/` 严格隔离）。
2. **Stage 2（自主迭代优化，`pipeline/` + `harness/`）**：
   - 外层调度器 `pipeline/runner.py` 驱动 **OpenAI Codex CLI** 进行“单假设、原子化”代码修改；
   - `GitWorkspaceGuard` 强制只允许编辑 `workspace/`，每次 `KEEP` 自动 `git commit`，任何 `DISCARD` 或越权修改自动 `git reset --hard` 回滚；
   - 只读 **Frozen Judge (`harness/evaluate.py`)** 执行 **Static AST Audit → Stage A（Step-0 Loss + Step-1 `ΔW` 权重增量对齐 + 场景专属校验）→ Stage B（有效非 Padding 吞吐 + MFU + Peak VRAM + 盲测 Eval Probe）** 10 项门禁裁决，并输出 40 行 Profiler 瓶颈报告反馈给下一轮 Agent。

---

## 目录结构

```text
autoresearch/
├── AGENTS.md                           # Codex CLI 自动读取的项目规范与单轮原子迭代规则
├── contracts/
│   └── train_contract.md               # Agent 代码与 Frozen Judge / 推理侧的 CLI & Checkpoint 契约
├── authoring/                          # Stage 1：Trivial Oracle 校验、Codex 自动出题与 Harbor 冻结打包
│   ├── verify_oracle.py                # Gate 1 (HF Logits FP64 余弦/误差对齐) + Gate 2 (收敛性)
│   ├── author_trivial.py               # Codex 驱动的 trivial_v0 自动生成与修复闭环
│   └── freeze_harbor_task.py           # 真机冻结 golden_snapshot.json 并导出标准 Harbor 任务包
├── benchmarks/
│   ├── BENCHMARK_SPEC.md               # 统一基准规范：输入字段、评分字段、4大类12项校验器、CPU/内存限额与分层原则
│   ├── training/
│   │   ├── s1_qwen35_4b_sft/           # S1 (L2): Qwen/Qwen3.5-4B (Hybrid Gated DeltaNet + GQA) 2x5090 / 8xH100
│   │   ├── s2_1_olmoe_sft/             # S2.1 (L3): allenai/OLMoE-1B-7B-0924 (64E Top-8 MoE) 2x5090 / 8xH100
│   │   ├── s2_2_minicpm5_moe_sft/      # S2.2 (L4): openbmb/MiniCPM5-15B-A2.5B (160E Top-16 + Shared Expert) 2x5090 / 8xH100
│   │   ├── s3_peft_lora_sft/           # S3 (L2): PEFT LoRA r=16 (Qwen/Qwen3.5-9B / GLM5.3f) 2x5090 / 8xH100
│   │   ├── s4_long_context_sft/        # S4 (L3): Long-Context 16K/32K SFT (LongAlign-10k，不限定并行策略)
│   │   ├── s5_dpo_alignment/           # S5 (L3): DPO Preference Alignment (UltraFeedback, β=0.1)
│   │   └── s1_dense_sft/               # S1 Dense (L1): 通用单卡 Dense SFT 参考题模板
│   └── harbor/
│       └── s1-dense-sft/               # Harbor 标准评测任务模板（支持 harbor run）
├── harness/                            # Frozen Judge（对 Agent 只读）
│   ├── task_spec.py                    # Task YAML 加载与强类型校验
│   ├── device_utils.py                 # CUDA (RTX 5090 / H100 / A100) / Ascend NPU / CPU 统一抽象
│   ├── hooks_api.py                    # BenchTelemetry 只读打点 SDK（多卡 sample_ids & peak VRAM 汇聚）
│   ├── anti_hack.py                    # 静态 AST 防作弊审计 + 冻结资产 SHA-256 校验
│   ├── metrics.py                      # Multiset sample 覆盖率、非 Padding 有效吞吐、MFU、三层漏斗判定
│   ├── verifier.py                     # Step-0 Loss、Step-1 ΔW 对齐、Eval Probe、Dense/Hybrid/MoE/DPO 插件
│   ├── local_judge.py                  # Harbor 容器内无盲测集时的 v0 自参照内循环引导
│   ├── profiler_summary.py             # Chrome Trace → 40 行瓶颈体检报告
│   ├── prepare_sft_data.py             # 统一冻结 SFT 数据切片与 dataset_manifest.json 生成器
│   └── evaluate.py                     # Frozen Judge 总入口（含进程组超时清理 & `--reward-json`）
├── pipeline/                           # Stage 2：外层 Codex AutoResearch 调度器
│   ├── git_guard.py                    # Git 白名单防篡改守卫 + 自动 commit / rollback
│   ├── prompt_builder.py               # 状态摘要 + 历史实验 + Profiler 热点 + 按架构自动路由 Skills
│   ├── runner.py                       # 无人值守迭代状态机（裸机 & Harbor 容器通用）
│   └── harbor_agent.py                 # Harbor Custom Agent (`AutoResearchCodexAgent`)
├── skills/                             # Research-Boost 风格一体化 Skill（方法论 + 微工具 + 领域手册，与题面严格解耦）
│   └── training-optimizer/
│       ├── SKILL.md                    # 5 步 Research-Boost SOP（算账诊断 → 高杠杆协同重构 → 5 秒本地快检 → 失败归因）
│       ├── scripts/                    # Codex 可直接调用的诊断与预检脚本
│       │   ├── vram_ledger.py          # 零依赖 VRAM / Roofline 账本（对比 FSDP2 / CPU Offload / EP / Chunked CE）
│       │   ├── equiv_check.py          # 5 秒合成模型 1-step 等价性 + HF safetensors 导出键名无损快检
│       │   └── microbench_layer.py     # 3 秒前反向 A/B 延迟与显存微基准（交卷前拦截负优化）
│       └── references/                 # 按场景与硬件自动路由的领域参考手册
│           ├── scaffold_bootstrap.md   # Phase 0：剥离 HF 生成纯 PyTorch 4 文件 v0
│           ├── sft_general.md          # L1~L2 硬件无关 SFT 优化（Chunked CE / Packing / FSDP2）
│           ├── hybrid_deltanet.md      # Qwen3.5 混合架构（Gated DeltaNet + GQA）
│           ├── moe_dist.md             # Sparse MoE（去 CPU Offload / 3D 专家张量 / Grouped GEMM / EP）
│           ├── peft_lora.md            # S3 PEFT LoRA（冻结底座常驻 + QKV/GateUp LoRA 融合）
│           ├── long_context.md         # S4 Long-Context（切块 CE / FlashAttention / CP/PP 自主选型）
│           ├── dpo.md                  # S5 DPO（Chosen+Rejected 合并前向 / 冻结参考模型高效管理）
│           └── cuda_5090.md            # RTX 5090 (sm_120, 32GB) CUDA 调优
├── templates/                          # 已通过 Stage 1 三重门禁的 Trivial v0 起点
│   ├── s1_qwen35_4b_v0/                # Qwen/Qwen3.5-4B (4.206B text-only) 2x5090 FSDP2 基线
│   ├── s2_olmoe_v0/                    # OLMoE-1B-7B-0924 (6.92B, 64 experts) 2x5090 FSDP2 基线
│   └── s1_dense_sft_v0/                # Dense 1-GPU 基线
├── artifacts/                          # 真机 2× RTX 5090 验证通过的优化产物与运行日志
│   ├── s1_qwen35_4b_v4_opt/            # S1 新版框架 Codex (gpt-6.3-astra xhigh, 2h) 终版产物（9.38×, 40.71% MFU, 11 文件）
│   ├── s1_qwen35_4b_codex_opt/         # S1 旧版框架 Codex (high, 3 轮) 产物（1.32×）
│   ├── s1_qwen35_4b_opt/               # S1 人工验题参考解（Chunked 248K CE + FSDP2 prefetch，1.78×）
│   ├── s2_olmoe_v4_opt/                # S2 新版框架 Codex (gpt-6.3-astra xhigh, 8h) 终版产物（13,046 tok/s/GPU, 48.45% 真实激活 MFU, 13 文件）
│   └── s2_olmoe_codex_opt/             # S2 旧版框架 Codex (high) 闭环验证产物（KEEP + DISCARD 回滚实证）
├── docs/
│   └── PROJECT_INTRO.md                # 项目架构、评测机制与实机实验介绍文档
└── tests/
    ├── test_frozen_judge.py            # Frozen Judge 与防作弊单测
    ├── test_runner_e2e.py              # Codex 外层闭环、Git 回滚与越权拦截端到端单测
    └── test_harbor_compat.py           # Harbor 任务格式、reward.json 与 Custom Agent 单测
```

---

## 2× RTX 5090 实机闭环验证汇总

所有结果均在真实 **2× NVIDIA RTX 5090 (32 GB × 2, PyTorch 2.11.0+cu128)** 上通过 10/10 Frozen Judge 门禁实测：

| 场景 | 模型 | 阶段 / 模式 | 有效吞吐 (`tok/s/GPU`) | 加速比 | MFU (%) | Peak VRAM (GB) | Blind Eval Loss | 说明 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1 Hybrid Dense** | `Qwen/Qwen3.5-4B` (4.21B) | Stage 1 `trivial_v0` 冻结基线 | 355.54 | 1.000× | 4.34% | 25.05 | 1.143121 | Gate 1 `cos=0.999932`；收敛 `-0.1695` |
| **S1 Hybrid Dense** | `Qwen/Qwen3.5-4B` (4.21B) | Stage 2 **旧版框架 Codex (`high`, 3 轮)** | 470.32 | 1.3228× | 5.74% | 26.81 | 1.142821 | 3/3 连续 `KEEP`（后 12 层去 reshard + 前 12 层微批复用 + 动态合并 microbatch） |
| **S1 Hybrid Dense** | `Qwen/Qwen3.5-4B` (4.21B) | 人工验题参考解 (`artifacts/s1_qwen35_4b_opt`) | 631.83 | 1.7771× | 7.72% | **22.83** | 1.142676 | 248K Vocab Chunked Linear CE + FSDP2 prefetch + `mbs=4` |
| **S1 Hybrid Dense** | `Qwen/Qwen3.5-4B` (4.21B) | Stage 2 **新版框架 Codex v4 (`xhigh`, 2h, 8/8 KEEP)** | **3333.78** | **9.3767×** | **40.71%** | 26.36 | 1.142892 | 自主演化出 2-Stage Pipeline + 7 个专用算子/调度模块（SM120 融合核、Packed GQA、248K 融合 CE），10/10 门禁全过 |
| **S2 Sparse MoE** | `OLMoE-1B-7B-0924` (6.92B / 1.28B 激活, 64E Top-8) | Stage 1 `trivial_v0` 冻结基线 | 37.17 | 1.000× | 0.14%* | 7.88 | 1.136526 | Gate 1 `cos=0.999905`；收敛 `-0.1121`；`aux_loss=8.1180`（CPU Offload 基线） |
| **S2 Sparse MoE** | `OLMoE-1B-7B-0924` (6.92B / 1.28B 激活) | Stage 2 **旧版框架 Codex (`high`, 45m)** | 37.88 | 1.0192× | 0.14%* | 19.73 | 1.137232 | Iter 1 `KEEP`；Iter 2 `DISCARD` 验证 Git 回滚与预算退出 |
| **S2 Sparse MoE** | `OLMoE-1B-7B-0924` (6.92B / 1.28B 激活) | Stage 2 **新版框架 Codex v4 (`xhigh`, 8h, 32 轮 / 18 KEEP)** | **13046.33** | **350.99×** | **48.45%*** | 28.04 | 1.136837 | 自主演化出 13 文件（5–8–3 折叠流水线、Triton Grouped GEMM、位级无损 3 字节 BF16 AdamW 压缩），10/10 门禁全过 |

*\*注：S2 MFU 已按 OLMoE-1B-7B 真实激活参数 `1.282B`（64 选 8 专家）校准。*

---

## 快速开始

### 1. Stage 1：准备冻结数据并冻结 Harbor 任务包

```bash
# 准备冻结 SFT 切片（国内镜像可加 HF_ENDPOINT=https://hf-mirror.com）
python3 -m autoresearch.harness.prepare_sft_data \
  --task autoresearch/benchmarks/training/s1_qwen35_4b_sft/task.yaml \
  --tier dev_5090_2gpu \
  --model-dir ~/data/models/Qwen3.5-4B-text \
  --output-dir ~/data/frozen/s1_qwen35_4b_sft/dev_5090_2gpu

# 验证 trivial_v0（Gate 1 Logits + Gate 2 收敛）并冻结 Golden + Harbor 任务包
python3 -m autoresearch.authoring.freeze_harbor_task \
  --task autoresearch/benchmarks/training/s1_qwen35_4b_sft/task.yaml \
  --tier dev_5090_2gpu \
  --trivial-workspace autoresearch/templates/s1_qwen35_4b_v0 \
  --model-dir ~/data/models/Qwen3.5-4B-text \
  --frozen-data-dir ~/data/frozen/s1_qwen35_4b_sft/dev_5090_2gpu \
  --golden-dir ~/data/golden/s1_qwen35_4b_sft/dev_5090_2gpu \
  --harbor-out-dir ~/data/harbor_frozen/s1-qwen35-4b-sft
```

### 2. Stage 2：启动 Codex AutoResearch 自主优化闭环

> **非交互式 SSH 代理提示**：若机器在交互式 shell 中通过本地代理（如 `127.0.0.1:7890`）访问 OpenAI，在非交互式脚本 / `ssh` / `cron` 中执行 `codex exec` 前请显式导出代理环境变量：
> ```bash
> export https_proxy="http://127.0.0.1:7890"
> export http_proxy="http://127.0.0.1:7890"
> export all_proxy="socks5://127.0.0.1:7890"
> ```

```bash
python3 -m autoresearch.pipeline.runner \
  --repo-root ~/data/codex_s1_run \
  --task autoresearch/benchmarks/training/s1_qwen35_4b_sft/task.yaml \
  --tier dev_5090_2gpu \
  --workspace ~/data/codex_s1_run/workspace \
  --runs-dir ~/data/codex_s1_run/runs/astra_high_run1 \
  --frozen-data-dir ~/data/frozen/s1_qwen35_4b_sft/dev_5090_2gpu \
  --golden-dir ~/data/golden/s1_qwen35_4b_sft/dev_5090_2gpu \
  --init-model-dir ~/data/models/Qwen3.5-4B-text \
  --time-budget-min 60 \
  --codex-cmd "codex exec -m gpt-6.3-astra -c model_reasoning_effort=high -c approval_policy=never --sandbox workspace-write --ephemeral -"
# 注：默认 --max-iters 0（不限轮次、纯按 --time-budget-min 时间上限控制，且不对 Agent 暴露剩余时间防偷懒/保守）
```

### 3. 标准 Harbor 框架评测与横评

```bash
# 使用 AutoResearch 迭代闭环作为 Harbor Custom Agent 运行（算法零改动）
harbor run -p ~/data/harbor_frozen/s1-qwen35-4b-sft \
  --agent autoresearch.pipeline.harbor_agent:AutoResearchCodexAgent \
  -m openai/gpt-6.3-astra
```

## 本地无 GPU 运行单测

```bash
python3 -m unittest discover -s autoresearch/tests -v
```
