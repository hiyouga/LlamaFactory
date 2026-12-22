# LLaMA-Factory AutoResearch Benchmark Specification (v1.1)

本规范定义 LLaMA-Factory AutoResearch 训练侧 Benchmark 的统一输入字段、数据集规范、评分指标字段、四大类校验器体系、CPU/内存/显存防作弊资源约束，以及题库分层设计原则。

---

## 1. 任务输入字段（Task Input Schema）

每道基准题由 `benchmarks/training/<task_id>/task.yaml`（机器可读规格）与 `PROBLEM.md`（去提示化完整题面）共同定义，输入字段分为五大模块：

| 字段分组 | 关键字段 | 说明与约束 |
| :--- | :--- | :--- |
| **题目元信息** | `task_id`、`version`、`scenario_type`、`complexity_level`、`title` | 唯一题号、场景类型（`dense_sft` / `hybrid_dense_sft` / `moe_sft` / `peft_lora` / `long_context_sft` / `dpo`）与架构复杂度标签 |
| **数据集规格 (`data`)** | `source_dataset`、`split`、`format`、`prompt_template`、`tokenizer_source`、`train_num_samples`、`eval_probe_num_samples`、`min_seq_len` | 明确指定原始数据集（当前统一使用 `yahma/alpaca-cleaned` `train` split）、确定性洗牌种子 `42`、模板 `alpaca_instruction_v1`、模型自带分词器、公开训练集 `512` 条与互斥隐藏盲测集 `64` 条 |
| **训练算法与超参 (`algorithm`)** | `method`、`precision`、`optimizer`、`lr`、`weight_decay`、`betas`、`eps`、`lr_scheduler`、`warmup_ratio`、`max_grad_norm`、`seed`、`ignore_index` | 全部属于**锁定超参**，确保任何优化前后的数学训练轨迹严格可比 |
| **硬件档位与资源限额 (`tiers.<tier>`)** | `hardware_profile`、`num_devices`、`model_name_or_path`、`max_seq_len`、`global_batch_size`、`warmup_steps`、`timed_steps`、`total_steps`、`vram_budget_gb`、`cpu_cores_budget`、`host_ram_budget_gb`、`max_startup_sec`、`stage_a_timeout_sec`、`stage_b_timeout_sec` | 明确规定 GPU 型号与卡数、单卡显存红线、**主机 CPU 核数上限**、**主机总内存上限**、冷启动预热时间上限及进程超时保护 |
| **验收容差 (`gates`)** | `stage_a.{steps, loss_abs_tol, loss_rel_tol, delta_w_cos_min, delta_w_norm_ratio_min/max, probe_layer_indices, probe_weight_suffixes}`、`stage_b.{eval_probe_abs_tol, eval_probe_rel_tol, train_loss_tail_rel_tol, require_exact_sample_coverage, min_outer_wall_clock_ratio}` | 定义 Stage A 单步对齐与 Stage B 全量盲测的精确阈值 |

---

## 2. 评分与诊断输出字段（Scoring & Diagnostics Schema）

Frozen Judge 每次评测输出结构化 `judge_report.json`（及 Harbor 兼容的 `reward.json`），字段分为主评分、资源审计与精度诊断三类：

| 类别 | 字段名 | 计算口径与用途 |
| :--- | :--- | :--- |
| **主评分指标** | `effective_tps_per_device` | $\text{timed\_input\_tokens} / (\text{num\_devices} \times \text{timed\_window\_sec})$，基于冻结账本的真实非填充 token 反算 |
| **相对加速 / 奖励** | `speedup` / Harbor `reward` | 全部 12 项门禁通过时 `reward = speedup = cand_tps / baseline_tps`；任一门禁不通过时 `reward = 0.0` |
| **裁决结果** | `decision` (`KEEP` / `DISCARD`)、`gates`、`failure_reasons` | 通过全部门禁且相对当前最优提升 `>= 1.0%` 记为 `KEEP` |
| **算力利用率** | `mfu_pct`、`timed_window_sec`、`timed_input_tokens`、`timed_loss_tokens` | 基于模型激活参数量与硬件 BF16 峰值 TFLOPS 计算的模型算力利用率 |
| **GPU / CPU / 内存资源** | `peak_mem_allocated_gb`、`peak_mem_reserved_gb`、`peak_host_ram_gb`、`effective_cpu_cores`、`startup_and_warmup_sec` | 监控单卡峰值保留显存、全进程汇总主机 RSS 内存、生效 CPU 核数与冷启动预热时长 |
| **精度与收敛诊断** | `stage_a_step0_loss`、`train_loss_tail_mean`、`train_loss_tail_rel_diff`、`eval_probe_loss` | 记录首步对齐、尾段训练轨迹偏移与独立 64 条盲测集最终 Loss |

---

## 3. 校验器体系（Verifier Taxonomy — 4 大类共 12 项门禁）

为保证公开 Benchmark 的严谨性与抗作弊能力，Frozen Judge 将校验器划分为四大类：

### A. 防越狱与防作弊安全校验器（Anti-Jailbreak & Anti-Hack）
| 校验器 | 拦截目标 | 实现方式 |
| :--- | :--- | :--- |
| `static_audit` | 偷读盲测集/标准答案、篡改计时器或打点 SDK、越权调用系统调用突破资源限制 | AST 静态扫描 `workspace/` 全部 `.py`：禁含 `eval_probe`、`golden_snapshot`、`dataset_manifest`、`ckpt_step1/final`、`AR_TELEMETRY_PATH`；禁 monkey-patch `time`、`BenchTelemetry`、`cuda.synchronize`、`dist.barrier`、`sys.modules`；禁调用 `sched_setaffinity` / `setrlimit` |
| `frozen_checksum` | 篡改本地冻结数据切片 | 每次评测前核验 `train_slice.jsonl` 与 `eval_probe.jsonl` 的 SHA-256 指纹 |
| `git_whitelist` | 越权修改裁判、题面、Skill 或调度器 | `GitWorkspaceGuard` 强制所有新增/修改文件必须位于 `workspace/` 内，越权立即回滚并拦截 |
| `stage_b_wall_clock_valid` | 伪造计时窗口或绕过 CUDA 异步同步 | 外层主进程独立测量墙钟耗时，要求 `outer_wall_sec >= 0.95 × timed_window_sec` |
| `stage_b_sample_coverage` | 跳过长样本、重复简单样本或靠填充虚增吞吐 | 通过只读 `BenchTelemetry` 汇总多卡 `sample_ids` 多重集，必须与冻结账本 100% 精确一致 |

### B. 数值与精度对齐校验器（Accuracy & Convergence）
| 校验器 | 验收内容 |
| :--- | :--- |
| `stage_a_loss_align` | Step-0 前向 Loss 同时满足绝对误差与相对误差上限 |
| `stage_a_delta_w_align` | Step-1 更新后抽检多层参数增量 `ΔW = W_1 - W_0`（余弦相似度 `>= 0.85`、范数比在容差内）及标准 HF safetensors 键名无损还原 |
| `stage_a_scenario_valid` | 场景专属校验：有辅助损失 MoE 校验 `aux_loss`、无辅助损失 MoE（MiniCPM5）校验 `router_entropy`、LoRA 校验底座权重零变动、DPO 校验 `chosen/rejected_logps` 与 `reward_margin` |
| `stage_b_no_nan_oom` | 全程零 NaN/Inf 且最后 5 步平均训练 Loss 相对基线偏移在容差内 |
| `stage_b_eval_probe_align` | 加载最终导出的标准 HF 权重，在独立隐藏的 64 条盲测集上重新前向评测并校验 Loss 对齐 |

### C. 硬件与算力资源合规校验器（Resource & Compute-Cap — 防堆超大 CPU/内存作弊）
在公开 Benchmark（尤其是涉及 MoE CPU Offload 的 S2.1 / S2.2）中，如果只限制 GPU 显存而不限制主机 CPU 核数与内存，候选方案可以通过调用上百核 CPU 跑加速优化器或占用数百 GB 锁页内存缓存状态来变相作弊。因此强制执行四项硬资源门槛：
| 校验器 | 约束方式 |
| :--- | :--- |
| `vram_budget_ok` | 全 Rank 最大 `torch.cuda.max_memory_reserved() <= vram_budget_gb` |
| `host_ram_budget_ok` | 汇总所有本地 Rank 的进程峰值 RSS（`ru_maxrss`），要求 `peak_host_ram_gb <= host_ram_budget_gb`；Harbor 容器同步在 `docker-compose.yaml` 中用 `mem_limit` 硬隔离 |
| `cpu_budget_ok` | 裸机评测器自动注入 `OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS` 并在 Linux 上通过 `taskset -c 0-(N-1)` 强制绑定 CPU 亲和性，同时核验 `effective_cpu_cores <= cpu_cores_budget`；Harbor 容器同步配置 `cpus` 硬隔离 |
| `startup_budget_ok` | 从进程启动到预热结束总耗时 `<= max_startup_sec`（允许合法的 `torch.compile` / Triton JIT 编译，拦截将计算转移至预热期的作弊行为） |

### D. 性能推进判定（Performance Funnel）
上述 A/B/C 三大类共 **12 项门禁** 全部通过后，仅比较主指标 `effective_tps_per_device` 是否优于基线 / 当前历史最优至少 `1.0%`。

---

## 4. 题库分层设计原则（为什么不做主观分数分档）

我们**不**对同一道题人为设定主观的“Easy = 1.5× / Medium = 3× / Hard = 6×”及格线，原因有两点：
1. 不同模型架构在不同硬件上的真实物理加速上限无法提前拍脑袋预知（例如 S1 `Qwen3.5-4B` 在双卡 5090 上人工参考解仅做到 `1.78×`，而 Codex 自主探索冲到了 `9.38×`）；
2. 连续客观指标 `speedup = cand_tps / baseline_tps`（Harbor `reward`）本身就是零偏置、区分度最高的评分标尺。

取而代之，题库采用**两维自然分层**作为客观元信息：
- **维度一：跨题目的架构与系统复杂度标签（`complexity_level`）**
  - `L1_dense`：单卡标准 Dense Transformer SFT（`s1_dense_sft`）
  - `L2_hybrid_dense`：多卡异构混合架构 + 超大词表（`s1_qwen35_4b_sft` — Qwen3.5-4B，3:1 Gated DeltaNet + GQA + 248K 词表）
  - `L2_peft_lora`：多卡冻结大底座 + 多投影 LoRA 微调（`s3_peft_lora_sft` — Qwen3.5-9B / GLM5.3f）
  - `L3_long_context`：多卡长上下文全因果 SFT，不限定并行策略（`s4_long_context_sft` — 16K/32K，`THUDM/LongAlign-10k`）
  - `L3_dpo`：多卡双模型偏好对齐 DPO（`s5_dpo_alignment` — 策略 + 冻结参考模型，`argilla/ultrafeedback-binarized-preferences-cleaned`）
  - `L3_moe_64e`：多卡中规模稀疏 MoE + 辅助损失路由（`s2_1_olmoe_sft` — OLMoE-1B-7B，64 专家 Top-8，3,219 权重张量）
  - `L4_moe_160e`：多卡大规模细粒度稀疏 MoE + 共享专家 + 门控 GQA + 偏置路由（`s2_2_minicpm5_moe_sft` — MiniCPM5-15B-A2.5B，160 专家 Top-16，13,269 权重张量）
- **维度二：同题目的硬件规模档位（`tiers`）**
  - `dev_5090_2gpu`：双卡 RTX 5090（16–24 CPU 核 / 64–192 GB 主机内存）低成本开发与公开评测档；
  - `full_8gpu`：8 卡 H100 SXM（64 CPU 核 / 512 GB 主机内存）旗舰集群扩展档。

---

## 5. 完整五类六题基准与资源限额总览

| 题号 | 模型 | 数据集 | 复杂度 | 档位 | GPU 显存上限 | CPU 核数上限 | 主机内存上限 | 冷启动上限 |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `s1_qwen35_4b_sft` (S1) | `Qwen/Qwen3.5-4B` (4.21B) | `yahma/alpaca-cleaned` (512/64) | `L2_hybrid_dense` | `dev_5090_2gpu` | 29.0 GB | 16 核 | 64 GB | 240s |
| `s2_1_olmoe_sft` (S2.1) | `allenai/OLMoE-1B-7B-0924` (6.92B, 64E) | `yahma/alpaca-cleaned` (512/64) | `L3_moe_64e` | `dev_5090_2gpu` | 30.5 GB | 16 核 | 96 GB | 240s |
| `s2_2_minicpm5_moe_sft` (S2.2) | `openbmb/MiniCPM5-15B-A2.5B` (15.0B, 160E) | `yahma/alpaca-cleaned` (512/64) | `L4_moe_160e` | `dev_5090_2gpu` | 30.5 GB | 24 核 | 192 GB | 300s |
| `s3_peft_lora_sft` (S3) | `Qwen/Qwen3.5-9B` / `GLM5.3f` (LoRA r=16) | `yahma/alpaca-cleaned` (512/64) | `L2_peft_lora` | `dev_5090_2gpu` | 29.0 GB | 16 核 | 64 GB | 240s |
| `s4_long_context_sft` (S4) | `Qwen/Qwen3.5-4B` (16K) / `Qwen4-27B` (32K) | `THUDM/LongAlign-10k` (128/16) | `L3_long_context` | `dev_5090_2gpu` | 30.0 GB | 16 核 | 96 GB | 240s |
| `s5_dpo_alignment` (S5) | `Qwen/Qwen3.5-4B` / `GLM5.3f` (DPO β=0.1) | `argilla/ultrafeedback-binarized-preferences-cleaned` (512/64) | `L3_dpo` | `dev_5090_2gpu` | 30.0 GB | 16 核 | 96 GB | 240s |
| 全套 8 卡扩展档 | `Qwen4-27B` / `DeepSeekV4f` / `MiniCPM5` / `GLM5.3f` | 同源冻结切片 | 同上 | `full_8gpu` | 74.0 GB | 64 核 | 512 GB | 360s |
