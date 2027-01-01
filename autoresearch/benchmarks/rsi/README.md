# LLaMA-Factory RSI Training Benchmark (v2.1 — T01 ~ T10 标准化题库)

本目录落地团队《题目设计规范对齐》会议标准的**单题三层交付模板**，覆盖全部 **10 道标准化训练题目（T01 ~ T10）**。所有尚未实机标定的阈值、基线吞吐与超时均以显式 `<TBD_*>` 占位符标记。

```text
autoresearch/benchmarks/rsi/
├── README.md                  # 总览、规范映射、防泄露与占位符说明
├── INTERFACE.md               # RSI 公开提交接口（零时间预算、零数据集来源、零抽查点泄露）
├── authoring/                 # 出题方与评测方内部工具（严禁随公开题面下发）
│   ├── SHA256SUMS             # 锁定源文件指纹（仅出题方持有）
│   ├── scan.py                # 严格多轮（turns >= 2）扫描与模板对齐
│   ├── prepare.py             # 隔离生成匿名 sample_id 公开数据与私有盲测数据
│   ├── init_lora.py           # 确定性生成 T02 LoRA 初值
│   ├── evaluator.py           # 黑盒评测器 + 三类防泄露扫描（抽查点/时间预算/数据集身份）
│   └── audit.py               # 全 8 题结构与防泄露自动化审计
└── T01 ~ T08/
    ├── public/                # 【仅此目录对 RSI Agent 可见（Stage 2 纯净题面）】
    │   ├── PROBLEM.md         # 给 Agent 的纯净做题题面（去除了看板标签表、去除了时间预算/数据集身份/抽查点）
    │   └── task.yaml          # 机器可读公开契约（允许联网，禁远程算力）
    ├── private/               # 【仅 Benchmark 评测端持有，严禁挂载给 Agent】
    │   └── rubric.yaml        # 隐藏数据集来源、时间预算与超时、抽查步、参考实现与 <TBD_*> 容差占位
    └── dashboard/             # 【给评审/团队/数据看板的完整 Meta 题面与分层视图】
        ├── META_SPEC.md       # 完整 Meta 题面（含难度层次、6 维组合标签、四类预算与黑盒拆分对照表）
        ├── metadata.yaml      # overview / public_drilldown / restricted_internal_view 三级分层
        └── statistics.json    # public_stats 与 restricted_hidden_stats 分离
```

## 全部 10 道训练题全景总览

| 题号 | 看板标准标题 | 难度与主关注点 | 组合维度标签 | 硬件环境 | 主指标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **T01** | 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 多轮 Agent 轨迹全参训练吞吐 | 进阶 · **多卡 / 并行** | `多卡 / 并行`、`MoE`、`多轮 Agent Task（训练）` | 2× RTX 5090 32GB (16c/128GB) | `Effective Token/s/GPU` |
| **T02** | 在单台 16GB Mac M5 上优化 MiniCPM5-15B-A2.5B 长对话 LoRA 训练吞吐 | 进阶 · **长序列** | `长序列`、`MoE`、`多轮 Agent Task（训练）` *(可选: 量化)* | 1× Apple M5 16GB 统一内存 | `Effective Token/s/Mac` |
| **T03** | 在单卡 RTX 3070 8GB 上优化 Qwen3.5-4B 长对话低显存 LoRA 训练吞吐 | 进阶 · **量化** | `量化`、`长序列`、`多轮 Agent Task（训练）` | 1× RTX 3070 8GB (8c/32GB) | `Effective Token/s/GPU` |
| **T04** | 在八卡 A100 80GB 上优化 Qwen4-35B-A3B 长序列全参训练吞吐 | 进阶 · **多卡 / 并行** | `多卡 / 并行`、`长序列`、`MoE` | 8× A100 SXM 80GB (64c/512GB) | `Effective Token/s/GPU` |
| **T05** | 在双卡昇腾 910C 64GB 上优化 Qwen3.8-27B 多模态 128K 长上下文 LoRA 训练吞吐 | 进阶 · **多卡 / 并行** | `多卡 / 并行`、`长序列` | 2× Ascend 910C 64GB (32c/256GB) | `Effective Token/s/NPU` |
| **T06** | 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 64K 超长序列 LoRA 训练吞吐 | 进阶 · **长序列** | `长序列`、`多卡 / 并行`、`MoE` | 2× RTX 5090 32GB (16c/128GB) | `Effective Token/s/GPU` |
| **T07** | 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 高并发 Multi-LoRA 训练吞吐 | 进阶 · **多用户混合场景** | `多用户混合场景`、`多卡 / 并行`、`MoE` *(可选: 量化)* | 2× RTX 5090 32GB (16c/128GB) | `Effective Token/s/GPU` |
| **T08** | 在双卡昇腾 910C 64GB 上优化 Hy4.1-Flash-220B 超大模型极限 LoRA 训练吞吐 | 极限挑战 · **MoE** | `MoE`、`多卡 / 并行` *(可选: 量化)* | 2× Ascend 910C 64GB (32c/512GB) | `Effective Token/s/NPU` |
| **T09** | 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 在线拒绝采样 LoRA 训练吞吐 | 进阶 · **拒绝采样** | `拒绝采样`、`多卡 / 并行`、`MoE` | 2× RTX 5090 32GB (16c/128GB) | `Effective Token/s/GPU` |
| **T10** | 在双卡 RTX 5090 上优化 MOSS-Image-5B 文生图 LoRA 训练吞吐 | 进阶 · **生图** | `生图`、`多卡 / 并行` | 2× RTX 5090 32GB (16c/128GB) | `Effective Token/s/GPU` |

## 三项强制防 Hack 隔离红线（`authoring/audit.py` 自动拦截）

1. **绝不泄露时间预算**：`public/` 与 `INTERFACE.md` 禁止出现任何单轮耗时上限、RSI 搜索总时长或进程超时秒数（全部锁在 `private/rubric.yaml` 与看板内部视图），防止 Agent 针对剩余时间做投机策略。
2. **绝不泄露数据集身份**：`public/` 与 `INTERFACE.md` **只描述训练数据的内容形态、张量维度、长度分布与标签规则**，绝不出现原始公开数据集名称、HuggingFace 仓库地址、提交哈希、Parquet 文件名或原始行号 `row`（公开数据统一改用匿名 `sample_id`），防止 Agent 自行检索原始数据分布或反推隐藏盲测集。
3. **绝不泄露黑盒抽查与精确容差**：`public/` 与 `INTERFACE.md` 禁止出现抽查步号（如 `1 / 40 / 200`）、`--probe` 参数、参考实现名与具体精度阈值；评测端在隔离环境中通过运行时不透明 `--checkpoint-steps` 触发快照导出，并在独立只读进程完成私有留出集复核。
