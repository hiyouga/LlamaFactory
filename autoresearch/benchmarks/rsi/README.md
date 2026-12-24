# LLaMA-Factory RSI Training Benchmark (v2 Standardized Template)

本目录落地团队《题目设计规范对齐》会议标准的**单题三层交付模板**（首批完成 **T01** 与 **T02**，后续 T03–T08 直接复用同一结构）：

```text
autoresearch/benchmarks/rsi/
├── README.md                  # 总览、规范映射与黑盒隔离原则
├── INTERFACE.md               # RSI 公开提交接口（无任何隐藏抽查点或 --probe 泄露）
├── authoring/                 # 出题方与评测方内部工具（严禁随公开题面下发给 Agent）
│   ├── SHA256SUMS             # 锁定模型配置/分词器与数据集文件指纹
│   ├── scan.py                # 严格多轮（turns >= 2）轨迹扫描与模板对齐
│   ├── prepare.py             # 隔离生成 public/data 与 private/hidden_data
│   ├── init_lora.py           # 确定性生成 T02 LoRA 初始权重（112 张量，2,809,856 参数）
│   ├── evaluator.py           # 黑盒评测器（独立核验步数/token/资源/精度/Rubric 一票否决裁决）
│   └── audit.py               # 公开/私有隔离审计、防泄露扫描与数据完整性校验
├── T01/
│   ├── public/                # 【仅此目录对 RSI Agent 可见】
│   │   ├── PROBLEM.md
│   │   └── task.yaml
│   ├── private/               # 【仅 Benchmark 评测端持有，严禁挂载给 Agent】
│   │   └── rubric.yaml
│   └── dashboard/             # 【数据看板分层视图】
│       ├── metadata.yaml
│       └── statistics.json
└── T02/
    ├── public/
    ├── private/
    └── dashboard/
```

## 首批两题总览

| 题号 | 看板标准标题 | 难度与主关注点 | 维度标签 | 硬件环境 | 主指标 | 当前状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T01** | 在双卡 RTX 5090 上优化 MiniCPM5-15B-A2.5B 多轮 Agent 轨迹全参训练吞吐 | 进阶 · **多卡 / 并行** | `多卡 / 并行`、`MoE`、`多轮 Agent Task（训练）` | 2× RTX 5090 32GB + 16c / 128GB RAM / 1TB SSD | `Effective Token/s/GPU` | 规范/数据/黑盒隔离已就绪；待 2×5090 实机定标 |
| **T02** | 在单台 16GB Mac M4 上优化 MiniCPM5-15B-A2.5B 长对话 LoRA 训练吞吐 | 进阶 · **长序列** | `长序列`、`MoE`、`多轮 Agent Task（训练）` *(量化为可选优化方向)* | 1× Apple M4 16GB 统一内存 | `Effective Token/s/Mac` | 规范/数据/LoRA 初值已就绪；待 M4 实机定标 |

## 黑盒防 Hack 隔离原则（P0 核心改造）

相较于 v1 草案，v2 完成了彻底的信息可见性切分：

1. **RSI 可见（`public/` + `INTERFACE.md`）**：仅包含模型与训练算法语义、输入数据格式与逻辑张量形状、公开训练数据、硬件/显存/CPU/内存/网络/时间预算、有效吞吐计算公式、以及“必须通过独立精度校验与权重重载复核”的一般性约束。
2. **Benchmark 私有（`private/`）**：所有抽查步骤（如第 `1 / 40 / 100` 步与第 `1 / 40 / 200` 步）、隐藏训练集、独立留出盲测集、参考实现曲线、精确误差容差阈值与最终隐藏分均保存在独立评测环境中，**绝不写入公开题面、公开 YAML 或公开提交接口**。
3. **无泄露的运行时抽查机制**：候选程序不再接收 `--probe` 路径，也不得在日志中自报 `probe` 字段。评测端在隔离的终审环境中，通过不透明的运行时 `--checkpoint-steps` 调度触发特定步的权重快照导出（导出耗时不计入训练吞吐），随后由独立只读评测进程加载权重并在私有留出集上复算 Loss 与 GradNorm。
4. **看板分层（`dashboard/`）**：`metadata.yaml` 与 `statistics.json` 严格划分为 `overview`（高层视图）、`public_drilldown`（公开下钻）和 `restricted_internal_view`（标记 `access_level: internal_only`，禁止下发至公开前端）。

## 大文件存储约定

为保持代码仓库轻量，实际物化的压缩分词数据（`public.tokens.jsonl.gz`）和初始适配器权重（`init.safetensors`）不提交至 Git，由 `authoring/prepare.py` 与 `authoring/init_lora.py` 基于锁定 SHA-256 的源数据确定性生成并由 `authoring/audit.py` 逐条验真。
