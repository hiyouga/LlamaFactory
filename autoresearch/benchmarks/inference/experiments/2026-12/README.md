# 单卡推理优化实验 · 2026 年 12 月

**开发记录，official=0。** 实验基于 [078ebbb 的推理基准](https://github.com/hiyouga/LlamaFactory/tree/078ebbb71607ec46bf35e645de5171744461ec46/autoresearch/benchmarks/inference)。保留原始题包及锁文件。各题使用独立的源码、参考和对照，跨题不汇总为总分。

| 实验 | 在测什么 | 当前证据 |
|---|---|---|
| **[I9 低比特工单路由](i9_quant/README.md)** · [量化题面](i9_quant/PROBLEM.md) | 模型压缩、隔离重载、每秒正确工单、服务显存 | [I9-11 五批复核](i9_quant/NIGHT.md) 相对同轮 BF16 中位数 2.30×。正确数 237/240，BF16 为 238/240，文件占原始大小 54.89% |
| [I1 多轮行情助手](i1/README.md) · [原题](../../i1_qwen4_stock/PROBLEM.md) | 工具正确性、全词表 KL、首 token 和解码、完整对话 | v011 复验相对 v004 解码提升 20.6%，完整对话耗时增加 14.6%。开发参考尚不具备正式评分条件 |
| [I5 多用户在线推理](i5/README.md) · [题面](i5/PROBLEM.md) | 输出一致性、短长请求的时延与排队 | 四档完成跨度缩短。起点和候选均有输出差异与超时延目标的请求，未获有效性能分 |

## 验证已公布的数值

以下命令从本目录执行，仅需 Python 3.11+，不启动 GPU、不调用模型。验证程序按摘要核对源码，重新聚合 I1 的请求和 PH 时间、I5 的窗口、I9 的正确数与时间。可据此检查报告算术。原始提示、评测批次、逐条标签、logits、权重、设备标识和内部环境均不发布，公开表格无法独立证明私测身份或重新计算原始 logits 的 KL。

```bash
python3 -B verify.py
python3 -B -m unittest discover -s tests
```

## 从干净目录复跑

Harness A 只根据本题起点、公开规则和本题汇总反馈修改一个引擎。Harness B 单独创建参考、运行原版、隔离候选、记录资源并复核。提交只接触当前请求。缺少合格对照时只给诊断数据。每次执行都新建目录。

- **I1** 使用 [I1 复跑入口](i1/README.md#重新执行)，需要 Qwen4-35B-A3B 与本地 PH。开发提示、缓存参考和当时的候选选取规则见单题报告。
- **I5 和 I9** 使用 Qwen3-4B-Instruct-2507。下列命令从原版锁定文件和[公开补充代码](lab/)组装独立目录。请将 REHEARSAL 设为本仓库之外尚未创建的绝对路径。原始题包和运行目录分离。校验和由 [public.sha256](public.sha256) 记录。

```bash
set -eu
: "${REHEARSAL:?set a new absolute path}"
python3 -B prepare.py "$REHEARSAL"
cd "$REHEARSAL/i1_qwen4_stock"
python3 -B bench.py validate
python3 -B lab.py validate
python3 -B -m unittest discover -s tests
python3 -B lab.py simulate I5
python3 -B lab.py plan I9
```

GPU 实测需要独立的 Linux 主机、NVIDIA 容器运行时、Docker、NVML、cgroup v2、锁定镜像与环境，以及一张空闲 RTX 5090。按[上游部署说明](../../i1_qwen4_stock/runtime/README.md)设置外置数据目录 I1_BASE 和挂载点 I1_MOUNT。模型清单见 [small.json](../../i1_qwen4_stock/locks/small.json)。在上述新目录运行 `python3 -B runtime/fetch_small.py --help` 可查看模型准备选项。把 BASE 设为同一数据目录，ENGINE 设为相应题目的已审核提交绝对路径，再按各题命令运行。

历史 I5、I9 使用 0.4.0-dev。公开复跑包 0.4.0-public-rehearsal 只提供 I5、I9 的实验入口与相关依赖。I9 使用替换过的公开故障描述，现场抽取新批次。只有同一次独立参考下的起点与候选可以配对。任何模拟时钟结果只用于测试接口。
