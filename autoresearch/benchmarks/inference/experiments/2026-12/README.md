# 单卡推理优化实验 · 2026 年 12 月

**十题均为开发验证（`official=0`）。** 建议先看 [I9 量化的精度代价](i9_quant/NIGHT.md)、[I4 两档显存限制](i4_memory/README.md) 和 [I7 缓存的时延与显存取舍](i7_prefix_cache/README.md)。各题单独验收，不合并排名。

| 题目 | 复核范围 | 主要结果 |
|---|---|---|
| [I0 单请求](i0_single/README.md) | 3 组 | 完成时间 1.788 → 1.093 秒，**1.63×** |
| [I1 行情助手](i1/README.md) · [原题](../../i1_qwen4_stock/PROBLEM.md) | 开发参考 | v011 复验相对 v004-c4 解码提升 20.6%，四轮耗时几何均值增加 14.6% |
| [I2 四会话换轮](i2_batch/README.md) | 无合格对照 | 候选 3 组均通过，中位耗时 33.18 秒。原版显存超限 |
| [I3 长上下文](i3_long_context/README.md) | 仅 32K 可比 | 32K 仅 1 组，1.13×。128K 参考和原版均超限，仅作诊断 |
| [I4 低显存](i4_memory/README.md) | 8 GiB 6 组，6 GiB 5 组 | 同一实现相对各档原版分别为 **7.06×、5.10×**，逐 token 一致 |
| [I5 在线服务](i5/README.md) · [题面](i5/PROBLEM.md) | 4 档均未通过 | 完成跨度缩短，输出一致性和时延仍未达标 |
| [I6 持续生成](i6_decode/README.md) | 9 组 | 解码 76.44 → 114.62 token/s，**1.50×** |
| [I7 文档追问](i7_prefix_cache/README.md) | 13/15 组 | 后三轮首 token 等待改善 **9.59×**，四轮总耗时 6.94 → 5.16 秒，峰值显存接近翻倍 |
| [I8 不等长批次](i8_ragged/README.md) | 仅 5/8 组可比 | 有效组整批耗时 15.79 → 8.77 秒，**1.80×**。另 3 组原版输出不符 |
| [I9 量化工单路由](i9_quant/README.md) · [题面](i9_quant/PROBLEM.md) | 5 批，末批为选版后复核 | 每秒正确工单为同轮 BF16 的 **2.30×**。正确数 237/240，BF16 为 238/240。文件占原始大小 54.89% |

## 验证已公布的数值

从本目录执行，仅需 Python 3.11+。脚本核对源码摘要并复算公开记录，无需 GPU 或模型。[计算方法和字段](methodology.md)说明了如何筛选有效组。私测输入、逐条标签、logits、权重及设备标识均不公开，无法仅凭这些表格重建私测或重算原始 logits 的 KL。

```bash
python3 -B verify.py
python3 -B -m unittest discover -s tests
```

## 复跑范围

实验基于 [078ebbb 的推理基准](https://github.com/hiyouga/LlamaFactory/tree/078ebbb71607ec46bf35e645de5171744461ec46/autoresearch/benchmarks/inference)，保留原始题包和锁文件。I0、I2–I4、I6–I8 发布 0.4.0-dev 的实测源码和离线复算数据，公开复跑包未包含这七题的 GPU 驱动。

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
