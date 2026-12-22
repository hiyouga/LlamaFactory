# I3 · 单卡长上下文推理

在独占的 RTX 5090 上优化 Qwen3-4B-Instruct-2507 单请求推理。分别报告两档的完成时间、首 token 延迟、每个后续 token 的平均耗时和整卡峰值。主指标为 `makespan_ms`，越低越好。

| variant | 输入 token 数 | 固定输出 token 数 |
|---|---:|---:|
| 0 | 32,768 | 32 |
| 1 | 131,072 | 32 |

复制 [engine.py](../i1_qwen4_stock/candidate/engine.py) 到独立工作区，只提交该文件。遵守 [JSON Lines 协议](../i1_qwen4_stock/AGENTS.md) 和 [冻结规格](../i1_qwen4_stock/spec/suite.json)。不得截断输入、跳过输出、读取未来 token 或预存答案。每档单独启动，按独立 BF16 缓存参考逐 token 对照。显存严格小于 32,000,000,000 字节，8 vCPU、192 GiB 主存、无交换、禁网。缺参考时为 unverified。不得用 32K 结果代替 128K。

## 运行

以下命令从仓库根目录进入共享套件。前两条 Python 命令只查看计划和模拟调度。

```bash
cd autoresearch/benchmarks/inference/i1_qwen4_stock
python -B bench.py plan I3
python -B bench.py simulate I3
```

在受信任的参考环境设置 MODEL、PRIVATE。模型目录必须符合 [权重锁](../i1_qwen4_stock/locks/small.json)。为两档分别冻结参考。

```bash
python -B bench.py verify-model small "$MODEL"
for v in 0 1; do
  python -B -m runner.freeze_small I3 "$v" "$MODEL" "$PRIVATE/i3-$v.json"
done
```

在已配置 Docker、NVML 和外部数据盘的宿主机执行。BASE 下的 models/Qwen3-4B-Instruct-2507 为同一快照，ENGINE 指向候选文件，RUN 为本次唯一标识。以每档相同参数另跑起始实现作为基线。

```bash
for v in 0 1; do
  python -B bench.py trial I3 --variant "$v" --backend small --gpu "$GPU" --base "$BASE" \
    --reference "$PRIVATE/i3-$v.json" --engine "$ENGINE" --out "$BASE/runs/$RUN-$v"
  python -B bench.py audit-run "$BASE/runs/$RUN-$v"
  python -B bench.py service-compare "$BASE/runs/$RUN-$v" "$BASE/runs/$BASELINE-$v"
done
```

开发版 official=0。随包的 CUDA 整数测试和虚拟时钟只验证流程，未证明真实模型在 128K 下可行。记录 OOM、超时和未通过的档位。
