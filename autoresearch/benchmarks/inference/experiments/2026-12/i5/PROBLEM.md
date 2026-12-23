# I5 · L4 · 多用户在线推理

> 公开复跑请先按 [说明](../README.md) 在新目录组装实验包。题面描述原实验规则。

客服平台会同时接到简短提问和带长记录的咨询。目标是在短请求和长请求都达到响应要求的前提下，增加按时服务的用户数。裁判按固定到达时钟发出可复算的 token 请求，不评判对话语义。引擎须处理动态入批，待处理用户的到达时刻不随上一个请求的完成时间改变。

## 四档独立负载

每档在 10 秒内安排 32 位单轮用户，短、长请求交替各 16 条，固定输出 64 个 token。每步至多处理 8 条。已接纳、正在排队或生成的请求合计受在途上限约束。

| 档位 | 到达模式 | 在途上限 | 分布 |
|---|---|---:|---|
| 0 | 稳态 | 8 | 从 0 ms 起每 312.5 ms 一条 |
| 1 | 稳态 | 32 | 从 0 ms 起每 312.5 ms 一条 |
| 2 | 突发 | 8 | 0 ms 和 5,000 ms 两波 |
| 3 | 突发 | 32 | 0 ms 和 5,000 ms 两波 |

每波 16 条，按 4 条一组，组起始偏移依次为 0、12、24、36 ms。允许在窗口结束后排空队列。四档分别起进程、冻结参考、测基线和候选，逐档报告。不得只报最好的窗口。

## 通过条件与计分

| 分组 | 输入 token | 首 token 延迟上限 | 后续每 token 平均时间上限 | 整请求耗时上限 |
|---|---:|---:|---:|---:|
| 短 | 1,024 | 1,500 ms | 100 ms | 8,000 ms |
| 长 | 8,192 | 5,000 ms | 200 ms | 20,000 ms |

首 token 延迟和整请求耗时从计划到达起算，包括尚未接纳和等待入批的时间。后续每 token 平均时间为末 token 与首 token 接收时间之差除以 63。参考输出一致且三项同时达标的请求才计入主指标。

- 主指标 `goodput_rps` 为合格请求数除以固定的 10 秒，越高越好。最高 3.2 请求/秒。另报实际完成跨度、系统 TPS 和各组达标率。每组至少 90% 达标，即各至少 15 条。失败和超时保留在分母，任何丢失的记录都使本次证据无效。
- 两个突发档各要求至少一个批步同时包含新请求的首步与已有请求的生成步。逐步复算接纳、调度顺序、在途峰值与批次成员。驱动观察到混批不能单独证明设备内部的并行方式。
- 观察 `summary.json` 每轮 `evidence` 中各组违约数、最长入批等待、未完成和从未入批的请求。32 条请求的尾部分位数仅作描述。三项延迟上限来自 v0.3.0 试行配置，完整模型达标情况仍需逐档实测。

## 提交与验收

1. A 从独立的 [起始引擎](starter.py) 副本开始，仅提交一个 Python 文件。遵守 [批步接口](../../../i1_qwen4_stock/AGENTS.md)。B 负责到达、FIFO 调度和计时，每步按请求顺序收取每条请求的一个 token ID。引擎不得访问裁判、未来请求或参考答案，不得跨任务保留状态。
2. 固定 [Qwen3-4B-Instruct-2507 快照](../../../i1_qwen4_stock/locks/small.json)。对每会话每轮的新增输入，CPU Torch Generator 的种子为 `seed + 1000003 × turn`，用 `torch.randint(100, 20000, (新增长度,), generator=gen)` 生成。轮次从 1 开始。贪心输出规定数量的 token，遇到 EOS 仍继续。
3. B 在独立环境生成串行 BF16 参考，逐 token 比较候选和基线。错一个 token 或漏请求即不合格。批量计算与串行参考若有数值分叉，记录失败，先复核参考与基线。禁止事后放宽容差、调换模型或用候选输出覆盖参考。
4. 独占一张 RTX 5090，整卡峰值严格小于 32,000,000,000 字节。8 vCPU、192 GiB 主存、无交换、禁网。单请求超时门槛为 180 秒。候选 OOM 或资源触线不能通过。缺参考、缺合格基线、采样异常或同卡其他进程干扰时暂停比较。
5. 保留计划、模型和代码摘要、原始输出、逐 token 时间、队列及批次证据、资源采样和比较结果。同卡、同环境、同策略、同档位、同参考下，基线和候选各预热 1 遍、计时 3 遍，每遍开始时重置状态。四遍均需通过门禁，取三次计时主指标的中位数。候选主指标差于基线则开发奖励为 0。开发版 `official=0`，模拟和旧 CUDA 整数测试只检验流程。

## 控制端命令

从部署好的 `inference/i1_qwen4_stock` 目录运行。先在 Python 3.11+ 环境检查计划和虚拟时钟仿真。

```bash
python3 -B lab.py plan I5
for v in 0 1 2 3; do
  python3 -B lab.py simulate I5 --variant "$v"
done
```

上卡需要受信 Linux 宿主机、Docker、NVIDIA 运行时、NVML、cgroup v2。设 `BASE` 为已部署 `envs/i1` 与 `models/Qwen3-4B-Instruct-2507` 的外置数据根目录，`GPU` 为空闲卡号，`ENGINE` 为审核过的候选文件绝对路径。裁判私有目录不得挂入候选容器。以下 Bash 命令会保留未过门槛的诊断记录，仅比较通过审核的配对。基础环境或证据异常时立即停止，重跑使用全新目录。若要额外进行未见输入复测，在另一套新目录运行，仅给 `freeze` 添加 `--private`。基线与候选共用这份新参考。

```bash
(
  set -eu
  umask 077
  : "${BASE:?set BASE}" "${GPU:?set GPU}" "${ENGINE:?set ENGINE}"
  mkdir -p "$BASE/private" "$BASE/runs"
  RUN="$(mktemp -d "$BASE/runs/I5.XXXXXXXX")"
  PRIVATE="$(mktemp -d "$BASE/private/I5.XXXXXXXX")"
  measure() {
    local code=0
    python3 -B lab.py "$@" || code=$?
    # Only a failed quality gate with a complete summary can be audited.
    if [ "$code" -ne 0 ] && [ "$code" -ne 2 ]; then exit "$code"; fi
  }
  audit() {
    local folder="$1" digest
    digest="$(sha256sum "$folder/summary.json" | cut -d' ' -f1)"
    [ -n "$digest" ] || exit 1
    measure audit "${opts[@]}" --reference "$REF" --out "$folder" --expect-sha256 "$digest"
  }
  for v in 0 1 2 3; do
    opts=(I5 --base "$BASE" --gpu "$GPU" --variant "$v")
    REF="$PRIVATE/ref-$v.json"
    BASELINE="$RUN/baseline-$v"
    OUT="$RUN/trial-$v"
    python3 -B lab.py check "${opts[@]}"
    python3 -B lab.py freeze "${opts[@]}" --reference "$REF"
    measure baseline "${opts[@]}" --reference "$REF" --out "$BASELINE"
    audit "$BASELINE"
    measure trial "${opts[@]}" --reference "$REF" --engine "$ENGINE" --out "$OUT"
    audit "$OUT"
    if python3 -B -c 'import json,sys
sys.exit(0 if all(json.load(open(f))["scores"]["gate"]=="pass" for f in sys.argv[1:]) else 2)' \
        "$BASELINE/summary.json" "$OUT/summary.json"; then
      measure compare "${opts[@]}" --reference "$REF" --out "$OUT" --baseline "$BASELINE"
    else
      echo "Variant $v has no eligible pair"
    fi
  done
)
```
