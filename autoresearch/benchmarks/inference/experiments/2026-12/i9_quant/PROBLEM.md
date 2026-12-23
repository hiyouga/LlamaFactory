# I9 · 从 BF16 模型交付低比特本地工单路由服务

> 公开复跑请先按 [说明](../README.md) 在新目录组装实验包。题面描述原实验规则。公开复跑使用新的示例故障描述，每次独立生成工单。历史私测集不随包发布，结果不能跨批次配对。

**L4 候选，独立开发题，official=0。** 工厂把维修单分给机械、电气、网络或软件班组。给定锁定的 Qwen3-4B-Instruct-2507 原始权重，提交一个自包含的 Python 文件，在本地生成紧凑模型，并在完全看不到原始权重的新容器内推理。B 只在质量、产物和资源都合格后比较每秒正确分派的工单数。

## 业务与负载

输入是中文工单、现场记录和随机排列的 A/B/C/D 班组。B 用原始模型的聊天模板和分词器编码，要求在四个候选 token 中做一次受约束的贪心选择。每次发一张单。模型输出四个原始 logits，B 取最大值对应的字母，相等时取靠前者。

[公开校准集](calibration.json) 提供 16 个带标注的合成示例，target 从 0 起计。评测端单独生成工单编号、故障描述和选项排列，使用不同于校准集的故障措辞。4 条独立预热后，连续测 3 组不同样本，每组 16 条、各类 4 条。种子与逐条标签只留在 B 端。题目只验证这一类短文本路由，未覆盖自由生成或长上下文质量。

## 交付与隔离

从 [参考起点](starter.py) 的全新副本独立优化。起点按输出通道做 INT8 量化，逐层按需转换为 BF16 完成矩阵计算。可自行选择位宽、量化方式和实现。禁止硬编码答案、按输入特征绕过模型、外部推理、借用其他模型或保存预先生成的答案。提交文件总长不超过 1 MiB，无额外依赖。

1. B 在新容器加载独立的 [BF16 参考](../lab/runner/quant_reference.py)，冻结测试输入和四选项分数。
2. 同卡新容器运行提交文件的 pack 阶段。只读挂载 /weights，唯一可写的持久路径为 /artifact。B 给出校准输入和标签。产物只允许有原版 config.json 和单个 weights.safetensors。量化器应把尺度等数据作为张量一起保存。支持 I8/U8 容器内打包更低位宽、FP8、混合精度，至少包含一个 8 位存储张量。普通文件、无链接。产物总字节数最多为原始权重分片总大小的 2/3，即 5,363,321,333 字节。
3. 同卡再次新建容器，挂载只读 /artifact，完全不挂载 /weights。运行同一份提交的 serve 阶段。B 每次只发当前请求的 token ID、四选项 ID 和随机校验标记。

单张空闲 RTX 5090，8 vCPU，192 GiB 主存，无交换，禁网，整卡观测峰值严格低于 32,000,000,000 字节。容器镜像、GPU、驱动、功率和 Torch 必须相同。每次应答超时 180 秒，启动握手最多 900 秒。宿主机按阶段记录资源采样。运行前审核提交，给外置盘预留容量并限制写入配额。

## 接口

容器入口接收三个位置参数 `small`、映射预算字节数、`pack` 或 `serve`。每条消息是单行 JSON。调试信息写 stderr。启动后输出 `{"ready":"small","devices":1,"torch":"实际版本"}`。退出消息为字符串 `"close"`，返回 `{"reserved":峰值预留字节}` 后退出。

- pack 接收 `{"op":"pack","calibration":[{"ids":[...],"choices":[...],"target":0},...]}`，完成写盘后返回 `{"packed":true}`。
- serve 接收 `{"op":"route","tag":"...","ids":[...],"choices":[...]}`，返回当前 tag 与四个有限的原始分数，如 `{"tag":"...","logits":[1.2,0.1,-0.3,2.0]}`。

## 分数与证据

- BF16 和候选都须至少答对 44/48，且每类至少 9/12。BF16 自身不达标则阻塞。候选相对 BF16 最多少答对 1 条。
- 四个选项分别做 log-softmax。逐单计算 KL(BF16‖候选)，48 单均值不得超过 0.05 nats。该指标只覆盖四个候选项。
- 主指标为 48 条计时请求的正确分派数除以从第 1 条发出到第 48 条收到的整段秒数，含进程通信。另列 BF16 相对倍率、时延、产物字节数、压缩比、三阶段整卡峰值与打包阶段墙钟时间。打包时间含容器启停。分词、加载、预热和打包均在服务计时外。
- 报告中的 speedup 相对同轮 BF16。vs_starter.speedup 相对同卡、同私测、同起点 INT8。只在质量达标时报告性能倍率。开发通过不保证快于基线。48 条不足以证明稳定的 P99。
- 支持外部保存 report.json 的 SHA256 后复核。证据含提交、计划、私测、token、原始分数、各阶段时钟和资源、产物哈希。禁止将这些文件发给 A。失败先读 failure.json 或 report.json 中的状态。环境缺失、不完整证据等返回 blocked，明确产物或精度失败返回 fail。进程中断需保留旧目录、查明原因再换目录重跑。

## 单卡实验

从 `inference/i1_qwen4_stock` 运行。先按题包说明准备 Linux、Docker、NVIDIA 运行时、NVML、cgroup v2、锁定镜像与 BASE 下的 envs/i1 和 models/Qwen3-4B-Instruct-2507。BASE 指向现有外置盘工作目录，GPU 指向空闲设备编号。每个 RUN 只能使用一次。

```bash
set -eu
: "${BASE:?外置盘工作目录}"
GPU="${GPU:-0}"
RUN="${RUN:-$(date +%Y%m%d-%H%M%S)}"
START="$BASE/runs/i9-$RUN-start"
TRIAL="$BASE/runs/i9-$RUN-trial"
python3 -B lab.py validate
python3 -B -m unittest discover -s tests -p 'test_quant*.py'
python3 -B lab.py plan I9
python3 -B lab.py check I9 --base "$BASE" --gpu "$GPU"
python3 -B lab.py run I9 --base "$BASE" --gpu "$GPU" --out "$START"
DIGEST="$(sha256sum "$START/report.json" | cut -d' ' -f1)"
python3 -B lab.py audit I9 --out "$START" --expect-sha256 "$DIGEST"
```

B 在首次运行后独立保管 DIGEST。审核后的提交路径放在 ENGINE。以下命令沿用起点的私有工单，在完整新运行中重建 BF16 对照。提交端不能自行挑选种子或更改评测材料。

```bash
: "${ENGINE:?已审核的候选 Python 文件}"
python3 -B lab.py run I9 --base "$BASE" --gpu "$GPU" --out "$TRIAL" \
  --engine "$ENGINE" --baseline "$START" --expect-sha256 "$DIGEST"
python3 -B lab.py audit I9 --out "$TRIAL"
python3 -B lab.py compare I9 --out "$TRIAL" --baseline "$START" --expect-sha256 "$DIGEST"
```

开发阈值仍待完整权重真机校准。小模型 CPU 正测验证了量化存储和离线恢复。模拟时钟与微型模型结果不能替代完整模型真机成绩。外部独立复跑及代码审查仍是正式验收前提。
