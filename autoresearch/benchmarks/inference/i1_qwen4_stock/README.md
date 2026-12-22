# I1 单卡推理与调度题包 v0.3.0

[当前题面](PROBLEM.md) · [单卡部署及 Astra 改码](runtime/README.md) · [I3 长上下文](../i3_long_context/PROBLEM.md)

**开发版。** 先看 [14 项验收表](COVERAGE.md)，包括六道题、三种旧版漏判、字段定义与正式发布条件。原题放在 [legacy/autoresearch](legacy/autoresearch/README.md)，哈希不变。下列命令均从新版 autoresearch 目录执行。新版命令一律输出 official=0。原版 finalize.py 仍保留旧语义，不能代替新版独立复验。

## 1　无需 GPU 的复验

Python 3.11+。Windows 请先设置 PYTHONUTF8=1。JSON 输出为 UTF-8。按顺序执行以下命令。

```bash
python -B bench.py validate
python -B -m unittest discover -s tests -v
python -B bench.py ph proofs/ph-fixture.json
python -B bench.py audit-run proofs/cuda-raw
python -B bench.py sensitivity
python -B bench.py plan I1
python -B bench.py simulate I5 --variant 2 --policy shortest
```

validate 检查题面与 22 个原版文件。audit-run 逐个重算 10 组 GPU 日志、141 个请求、批次和资源峰值。simulate 使用虚拟时钟，不能汇报为硬件结果。proofs/tiny.json 含原版裁判在实际 RTX 5090 上运行的随机微型 Qwen4 MoE 结果。工具使用脚本回答，私测只保留本次验收摘要。压缩包不含模型或密钥。

## 2　Linux 单卡运行

从已部署题包的目录执行。BASE 指向外置盘上的数据根目录。只有宿主机受信控制程序可操作 Docker。运行其他人的提交之前先审核，禁止把 Docker 套接字挂进候选容器。下方先查询当前状态。示例使用空闲的 0 卡。

```bash
export BASE="${I1_BASE:-$HOME/data/rsi-i1}"
nvidia-smi
python3 -B bench.py validate
python3 -B bench.py trial all --base "$BASE" --gpu 0 --out "$BASE/runs/trial-$(date +%s)"
python3 -B bench.py trial I5 --base "$BASE" --variant 2 --policy shortest --gpu 0 --out "$BASE/runs/burst-$(date +%s)"
```

默认 backend=toy，在隔离容器执行可核对的整数 CUDA 测试。只用于验证运行器。all 顺序跑 I0/I2/I3/I4/I5 的 10 个配置，单进程共享最高峰。I1 另走 PH 与回放流程。I3 下标 0/1 为 32K/128K，I4 为 8/6 GiB，I5 依次为稳态 8、稳态 32、突发 8、突发 32。CPU、内存、显存、外部采样、网络及单卡检查由 runner/isolated.py 执行。若 GPU 忙，等候空闲。试验失败后使用新输出目录，避免覆盖旧记录。

每个输出目录保留 summary.json、resources.json、samples.json 和各档原始请求 0.json 等。audit-run 的路径参数指向该目录。service-compare 的两个目录必须为同卡同版本同计划，并逐档通过资源复核。GPU UUID、功率上限、驱动、镜像与 Torch 必须匹配，不能跨卡比较。推荐对每个配置单独启动并留存全量日志。

微型 Qwen4 自检仅在受信参考环境使用。设置 RSI_RUN 为新的外部输出目录，运行 `python -B runner/kl_probe.py`。

依赖为 Linux、cgroup v2、Docker、NVIDIA 容器运行时和 NVML。镜像摘要固定在 runner/isolated.py。环境目录为 BASE/envs/i1，容器内路径 /rsi/envs/i1，Python 3.12，包版本见 locks/i1.lock 和 locks/tools.lock。主机须有足够余量。换机器需要还原依赖、核对设备并重新生成基线。

## 3　I1 业务与真实 PH

模型为 Qwen/Qwen4-35B-A3B，revision 及文件校验信息在 locks/model.json。模型端遵守 spec/suite.json。只用本地固定权重、原版行情工具和贪心生成。PH 与模型分开运行。安装 Node.js 与 PenguinHarness Core 0.2.22，设置 I1_PH_CORE 为该包根目录。下面的 PY_MCP 指向安装 mcp==2.3.0 的 Python。PH 所在机器不需要 GPU。脚本只连接本地环回服务，不接收 API 密钥。

```bash
node runner/ph.mjs "$PY_MCP" --fixture > fixture.json
python -B bench.py ph fixture.json
node runner/ph.mjs "$PY_MCP" --local http://127.0.0.1:8000 > live-ph.json
python -B bench.py ph live-ph.json --live
```

第二组命令需要已由出题方启动的受信任本地模型服务。接口为 POST /v1/chat/completions，非流式 OpenAI 消息格式，单条 choices。请求一须生成唯一的 mcp__market__get_daily_bar 工具调用，请求二须产生纯 JSON。工具响应由 MCP 实际提供。完整 API 请求、模板与 token ID 应由可信观察端复核。随包提供 [Qwen4 开发联调桥接](runtime/README.md)，不能从 --local 字段单独推断模型身份。

冻结基线时本地服务还要在 HTTP 响应顶层给出 i1_trace，格式为 {"prefix":[实际输入ID…],"continuation":[实际输出ID…]}，包含真实保留的结束标记。每个请求独立记录。缺失 ID 会阻止导出，禁止事后猜测或用合成文本重建。export-trace 的 --vocab 传入 config.json 的 text_config.vocab_size。固定 tool schema 与 system 字段见 runner/ph.mjs 和 spec/suite.json。4 次 E2E 只计 PH 的用户轮次，模型服务启动和 MCP 启动另报。

私测在裁判私有目录按场次随机生成。环境变量仅对 PH 观察进程生效。私测的成交量是合成值，不用作金融数据。只可将当次问题和确实调用后返回的工具输出传给候选，禁止挂载整个私测文件。测试结束后按评测方流程保管。

```bash
python -B bench.py private-init "$PRIVATE/cases.json"
I1_PRIVATE_CASES="$PRIVATE/cases.json" node runner/ph.mjs "$PY_MCP" --local http://127.0.0.1:8000 > "$PRIVATE/hidden.json"
python -B bench.py private-check "$PRIVATE/hidden.json" "$PRIVATE/cases.json" --live
```

## 4　真实权重与参考生成

仅使用可信来源的本地快照，不加载远程 Python，不放软链接。权重目录位于外置盘 models 下。两套清单分别约 113.68 GB、8.06 GB，按十进制计。权重不随题包分发。下方生成参考的命令在配置好的可信 GPU 参考环境中运行，不在候选进程内执行。路径变量应在该环境可见。

```bash
python -B bench.py verify-model stock "$BASE/models/Qwen4-35B-A3B"
python -B bench.py verify-model small "$BASE/models/Qwen3-4B-Instruct-2507"
python -B -m runner.freeze_stock "$BASE/models/Qwen4-35B-A3B" baseline-ph.json "$PRIVATE/reference"
python -B -m runner.freeze_small I0 0 "$BASE/models/Qwen3-4B-Instruct-2507" "$PRIVATE/i0-ref.json"
```

freeze_stock 先校验文件，再用 PH 实测 ID 生成 BF16 eager 缓存参考，逐位置独立重算无缓存 logits。参考校验严格小于 0.01。若目录生成中断，禁止批准残缺目录。freeze_small 以逐用户、带缓存、贪心的 BF16 结果为开发对照；扩展题当前采用逐 token 完全相同的门槛。若算子数值微差造成分叉，应先校准参考并换版，不能事后放宽。

真实扩展题在宿主机按单档运行，模型不使用磁盘卸载。长上下文的无缓存起始实现开销很高，真实可行性尚待验证。

```bash
python3 -B bench.py trial I0 --base "$BASE" --variant 0 --gpu 0 --backend small --reference "$PRIVATE/i0-ref.json" --out "$BASE/runs/i0-$(date +%s)"
python3 -B bench.py service-compare "$TRIAL_DIR" "$BASELINE_DIR"
```

candidate/engine.py 是扩展题的单文件起点，另一个候选通过 --engine FILE 传入。协议见 [AGENTS.md](AGENTS.md)。没有参考时 gate=unverified。显存受同卡观测阈值约束，max_memory 仅指导设备映射，无法硬性切割显存。I1 仍用原版 Engine.step 接口，不适用扩展题的 trial 命令。

## 5　证据与 Agent 反馈

开发演示使用独立的脚本 PH 与微型 Qwen4 记录拼装样例。自比倍率必为 1，不代表优化收益。

```bash
python -B bench.py example > example.json
python -B bench.py compare example.json example.json --best 1 --elapsed 90 --tokens 0 --cny 0
python -B bench.py review "$BUNDLE" "$APPROVAL" "$MODEL" "$SECRET" > trial.json
python -B bench.py compare trial.json baseline.json --best 1.03 --elapsed 600
```

review 由独立观察端执行，输入见 [证据契约](EVIDENCE.md)。最后两条命令需要真实材料。compare 只对同一工作负载、同卡、同版本、同配置做数值比较。输出包括当前值、相对变化、最佳合格值、失败原因、阶段耗时、剩余预算和复现参数。空额度表示未设置，不可当作授权。无效材料退出码 1，开发退化看 status 和 reasons。缺权重、缺日志或采集失效应标记阻塞并重跑，不给候选记性能零分。
