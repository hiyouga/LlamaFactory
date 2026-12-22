# I1 · 实验运行手册

在解压后的 autoresearch 目录执行。先读 README.md。以下命令以 Linux、Python 3.12 为例，Windows 请开启 PYTHONUTF8=1。构建和运行分开，候选代码不能改题、工具、权重或裁判。

## 1 · 无 GPU 检查

```bash
uv run --python 3.12 --with torch==2.7.1 --with transformers==4.53.3 python tests/smoke.py
uv run --python 3.12 --with torch==2.7.1 python tests/decision.py
uv run --python 3.12 --with mcp==2.3.0 python tests/mcp_smoke.py
uv run --python 3.12 --with harbor==0.28.0 python -c "from harbor.models.task.task import Task; print(Task('benchmarks/harbor/i1-qwen4-stock').config.task)"
```

在 CPU 上测试的是随机微型 Qwen2 与简化输入，不能据此推断 Qwen4 的兼容性或速度。工具测试实际启动本地 MCP 子进程。Harbor 命令只读任务定义。

## 2 · 出题方生成参考（参考机）

[Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 列有 35B 主体、额外 20B n-gram embedding 及 2B MTP。参考机须备足显存或主存并在本地放置完整快照。候选使用单张独占 5090，容器主存上限固定为 192 GiB。宿主机还须为系统和监控进程保留内存。使用大容量数据盘，模型目录须为容器能独立读取的实文件，勿只挂载指向外部的软链接。

```bash
export HOST_MODEL_DIR=/data/models/Qwen4-35B-A3B
export T=benchmarks/harbor/i1-qwen4-stock
# 在具备 CUDA PyTorch 的参考环境中，使用与 Dockerfile 相同的依赖，记录镜像摘要和实际安装版本
# 仅开发回放执行下行。正式流程跳过，改用下方带 --ph-trace 的命令，二者只选一个。
python reference/freeze.py --model "$HOST_MODEL_DIR"
```

先核对模型来源、权重校验和及 revision c93e56b88723044caa5fb44d752795e41f7a0cc8。权重校验由出题方执行，脚本记录预期 revision。脚本采用 HF PyTorch eager、BF16、逐步 KV cache，生成 8 份参考 logits、trace.json 和 freeze.json。目标目录 tests/frozen 必须不存在，防止覆盖。默认是简化文本历史。正式构建请在新的干净副本运行下方命令，使用真实 PH 导出和同一次采集的版本号。v0.2 的旧冻结文件必须重建，格式见 [接口约定](contracts/inference_contract.md)。

```bash
: "${PH_VERSION:?填入采集轨迹时记录的 PenguinHarness 实际版本}"
python reference/freeze.py --model "$HOST_MODEL_DIR" --ph-trace /data/trace.json --ph-version "$PH_VERSION"
```

独立校验至少覆盖单次全前向与带缓存逐步推理、同输入重复运行、工具回包前后的位置。逐位置核对数值，保留最大误差和分位数。通过后才把参考清单交给评测方。只有复核通过后才可在可信端执行以下命令，并将批准文件保存到候选不可写的位置。严禁把候选结果回填为 Golden。

```bash
sha256sum "$T/tests/frozen/freeze.json" | cut -d ' ' -f 1 > /data/approved.sha256
```

## 3 · 在目标机复跑（开发回放）

```bash
export T=benchmarks/harbor/i1-qwen4-stock
export HOST_MODEL_DIR=/data/models/Qwen4-35B-A3B
test -f "$T/tests/frozen/freeze.json" || exit 1
uv run --python 3.12 --with harbor==0.28.0 harbor run -p "$T" -a oracle
```

要求 Docker、NVIDIA 容器运行时、可见单卡及只读挂载。参考机与目标机分开时先传输完整 tests/frozen。Oracle 恢复初始推理实现。若启动报错，先排查 Qwen4 模型类、eager 支持、logits_to_keep、CPU 卸载和显存映射。评分器缺少参考会报错，不允许把环境失败当作有效性能分。开发回放使用共享进程。正式评测要求候选进程隔离，并由外部观察端监控资源。

## 4 · PH 实验与回传

按 contracts/inference_contract.md 配置只读工具，连接候选推理服务并跑三个会话。通过外部 PH 服务桥接采集原始日志，按接口契约转换。观察端导出后执行

```bash
python benchmarks/inference/i1_qwen4_stock/check_live.py /data/ph-events.jsonl
```

## 5 · 由可信评测方合并判分

在候选环境外保管复核后的 approved.sha256（仅一行 freeze.json 的十六进制 SHA-256），以及 PH 与资源观察记录。先核对实际 cgroup 配额、镜像、设备和权重。Harbor 的 memory_mb 声明不代替实际字节检查。未达到规范的机器只做开发。

```bash
python finalize.py --metrics /data/metrics.json --live /data/observer.json \
  --submission /data/submission --frozen "$T/tests/frozen" \
  --approved /data/approved.sha256 > /data/final.json
```

入榜还要求可信评测环境、独立观察端和基线复核记录。退出码 0 且 official=1 只说明合并器接受所给证据。脚本校验记录一致性，无法替代可信采集。observer.json 来自外部评测方，不能用候选自报或示例数据充当真机证据。保存原始工具时间线、资源采样、版本哈希、metrics.json 和判定原因。不得上传凭据、私人会话、模型权重或完整 Golden。
