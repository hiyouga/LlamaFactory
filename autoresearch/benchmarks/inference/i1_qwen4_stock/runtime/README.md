# 单卡观测与本地改码

从 `autoresearch/benchmarks/inference/i1_qwen4_stock` 执行命令。部署整个 `inference/` 目录，保留相邻的 I3 题面。记录 Git 提交号和 `SHA256SUMS` 的摘要。在受信机器从指定提交独立取得摘要，然后在两端检查。

```bash
python3 -B runtime/verify_bundle.py --sha256 "$BUNDLE_SHA256"
python3 -B bench.py validate
python3 -B -m unittest discover -s tests
python3 -B bench.py audit-run proofs/cuda-raw
```

## 1. 运行环境

Linux 主机使用 Docker、NVIDIA 运行时、cgroup v2、NVML 和 Python 3.11+。I1_BASE 默认是 ~/data/rsi-i1，必须是当前用户所有的外置盘子目录。I1_MOUNT 默认 /srv/data。题包也应部署在此工作目录内。不要把权重或凭据放进代码仓库。

- [restore](restore) 用两个版本锁检查已安装的环境，缺失时才联网创建。先准备好 [固定镜像](../runner/isolated.py)，执行 `bash runtime/restore`。容器内使用 /rsi/envs/i1 和 /rsi/envs/tools。
- 使用 [模型锁](../locks/model.json) 核验 models/Qwen4-35B-A3B。准备新机器时可选 `python3 -B runtime/fetch_qwen4.py`，会联网下载约 114 GB 并校验文件。已准备的机器执行 `python3 -B bench.py verify-model stock "$I1_BASE/models/Qwen4-35B-A3B"`。
- [单卡引擎](qwen4_engine.py) 在 BF16 下分片装载并分配 CPU/GPU 常驻专家。[test_routing.py](test_routing.py) 是显式运行的 CUDA 微型模型对照，需在配好依赖的独占卡运行。
- [观测端](observe_qwen4.py) 只挂载指定引擎、问答程序、清单、环境、权重及独立输出和缓存目录。单卡、无外网、只读根文件系统。只用于受信参考代码。不要把未审查的 Agent 提交交给此脚本。

## 2. PH 联调

控制端需要 Node.js、PenguinHarness Core 0.2.22 和安装 mcp==2.3.0 的 Python。I1_PH_CORE 指向包根目录。使用 OpenSSH 别名和外置盘上同一提交的题目绝对路径。两端清单必须相同。若部署在同一台 Linux 主机，可省略 SSH 三个参数。

```bash
python -B runtime/live_i1.py --gpu 0 --out "$NEW_RESULTS" \
  --host "$SSH_ALIAS" --ssh-config "$SSH_CONFIG" --remote-task "$REMOTE_TASK"
```

程序先做一次普通问答，再通过本机环回接口和 SSH 标准输入输出桥接 8 次请求。模型在 GPU 主机的隔离容器中运行。SSH 往返时间会影响整轮耗时。输出日志、实际 token、观测和峰值仅用于开发联调。私测、可信回放、同引擎复核与外部批准仍按 [EVIDENCE.md](../EVIDENCE.md) 执行。没有这些材料不能发布正式成绩。

## 3. Codex 单轮实验

[agent.json](agent.json) 指定 gpt-6.3-astra 和 xhigh。Codex CLI 在已登录的控制端执行，GPU 服务器不需要 Codex 登录。以下命令只显示计划，不发模型请求。

```bash
python -B runtime/agent.py I1
python -B runtime/agent.py I3
```

获准使用账户额度后，增加 `--run --out <新的外部目录>` 执行一轮。可以传 `--engine <已验收文件>`、`--feedback <公开摘要>` 和 `--elapsed <已用秒数>`。控制端负责跨轮累计耗时与费用，禁止向模型提供私测内容、凭据、权重或原始运行日志。用独立低权限工作环境操作，写入沙箱并不保证其他可读目录的保密性。

输出包含 iteration.json、agent.log 和 workspace/engine.py。成功只标记 pending_evaluation。经审核后由评测方传输单文件到对应的隔离评测环境。I1 要求同一引擎通过 PH 和回放，I3 按两档分别验收。此入口不自动连接服务器、改动 Git、保留最佳或发布成绩。
