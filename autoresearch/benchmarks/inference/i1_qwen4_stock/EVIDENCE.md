# I1 外部观察证据契约

review 的输入由评测方独立采集，不能由候选填表自证。它检查证据之间是否一致，不提供数字签名、运行身份认证或可信硬件证明。独立评测方应保存原始事件和只读审批记录，再审查两阶段是否使用同一实现与量化设置。统一采用 UTF-8 JSON，拒绝重复键和非有限数。

## 交付目录

| 相对路径 | 产生方与内容 |
|---|---|
| submission/engine.py | 只接收一个自包含的实现文件。旧判题器的目录摘要与新运行器的文件摘要分别核对 |
| baseline-ph.json | 可信参考机上的 PH --local 日志，含实际 i1_trace。固定 8 个前缀及 continuation |
| frozen/freeze.json、trace.json、0.pt 至 7.pt | runner.freeze_stock 生成，trace 和 8 份参考在 frozen 子目录。复核完整哈希与 revision |
| reference-audit.json | 无缓存重算的每个 KL 值，positions 为 8 个数组，长度逐项等于冻结输出长度 |
| ph.json、hidden.json | 同一候选在公开和私有场次的真实 PH 日志。与参考采集分开。私测只供功能门槛，不进速度分 |
| live.json、replay.json | 两次独立进程的资源观察记录。结构见 proofs/cuda-raw/resources.json，分别记录实际峰值、设备和限制 |
| live-samples.json、replay-samples.json | 对应的时间戳和 NVML 整卡字节数数组。格式见 proofs/cuda-raw/samples.json，时间单位为纳秒 |
| metrics.json | 原版 judge.evaluate 的 8 请求 × 3 遍逐次测量和身份字段。protocol=0.2.1、source=ph-export、revision、freeze_sha256、candidate_sha256、gpu_uuid、gpu_name、peak_bytes。peak_bytes 为回放观察峰值和保留显存的较大值 |

外部批准文件 APPROVAL 和私测原始文件 SECRET 必须置于 BUNDLE 之外且候选不可写。APPROVAL 由评测方在验明实际来源后冻结，以下为结构说明。禁止从候选上传的摘要直接派生批准结论。

| 字段 | 获取和验证方式 |
|---|---|
| files | 前表除 trace 和 .pt 外 11 个文件的相对 POSIX 路径到 SHA-256 的映射。trace 和 .pt 由 freeze.json 约束 |
| suite_hash | runner.core.fingerprint(CFG)，按键排序和紧凑 JSON 计算的摘要，见 locks/config.sha256 |
| model_manifest | verify-model stock 输出中的 manifest。必须基于出题方独立核过的模型锁 |
| commitment | private-init 返回的摘要。确认挑战未被替换，原始材料保留在裁判端 |
| same_engine_verified | 布尔值。评测方已经复核两次进程、代码、量化、权重、调用路径和独占记录后才可填 true |
| gpu_uuid、image、environment | 固定同张卡、镜像摘要。environment 至少含 driver、torch、power_limit_w，值与两段宿主机记录逐项一致 |

## 失效条件

- 不读取候选提供的 pickle 或模型 Python。参考文件只用于可信评测端。缺文件、采样中断、硬件不符、缺少独立复核时，退回复验。
- 公开答案预存、外部推理、跨会话缓存、泄露调试信息、额外工具、篡改时钟或模型、换卡、缩短请求、超峰值、错误答案、非有限数或 KL 触线均不接受。
- 单独的 review 结果为 evidence_consistent 和 official=0。对照基线与提交需各自经过外部审核。人工确认原始采集来源、独立重跑及统计稳定性之后，才具备讨论发布的条件。
- 当前题包给出外部准入检查器和扩展题的独立运行器。I1 的完整模型 PH 服务、可信隔离回放采集和第三方批准材料须由正式环境提供。原版同进程开发裁判不能替代这一环节。
