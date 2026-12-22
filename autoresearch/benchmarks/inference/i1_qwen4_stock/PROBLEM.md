# I1 · Qwen4 单卡多轮行情推理

在一张 RTX 5090 上交付自包含的 `engine.py`。保持 [原版引擎接口](legacy/autoresearch/benchmarks/harbor/i1-qwen4-stock/environment/engine.py)，用同一份实现通过 PH 实际工具调用和设备回放。模型、硬件和预算见 [suite.json](spec/suite.json)。不得联网推理、改动工具、缓存答案或跨会话泄露历史。

按[原始问题](legacy/autoresearch/benchmarks/inference/i1_qwen4_stock/PROBLEM.md)完成三个会话、四个用户轮次。每轮只调用一次行情工具并返回七字段 JSON。公开和隐藏场次均须通过。回放 8 个请求，预热一遍，计时三遍。每请求每遍平均 KL 严格小于 0.01，整卡峰值严格小于 32,000,000,000 字节。

v0.3.0 另报 TTFT、Decode TPS 和 PH 整轮耗时相对基线的几何平均收益。任一轮或最差回放超过两倍退化，或总倍率低于 1，开发奖励为零。完整口径见[指标说明](COVERAGE.md)，采集与批准要求见[证据契约](EVIDENCE.md)。[运行说明](README.md)中的示例只供联调。

I3 等服务题使用另一套协议。[candidate/engine.py](candidate/engine.py) 仅供这些扩展题使用。
