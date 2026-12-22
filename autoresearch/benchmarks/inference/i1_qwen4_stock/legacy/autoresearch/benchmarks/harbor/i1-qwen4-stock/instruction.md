# I1 · Qwen4 多轮股票查询推理优化

在单张 RTX 5090 上为 Qwen/Qwen4-35B-A3B 优化推理实现，让 PenguinHarness 处理用户请求“帮我找到NVIDIA2025年10月31日的股票数据”。会话包含选择工具、读取日行情、返回结果，第三段会话必须追问下一个交易日。模型权重位于 /mnt/models，固定 revision c93e56b88723044caa5fb44d752795e41f7a0cc8。

交付 /app/workspace/engine.py 及本地依赖。保留 Engine(path)、reset() 和 step(ids, new_request)。ids 是设备上的 int64 [1,L]。每个新会话调用 reset()。每个请求首次传入完整历史并标记 True，随后逐次传入一个新 token 并标记 False。每次返回长度为完整词表大小的一维 GPU logits。可在同会话复用已验证匹配的前缀。不得缓存答案、截断词表、修改测试或联网。允许重排权重、卸载至 CPU 和运行时量化，源文件只读。

开发评分以固定历史逐步回放。每轮平均 KL(P_ref || P_candidate) < 0.01，专用 GPU 峰值 < 32,000,000,000 bytes。先满足约束，再降低首 token 延迟并提高后续 token/s。时间含同步和 argmax，排除模型加载、工具与网络等待。TTFT 和 TPS 各按请求取 3 遍中位数，再跨 8 请求取几何平均。KL 单独逐遍验收，不取中位数。开发分 sqrt((1000 / TTFT_ms) × (TPS / 10))，尺度常数仅用于归一化。

v0.2.1 固定 8 vCPU、192 GiB 主存上限、禁用 swap、外网与磁盘权重卸载。回放整组预热一遍，8 个模型请求各实测 3 遍，24 个逐请求 KL 均值必须全部小于 0.01 nats。Harbor reward 为开发分。

正式验收在同一台机器上调用同一份候选代码，PH 真实运行原题、10 月 29 日查询、10 月 30 日查询及同会话下一交易日追问。每条消息只允许一次 get_daily_bar 调用和一次最终回答，贪心解码。四次答案均须为单个 JSON 对象，且 symbol、date、open、high、low、close、volume 七字段与工具响应一致。显存限制同时适用于真实执行和回放。
