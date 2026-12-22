# 推理优化 Agent 工作约定

先运行 python -B bench.py validate 与 python -B -m unittest discover -s tests。保留原版、自测记录和裁判只读。不要修改题目、工具、模型、时间戳或审批。不得调用外部推理、读隐藏文件或将样例结果写死。开发试验仅操作自己的候选副本和新建的输出目录。大型数据始终放外置 data。凭据不进题包。

## 两类接口

I1 提交单个 engine.py，按 legacy/autoresearch/benchmarks/harbor/i1-qwen4-stock/environment/engine.py 实现 Engine(path)、reset()、step(ids,new_request)。step 返回设备上的一维全词表 logits。回放只接收当前允许的前缀或上一 token。不同会话清理状态，追问可以沿用合法历史。真实 PH 与回放必须用同一份引擎。

扩展题以 candidate/engine.py 为起点，交给 trial --engine。解释器用 -IBu 启动，参数为 backend 与映射预算字节数。标准输入输出每行一个 JSON，调试走 stderr。

1. 初始回复对象含 ready、devices、torch。ready 与启动参数相同，devices 必须为 1。
2. 输入字符串 reset 时清空状态，返回 true。输入 close 时返回含 reserved 字节数的对象，退出。
3. 其他输入是一个批步的请求数组。每行有 rid、session、seed、input_tokens、output_tokens、turn 和从 0 开始的 step。每次为每条请求按原顺序返回一个非负整数 ID。混批时新旧请求共享该步，候选维护按会话隔离的状态。不得等待未来 token。
4. small 的第 t 轮用 CPU torch.Generator，种子 seed + 1000003 × t，torch.randint(100,20000) 填足当前目标输入长度。多轮先保留前轮输入及生成。固定输出长度，不因 EOS 提前结束。toy 仅测试调度器，不得用其成绩替代模型成绩。

## 优化循环

记录候选哈希、改动假设、同卡基线与命令。一次只改一个主要变量。先验证正确性和资源，再看 compare 或 service-compare 的瓶颈、退化和预算。保留最佳合格提交。每次失败区分候选错误、环境故障和证据缺失。无正式参考时只记开发结果。预算耗尽停止试验。不得从余额自行推定消费上限。
