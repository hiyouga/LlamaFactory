# I1 · 交付接口与证据

**解题方**　在 /app/workspace 提交 engine.py 和其依赖。提供 Engine(path)、reset() 和 step(ids, new_request) 供回放裁判使用。详细张量契约见 Harbor 题面。采用逐步 logits 接口便于精度核对，无法公平评估整段投机解码。正式 PH 接入需用同一份候选实现提供兼容 PH 的聊天服务，保留工具调用和流式输出。

**出题方**　模型目录只读。出题阶段用 reference/freeze.py 生成标准历史的逐步参考 logits，文件和 SHA-256 清单归裁判保存。冻结前须另做独立比对。不要用本地合成回放冒充 PH 行为。

### PH 工具

在独立测试 Agent 中把唯一行情工具注册为 stdio MCP。示例路径须换成当前机器的绝对路径。工具进程使用 mcp==2.3.0。

```yaml
tools:
  builtin: []
  mcpServers:
    - name: market
      config:
        transport: stdio
        command: /absolute/venv/bin/python
        args: [/absolute/autoresearch/benchmarks/inference/i1_qwen4_stock/market.py]
```

系统提示补充“每次查询须调用行情工具，最后只返回工具给出的七字段 JSON，保留数字类型。”按 cases.json 跑三个独立会话。follow_up 的两条消息共用一个会话。不要把 bars.json 直接放入模型提示。

### PH 行为导出

由可信观察端生成 UTF-8 JSONL，按 cases.json 依次四行。每行包括 session、turn（从 1 开始）、prompt、model_calls、calls、answer。calls 每项包含 name、args、result。answer 和 result 是已解析的七字段对象。运行 check_live.py 校验。正式实验需要留存原始工具时间线和会话标识，不能直接信任候选程序自行填报的日志。

### 推理回放导出

冻结程序接收一个 JSON 数组。每项包含 session、turn（会话内从 1 开始的整数）、phase（tool_call 或 answer）、prefix（含渲染后系统提示、工具和历史的完整输入 token ID 列表）、continuation（本次输出 token ID 列表，长度至少 2）。顺序固定为 original/1、date_shift/1、follow_up/1、follow_up/2，每条依次为 tool_call、answer。共 8 项。prefix 非空，continuation 长度至少 2，ID 均为非负整数。导出时须由出题方校验模型词表和轨迹来源。保留分词器版本，剔除凭据及私人上下文。未指定 --ph-trace 时仅构造简化文本模板。不得将默认模板标注为 PH 实测。

### observer.json · 正式合并器输入

由可信观察端读取以上四条事件，增加 ph_session_id、greedy、tool_order_verified。后两项必须为 true，分别由采样设置、调用与工具回包先后顺序确定。将四条事件依次放入 turns 数组。实际会话 ID 前三个互异，第四个与第三个相同。

顶层必须有 protocol（字符串 0.2.1）、harness（PenguinHarness）、harness_version、revision、gpu_uuid、candidate_sha256、same_engine_verified、turns 和 resources。提交哈希由 tests/judge.py 的 code_hash 计算，不含 __pycache__。harness_version 须与冻结时 --ph-version 完全相同。cases.json、bars.json、market.py 的文件摘要须与冻结清单一致，包括换行格式。同一候选须使用同一模型权重、配置、依赖及推理路径，复核后才填 same_engine_verified=true。仅相同源码摘要不能证明运行路径一致。

resources 下 live 和 replay 分别填写 cpus、memory_limit_bytes、host_peak_bytes、gpu_peak_bytes、no_swap、exclusive。前四项为实际采集数字，后两项为布尔值。字段示例见 tests/decision.py 的 example()。该文件使用模拟记录，禁止当作实测。
