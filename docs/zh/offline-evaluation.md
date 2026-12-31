# 离线推理与一键评估报告

`llamafactory-cli evaluate` 可以加载普通模型或 LoRA Adapter，对测试数据进行批量推理，
并自动生成 JSON、Markdown、逐条预测和混淆矩阵。该命令不训练模型，也不会修改权重。

## 配置

可以参考 [`examples/evaluate/classification_report.yaml`](../../examples/evaluate/classification_report.yaml)。
模型和生成参数放在顶层，评估参数统一放在 `evaluation` 下。

数据文件支持 JSON 和 JSONL。常用字段包括 `input`、`instruction`、`system`、
`expected` 或 `output`。如果问题和答案分开存放，可以设置 `answer_key_file`，
支持映射或带 `id` 的列表两种格式。

## 执行

```bash
llamafactory-cli evaluate examples/evaluate/classification_report.yaml
```

也可以覆盖嵌套配置：

```bash
llamafactory-cli evaluate path/to/report.yaml \
  evaluation.max_samples=20 \
  evaluation.output_dir=evaluation_reports/debug
```

## 分类指标

分类评估会输出：

- 总准确率
- 每个类别的 Precision、Recall、F1 和样本数
- Macro F1 与 Weighted F1
- 混淆矩阵
- 无法解析、存在歧义或推理失败的数量
- 全部错误样本

生成结果会被标准化后与配置标签匹配。状态包括：

- `exact`：输出就是某个标签
- `extracted`：输出中只找到一个合法标签
- `ambiguous`：同时找到多个标签
- `unparsed`：没有找到合法标签

## 输出文件

`output_dir` 中会生成：

```text
predictions.jsonl
report.json
report.md
confusion_matrix.csv
```

自由生成任务可以设置 `task_type: exact_match`，输出精确匹配率和平均文本相似度。

