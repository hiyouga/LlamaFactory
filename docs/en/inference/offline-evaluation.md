# Offline Inference and Evaluation Reports

The `evaluate` command runs batch inference with a chat model or LoRA adapter and
creates reproducible JSON, Markdown, prediction, and confusion-matrix reports.
It does not train the model or update its parameters.

## Configuration

Create a YAML file based on
[`examples/evaluate/classification_report.yaml`](../../examples/evaluate/classification_report.yaml).
Normal LlamaFactory inference options stay at the top level. Evaluation options
belong under `evaluation`.

The dataset can be a JSON or JSONL list. Common fields are `input`,
`instruction`, `system`, and `expected` or `output`. When labels are stored in a
separate file, set `answer_key_file`; both mapping and list forms are supported.

## Run

```bash
llamafactory-cli evaluate examples/evaluate/classification_report.yaml
```

Override nested values in the usual way:

```bash
llamafactory-cli evaluate path/to/report.yaml \
  evaluation.max_samples=20 \
  evaluation.output_dir=evaluation_reports/debug
```

## Classification metrics

Classification evaluation reports:

- overall accuracy
- per-label precision, recall, F1, and support
- macro and weighted F1
- confusion matrix
- invalid, ambiguous, and failed predictions
- every incorrect sample

Generated responses are normalized and matched to configured labels. A response
is considered `exact` when it contains only a label, `extracted` when exactly one
configured label is found, `ambiguous` when multiple labels are found, and
`unparsed` when no label is found.

## Outputs

The `output_dir` contains:

```text
predictions.jsonl
report.json
report.md
confusion_matrix.csv
```

For free-form generation tasks, set `task_type: exact_match` to receive exact
match rate and average string similarity instead of classification metrics.

