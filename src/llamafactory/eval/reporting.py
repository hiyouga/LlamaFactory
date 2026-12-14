# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import csv
import json
import platform
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from difflib import SequenceMatcher
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Optional

from tqdm import tqdm

from ..chat import ChatModel
from ..hparams import read_args


UNPARSED = "__unparsed__"
AMBIGUOUS = "__ambiguous__"
INFERENCE_ERROR = "__error__"
PUNCTUATION_PATTERN = re.compile(r"[\s，。！？、,.!?：:；;‘’“”'\"`（）()\[\]{}<>《》【】]+")
EVALUATE_HELP = """Usage: llamafactory-cli evaluate <config.yaml> [key=value ...]

The YAML file contains normal LlamaFactory inference arguments plus an
`evaluation` mapping. Supported fields include:

  dataset, output_dir, task_type, answer_key_file, labels,
  input_field, instruction_field, system_field, expected_field,
  max_samples, normalize_predictions, extract_label_from_response,
  continue_on_error, report_title

Example:
  llamafactory-cli evaluate examples/evaluate/classification_report.yaml
  llamafactory-cli evaluate config.yaml evaluation.max_samples=20
"""


@dataclass
class OfflineEvaluationArguments:
    r"""Arguments for offline inference and evaluation report generation."""

    dataset: str
    output_dir: str
    task_type: Literal["classification", "exact_match"] = "classification"
    answer_key_file: Optional[str] = None
    labels: Optional[list[str]] = None
    input_field: str = "input"
    instruction_field: Optional[str] = "instruction"
    system_field: Optional[str] = "system"
    expected_field: Optional[str] = None
    system_override: Optional[str] = None
    max_samples: Optional[int] = None
    normalize_predictions: bool = True
    strip_punctuation: bool = True
    ignore_case: bool = True
    extract_label_from_response: bool = True
    continue_on_error: bool = False
    report_title: str = "LlamaFactory Offline Evaluation"
    max_errors_in_markdown: int = 50

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "OfflineEvaluationArguments":
        valid_keys = {item.name for item in fields(cls)}
        unknown_keys = sorted(set(values) - valid_keys)
        if unknown_keys:
            raise ValueError(f"Unknown fields in `evaluation`: {', '.join(unknown_keys)}")

        normalized = dict(values)
        labels = normalized.get("labels")
        if isinstance(labels, str):
            normalized["labels"] = [item.strip() for item in labels.split(",") if item.strip()]

        return cls(**normalized)

    def to_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}


PredictionFunction = Callable[[dict[str, Any], Optional[str], str], str]


def normalize_text(
    text: str,
    strip_punctuation: bool = True,
    ignore_case: bool = True,
) -> str:
    result = text.strip()
    if strip_punctuation:
        result = PUNCTUATION_PATTERN.sub("", result)
    if ignore_case:
        result = result.casefold()
    return result


def parse_classification_prediction(
    response: str,
    labels: Sequence[str],
    strip_punctuation: bool = True,
    ignore_case: bool = True,
    extract_label: bool = True,
) -> tuple[str, str]:
    r"""Return the canonical label and parse status of a generated response."""
    compact = normalize_text(response, strip_punctuation=strip_punctuation, ignore_case=ignore_case)
    label_map = {
        normalize_text(label, strip_punctuation=strip_punctuation, ignore_case=ignore_case): label for label in labels
    }
    if compact in label_map:
        return label_map[compact], "exact"

    if extract_label:
        matches = [
            label
            for normalized_label, label in sorted(label_map.items(), key=lambda item: len(item[0]), reverse=True)
            if normalized_label and normalized_label in compact
        ]
        if len(matches) == 1:
            return matches[0], "extracted"
        if len(matches) > 1:
            return AMBIGUOUS, "ambiguous"

    return UNPARSED, "unparsed"


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Evaluation dataset must be a JSON/JSONL list of objects.")
    return records


def _load_answer_key(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return {str(key): str(value) for key, value in payload.items()}
    if isinstance(payload, list):
        answers = {}
        for item in payload:
            if not isinstance(item, dict) or "id" not in item:
                raise ValueError("Answer-key list items require `id` and an expected label.")
            expected = item.get("expected", item.get("output"))
            if expected is None:
                raise ValueError("Answer-key list items require `expected` or `output`.")
            answers[str(item["id"])] = str(expected)
        return answers
    raise ValueError("Answer key must be a mapping or a list of objects with `id`.")


def load_evaluation_records(args: OfflineEvaluationArguments) -> list[dict[str, Any]]:
    records = _load_json_records(Path(args.dataset))
    if args.answer_key_file:
        answers = _load_answer_key(Path(args.answer_key_file))
        merged = []
        for index, record in enumerate(records):
            sample_id = str(record.get("id", index))
            if sample_id not in answers:
                raise ValueError(f"Missing expected answer for sample id `{sample_id}`.")
            merged.append({**record, "__expected__": answers[sample_id]})
        records = merged

    if args.max_samples is not None:
        records = records[: args.max_samples]
    if not records:
        raise ValueError("Evaluation dataset is empty.")
    return records


def _get_expected(record: Mapping[str, Any], index: int, field_name: Optional[str]) -> str:
    if "__expected__" in record:
        return str(record["__expected__"])
    candidates = [field_name] if field_name else ["expected", "output", "label", "answer"]
    for candidate in candidates:
        if candidate and candidate in record and record[candidate] is not None:
            return str(record[candidate])
    raise ValueError(f"Sample {index} has no expected value. Set `evaluation.expected_field`.")


def _get_prompt(record: Mapping[str, Any], index: int, args: OfflineEvaluationArguments) -> str:
    pieces = []
    if args.instruction_field and record.get(args.instruction_field):
        pieces.append(str(record[args.instruction_field]).strip())
    if args.input_field and record.get(args.input_field):
        pieces.append(str(record[args.input_field]).strip())
    if not pieces and record.get("prompt"):
        pieces.append(str(record["prompt"]).strip())
    if not pieces:
        raise ValueError(f"Sample {index} has no prompt content. Check the configured input fields.")
    return "\n".join(piece for piece in pieces if piece)


def _classification_metrics(rows: Sequence[dict[str, Any]], labels: Sequence[str]) -> dict[str, Any]:
    confusion = {expected: Counter() for expected in labels}
    per_label = {}
    correct = sum(1 for row in rows if row["correct"])
    for label in labels:
        true_positive = sum(1 for row in rows if row["expected"] == label and row["predicted"] == label)
        false_positive = sum(1 for row in rows if row["expected"] != label and row["predicted"] == label)
        support = sum(1 for row in rows if row["expected"] == label)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": support,
            "correct": true_positive,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    for row in rows:
        confusion.setdefault(row["expected"], Counter())[row["predicted"]] += 1

    macro_f1 = sum(item["f1"] for item in per_label.values()) / len(labels) if labels else 0.0
    total = len(rows)
    weighted_f1 = sum(item["f1"] * item["support"] for item in per_label.values()) / total if total else 0.0
    invalid_statuses = {"unparsed", "ambiguous", "error"}
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "invalid_predictions": sum(1 for row in rows if row["parse_status"] in invalid_statuses),
        "confusion_matrix": {expected: dict(counts) for expected, counts in confusion.items()},
        "per_label": per_label,
    }


def _exact_match_metrics(rows: Sequence[dict[str, Any]], args: OfflineEvaluationArguments) -> dict[str, Any]:
    similarities = []
    correct = 0
    for row in rows:
        expected = normalize_text(row["expected"], args.strip_punctuation, args.ignore_case)
        predicted = normalize_text(row["prediction"], args.strip_punctuation, args.ignore_case)
        matched = expected == predicted
        correct += int(matched)
        similarities.append(SequenceMatcher(None, expected, predicted).ratio())
    total = len(rows)
    return {
        "total": total,
        "correct": correct,
        "exact_match": correct / total if total else 0.0,
        "average_similarity": sum(similarities) / total if total else 0.0,
    }


def evaluate_records(
    records: Sequence[dict[str, Any]],
    predict: PredictionFunction,
    args: OfflineEvaluationArguments,
) -> dict[str, Any]:
    expected_values = [_get_expected(record, index, args.expected_field) for index, record in enumerate(records)]
    labels = args.labels or list(dict.fromkeys(expected_values))
    if args.task_type == "classification" and not labels:
        raise ValueError("Classification evaluation requires at least one label.")
    if args.task_type == "classification":
        missing_labels = sorted(set(expected_values) - set(labels))
        if missing_labels:
            raise ValueError(f"Expected labels missing from `evaluation.labels`: {', '.join(missing_labels)}")

    rows = []
    started = time.perf_counter()
    for index, record in enumerate(tqdm(records, desc="Evaluating")):
        expected = expected_values[index]
        prompt = _get_prompt(record, index, args)
        system = args.system_override
        if system is None and args.system_field:
            system = record.get(args.system_field)
        sample_started = time.perf_counter()
        error = None
        try:
            response = predict(record, system, prompt)
        except Exception as exc:
            if not args.continue_on_error:
                raise
            response = ""
            error = f"{type(exc).__name__}: {exc}"

        if args.task_type == "classification":
            if error:
                predicted, parse_status = INFERENCE_ERROR, "error"
            elif args.normalize_predictions:
                predicted, parse_status = parse_classification_prediction(
                    response,
                    labels,
                    strip_punctuation=args.strip_punctuation,
                    ignore_case=args.ignore_case,
                    extract_label=args.extract_label_from_response,
                )
            else:
                predicted = response
                parse_status = "exact" if predicted == expected else "unparsed"
            correct = predicted == expected
        else:
            predicted = response
            correct = normalize_text(response, args.strip_punctuation, args.ignore_case) == normalize_text(
                expected, args.strip_punctuation, args.ignore_case
            )
            parse_status = "exact" if correct else "different"

        rows.append(
            {
                "index": index,
                "id": record.get("id", index),
                "input": prompt,
                "system": system,
                "expected": expected,
                "prediction": response,
                "predicted": predicted,
                "parse_status": parse_status,
                "correct": correct,
                "latency_ms": round((time.perf_counter() - sample_started) * 1000, 3),
                "error": error,
            }
        )

    if args.task_type == "classification":
        metrics = _classification_metrics(rows, labels)
    else:
        metrics = _exact_match_metrics(rows, args)

    return {
        "schema_version": 1,
        "title": args.report_title,
        "generated_at": datetime.now(UTC).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "task_type": args.task_type,
        "labels": labels,
        "metrics": metrics,
        "errors": [row for row in rows if not row["correct"]],
        "predictions": rows,
    }


def _package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _format_percent(value: float) -> str:
    return f"{value:.2%}"


def _escape_markdown_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _render_markdown(report: Mapping[str, Any], args: OfflineEvaluationArguments) -> str:
    metrics = report["metrics"]
    lines = [f"# {report['title']}", "", "## Summary", "", "| Metric | Value |", "|---|---:|"]
    if report["task_type"] == "classification":
        lines.extend(
            [
                f"| Accuracy | {_format_percent(metrics['accuracy'])} |",
                f"| Correct | {metrics['correct']}/{metrics['total']} |",
                f"| Macro F1 | {metrics['macro_f1']:.4f} |",
                f"| Weighted F1 | {metrics['weighted_f1']:.4f} |",
                f"| Invalid predictions | {metrics['invalid_predictions']} |",
                f"| Errors | {len(report['errors'])} |",
            ]
        )
        lines.extend(
            [
                "",
                "## Per-label metrics",
                "",
                "| Label | Support | Correct | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for label, values in metrics["per_label"].items():
            lines.append(
                f"| {label} | {values['support']} | {values['correct']} | "
                f"{values['precision']:.4f} | {values['recall']:.4f} | {values['f1']:.4f} |"
            )

        observed_columns = list(
            dict.fromkeys(predicted for row in report["predictions"] for predicted in [row["predicted"]])
        )
        lines.extend(["", "## Confusion matrix", "", "| Expected \\ Predicted |"])
        header = lines[-1] + "".join(f" {column} |" for column in observed_columns)
        lines[-1] = header
        lines.append("|---|" + "---:|" * len(observed_columns))
        for expected in report["labels"]:
            counts = metrics["confusion_matrix"].get(expected, {})
            lines.append(f"| {expected} |" + "".join(f" {counts.get(column, 0)} |" for column in observed_columns))
    else:
        lines.extend(
            [
                f"| Exact match | {_format_percent(metrics['exact_match'])} |",
                f"| Average similarity | {metrics['average_similarity']:.4f} |",
                f"| Correct | {metrics['correct']}/{metrics['total']} |",
            ]
        )

    error_rows = report["errors"][: args.max_errors_in_markdown]
    if error_rows:
        lines.extend(["", "## Errors", "", "| ID | Expected | Predicted | Input |", "|---|---|---|---|"])
        for row in error_rows:
            lines.append(
                f"| {_escape_markdown_cell(row['id'])} | {_escape_markdown_cell(row['expected'])} | "
                f"{_escape_markdown_cell(row['predicted'])} | {_escape_markdown_cell(row['input'])} |"
            )
        if len(report["errors"]) > len(error_rows):
            lines.extend(["", f"Only the first {len(error_rows)} errors are shown in Markdown."])
    return "\n".join(lines) + "\n"


def _write_confusion_csv(path: Path, report: Mapping[str, Any]) -> None:
    rows = report["predictions"]
    columns = list(dict.fromkeys([*report["labels"], *(row["predicted"] for row in rows)]))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["expected\\predicted", *columns])
        for expected in report["labels"]:
            writer.writerow(
                [
                    expected,
                    *[
                        sum(1 for row in rows if row["expected"] == expected and row["predicted"] == predicted)
                        for predicted in columns
                    ],
                ]
            )


def save_reports(
    report: Mapping[str, Any],
    args: OfflineEvaluationArguments,
    model_info: Optional[Mapping[str, Any]] = None,
) -> dict[str, str]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8", newline="\n") as file:
        for row in report["predictions"]:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    payload = {
        **{key: value for key, value in report.items() if key != "predictions"},
        "evaluation_config": args.to_dict(),
        "model": dict(model_info or {}),
        "runtime": {
            "python": platform.python_version(),
            "torch": _package_version("torch"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "llamafactory": _package_version("llamafactory"),
        },
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path = output_dir / "report.md"
    markdown_path.write_text(_render_markdown(report, args), encoding="utf-8")
    paths = {
        "report_json": str(report_path),
        "report_markdown": str(markdown_path),
        "predictions_jsonl": str(predictions_path),
    }
    if report["task_type"] == "classification":
        confusion_path = output_dir / "confusion_matrix.csv"
        _write_confusion_csv(confusion_path, report)
        paths["confusion_matrix_csv"] = str(confusion_path)
    return paths


def _extract_runner_config(raw_args: Optional[dict[str, Any]]) -> tuple[dict[str, Any], OfflineEvaluationArguments]:
    values = read_args(raw_args)
    if isinstance(values, list) and any(item in ("-h", "--help") for item in values):
        print(EVALUATE_HELP)
        raise SystemExit(0)
    if not isinstance(values, dict):
        raise ValueError("`llamafactory-cli evaluate` requires a YAML or JSON configuration file.")
    config = dict(values)
    evaluation_values = config.pop("evaluation", None)
    if not isinstance(evaluation_values, dict):
        raise ValueError("Evaluation config must contain an `evaluation` mapping.")
    return config, OfflineEvaluationArguments.from_mapping(evaluation_values)


def run_evaluate(args: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    r"""Run batch inference from a YAML/JSON config and save an offline evaluation report."""
    inference_config, eval_args = _extract_runner_config(args)
    records = load_evaluation_records(eval_args)
    chat_model = ChatModel(inference_config)

    def predict(record: dict[str, Any], system: Optional[str], prompt: str) -> str:
        responses = chat_model.chat([{"role": "user", "content": prompt}], system=system)
        if not responses:
            raise RuntimeError("Inference engine returned no response.")
        return responses[0].response_text.strip()

    report = evaluate_records(records, predict, eval_args)
    model_info = {
        "name_or_path": inference_config.get("model_name_or_path"),
        "adapter_name_or_path": inference_config.get("adapter_name_or_path"),
        "template": inference_config.get("template"),
        "infer_backend": inference_config.get("infer_backend", "huggingface"),
    }
    paths = save_reports(report, eval_args, model_info=model_info)
    metrics = report["metrics"]
    print(f"Evaluation complete: {metrics.get('correct')}/{metrics.get('total')} correct")
    if report["task_type"] == "classification":
        print(f"Accuracy: {metrics['accuracy']:.2%}")
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
    else:
        print(f"Exact match: {metrics['exact_match']:.2%}")
    for name, path in paths.items():
        print(f"{name}: {path}")
    return {"report": report, "paths": paths}
