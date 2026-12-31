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

import json

from llamafactory.eval.reporting import (
    AMBIGUOUS,
    UNPARSED,
    OfflineEvaluationArguments,
    evaluate_records,
    load_evaluation_records,
    normalize_text,
    parse_classification_prediction,
    save_reports,
)


def test_normalize_and_parse_classification_prediction():
    labels = ["物流", "退款"]
    assert normalize_text("  Refund。 ") == "refund"
    assert parse_classification_prediction("  退款。 ", labels) == ("退款", "exact")
    assert parse_classification_prediction("类别是退款", labels) == ("退款", "extracted")
    assert parse_classification_prediction("可能是物流或退款", labels) == (AMBIGUOUS, "ambiguous")
    assert parse_classification_prediction("无法判断", labels) == (UNPARSED, "unparsed")


def test_load_records_with_separate_answer_key(tmp_path):
    input_path = tmp_path / "inputs.json"
    answer_path = tmp_path / "answers.json"
    input_path.write_text(
        json.dumps([{"id": "sample-1", "input": "包裹在哪里？"}], ensure_ascii=False),
        encoding="utf-8",
    )
    answer_path.write_text(
        json.dumps([{"id": "sample-1", "expected": "物流"}], ensure_ascii=False),
        encoding="utf-8",
    )
    args = OfflineEvaluationArguments(
        dataset=str(input_path),
        answer_key_file=str(answer_path),
        output_dir=str(tmp_path / "report"),
        labels=["物流", "退款"],
    )
    records = load_evaluation_records(args)
    assert records[0]["__expected__"] == "物流"


def test_classification_report(tmp_path):
    records = [
        {"id": "1", "system": "分类器", "instruction": "分类", "input": "快递没到", "expected": "物流"},
        {"id": "2", "system": "分类器", "instruction": "分类", "input": "钱还没退", "expected": "退款"},
        {"id": "3", "system": "分类器", "instruction": "分类", "input": "忘记密码", "expected": "账号"},
    ]
    responses = {
        "快递没到": "物流",
        "钱还没退": "答案应该是退款。",
        "忘记密码": "无法判断",
    }
    args = OfflineEvaluationArguments(
        dataset="unused.json",
        output_dir=str(tmp_path),
        labels=["物流", "退款", "账号"],
        report_title="Classification Test",
    )
    report = evaluate_records(records, lambda record, _system, _prompt: responses[record["input"]], args)
    metrics = report["metrics"]
    assert metrics["correct"] == 2
    assert metrics["total"] == 3
    assert metrics["accuracy"] == 2 / 3
    assert metrics["invalid_predictions"] == 1
    assert metrics["per_label"]["退款"]["f1"] == 1.0
    assert len(report["errors"]) == 1

    paths = save_reports(report, args, model_info={"name_or_path": "dummy"})
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "predictions.jsonl").exists()
    assert (tmp_path / "confusion_matrix.csv").exists()
    assert "Accuracy" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert paths["report_json"].endswith("report.json")


def test_exact_match_generation_report(tmp_path):
    records = [{"input": "translate", "expected": "Hello world"}]
    args = OfflineEvaluationArguments(
        dataset="unused.json",
        output_dir=str(tmp_path),
        task_type="exact_match",
    )
    report = evaluate_records(records, lambda _record, _system, _prompt: "hello world.", args)
    assert report["metrics"]["correct"] == 1
    assert report["metrics"]["exact_match"] == 1.0
