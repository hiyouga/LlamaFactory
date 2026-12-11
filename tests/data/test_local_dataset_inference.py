# Copyright 2025 the LlamaFactory team.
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
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Seq2SeqTrainingArguments

from llamafactory.data.loader import _get_merged_dataset, get_dataset
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments


@pytest.fixture
def load_local_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def load(name, stage="sft", *, auto_detect=True, streaming=False, is_eval=False, workers=None):
        datasets = {"eval_dataset" if is_eval else "dataset": name}
        data_args = DataArguments(
            dataset_dir=str(tmp_path),
            dataset_auto_detect=auto_detect,
            streaming=streaming,
            preprocessing_num_workers=workers,
            **datasets,
        )
        return _get_merged_dataset(
            data_args.eval_dataset if is_eval else data_args.dataset,
            ModelArguments(model_name_or_path="unused", cache_dir="cache"),
            data_args,
            Seq2SeqTrainingArguments(output_dir=str(tmp_path / "out"), report_to=[]),
            stage=stage,
        )

    return load


def write_jsonl(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.mark.runs_on(["cpu"])
@pytest.mark.parametrize(
    "row,prompt,response,system",
    [
        ({"instruction": "What?", "input": "Context", "output": "Answer"}, "What?\nContext", "Answer", ""),
        ({"instruction": "What?", "input": None, "output": "Answer"}, "What?", "Answer", ""),
        ({"prompt": "What?", "response": "Answer", "system": "Background"}, "What?", "Answer", "Background"),
        (
            {"conversations": [{"from": "human", "value": "What?"}, {"from": "gpt", "value": "Answer"}]},
            "What?",
            "Answer",
            "",
        ),
        (
            {
                "messages": [
                    {"role": "system", "content": "Background"},
                    {"role": "user", "content": "What?"},
                    {"role": "assistant", "content": "Answer"},
                ]
            },
            "What?",
            "Answer",
            "Background",
        ),
    ],
)
def test_infer_sft(tmp_path, load_local_dataset, row, prompt, response, system):
    write_jsonl(tmp_path / "train.jsonl", row)
    sample = load_local_dataset("train.jsonl")[0]
    assert sample["_prompt"] == [{"role": "user", "content": prompt}]
    assert sample["_response"] == [{"role": "assistant", "content": response}]
    assert sample["_system"] == system


@pytest.mark.runs_on(["cpu"])
def test_infer_absolute_eval_text_file(tmp_path, load_local_dataset):
    path = tmp_path / "eval.txt"
    path.write_text("First\nSecond\n", encoding="utf-8")
    result = load_local_dataset(str(path), "pt", is_eval=True)
    assert list(result["_prompt"]) == [[{"role": "user", "content": line}] for line in ("First", "Second")]


@pytest.mark.runs_on(["cpu"])
def test_infer_preferences(tmp_path, load_local_dataset):
    write_jsonl(tmp_path / "pref.jsonl", {"prompt": "What?", "chosen": "Better", "rejected": "Worse"})
    sample = load_local_dataset("pref.jsonl", "rm")[0]
    assert sample["_prompt"] == [{"role": "user", "content": "What?"}]
    assert sample["_response"] == [
        {"role": "assistant", "content": "Better"},
        {"role": "assistant", "content": "Worse"},
    ]
    with pytest.raises(ValueError, match=r"pref\.jsonl.*preference.*dataset_info\.json"):
        load_local_dataset("pref.jsonl")


@pytest.mark.runs_on(["cpu"])
def test_infer_media_and_nullable_system(tmp_path, load_local_dataset):
    media = tmp_path / "photo.png"
    media.touch()
    write_jsonl(
        tmp_path / "train.jsonl",
        {"prompt": "<image> What?", "response": "Answer", "images": [media.name], "system": None},
    )
    sample = load_local_dataset("train.jsonl")[0]
    assert list(map(Path, sample["_images"])) == [media]
    assert sample["_system"] == ""


@pytest.mark.runs_on(["cpu"])
def test_registered_mapping_takes_priority(tmp_path, load_local_dataset):
    write_jsonl(tmp_path / "train.jsonl", {"prompt": "What?", "response": "Inferred", "answer": "Explicit"})
    config = {"train.jsonl": {"file_name": "train.jsonl", "columns": {"prompt": "prompt", "response": "answer"}}}
    (tmp_path / "dataset_info.json").write_text(json.dumps(config), encoding="utf-8")
    assert load_local_dataset("train.jsonl")[0]["_response"] == [{"role": "assistant", "content": "Explicit"}]


@pytest.mark.runs_on(["cpu"])
@pytest.mark.parametrize("config", ["{broken", "null"])
def test_malformed_registration_fails(tmp_path, load_local_dataset, config):
    write_jsonl(tmp_path / "train.jsonl", {"prompt": "What?", "response": "Answer"})
    (tmp_path / "dataset_info.json").write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match=r"dataset_info\.json"):
        load_local_dataset("train.jsonl")


@pytest.mark.runs_on(["cpu"])
def test_inference_is_opt_in_and_single_file_only(tmp_path, load_local_dataset):
    write_jsonl(tmp_path / "train.jsonl", {"prompt": "What?", "response": "Answer"})
    with pytest.raises(ValueError, match=r"dataset_info\.json"):
        load_local_dataset("train.jsonl", auto_detect=False)
    with pytest.raises(ValueError, match="turn off `streaming`"):
        load_local_dataset("train.jsonl", streaming=True)
    with pytest.raises(ValueError, match="unavailable for the 'kto' stage"):
        load_local_dataset("train.jsonl", "kto")
    (tmp_path / "shards").mkdir()
    with pytest.raises(ValueError, match="requires a single local file"):
        load_local_dataset("shards")


@pytest.mark.runs_on(["cpu"])
@pytest.mark.parametrize(
    "row,detail",
    [
        ({"question": "What?"}, "no supported"),
        ({"prompt": "What?", "response": "Answer", "instruction": "What?", "output": "Answer"}, "ambiguous"),
    ],
)
def test_inference_requires_one_mapping(tmp_path, load_local_dataset, row, detail):
    write_jsonl(tmp_path / "train.jsonl", row)
    with pytest.raises(ValueError, match=rf"train\.jsonl.*{detail}.*dataset_info\.json"):
        load_local_dataset("train.jsonl")


@pytest.mark.runs_on(["cpu"])
@pytest.mark.parametrize("workers", [None, 2])
@pytest.mark.parametrize(
    "good,bad",
    [
        ({"prompt": "What?", "response": "Answer"}, {"prompt": "Missing response"}),
        (
            {"messages": [{"role": "user", "content": "What?"}, {"role": "assistant", "content": "Answer"}]},
            {"messages": [{"role": "assistant", "content": "Wrong first role"}]},
        ),
    ],
)
def test_inference_validates_later_rows(tmp_path, load_local_dataset, good, bad, workers):
    write_jsonl(tmp_path / "train.jsonl", good, bad)
    with pytest.raises(ValueError, match=r"train\.jsonl.*row 2.*dataset_info\.json"):
        load_local_dataset("train.jsonl", workers=workers)


@pytest.mark.runs_on(["cpu"])
def test_inferred_train_and_eval_reach_tokenization(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_jsonl(tmp_path / "train.jsonl", {"prompt": "Question", "response": "Training"})
    write_jsonl(tmp_path / "eval.jsonl", {"instruction": "Question", "output": "Evaluation"})

    vocabulary = {"[UNK]": 0, "[EOS]": 1, "Question": 2, "Training": 3, "Evaluation": 4}
    base_tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    base_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=base_tokenizer, unk_token="[UNK]", eos_token="[EOS]")
    data_args = DataArguments(
        dataset="train.jsonl",
        eval_dataset="eval.jsonl",
        dataset_dir=str(tmp_path),
        dataset_auto_detect=True,
        template="empty",
    )
    dataset_module = get_dataset(
        get_template_and_fix_tokenizer(tokenizer, data_args),
        ModelArguments(model_name_or_path="unused", cache_dir="cache"),
        data_args,
        Seq2SeqTrainingArguments(output_dir=str(tmp_path / "out"), report_to=[]),
        "sft",
        tokenizer,
    )
    assert vocabulary["Training"] in dataset_module["train_dataset"][0]["labels"]
    assert vocabulary["Evaluation"] in dataset_module["eval_dataset"][0]["labels"]


@pytest.mark.runs_on(["cpu"])
def test_mixed_json_column_types_report_dataset_name(tmp_path, load_local_dataset):
    write_jsonl(
        tmp_path / "train.jsonl",
        {"prompt": "Question", "response": "Answer"},
        {"prompt": "Question", "response": {"text": "Answer"}},
    )
    with pytest.raises(ValueError, match=r"train\.jsonl.*could not be read.*dataset_info\.json"):
        load_local_dataset("train.jsonl")
