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

import runpy
from pathlib import Path

import pytest
from datasets import Dataset


@pytest.mark.parametrize(
    ("options", "columns"),
    [
        ({}, {"input_ids": [[1, 2], [1, 2, 3, 4]]}),
        (
            {"stage": "dpo"},
            {"chosen_input_ids": [[1], [1, 2, 3, 4]], "rejected_input_ids": [[1, 2], [1]]},
        ),
    ],
)
def test_length_cdf(options, columns, monkeypatch, capsys):
    stage = options.get("stage", "sft")

    def get_train_args(args):
        assert args["stage"] == stage
        return None, None, None, None, None

    def get_dataset(template, model_args, data_args, training_args, dataset_stage, **kwargs):
        assert dataset_stage == ("rm" if stage == "dpo" else "sft")
        return {"train_dataset": Dataset.from_dict(columns)}

    monkeypatch.setattr("llamafactory.hparams.get_train_args", get_train_args)
    monkeypatch.setattr("llamafactory.model.load_tokenizer", lambda _: {"tokenizer": None})
    monkeypatch.setattr("llamafactory.data.get_template_and_fix_tokenizer", lambda *_: None)
    monkeypatch.setattr("llamafactory.data.get_dataset", get_dataset)
    script = Path(__file__).parents[2] / "scripts/stat_utils/length_cdf.py"
    runpy.run_path(str(script))["length_cdf"]("unused", interval=2, **options)
    assert capsys.readouterr().out.splitlines() == [
        "1 (50.00%) samples have length < 4.",
        "2 (100.00%) samples have length < 6.",
    ]
