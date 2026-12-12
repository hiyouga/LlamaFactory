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

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from datasets import Dataset
from transformers import HfArgumentParser

from llamafactory.data import loader
from llamafactory.data.converter import align_dataset
from llamafactory.data.parser import DatasetAttr
from llamafactory.hparams import DataArguments
from llamafactory.train.test_utils import load_dataset_module


DEMO_DATA = os.getenv("DEMO_DATA", "llamafactory/demo_data")

TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TINY_DATA = os.getenv("TINY_DATA", "llamafactory/tiny-supervised-dataset")

TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "full",
    "template": "llama3",
    "dataset": TINY_DATA,
    "dataset_dir": "ONLINE",
    "cutoff_len": 8192,
    "output_dir": "dummy_dir",
    "overwrite_output_dir": True,
    "fp16": True,
}


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_load_train_only():
    dataset_module = load_dataset_module(**TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is None


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_load_val_size():
    dataset_module = load_dataset_module(val_size=0.1, **TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is not None


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_load_eval_data():
    dataset_module = load_dataset_module(eval_dataset=TINY_DATA, **TRAIN_ARGS)
    assert dataset_module.get("train_dataset") is not None
    assert dataset_module.get("eval_dataset") is not None


@pytest.mark.parametrize(
    "cli_args,local_process_index,expected",
    [
        ([], 0, True),
        (["--overwrite_cache"], 0, False),
        (["--overwrite_cache"], 1, True),
        (["--enable_preprocessing_cache", "false"], 0, False),
        (["--enable_preprocessing_cache", "false"], 1, False),
        (["--enable_preprocessing_cache", "false", "--overwrite_cache"], 1, False),
        (["--enable_preprocessing_cache", "false", "--streaming"], 0, None),
    ],
)
def test_preprocessing_cache_policy(monkeypatch, cli_args, local_process_index, expected):
    (data_args,) = HfArgumentParser(DataArguments).parse_args_into_dataclasses(cli_args)
    dataset = Dataset.from_dict({"instruction": ["hello"], "output": ["world"]})
    if data_args.streaming:
        dataset = dataset.to_iterable_dataset()

    map_dataset = Mock(return_value=dataset)
    monkeypatch.setattr(dataset, "map", map_dataset)
    monkeypatch.setattr(loader, "_get_dataset_processor", Mock(return_value=Mock()))
    training_args = SimpleNamespace(
        local_process_index=local_process_index, predict_with_generate=False, should_log=False
    )

    align_dataset(dataset, DatasetAttr("file", dataset_name="sample.json"), data_args, training_args)
    loader._get_preprocessed_dataset(dataset, data_args, training_args, "sft", template=None, tokenizer=None)

    assert map_dataset.call_count == 2
    for call in map_dataset.call_args_list:
        if expected is None:
            assert "load_from_cache_file" not in call.kwargs
        else:
            assert call.kwargs["load_from_cache_file"] is expected
