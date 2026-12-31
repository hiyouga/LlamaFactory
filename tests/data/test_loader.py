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

import pytest
from datasets import Dataset, DatasetDict

from llamafactory.data import TEMPLATES, get_dataset
from llamafactory.data.loader import _get_dataset_processor
from llamafactory.data.processor import SupervisedDatasetProcessor
from llamafactory.hparams import DataArguments, ModelArguments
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


@pytest.mark.parametrize("name", ["default", "minicpm_o"])
def test_minicpmo55_preserves_generic_sft(name):
    processor = _get_dataset_processor(DataArguments(template=name), "sft", TEMPLATES[name], None, None)
    assert type(processor) is SupervisedDatasetProcessor


def test_minicpmo55_cache_requires_aligned_rows(tmp_path):
    template = TEMPLATES["minicpmo5_5"]
    model = ModelArguments(model_name_or_path=str(tmp_path))
    model.minicpmo55_sft = True
    args = DataArguments(template="minicpmo5_5", tokenized_path=str(tmp_path))
    DatasetDict({"train": Dataset.from_dict({"input_ids": [[1, 2]]})}).save_to_disk(str(tmp_path))
    with pytest.raises(ValueError, match="processor"):
        get_dataset(template, model, args, None, "sft", None)

    with pytest.raises(ValueError, match="tokenized_path"):
        get_dataset(template, model, args, None, "sft", None, object())


def test_minicpmo55_cached_agent_rejects_default_system(tmp_path):
    model = ModelArguments(model_name_or_path=str(tmp_path))
    model.minicpmo55_sft = True
    args = DataArguments(template="minicpmo5_5", tokenized_path=str(tmp_path), default_system="Test")
    row = {"_prompt": [], "_response": [], "_system": "", "_tools": "", "_agent_item": "local.pt"}
    row.update({"_images": None, "_videos": None, "_audios": None})
    Dataset.from_list([row]).save_to_disk(str(tmp_path))
    with pytest.raises(ValueError, match="default_system"):
        get_dataset(TEMPLATES[args.template], model, args, None, "sft", None, object())
