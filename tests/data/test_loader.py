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
import os
from types import SimpleNamespace

import pytest

from llamafactory.data.loader import _load_single_dataset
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


def _load_streaming_local_dataset(tmp_path, num_rows: int, num_workers: int):
    rows = [{"instruction": f"q{i}", "input": "", "output": f"a{i}"} for i in range(num_rows)]
    (tmp_path / "toy.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return _load_single_dataset(
        DatasetAttr("file", "toy.jsonl"),
        SimpleNamespace(cache_dir=str(tmp_path / "cache"), hf_hub_token=None),
        DataArguments(dataset_dir=str(tmp_path), streaming=True),
        SimpleNamespace(dataloader_num_workers=num_workers),
    )


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    ("num_rows", "num_workers"),
    [(1, 2), (2, 4), (4, 2), (4, 0)],
)
def test_load_streaming_local_dataset_shard_cap(tmp_path, num_rows: int, num_workers: int):
    # Regression test for #11093: more dataloader workers than rows used to crash
    # in `to_iterable_dataset`; the shard count is now capped at the row count.
    dataset = _load_streaming_local_dataset(tmp_path, num_rows, num_workers)
    assert len(list(dataset)) == num_rows
