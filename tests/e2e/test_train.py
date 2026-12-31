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
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest
from huggingface_hub import HfApi
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.utils import cached_file

from llamafactory.extras.constants import V_HEAD_SAFE_WEIGHTS_NAME, V_HEAD_WEIGHTS_NAME
from llamafactory.train.tuner import export_model, run_exp


DEMO_DATA = os.getenv("DEMO_DATA", "llamafactory/demo_data")

TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TINY_LLAMA_ADAPTER = os.getenv("TINY_LLAMA_ADAPTER", "llamafactory/tiny-random-Llama-3-lora")

TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "do_train": True,
    "finetuning_type": "lora",
    "dataset_dir": "REMOTE:" + DEMO_DATA,
    "template": "llama3",
    "cutoff_len": 1,
    "overwrite_output_dir": True,
    "per_device_train_batch_size": 1,
    "max_steps": 1,
    "report_to": "none",
}

INFER_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "adapter_name_or_path": TINY_LLAMA_ADAPTER,
    "finetuning_type": "lora",
    "template": "llama3",
    "infer_dtype": "float16",
}

OS_NAME = os.getenv("OS_NAME", "")


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    "stage,dataset",
    [
        ("pt", "c4_demo"),
        ("sft", "alpaca_en_demo"),
        ("dpo", "dpo_en_demo"),
        ("kto", "kto_en_demo"),
        pytest.param("rm", "dpo_en_demo", marks=pytest.mark.xfail(OS_NAME.startswith("windows"), reason="OS error.")),
    ],
)
def test_run_exp(stage: str, dataset: str):
    output_dir = os.path.join("output", f"train_{stage}")
    run_exp({"stage": stage, "dataset": dataset, "output_dir": output_dir, **TRAIN_ARGS})
    assert os.path.exists(output_dir)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_export():
    export_dir = os.path.join("output", "llama3_export")
    export_model({"export_dir": export_dir, **INFER_ARGS})
    assert os.path.exists(export_dir)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("head_files", [(V_HEAD_SAFE_WEIGHTS_NAME, V_HEAD_WEIGHTS_NAME), (V_HEAD_WEIGHTS_NAME,)])
def test_export_reward_head_to_hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head_files: tuple[str, ...]):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    for filename in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy(cached_file(TINY_LLAMA_ADAPTER, filename), adapter_dir)
    for filename in head_files:
        (adapter_dir / filename).write_bytes(filename.encode())

    repo_id = "test/reward-model"
    export_dir = tmp_path / "export"
    push_to_hub = Mock()
    push_to_hub.return_value.repo_url.repo_id = repo_id
    upload_file = Mock()
    monkeypatch.setattr(PreTrainedModel, "push_to_hub", push_to_hub)
    monkeypatch.setattr(PreTrainedTokenizerBase, "push_to_hub", Mock())
    monkeypatch.setattr(HfApi, "upload_file", upload_file)
    export_model(
        {
            **INFER_ARGS,
            "stage": "rm",
            "adapter_name_or_path": str(adapter_dir),
            "export_dir": str(export_dir),
            "export_hub_model_id": "reward-model",
            "hf_hub_token": "test-token",
        }
    )

    selected = head_files[0]
    assert (export_dir / selected).read_bytes() == (adapter_dir / selected).read_bytes()
    upload_file.assert_called_once_with(
        path_or_fileobj=str(export_dir / selected), path_in_repo=selected, repo_id=repo_id, token="test-token"
    )
