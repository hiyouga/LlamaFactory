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

import importlib.metadata
from dataclasses import dataclass

import pytest
from transformers import HfArgumentParser

from llamafactory.hparams.parser import _parse_args, get_train_args


@dataclass
class V5Args:
    warmup_steps: float = 0


@dataclass
class V4Args:
    warmup_ratio: float = 0.0
    warmup_steps: int = 0


def test_warmup_ratio_maps_to_warmup_steps():
    (args,) = _parse_args(HfArgumentParser(V5Args), {"warmup_ratio": 0.1})
    assert args.warmup_steps == 0.1


def test_warmup_steps_wins_over_warmup_ratio():
    (args,) = _parse_args(HfArgumentParser(V5Args), {"warmup_ratio": 0.1, "warmup_steps": 50})
    assert args.warmup_steps == 50


def test_warmup_ratio_kept_when_supported():
    (args,) = _parse_args(HfArgumentParser(V4Args), {"warmup_ratio": 0.1})
    assert args.warmup_ratio == 0.1
    assert args.warmup_steps == 0


@pytest.mark.parametrize(
    ("template", "sdk_version"),
    [("minicpmo5_5", None), ("minicpmo5_5", "0.2.0"), ("minicpmo5_5", "0.2.1"), ("minicpm_o", None)],
)
def test_minicpmo55_sdk_requirement(monkeypatch, tmp_path, template, sdk_version):
    original_version = importlib.metadata.version

    def version(name):
        if name != "o55_toolkit":
            return original_version(name)
        if sdk_version is None:
            raise importlib.metadata.PackageNotFoundError(name)

        return sdk_version

    monkeypatch.setattr(importlib.metadata, "version", version)
    args = {
        "model_name_or_path": str(tmp_path),
        "template": template,
        "output_dir": str(tmp_path),
        "do_eval": True,
        "eval_dataset": "demo",
        "per_device_eval_batch_size": 1,
        "report_to": "none",
        "use_cpu": True,
    }
    if template == "minicpmo5_5" and sdk_version != "0.2.1":
        with pytest.raises(ImportError, match=r"pip install o55_toolkit==0\.2\.1"):
            get_train_args(args)
    else:
        model_args, *_ = get_train_args(args)
        assert model_args.minicpmo55_sft == (template == "minicpmo5_5")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"stage": "rm"}, "SFT"),
        ({"per_device_train_batch_size": 2}, "per_device_train_batch_size"),
        ({"do_eval": True, "eval_dataset": "demo"}, "per_device_eval_batch_size"),
        ({"predict_with_generate": True}, "predict_with_generate"),
        ({"do_predict": True}, "do_predict"),
        ({"packing": True}, "unpacked"),
        ({"neat_packing": True}, "unpacked"),
        ({"train_on_prompt": True}, "assistant-only"),
        ({"mask_history": True, "tokenized_path": "cache"}, "assistant-only"),
        ({"include_effective_tokens_per_second": True}, "include_effective_tokens_per_second"),
        ({"use_asft_loss": True}, "use_asft_loss"),
        ({"use_dft_loss": True}, "use_dft_loss"),
        ({"use_eaft_loss": True}, "use_eaft_loss"),
        ({"label_smoothing_factor": 0.1}, "label_smoothing_factor"),
    ],
)
def test_minicpmo55_invalid_settings(tmp_path, options, message):
    args = {
        "model_name_or_path": str(tmp_path),
        "template": "minicpmo5_5",
        "output_dir": str(tmp_path),
        "do_train": True,
        "dataset": "demo",
        "per_device_train_batch_size": 1,
        "report_to": "none",
        "use_cpu": True,
    }
    with pytest.raises(ValueError, match=message):
        get_train_args({**args, **options})
