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

from dataclasses import dataclass

import torch
from transformers import HfArgumentParser

from llamafactory.hparams import parser
from llamafactory.hparams.parser import _parse_args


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


def test_use_cpu_keeps_training_model_device_map_on_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(parser, "get_current_device", lambda: torch.device("cuda", 0))
    model_args, _, training_args, _, _ = parser.get_train_args(
        {
            "model_name_or_path": "unused",
            "stage": "sft",
            "do_train": True,
            "dataset": "unused",
            "output_dir": str(tmp_path),
            "use_cpu": True,
            "report_to": "none",
        }
    )

    assert training_args.device.type == "cpu"
    assert model_args.device_map == {"": torch.device("cpu")}
