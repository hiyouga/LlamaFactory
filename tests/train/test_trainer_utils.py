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

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from llamafactory.hparams import FinetuningArguments, TrainingArguments
from llamafactory.train import trainer_utils


@pytest.mark.parametrize("optimizer_name", ["galore", "apollo"])
def test_custom_optimizer_skips_weight_decay_on_norm(monkeypatch: pytest.MonkeyPatch, optimizer_name: str):
    # the optional optimizer packages are not needed to check the parameter groups
    monkeypatch.setattr(trainer_utils, "GaLoreAdamW", torch.optim.AdamW, raising=False)
    monkeypatch.setattr(trainer_utils, "APOLLOAdamW", torch.optim.AdamW, raising=False)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    optimizer = trainer_utils.create_custom_optimizer(
        model,
        TrainingArguments(output_dir="dummy_dir", optim="adamw_torch", weight_decay=0.1, report_to="none"),
        FinetuningArguments(finetuning_type="full", **{f"use_{optimizer_name}": True}),
    )
    weight_decay = {id(param): group["weight_decay"] for group in optimizer.param_groups for param in group["params"]}
    for name, param in model.named_parameters():
        assert weight_decay[id(param)] == (0.0 if "norm" in name else 0.1), name
