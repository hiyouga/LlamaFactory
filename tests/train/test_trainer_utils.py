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


class _AdamWWithoutFused(torch.optim.Optimizer):
    r"""Same constructor as `GaLoreAdamW` and `APOLLOAdamW`: no `fused` argument."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0, correct_bias=True):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))


@pytest.mark.parametrize("method,optim_class_name", [("galore", "GaLoreAdamW"), ("apollo", "APOLLOAdamW")])
@pytest.mark.parametrize("optim", ["adamw_torch", "adamw_torch_fused"])
@pytest.mark.parametrize("layerwise", [False, True])
def test_galore_apollo_accept_adamw_torch_fused(monkeypatch, tmp_path, method, optim_class_name, optim, layerwise):
    # `adamw_torch_fused` is the default `optim` in transformers on torch>=2.8
    monkeypatch.setattr(trainer_utils, optim_class_name, _AdamWWithoutFused, raising=False)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config)
    training_args = TrainingArguments(output_dir=str(tmp_path), optim=optim, report_to="none")
    finetuning_args = FinetuningArguments(
        finetuning_type="full",
        **{f"use_{method}": True, f"{method}_target": "all", f"{method}_layerwise": layerwise},
    )
    optimizer = trainer_utils.create_custom_optimizer(model, training_args, finetuning_args)
    assert isinstance(optimizer, trainer_utils.DummyOptimizer if layerwise else _AdamWWithoutFused)
