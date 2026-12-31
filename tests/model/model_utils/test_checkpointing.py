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
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from llamafactory.extras.misc import get_current_device
from llamafactory.hparams import ModelArguments
from llamafactory.model.model_utils.checkpointing import (
    get_custom_gradient_checkpointing_func,
    prepare_model_for_training,
)
from llamafactory.train.test_utils import load_train_model


TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "stage": "sft",
    "do_train": True,
    "finetuning_type": "lora",
    "lora_target": "all",
    "dataset": "llamafactory/tiny-supervised-dataset",
    "dataset_dir": "ONLINE",
    "template": "llama3",
    "cutoff_len": 1024,
    "output_dir": "dummy_dir",
    "overwrite_output_dir": True,
    "fp16": True,
}


@pytest.mark.parametrize("disable_gradient_checkpointing", [False, True])
def test_vanilla_checkpointing(disable_gradient_checkpointing: bool):
    model = load_train_model(disable_gradient_checkpointing=disable_gradient_checkpointing, **TRAIN_ARGS)
    for module in filter(lambda m: hasattr(m, "gradient_checkpointing"), model.modules()):
        assert getattr(module, "gradient_checkpointing") != disable_gradient_checkpointing


def test_unsloth_gradient_checkpointing():
    model = load_train_model(use_unsloth_gc=True, **TRAIN_ARGS)
    for module in filter(lambda m: hasattr(m, "gradient_checkpointing"), model.modules()):
        assert module._gradient_checkpointing_func.__self__.__name__ == "UnslothGradientCheckpointing"


def test_checkpointing_resolves_module_from_unbound_partial():
    class DummyLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, hidden_states):
            return hidden_states * self.weight

    checkpoint_calls = []

    def checkpoint_func(func, *args, **kwargs):
        checkpoint_calls.append(func)
        return func(*args, **kwargs)

    layer = DummyLayer()
    hidden_states = torch.ones(1)
    checkpoint = get_custom_gradient_checkpointing_func(checkpoint_func)
    output = checkpoint(partial(DummyLayer.forward, layer), hidden_states)

    assert checkpoint_calls
    assert hidden_states.requires_grad
    torch.testing.assert_close(output, torch.ones(1))


def test_upcast_layernorm():
    model = load_train_model(upcast_layernorm=True, **TRAIN_ARGS)
    for name, param in model.named_parameters():
        if param.ndim == 1 and "norm" in name:
            assert param.dtype == torch.float32


def test_upcast_lmhead_output():
    model = load_train_model(upcast_lmhead_output=True, **TRAIN_ARGS)
    inputs = torch.randn((1, 16), dtype=torch.float16, device=get_current_device())
    outputs: torch.Tensor = model.get_output_embeddings()(inputs)
    assert outputs.dtype == torch.float32


@pytest.mark.parametrize(("audio", "tts"), [("frozen", False), ("both", True)])
def test_minicpmo55_checkpointing(monkeypatch, audio, tts):
    pytest.importorskip("o55_toolkit.model")
    monkeypatch.setenv("O55_AUDIO", audio)
    monkeypatch.setenv("O55_TTS", str(int(tts)))

    class Tower:
        checkpoint = None
        input_grads = False

        def _set_gradient_checkpointing(self, enable, gradient_checkpointing_func):
            assert enable
            self.checkpoint = gradient_checkpointing_func

        def enable_input_require_grads(self):
            self.input_grads = True

    model = SimpleNamespace(config=SimpleNamespace(), supports_gradient_checkpointing=True, llm=Tower(), apm=Tower())
    if tts:
        model.tts = SimpleNamespace(model=Tower())

    args = ModelArguments(model_name_or_path="dummy", use_reentrant_gc=False)
    args.minicpmo55_sft = True
    prepare_model_for_training(model, args)
    assert model.llm.input_grads and not model.config.use_cache
    assert (model.apm.checkpoint is not None) == (audio == "both")
    if tts:
        assert model.tts.model.checkpoint is model.apm.checkpoint is model.llm.checkpoint

    hidden = torch.tensor([2.0], requires_grad=True)
    frozen = torch.nn.Linear(1, 1, bias=False).requires_grad_(False)
    model.llm.checkpoint(frozen, hidden).sum().backward()
    torch.testing.assert_close(hidden.grad, frozen.weight[0])
