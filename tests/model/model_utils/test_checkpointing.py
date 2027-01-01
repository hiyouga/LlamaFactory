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

import pytest
import torch

from llamafactory.extras.misc import get_current_device
from llamafactory.model.model_utils import checkpointing
from llamafactory.model.model_utils.checkpointing import get_custom_gradient_checkpointing_func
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


class _FrozenLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, hidden_states):
        return hidden_states * self.weight


class _FrozenLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(4, 4), requires_grad=False)

    def forward(self, hidden_states):
        return torch.tanh(hidden_states @ self.weight)


def _collecting_checkpoint_func(calls):
    def checkpoint_func(func, *args, **kwargs):
        calls.append(func)
        return func(*args, **kwargs)

    return checkpoint_func


def test_checkpointing_skips_frozen_layer_without_zero3(monkeypatch):
    monkeypatch.setattr(checkpointing, "is_deepspeed_zero3_enabled", lambda: False)
    calls = []
    layer = _FrozenLayer()
    hidden_states = torch.ones(1, requires_grad=True)
    checkpoint = get_custom_gradient_checkpointing_func(_collecting_checkpoint_func(calls))

    output = checkpoint(partial(_FrozenLayer.forward, layer), hidden_states)

    assert not calls
    torch.testing.assert_close(output, torch.ones(1))


def test_checkpointing_applies_to_frozen_layer_under_zero3(monkeypatch):
    monkeypatch.setattr(checkpointing, "is_deepspeed_zero3_enabled", lambda: True)
    calls = []
    layer = _FrozenLayer()
    hidden_states = torch.ones(1, requires_grad=True)
    checkpoint = get_custom_gradient_checkpointing_func(_collecting_checkpoint_func(calls))

    output = checkpoint(partial(_FrozenLayer.forward, layer), hidden_states)

    assert calls
    assert hidden_states.requires_grad
    torch.testing.assert_close(output, torch.ones(1))


def test_checkpointing_skips_frozen_layer_without_grad_inputs_under_zero3(monkeypatch):
    monkeypatch.setattr(checkpointing, "is_deepspeed_zero3_enabled", lambda: True)
    calls = []
    layer = _FrozenLayer()
    hidden_states = torch.ones(1)
    checkpoint = get_custom_gradient_checkpointing_func(_collecting_checkpoint_func(calls))

    output = checkpoint(partial(_FrozenLayer.forward, layer), hidden_states)

    assert not calls
    assert not hidden_states.requires_grad
    torch.testing.assert_close(output, torch.ones(1))


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_checkpointing_frozen_layer_gradients_under_zero3(monkeypatch, use_reentrant):
    monkeypatch.setattr(checkpointing, "is_deepspeed_zero3_enabled", lambda: True)
    torch.manual_seed(0)
    layer = _FrozenLinear()
    reference_input = torch.randn(2, 4, requires_grad=True)
    reference_output = layer(reference_input)
    reference_output.sum().backward()

    checkpoint = get_custom_gradient_checkpointing_func(
        partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
    )
    hidden_states = reference_input.detach().clone().requires_grad_(True)
    output = checkpoint(partial(_FrozenLinear.forward, layer), hidden_states)
    output.sum().backward()

    torch.testing.assert_close(output, reference_output)
    torch.testing.assert_close(hidden_states.grad, reference_input.grad)


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_checkpointing_frozen_layer_does_not_save_weights_under_zero3(monkeypatch, use_reentrant):
    monkeypatch.setattr(checkpointing, "is_deepspeed_zero3_enabled", lambda: True)
    layer = _FrozenLinear()

    saved_plain = []

    def pack_plain(tensor):
        saved_plain.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_plain, lambda tensor: tensor):
        layer(torch.randn(2, 4, requires_grad=True))

    checkpoint = get_custom_gradient_checkpointing_func(
        partial(torch.utils.checkpoint.checkpoint, use_reentrant=use_reentrant)
    )
    saved_checkpointed = []

    def pack_checkpointed(tensor):
        saved_checkpointed.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_checkpointed, lambda tensor: tensor):
        checkpoint(partial(_FrozenLinear.forward, layer), torch.randn(2, 4, requires_grad=True))

    assert (4, 4) in saved_plain
    assert (4, 4) not in saved_checkpointed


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
