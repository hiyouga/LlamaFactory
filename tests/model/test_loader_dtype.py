# Copyright 2026 the LlamaFactory team.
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

from types import SimpleNamespace

import pytest
import torch

from llamafactory.extras import misc
from llamafactory.model import loader
from llamafactory.webui.components import train as train_component


def _make_model_args(**overrides):
    defaults = {
        "model_name_or_path": "dummy/model",
        "quantization_bit": None,
        "compute_dtype": torch.float16,
        "ple_embedding_on_cpu": False,
        "train_from_scratch": False,
        "use_unsloth": False,
        "mixture_of_depths": None,
        "use_v1_kernels": False,
        "print_param_status": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    ("config", "compute_dtype", "expected_dtype"),
    [
        (SimpleNamespace(torch_dtype=torch.bfloat16), torch.float16, torch.float16),
        (SimpleNamespace(dtype="bfloat16"), torch.float16, torch.float16),
        (SimpleNamespace(dtype="bfloat16"), None, torch.float16),
        (SimpleNamespace(dtype="bfloat16"), torch.float32, torch.float32),
        (
            SimpleNamespace(get_text_config=lambda: SimpleNamespace(dtype="bfloat16")),
            torch.float16,
            torch.float16,
        ),
    ],
)
def test_resolve_model_torch_dtype_non_bf16_accelerator(monkeypatch, config, compute_dtype, expected_dtype):
    monkeypatch.setattr(misc, "_is_bf16_available", False)
    monkeypatch.setattr(misc, "_is_fp16_available", True)

    model_args = _make_model_args(compute_dtype=compute_dtype)
    init_kwargs = {"device_map": {"": "npu:0"}}

    assert loader._resolve_model_torch_dtype(config, model_args, init_kwargs) == expected_dtype


@pytest.mark.parametrize(
    ("bf16_avail", "fp16_avail", "config", "model_args_overrides", "init_kwargs"),
    [
        (True, True, SimpleNamespace(dtype="bfloat16"), {}, {"device_map": {"": "npu:0"}}),
        (False, False, SimpleNamespace(dtype="bfloat16"), {}, {"device_map": "auto"}),
        (False, True, SimpleNamespace(dtype="bfloat16"), {}, {"device_map": {"": torch.device("cpu")}}),
        (False, True, SimpleNamespace(dtype="bfloat16"), {}, {"device_map": "cpu"}),
        (False, True, SimpleNamespace(dtype="bfloat16"), {"quantization_bit": 4}, {"device_map": {"": "npu:0"}}),
        (
            False,
            True,
            SimpleNamespace(dtype="bfloat16", quantization_config={"quant_method": "gptq"}),
            {},
            {"device_map": {"": "npu:0"}},
        ),
        (
            False,
            True,
            SimpleNamespace(dtype="bfloat16"),
            {},
            {"device_map": {"": "npu:0"}, "quantization_config": object()},
        ),
        (
            False,
            True,
            SimpleNamespace(dtype="bfloat16"),
            {"compute_dtype": torch.bfloat16},
            {"device_map": {"": "npu:0"}},
        ),
        (False, True, SimpleNamespace(dtype="float16"), {}, {"device_map": {"": "npu:0"}}),
        (False, True, SimpleNamespace(torch_dtype=torch.float32), {}, {"device_map": {"": "npu:0"}}),
    ],
)
def test_resolve_model_torch_dtype_preserves_auto(
    monkeypatch, bf16_avail, fp16_avail, config, model_args_overrides, init_kwargs
):
    monkeypatch.setattr(misc, "_is_bf16_available", bf16_avail)
    monkeypatch.setattr(misc, "_is_fp16_available", fp16_avail)

    model_args = _make_model_args(**model_args_overrides)
    assert loader._resolve_model_torch_dtype(config, model_args, init_kwargs) == "auto"


@pytest.mark.parametrize(
    ("bf16_avail", "fp16_avail", "expected_dtype"),
    [
        (False, True, torch.float16),
        (True, True, "auto"),
    ],
)
def test_load_model_passes_resolved_torch_dtype(monkeypatch, bf16_avail, fp16_avail, expected_dtype):
    monkeypatch.setattr(misc, "_is_bf16_available", bf16_avail)
    monkeypatch.setattr(misc, "_is_fp16_available", fp16_avail)

    config = SimpleNamespace(model_type="qwen3", dtype="bfloat16")
    captured_kwargs = {}

    class DummyModel:
        def __init__(self):
            self.config = config

        def modules(self):
            return []

        def requires_grad_(self, _flag):
            return self

        def eval(self):
            return self

        def train(self):
            return self

    def fake_from_pretrained(**kwargs):
        captured_kwargs.update(kwargs)
        return DummyModel()

    monkeypatch.setattr(loader, "_get_init_kwargs", lambda _args: {})
    monkeypatch.setattr(loader, "load_config", lambda _args: config)
    monkeypatch.setattr(loader, "patch_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "apply_liger_kernel", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=fake_from_pretrained))
    monkeypatch.setattr(loader, "patch_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "register_autoclass", lambda *args, **kwargs: None)
    monkeypatch.setattr(loader, "init_adapter", lambda _cfg, model, *_args: model)
    monkeypatch.setattr(loader, "count_parameters", lambda _model: (0, 1))

    model_args = _make_model_args(compute_dtype=torch.float16)
    finetuning_args = SimpleNamespace(stage="sft", finetuning_type="lora")

    loader.load_model(tokenizer=None, model_args=model_args, finetuning_args=finetuning_args, is_trainable=True)
    assert captured_kwargs["torch_dtype"] == expected_dtype


@pytest.mark.parametrize(
    ("bf16_avail", "fp16_avail", "expected_default"),
    [
        (False, True, "fp16"),
        (True, True, "bf16"),
        (False, False, "bf16"),
    ],
)
def test_webui_default_compute_type(monkeypatch, bf16_avail, fp16_avail, expected_default):
    monkeypatch.setattr(misc, "_is_bf16_available", bf16_avail)
    monkeypatch.setattr(misc, "_is_fp16_available", fp16_avail)

    assert train_component._get_default_compute_type() == expected_default
