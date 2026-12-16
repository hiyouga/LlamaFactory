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
from unittest.mock import patch

import pytest
import torch
from transformers import AutoModelForCausalLM

from llamafactory.extras.packages import is_transformers_version_greater_than
from llamafactory.hparams import FinetuningArguments, ModelArguments
from llamafactory.model import loader


pytestmark = pytest.mark.skipif(not is_transformers_version_greater_than("5.0.0"), reason="Transformers v5 loading")


@pytest.fixture
def worker(monkeypatch, tmp_path):
    monkeypatch.setenv("FSDP_VERSION", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(loader, "is_fsdp_enabled", lambda: True)
    monkeypatch.setattr(loader, "dist", SimpleNamespace(get_rank=lambda: 1, get_world_size=lambda: 2))
    args = ModelArguments(model_name_or_path=str(tmp_path), disable_gradient_checkpointing=True, use_v1_kernels=False)
    lora = FinetuningArguments(stage="sft", finetuning_type="lora", lora_target="q_proj,v_proj", lora_rank=8)
    return args, lora


def test_fsdp2_worker_skips_base_weights(worker, tmp_path, monkeypatch):
    from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

    config = Qwen3NextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        head_dim=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
    )
    Qwen3NextForCausalLM(config).bfloat16().save_pretrained(tmp_path, max_shard_size="20KB")
    args, lora = worker
    tokenizer = SimpleNamespace(init_kwargs={})
    with patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=AssertionError("unexpected base load")):
        model = loader.load_model(tokenizer, args, lora, is_trainable=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == 4
    assert all(p.device.type == "cpu" for p in trainable)
    assert len({p.data_ptr() for p in trainable}) == len(trainable)
    assert all(p.is_meta for p in model.parameters() if not p.requires_grad)

    monkeypatch.setattr(loader.dist, "get_rank", lambda: 0)
    reference = loader.load_model(tokenizer, args, lora, is_trainable=True)
    assert not any(p.is_meta for p in reference.parameters())
    assert [(k, t.shape, t.dtype) for k, t in model.state_dict().items()] == [
        (k, t.shape, t.dtype) for k, t in reference.state_dict().items()
    ]
    buffers = dict(model.named_buffers())
    assert any(k.endswith("inv_freq") for k in buffers)
    torch.testing.assert_close(buffers, dict(reference.named_buffers()))


def test_fsdp2_empty_init_requires_local_safetensors_and_ram_efficient_loading(worker, tmp_path, monkeypatch):
    args, lora = worker
    config = SimpleNamespace(model_type="qwen3_next", dtype=torch.bfloat16)
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)
    (tmp_path / "model.safetensors").touch()
    assert loader._use_fsdp2_empty_init(config, args, lora, True)
    assert not loader._use_fsdp2_empty_init(config, args, lora, False)
    monkeypatch.setenv("FSDP_VERSION", "1")
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)
    monkeypatch.setenv("FSDP_VERSION", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    monkeypatch.setattr(loader, "is_fsdp_enabled", lambda: False)
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)


def test_fsdp2_preserves_embedded_adapter_loading(worker, tmp_path):
    args, lora = worker
    config = SimpleNamespace(model_type="qwen3_next", dtype=torch.bfloat16)
    (tmp_path / "model.safetensors.index.json").touch()
    assert loader._use_fsdp2_empty_init(config, args, lora, True)
    (tmp_path / "adapter_config.json").touch()
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_type", "llama"),
        ("dtype", None),
        ("quantization_config", {"quant_method": "fp8"}),
        ("quantization_bit", 4),
        ("adapter_name_or_path", ["adapter"]),
        ("resize_vocab", True),
        ("stage", "dpo"),
        ("finetuning_type", "full"),
        ("additional_target", ["lm_head"]),
        ("pissa_init", True),
        ("use_dora", True),
    ],
)
def test_fsdp2_preserves_other_loading_paths(worker, tmp_path, field, value):
    args, lora = worker
    config = SimpleNamespace(model_type="qwen3_next", dtype=torch.bfloat16, quantization_config=None)
    (tmp_path / "model.safetensors").touch()
    target = next(obj for obj in (config, args, lora) if hasattr(obj, field))
    setattr(target, field, value)
    assert not loader._use_fsdp2_empty_init(config, args, lora, True)
