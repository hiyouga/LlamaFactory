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
from transformers import AutoModelForCausalLM, Gemma3Config, GPT2Config, HfArgumentParser, LlamaConfig

from llamafactory.hparams import ModelArguments
from llamafactory.model.model_utils.rope import configure_rope


def test_parse_rope_theta():
    parser = HfArgumentParser(ModelArguments)
    (model_args,) = parser.parse_args_into_dataclasses(["--model_name_or_path", "local", "--rope_theta", "500000"])
    assert model_args.rope_theta == 500000.0


@pytest.mark.parametrize("rope_theta", [0, -1, float("nan"), float("inf"), True, "invalid"])
def test_reject_invalid_rope_theta(rope_theta):
    with pytest.raises(ValueError, match="finite positive number"):
        ModelArguments(model_name_or_path="local", rope_theta=rope_theta)


@pytest.mark.parametrize(
    "backend_args", [{"infer_backend": "vllm"}, {"infer_backend": "sglang"}, {"use_unsloth": True}]
)
def test_reject_unsupported_rope_theta_backend(backend_args):
    with pytest.raises(ValueError, match="requires the Hugging Face backend without Unsloth"):
        ModelArguments(model_name_or_path="local", rope_theta=500000.0, **backend_args)


def test_default_preserves_rope_config():
    config = LlamaConfig()
    original = config.to_dict()
    configure_rope(config, ModelArguments(model_name_or_path="local"))
    assert config.to_dict() == original


def test_reject_rope_theta_for_model_without_rope():
    config = GPT2Config()
    with pytest.raises(ValueError, match="gpt2 text config does not support `rope_theta`"):
        configure_rope(config, ModelArguments(model_name_or_path="local", rope_theta=500000.0))


@pytest.mark.parametrize("rope_scaling", [None, "linear"])
def test_rope_theta_used_after_config_reload(tmp_path, rope_scaling):
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    configure_rope(config, ModelArguments(model_name_or_path="local", rope_theta=500000.0, rope_scaling=rope_scaling))
    config.save_pretrained(tmp_path)
    reloaded = LlamaConfig.from_pretrained(tmp_path)
    assert reloaded.max_position_embeddings == (64 if rope_scaling is None else 128)
    model = AutoModelForCausalLM.from_config(reloaded)
    expected = 500000.0 ** (-torch.arange(0, 8, 2, dtype=torch.float32) / 8)
    if rope_scaling is not None:
        expected /= 2.0

    torch.testing.assert_close(model.model.rotary_emb.inv_freq, expected)


def test_rope_theta_updates_rope_layers_in_multimodal_config(tmp_path):
    config = Gemma3Config()
    original_vision = config.vision_config.to_dict()
    text_config = config.get_text_config()
    if hasattr(text_config, "rope_parameters"):
        original_rope = text_config.to_dict()["rope_parameters"]
        # A missing base frequency in a layer's parameters should still be overridden.
        text_config.rope_parameters["sliding_attention"].pop("rope_theta")

    configure_rope(config, ModelArguments(model_name_or_path="local", rope_theta=500000.0))
    config.save_pretrained(tmp_path)
    reloaded = Gemma3Config.from_pretrained(tmp_path)
    text_config = reloaded.get_text_config()

    assert reloaded.vision_config.to_dict() == original_vision
    if hasattr(text_config, "rope_parameters"):
        assert text_config.rope_parameters == {
            layer: {**params, "rope_theta": 500000.0} for layer, params in original_rope.items()
        }
    else:
        assert text_config.rope_theta == 500000.0
        assert text_config.rope_local_base_freq == 500000.0
