# Copyright 2025 LMSYS and the LlamaFactory team.
# Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
# This code is inspired by the LMSYS's FastChat library.
# https://github.com/lm-sys/FastChat/blob/v0.2.30/fastchat/train/train.py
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

import math
from typing import TYPE_CHECKING

from ...extras import logging
from ...extras.constants import RopeScaling


if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from ...hparams import ModelArguments


logger = logging.get_logger(__name__)


def configure_rope(config: "PretrainedConfig", model_args: "ModelArguments") -> None:
    _configure_rope_scaling(config, model_args)
    if model_args.rope_theta is not None:
        _configure_rope_theta(config.get_text_config(), model_args.rope_theta)


def _configure_rope_theta(config: "PretrainedConfig", rope_theta: float) -> None:
    rope_parameters = getattr(config, "rope_parameters", None)
    has_legacy_theta = hasattr(config, "rope_theta")
    if not rope_parameters and not has_legacy_theta:
        raise ValueError(f"The {config.model_type} text config does not support `rope_theta`.")

    if rope_parameters:
        # Transformers v5 may store distinct RoPE parameters for each layer type.
        layer_types = getattr(config, "_rope_type_labels", getattr(config, "layer_types", None)) or ()
        rope_layer_types = rope_parameters.keys() & set(layer_types)
        if rope_layer_types:
            config.rope_parameters = {
                key: {**params, "rope_theta": rope_theta} if key in rope_layer_types and params is not None else params
                for key, params in rope_parameters.items()
            }
        else:
            config.rope_parameters = {**rope_parameters, "rope_theta": rope_theta}

    if has_legacy_theta:
        config.rope_theta = rope_theta
        if hasattr(config, "rope_local_base_freq"):  # Gemma 3 on Transformers v4
            config.rope_local_base_freq = rope_theta

    logger.info_rank0(f"Set the text RoPE base frequency to {rope_theta}.")


def _configure_rope_scaling(config: "PretrainedConfig", model_args: "ModelArguments") -> None:
    if model_args.rope_scaling is None:
        return

    if not hasattr(config, "rope_scaling"):
        logger.warning_rank0("Current model does not support RoPE scaling.")
        return

    rope_scaling = getattr(config, "rope_scaling", None)
    if isinstance(rope_scaling, dict) and "original_max_position_embeddings" in rope_scaling:
        old_max_length = rope_scaling["original_max_position_embeddings"]
    elif hasattr(config, "max_position_embeddings"):
        old_max_length = getattr(config, "max_position_embeddings", None)
    else:
        logger.warning_rank0("Cannot find the max position embeddings in the config.")
        return

    if model_args.model_max_length is not None:  # training
        if model_args.model_max_length <= old_max_length:
            logger.warning_rank0("Input length is smaller than max length. Disabling rope scaling.")
            return

        if model_args.rope_scaling == RopeScaling.DYNAMIC:
            logger.warning_rank0(
                "Dynamic NTK scaling may not work well with fine-tuning. "
                "See: https://github.com/huggingface/transformers/pull/24653"
            )

        rope_factor = float(math.ceil(model_args.model_max_length / old_max_length))
    else:  # inference
        rope_factor = 2.0

    rope_kwargs = {
        "rope_type": getattr(model_args.rope_scaling, "value", model_args.rope_scaling),  # handle enum
        "factor": rope_factor,
    }
    new_max_length = int(old_max_length * rope_factor)
    setattr(config, "max_position_embeddings", new_max_length)
    logger.info_rank0(f"Enlarge max model length from {old_max_length} to {new_max_length}.")

    if model_args.rope_scaling in [RopeScaling.DYNAMIC, RopeScaling.YARN]:
        rope_kwargs["original_max_position_embeddings"] = old_max_length
    elif model_args.rope_scaling == RopeScaling.LLAMA3:
        rope_kwargs["original_max_position_embeddings"] = old_max_length
        rope_kwargs["low_freq_factor"] = 1.0
        rope_kwargs["high_freq_factor"] = 4.0

    setattr(config, "rope_scaling", rope_kwargs)
    logger.info_rank0(
        f"Using {rope_kwargs['rope_type']} scaling strategy and setting scaling factor to {rope_kwargs['factor']}."
    )
