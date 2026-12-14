# Copyright 2025 Tencent Inc. and the LlamaFactory team.
#
# This code is inspired by the Tencent's LLaMA-Pro library.
# https://github.com/TencentARC/LLaMA-Pro/blob/main/scripts/block_expansion.py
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

import json
import os
import re
from collections import OrderedDict
from typing import TYPE_CHECKING, Any

import fire
import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import save_file
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
)
from transformers.modeling_utils import SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME, WEIGHTS_INDEX_NAME, WEIGHTS_NAME


if TYPE_CHECKING:
    from transformers import PretrainedConfig


LAYER_KEY_PATTERN = re.compile(r"^(.*\.layers\.)(\d+)(\..*)$")
ZERO_INIT_PROJECTIONS: tuple[str, ...] = ("down_proj", "o_proj", "out_proj")
NON_TEXT_PREFIX_SEGMENTS: frozenset[str] = frozenset(
    {"visual", "vision_tower", "vision_model", "audio_tower", "audio_model", "image_encoder", "speech_encoder"}
)
MODEL_CLASS_CANDIDATES: tuple[type[Any], ...] = (AutoModelForImageTextToText, AutoModelForSeq2SeqLM)


def change_name(name: str, old_index: int, new_index: int) -> str:
    if f".layers.{old_index:d}." in name:
        return name.replace(f".layers.{old_index:d}.", f".layers.{new_index:d}.")

    return name.replace(f".{old_index:d}.", f".{new_index:d}.")


def _resolve_text_config(config: "PretrainedConfig") -> "PretrainedConfig":
    text_config = getattr(config, "text_config", None)
    return text_config if text_config is not None else config


def _resolve_model_class(config: "PretrainedConfig") -> type[PreTrainedModel]:
    for model_cls in MODEL_CLASS_CANDIDATES:
        mapping = getattr(model_cls, "_model_mapping", None)
        if mapping is not None and type(config) in mapping:
            return model_cls

    return AutoModelForCausalLM


def _is_non_text_layer_prefix(prefix: str) -> bool:
    # Avoid expanding vision/audio encoder `.layers.<idx>.` modules when expanding text decoder layers.
    return any(segment in NON_TEXT_PREFIX_SEGMENTS for segment in prefix.split("."))


def _build_layer_mapping(
    num_layers: int, num_expand: int, old_layer_types: list[str] | None
) -> tuple[dict[int, list[int]], list[str] | None, int]:
    if num_layers <= 0:
        raise ValueError(f"`num_layers` must be positive, got {num_layers}.")

    if num_expand <= 0:
        raise ValueError(f"`num_expand` must be positive, got {num_expand}.")

    if num_layers % num_expand != 0:
        raise ValueError(f"`num_layers` {num_layers} should be divisible by `num_expand` {num_expand}.")

    if old_layer_types is not None and len(old_layer_types) != num_layers:
        raise ValueError(
            f"Length of `layer_types` ({len(old_layer_types)}) does not match `num_hidden_layers` ({num_layers})."
        )

    split = num_layers // num_expand
    layer_mapping: dict[int, list[int]] = {}
    new_layer_types: list[str] | None = [] if old_layer_types is not None else None
    layer_cnt = 0

    for i in range(num_layers):
        targets = [layer_cnt]
        print(f"Add layer {layer_cnt} copied from layer {i}.")
        layer_cnt += 1
        if new_layer_types is not None and old_layer_types is not None:
            new_layer_types.append(old_layer_types[i])

        if (i + 1) % split == 0:
            targets.append(layer_cnt)
            print(f"Add layer {layer_cnt} expanded from layer {i}.")
            layer_cnt += 1
            if new_layer_types is not None and old_layer_types is not None:
                new_layer_types.append(old_layer_types[i])

        layer_mapping[i] = targets

    return layer_mapping, new_layer_types, layer_cnt


def _expand_state_dict(
    state_dict: dict[str, torch.Tensor], layer_mapping: dict[int, list[int]]
) -> OrderedDict[str, torch.Tensor]:
    output_state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()

    for key, value in state_dict.items():
        match = LAYER_KEY_PATTERN.match(key)
        if not match:
            output_state_dict[key] = value
            continue

        prefix, old_idx_str, suffix = match.groups()
        old_idx = int(old_idx_str)
        if _is_non_text_layer_prefix(prefix) or old_idx not in layer_mapping:
            output_state_dict[key] = value
            continue

        for copy_idx, new_idx in enumerate(layer_mapping[old_idx]):
            new_key = f"{prefix}{new_idx}{suffix}"
            if copy_idx > 0 and any(proj in suffix for proj in ZERO_INIT_PROJECTIONS):
                output_state_dict[new_key] = torch.zeros_like(value)
            elif copy_idx > 0:
                output_state_dict[new_key] = torch.clone(value)
            else:
                output_state_dict[new_key] = value

    return output_state_dict


def _save_sharded_weights(
    output_state_dict: dict[str, torch.Tensor], output_dir: str, shard_size: str, save_safetensors: bool
) -> None:
    weights_name = SAFE_WEIGHTS_NAME if save_safetensors else WEIGHTS_NAME
    filename_pattern = weights_name.replace(".bin", "{suffix}.bin").replace(".safetensors", "{suffix}.safetensors")
    state_dict_split = split_torch_state_dict_into_shards(
        output_state_dict, filename_pattern=filename_pattern, max_shard_size=shard_size
    )
    for shard_file, tensors in tqdm(state_dict_split.filename_to_tensors.items(), desc="Save weights"):
        shard = {tensor: output_state_dict[tensor].contiguous() for tensor in tensors}
        if save_safetensors:
            save_file(shard, os.path.join(output_dir, shard_file), metadata={"format": "pt"})
        else:
            torch.save(shard, os.path.join(output_dir, shard_file))

    if not state_dict_split.is_sharded:
        print(f"Model weights saved in {os.path.join(output_dir, weights_name)}.")
    else:
        index = {
            "metadata": state_dict_split.metadata,
            "weight_map": state_dict_split.tensor_to_filename,
        }
        index_name = SAFE_WEIGHTS_INDEX_NAME if save_safetensors else WEIGHTS_INDEX_NAME
        with open(os.path.join(output_dir, index_name), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2, sort_keys=True)

        print(f"Model weights saved in {output_dir}.")


def block_expansion(
    model_name_or_path: str,
    output_dir: str,
    num_expand: int,
    shard_size: str = "5GB",
    save_safetensors: bool = True,
    num_layers: int | None = None,
) -> None:
    r"""Perform block expansion for causal LMs, VLMs, and hybrid-layer models.

    Usage: python llama_pro.py --model_name_or_path meta-llama/Llama-2-7b-hf --output_dir llama2_pro --num_expand 8
    """
    config: PretrainedConfig = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
    target_config = _resolve_text_config(config)
    if num_layers is None:
        num_layers = getattr(target_config, "num_hidden_layers", None)
        if num_layers is None:
            raise ValueError("Could not infer `num_hidden_layers` from model config; pass `--num_layers` explicitly.")

    old_layer_types: list[str] | None = getattr(target_config, "layer_types", None)
    layer_mapping, new_layer_types, new_num_layers = _build_layer_mapping(num_layers, num_expand, old_layer_types)

    model_cls = _resolve_model_class(config)
    print(f"Expanding model ({model_cls.__name__}) from {num_layers} layers to {new_num_layers} layers.")
    model = model_cls.from_pretrained(
        model_name_or_path, torch_dtype="auto", device_map="cpu", trust_remote_code=True, low_cpu_mem_usage=True
    )
    assert isinstance(model, PreTrainedModel)  # type hint

    model_target_config = _resolve_text_config(model.config)
    is_tied = getattr(model.config, "tie_word_embeddings", False) or getattr(
        model_target_config, "tie_word_embeddings", False
    )
    if save_safetensors and is_tied and hasattr(model, "lm_head"):
        del model.lm_head  # safetensors does not allow shared weights

    output_state_dict = _expand_state_dict(model.state_dict(), layer_mapping)

    setattr(model_target_config, "num_hidden_layers", new_num_layers)
    if new_layer_types is not None:
        setattr(model_target_config, "layer_types", new_layer_types)

    os.makedirs(output_dir, exist_ok=True)
    model.config.save_pretrained(output_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_dir)

    if model_cls is not AutoModelForCausalLM:
        try:
            processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
            processor.save_pretrained(output_dir)
        except (OSError, ValueError):
            pass

    _save_sharded_weights(output_state_dict, output_dir, shard_size, save_safetensors)

    print("- Fine-tune this model with:")
    print(f"model_name_or_path: {output_dir}")
    print("finetuning_type: freeze")
    print(f"freeze_trainable_layers: {num_expand}")
    print("use_llama_pro: true")


if __name__ == "__main__":
    fire.Fire(block_expansion)
