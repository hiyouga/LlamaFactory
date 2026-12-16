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
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypedDict

import torch
import torch.distributed as dist
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from torch import nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForTextToWaveform,
    AutoProcessor,
    AutoTokenizer,
)
from transformers.modeling_utils import is_fsdp_enabled
from transformers.utils import ADAPTER_CONFIG_NAME, SAFE_WEIGHTS_INDEX_NAME, SAFE_WEIGHTS_NAME
from trl import AutoModelForCausalLMWithValueHead

from ..extras import logging
from ..extras.misc import count_parameters, skip_check_imports, try_download_model_from_other_hub
from ..extras.packages import is_torch_version_greater_than, is_transformers_version_greater_than
from .adapter import init_adapter
from .model_utils.embedding import QWEN4_PLE_EMBEDDING_NAME, prepare_shared_cpu_embedding
from .model_utils.liger_kernel import apply_liger_kernel
from .model_utils.misc import register_autoclass
from .model_utils.mod import convert_pretrained_model_to_mod, load_mod_pretrained_model
from .model_utils.unsloth import load_unsloth_peft_model, load_unsloth_pretrained_model
from .model_utils.valuehead import load_valuehead_params
from .patcher import patch_config, patch_model, patch_processor, patch_tokenizer, patch_valuehead_model


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizer, ProcessorMixin

    from ..hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


class TokenizerModule(TypedDict):
    tokenizer: "PreTrainedTokenizer"
    processor: Optional["ProcessorMixin"]


def _get_init_kwargs(model_args: "ModelArguments") -> dict[str, Any]:
    r"""Get arguments to load config/tokenizer/model.

    Note: including inplace operation of model_args.
    """
    skip_check_imports()
    model_args.model_name_or_path = try_download_model_from_other_hub(model_args)

    return {
        "trust_remote_code": model_args.trust_remote_code,
        "cache_dir": model_args.cache_dir,
        "revision": model_args.model_revision,
        "token": model_args.hf_hub_token,
    }


def load_tokenizer(model_args: "ModelArguments") -> "TokenizerModule":
    r"""Load pretrained tokenizer and optionally loads processor.

    Note: including inplace operation of model_args.
    """
    init_kwargs = _get_init_kwargs(model_args)
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            split_special_tokens=model_args.split_special_tokens,
            padding_side="right",
            **init_kwargs,
        )
    except ValueError:  # try another one
        tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            padding_side="right",
            **init_kwargs,
        )
    except Exception as e:
        raise OSError("Failed to load tokenizer.") from e

    patch_tokenizer(tokenizer, model_args)

    try:
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except ValueError:  # try another one
        processor = AutoProcessor.from_pretrained(
            model_args.model_name_or_path,
            use_fast=not model_args.use_fast_tokenizer,
            **init_kwargs,
        )
    except Exception as e:
        logger.info_rank0(f"Failed to load processor: {e}.")
        processor = None

    # Avoid load tokenizer, see:
    # https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/models/auto/processing_auto.py#L324
    if processor is not None and "Processor" not in processor.__class__.__name__:
        logger.debug("The loaded processor is not an instance of Processor. Dropping it.")
        processor = None

    if processor is not None:
        patch_processor(processor, tokenizer, model_args)

    return {"tokenizer": tokenizer, "processor": processor}


def load_config(model_args: "ModelArguments") -> "PretrainedConfig":
    r"""Load model config."""
    init_kwargs = _get_init_kwargs(model_args)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, **init_kwargs)
    if model_args.use_kt:
        from transformers.integrations.kt_artifacts import prepare_kt_pretrained_config

        prepare_kt_pretrained_config(config)

    return config


def _load_qwen4_with_shared_ple(load_class, init_kwargs):
    """Load the original Qwen4 checkpoint and share one PLE table across local ranks."""
    from transformers.conversion_mapping import (
        USER_REGISTERED_MAPPINGS,
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )
    from transformers.core_model_loading import Concatenate

    if not dist.is_initialized() or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != dist.get_world_size():
        raise ValueError("Shared CPU PLE requires native FSDP2 on one host.")

    rank = dist.get_rank()
    directory = None
    shared_path = None
    model_type = "qwen4_moe_text"
    original = get_checkpoint_conversion_mapping(model_type)
    mapping = get_checkpoint_conversion_mapping(model_type)
    was_registered = model_type in USER_REGISTERED_MAPPINGS

    class SharedConcatenate(Concatenate):
        @torch.no_grad()
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            nonlocal directory, shared_path
            shards = input_dict[source_patterns[0]]
            dtype = shards[0].dtype
            shape = torch.Size((sum(shard.shape[0] for shard in shards), *shards[0].shape[1:]))
            result = [None]
            if rank == 0:
                try:
                    directory = tempfile.TemporaryDirectory(prefix="llamafactory-ple-", dir="/dev/shm")
                    table_path = Path(directory.name) / "weight"
                    with table_path.open("xb") as file:
                        os.posix_fallocate(file.fileno(), 0, shape.numel() * shards[0].element_size())
                    weight = torch.from_file(str(table_path), shared=True, size=shape.numel(), dtype=dtype).view(shape)
                    torch.cat(shards, dim=0, out=weight)
                    result[0] = (str(table_path), None)
                except (OSError, RuntimeError) as exc:
                    result[0] = (None, str(exc))

            dist.broadcast_object_list(result, src=0)
            shared_path, error = result[0]
            if error is not None:
                raise RuntimeError(f"Unable to materialize the shared Qwen4 PLE table: {error}")

            if rank != 0:
                weight = torch.from_file(shared_path, shared=True, size=shape.numel(), dtype=dtype).view(shape)
            return {self.get_target_pattern(target_patterns): weight}

    for converter in mapping or ():
        if converter.source_patterns == ["ngram_embedding.shard_*.weight"]:
            converter.operations = [SharedConcatenate(dim=0, num_shards_attribute="split_ngram_parts")]
            break
    else:
        raise RuntimeError("The Transformers Qwen4 PLE shard conversion is unavailable.")

    register_checkpoint_conversion_mapping(model_type, mapping, overwrite=True)
    try:
        model = load_class.from_pretrained(**{**init_kwargs, "device_map": {"": "cpu"}})
        if shared_path is None:
            return model

        dist.barrier()
        for name, module in model.named_modules():
            if name.endswith("." + QWEN4_PLE_EMBEDDING_NAME) and type(module) is nn.Embedding:
                weight = module.weight
                if weight.device.type == "cpu" and weight.untyped_storage().filename == shared_path:
                    prepare_shared_cpu_embedding(module)
                    return model
                break

        raise RuntimeError("Shared CPU PLE requires a Qwen4 checkpoint with sharded n-gram weights.")
    finally:
        register_checkpoint_conversion_mapping(model_type, original, overwrite=True)
        if not was_registered:
            USER_REGISTERED_MAPPINGS.discard(model_type)
        if directory is not None:
            directory.cleanup()


def _use_fsdp2_empty_init(
    config: "PretrainedConfig",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool,
) -> bool:
    """Skip base checkpoint reads on workers that will receive weights from rank 0."""
    if not (is_trainable and os.getenv("FSDP_VERSION") == "2" and is_fsdp_enabled()):
        return False

    if dist.get_rank() == 0 or os.getenv("LOCAL_WORLD_SIZE") != str(dist.get_world_size()):
        return False

    # Only handle fresh LoRA adapters that do not need base weight values before sharding.
    if not (
        is_transformers_version_greater_than("5.0.0")
        and config.model_type == "qwen3_next"
        and config.dtype is not None
        and not getattr(config, "quantization_config", None)
        and model_args.quantization_bit is None
        and model_args.adapter_name_or_path is None
        and not model_args.resize_vocab
        and not model_args.use_kt
        and model_args.mixture_of_depths is None
        and finetuning_args.stage == "sft"
        and finetuning_args.finetuning_type == "lora"
        and finetuning_args.additional_target is None
        and not finetuning_args.pissa_init
        and not finetuning_args.use_dora
    ):
        return False

    checkpoint = Path(model_args.model_name_or_path)
    # from_pretrained can discover an adapter in the base directory even without adapter_name_or_path.
    if (checkpoint / ADAPTER_CONFIG_NAME).is_file():
        return False

    return (checkpoint / SAFE_WEIGHTS_NAME).is_file() or (checkpoint / SAFE_WEIGHTS_INDEX_NAME).is_file()


def load_model(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    is_trainable: bool = False,
    add_valuehead: bool = False,
) -> "PreTrainedModel":
    r"""Load pretrained model."""
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    patch_config(config, tokenizer, model_args, init_kwargs, is_trainable)
    apply_liger_kernel(config, model_args, is_trainable, require_logits=(finetuning_args.stage not in ["pt", "sft"]))

    use_cpu_ple = (
        config.model_type in {"qwen4_moe", "qwen4_moe_text"}
        and model_args.ple_embedding_on_cpu
        and is_trainable
        and finetuning_args.stage == "sft"
        and finetuning_args.finetuning_type in {"full", "lora"}
        and os.getenv("ACCELERATE_USE_FSDP", "").lower() == "true"
        and os.getenv("FSDP_VERSION") == "2"
        and os.getenv("FSDP_CPU_RAM_EFFICIENT_LOADING", "").lower() == "false"
        and model_args.quantization_bit is None
        and not model_args.train_from_scratch
        and not model_args.use_unsloth
        and model_args.mixture_of_depths is None
        and bool(getattr(config.get_text_config(), "ple_layer_ids", None))
        and dist.is_initialized()
        and os.getenv("LOCAL_WORLD_SIZE", "1") == str(dist.get_world_size())
    )

    empty_init = False
    model = None
    if model_args.use_unsloth:
        if model_args.adapter_name_or_path is not None:
            model = load_unsloth_peft_model(config, model_args, finetuning_args, is_trainable=is_trainable)
        elif is_trainable:
            model = load_unsloth_pretrained_model(config, model_args, finetuning_args)

    if model is None:
        init_kwargs["config"] = config
        init_kwargs["pretrained_model_name_or_path"] = model_args.model_name_or_path
        init_kwargs["torch_dtype"] = "auto"

        if model_args.mixture_of_depths == "load":
            model = load_mod_pretrained_model(**init_kwargs)
        else:
            if type(config) in AutoModelForImageTextToText._model_mapping.keys():  # image-text
                load_class = AutoModelForImageTextToText
            elif type(config) in AutoModelForSeq2SeqLM._model_mapping.keys():  # audio-text
                load_class = AutoModelForSeq2SeqLM
            elif type(config) in AutoModelForTextToWaveform._model_mapping.keys():  # audio-text for qwen omni
                load_class = AutoModelForTextToWaveform
            else:
                load_class = AutoModelForCausalLM

            if model_args.train_from_scratch:
                model = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
            else:
                if use_cpu_ple:
                    model = _load_qwen4_with_shared_ple(load_class, init_kwargs)
                elif _use_fsdp2_empty_init(config, model_args, finetuning_args, is_trainable):
                    # Accelerate restores non-persistent buffers (e.g. RoPE) from each rank's local copy.
                    with init_empty_weights(include_buffers=False):
                        model = load_class.from_config(config, trust_remote_code=model_args.trust_remote_code)
                    empty_init = True
                    logger.debug("FSDP2 rank %d skipped base checkpoint loading.", dist.get_rank())
                else:
                    model = load_class.from_pretrained(**init_kwargs)
                if getattr(model.config, "model_type", None) in ["qwen2_5_omni", "qwen3_omni_moe"]:
                    model = getattr(model, "thinker")

        if model_args.mixture_of_depths == "convert":
            model = convert_pretrained_model_to_mod(model, config, model_args)

    patch_model(model, tokenizer, model_args, is_trainable, add_valuehead)
    register_autoclass(config, model, tokenizer)

    model = init_adapter(config, model, model_args, finetuning_args, is_trainable)

    if empty_init:
        # PEFT follows the base device. Accelerate maps optimizer parameters by data_ptr() before
        # broadcasting rank 0's values, so trainable adapters need distinct storage even on workers.
        for name, param in model.named_parameters():
            if param.requires_grad and param.is_meta:
                set_module_tensor_to_device(model, name, "cpu", value=torch.empty_like(param, device="cpu"))

    if add_valuehead:
        model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
        patch_valuehead_model(model)

        if model_args.adapter_name_or_path is not None:
            vhead_path = model_args.adapter_name_or_path[-1]
        else:
            vhead_path = model_args.model_name_or_path

        vhead_params = load_valuehead_params(vhead_path, model_args)
        if vhead_params is not None:
            model.load_state_dict(vhead_params, strict=False)
            logger.info_rank0(f"Loaded valuehead from checkpoint: {vhead_path}")

    # Conv3D is not recommended when using torch 2.9.x
    if is_torch_version_greater_than("2.9.0") and not is_torch_version_greater_than("2.10.0"):
        conv3d_modules = [module for module in model.modules() if isinstance(module, torch.nn.Conv3d)]
        kt_conv3d_ready = (
            model_args.use_kt
            and is_trainable
            and bool(conv3d_modules)
            and all(getattr(module, "_kt_conv3d_compatible", False) for module in conv3d_modules)
        )
        if conv3d_modules and not kt_conv3d_ready:
            raise ValueError(
                "Unsupported torch version detected: torch 2.9.x with Conv3D. "
                "This combination is known to cause severe performance regression. "
                "Please downgrade torch to <2.9 or remove Conv3D. "
                "See https://github.com/pytorch/pytorch/issues/166122"
            )
        elif kt_conv3d_ready:
            logger.info_rank0("Using KTransformers instance-scoped Conv3D fallback for torch 2.9.x VLM training.")

    if not is_trainable:
        model.requires_grad_(False)
        model.eval()
    else:
        model.train()

    # Borrowing the kernel plugins ability of v1 to temporarily apply the NPU fusion operator to v0,
    # it is turned off by default, and can be discarded after the transition period ends.
    if model_args.use_v1_kernels and is_trainable:
        logger.warning_rank0(
            "You are try to using future feature about kernels, please note that this feature "
            "is not supported for all models. If get any error, please disable this feature, or report the issue."
        )
        from ..v1.plugins.model_plugins.kernels.interface import apply_v1_kernels

        model = apply_v1_kernels(model, use_v1_kernels=model_args.use_v1_kernels)

    trainable_params, all_param = count_parameters(model)
    if is_trainable:
        param_stats = (
            f"trainable params: {trainable_params:,} || "
            f"all params: {all_param:,} || trainable%: {100 * trainable_params / all_param:.4f}"
        )
    else:
        param_stats = f"all params: {all_param:,}"

    logger.info_rank0(param_stats)

    if model_args.print_param_status and int(os.getenv("LOCAL_RANK", "0")) == 0:
        for name, param in model.named_parameters():
            print(f"name: {name}, dtype: {param.dtype}, device: {param.device}, trainable: {param.requires_grad}")

    return model
