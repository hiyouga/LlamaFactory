# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HyperParallel-specific meta model construction and sharded weight loading."""

import os
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from hyper_parallel import init_empty_weights
from hyper_parallel.integration.llamafactory import parallelize_model
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoModelForTextToWaveform,
)
from transformers.modeling_utils import ContextManagers

from ...extras import logging
from ...extras.misc import count_parameters
from ...extras.packages import is_torch_version_greater_than
from ...model.adapter import init_adapter
from ...model.loader import _get_init_kwargs, load_config
from ...model.model_utils.liger_kernel import apply_liger_kernel
from ...model.model_utils.misc import register_autoclass
from ...model.patcher import patch_config, patch_model
from .model_registry import apply_replicated_vision_plan, get_model_layout


if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from ...hparams import FinetuningArguments, ModelArguments


logger = logging.get_logger(__name__)


def _get_no_init_weights():
    """Resolve the Transformers no-init context across supported versions."""
    try:
        from transformers.modeling_utils import no_init_weights
    except ImportError:
        from transformers.initialization import no_init_weights

    return no_init_weights


def _get_model_class(config):
    """Select the same Transformers AutoModel class as the native loader."""
    if type(config) in AutoModelForImageTextToText._model_mapping.keys():
        return AutoModelForImageTextToText
    if type(config) in AutoModelForSeq2SeqLM._model_mapping.keys():
        return AutoModelForSeq2SeqLM
    if type(config) in AutoModelForTextToWaveform._model_mapping.keys():
        return AutoModelForTextToWaveform
    return AutoModelForCausalLM


def _validate_conv3d_compatibility(model: "PreTrainedModel", model_args: "ModelArguments") -> None:
    """Retain the native loader's torch 2.9 Conv3D compatibility guard."""
    if not is_torch_version_greater_than("2.9.0") or is_torch_version_greater_than("2.10.0"):
        return

    conv3d_modules = [module for module in model.modules() if isinstance(module, torch.nn.Conv3d)]
    kt_conv3d_ready = (
        model_args.use_kt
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
    if kt_conv3d_ready:
        logger.info_rank0("Using KTransformers instance-scoped Conv3D fallback for torch 2.9.x VLM training.")


def load_hyper_parallel_model(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    finetuning_args: "FinetuningArguments",
    distributed_setup,
    hp_args,
    is_trainable: bool = False,
) -> "PreTrainedModel":
    """Build on meta, apply HyperParallel layouts, then load local weight shards."""
    init_kwargs = _get_init_kwargs(model_args)
    config = load_config(model_args)
    patch_config(config, tokenizer, model_args, init_kwargs, is_trainable)
    apply_liger_kernel(config, model_args, is_trainable, require_logits=False)

    load_class = _get_model_class(config)
    no_init_weights = _get_no_init_weights()
    with ContextManagers([no_init_weights(), init_empty_weights()]):
        model = load_class.from_config(
            config,
            trust_remote_code=model_args.trust_remote_code,
            dtype=model_args.compute_dtype,
        )

    if getattr(model.config, "model_type", None) in ["qwen2_5_omni", "qwen3_omni_moe"]:
        model = getattr(model, "thinker")

    patch_model(model, tokenizer, model_args, is_trainable, add_valuehead=False)
    register_autoclass(config, model, tokenizer)
    model = init_adapter(config, model, model_args, finetuning_args, is_trainable)

    if model_args.use_v1_kernels and is_trainable:
        logger.warning_rank0(
            "You are try to using future feature about kernels, please note that this feature "
            "is not supported for all models. If get any error, please disable this feature, or report the issue."
        )
        from ...v1.plugins.model_plugins.kernels.interface import apply_v1_kernels

        model = apply_v1_kernels(model, use_v1_kernels=model_args.use_v1_kernels)

    apply_replicated_vision_plan(model, distributed_setup)
    model_spec = get_model_layout(model)
    layout_kwargs = {}
    if (
        config.model_type == "qwen4_moe"
        and getattr(model_args, "ple_embedding_on_cpu", False)
        and model_spec is not None
        and is_trainable
        and finetuning_args.stage == "sft"
        and finetuning_args.pure_bf16
        and model_args.compute_dtype == torch.bfloat16
        and not model_args.train_from_scratch
        and hp_args.tp_size == hp_args.ep_size == hp_args.cp_size == 1
        and bool(getattr(config.get_text_config(), "ple_layer_ids", None))
        and dist.is_initialized()
        and os.getenv("LOCAL_WORLD_SIZE", "1") == str(dist.get_world_size())
    ):
        model_spec = replace(model_spec, external_state=_build_shared_cpu_ple)
        distributed_setup = _configure_cpu_ple_fsdp2(distributed_setup)
        layout_kwargs["model_init_dtype"] = "bfloat16"

    if model_spec is not None:
        layout_kwargs["model_spec"] = model_spec
    model = parallelize_model(
        model,
        distributed_setup,
        pretrained_path=None if model_args.train_from_scratch else model_args.model_name_or_path,
        activation_checkpoint=hp_args.activation_checkpoint,
        **layout_kwargs,
    )

    _validate_conv3d_compatibility(model, model_args)
    if not is_trainable:
        model.requires_grad_(False)
        model.eval()
    else:
        model.train()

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


def _checkpoint_parts(index, name):
    """Resolve the native packed or numerically ordered sharded table."""
    if name in index.files_by_key:
        return [name]

    pattern = re.compile(re.escape(name.removesuffix(".weight")) + r"\.shard_(\d+)\.weight")
    shards = sorted((int(match[1]), key) for key in index.files_by_key if (match := pattern.fullmatch(key)))
    if not shards or [number for number, _ in shards] != list(range(len(shards))):
        raise ValueError(f"Missing or non-contiguous PLE shards for {name}.")
    return [key for _, key in shards]


def _write_shared_table(filename, index, parts, shape, dtype):
    """Copy checkpoint shards directly into the shared CPU allocation."""
    weight = None
    offset = 0
    for key in parts:
        shard = index.load_tensor(key)
        if weight is None:
            with open(filename, "r+b") as file:
                os.posix_fallocate(file.fileno(), 0, shape.numel() * dtype.itemsize)
            weight = torch.from_file(filename, shared=True, size=shape.numel(), dtype=dtype).view(shape)
        end = offset + shard.shape[0]
        if shard.shape[1:] != shape[1:] or end > shape[0] or not shard.is_floating_point():
            raise ValueError(f"Incompatible PLE checkpoint shard {key}.")
        if shard.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError(
                f"Unsupported PLE checkpoint shard dtype {shard.dtype} for {key}. "
                "The shared CPU PLE table requires an unquantized floating-point checkpoint."
            )
        weight[offset:end].copy_(shard)
        offset = end
    if offset != shape[0]:
        raise ValueError(f"PLE checkpoint contains {offset} rows for a table with {shape[0]} rows.")
    return weight


def _configure_cpu_ple_fsdp2(distributed_setup):
    """Use the existing Hyper external-state precision policy for pure BF16 SFT."""
    strategy = distributed_setup.strategy_config
    precision = strategy.mix_precision
    if (
        distributed_setup.fp32_main_params
        or precision.param_dtype not in (None, "bfloat16")
        or precision.reduce_dtype not in (None, "bfloat16")
    ):
        raise ValueError("Shared CPU PLE requires BF16 parameters and gradient reduction.")

    precision = replace(
        precision, param_dtype="bfloat16", reduce_dtype="bfloat16", output_dtype=None, cast_forward_inputs=False
    )
    return replace(distributed_setup, strategy_config=replace(strategy, mix_precision=precision))


class _SharedPLECheckpointModel:
    """Expose one copy of the shared table to the rank-local HSDP checkpoint helpers."""

    def __init__(self, model, name, weight):
        self.model = model
        self.name = name
        self.weight = weight

    def state_dict(self):
        state = self.model.state_dict()
        if dist.get_rank() != 0:
            del state[self.name]
        return state

    def load_state_dict(self, state):
        dist.barrier()
        if dist.get_rank() != 0:
            state[self.name] = self.weight.detach()
        return self.model.load_state_dict(state)


class _SharedFrozenPLE:
    """Own a registered, frozen CPU parameter and its pretrained source keys."""

    def __init__(self, name, embedding):
        self.name = name
        self.embedding = embedding
        self.parameters = {name: embedding.weight}

    def checkpoint_model(self, model):
        return _SharedPLECheckpointModel(model, self.name, self.embedding.weight)

    def check_identities(self):
        if self.embedding.weight is not self.parameters[self.name] or self.embedding.weight.requires_grad:
            raise RuntimeError("The frozen Qwen4 PLE parameter changed identity or became trainable.")
        if self.embedding.weight.device.type != "cpu":
            raise RuntimeError("The frozen Qwen4 PLE parameter must stay on CPU.")

    def materialize(self, context):
        from hyper_parallel.components.checkpoint.load_groups import resolve_checkpoint_index
        from hyper_parallel.models.external_state import ExternalMaterializationResult

        if not context.load_base_model or not context.pretrained_path:
            raise ValueError("Shared CPU PLE requires a pretrained safetensors checkpoint.")

        # Only rank zero reads the table. Send the mmap descriptor after its contents are complete.
        rank = dist.get_rank()
        shape = self.embedding.weight.shape
        result = [None]
        filename = None
        try:
            if rank == 0:
                try:
                    index = resolve_checkpoint_index(context.pretrained_path)
                    parts = _checkpoint_parts(index, self.name)
                    fd, filename = tempfile.mkstemp(prefix="llamafactory-ple-", dir="/dev/shm")
                    os.close(fd)
                    weight = _write_shared_table(filename, index, parts, shape, torch.bfloat16)
                    result[0] = (filename, weight.dtype, tuple(parts), None)
                except Exception as exc:
                    result[0] = (None, None, (), str(exc))
            dist.broadcast_object_list(result, src=0)
            shared_path, dtype, source_keys, error = result[0]
            if error is not None:
                raise RuntimeError(f"Unable to load the frozen Qwen4 PLE table: {error}")

            if rank != 0:
                weight = torch.from_file(shared_path, shared=True, size=shape.numel(), dtype=dtype).view(shape)

            parameter = self.parameters[self.name]
            torch.utils.swap_tensors(parameter, nn.Parameter(weight, requires_grad=False))
            dist.barrier()
            self.check_identities()
            return ExternalMaterializationResult(frozenset(self.parameters), frozenset(source_keys))
        finally:
            if filename is not None:
                Path(filename).unlink(missing_ok=True)


def _build_shared_cpu_ple(model, context):
    """Keep the Qwen4 table out of FSDP while retaining its state-dict key."""
    from ...model.model_utils.embedding import QWEN4_PLE_EMBEDDING_NAME, prepare_shared_cpu_embedding

    del context
    if not dist.is_initialized() or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != dist.get_world_size():
        raise ValueError("Shared CPU PLE requires a single-node HyperParallel job.")

    targets = [
        (fqn, module)
        for fqn, module in model.named_modules()
        if fqn.endswith("." + QWEN4_PLE_EMBEDDING_NAME) and type(module) is nn.Embedding
    ]
    if len(targets) != 1:
        raise ValueError(f"Expected one Qwen4 PLE table, found {len(targets)}.")

    fqn, embedding = targets[0]
    prepare_shared_cpu_embedding(embedding)
    return _SharedFrozenPLE(f"{fqn}.weight", embedding)
