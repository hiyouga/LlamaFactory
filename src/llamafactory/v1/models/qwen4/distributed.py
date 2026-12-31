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

"""Qwen4 module ownership for FSDP2 and expert parallelism."""

from collections.abc import Iterable
from importlib.util import find_spec

from torch import nn

from ...accelerator.interface import DistributedInterface
from ...utils.types import HFModel


def get_fsdpturbo_model_class(config, training_args):
    """Select the registered Qwen4 model and its native Ulysses operators."""
    from fsdp_turbo.models.utils import get_model_by_name

    if config.model_type != "qwen4_moe":
        return None

    text = config.get_text_config()
    text.use_cache = False
    config.use_cache = False
    npu_bf16 = DistributedInterface().current_device.type == "npu" and training_args.bf16
    ulysses = training_args.cp_size > 1 and training_args.cp_mode == "ulysses"
    if npu_bf16 and (ulysses or training_args.cp_size == 1) and find_spec("fla_npu") and find_spec("mindspeed_ops"):
        text.gdn_implementation = "ascendc"
        text.causal_conv1d_implementation = "ascendc"
    elif ulysses:
        raise ValueError(
            "Qwen4 Ulysses needs NPU BF16, fla_npu and mindspeed_ops. Use cp_mode=qwen4_kv with SDPA otherwise."
        )
    if ulysses:
        text.qsa_implementation = "flash_attention_2"
    return get_model_by_name(config.model_type)


def get_host_vocab_modules(model: HFModel) -> list[str]:
    """Only the n-gram table belongs to VP. Its projections stay with the decoder."""
    return [name for name, _ in model.named_modules() if name.endswith(".ple.ple_embedding.ngram_embedding")]


def get_fsdp2_wrap_modules(modules: Iterable[nn.Module]) -> tuple[set[nn.Module], set[nn.Module]]:
    """Unshard PLE at the lookup owner before it inspects the embedding weight."""
    owners = {module for module in modules if type(module).__name__ == "Qwen4MoeTextNGramEmbedding"}
    children = {module.ngram_embedding for module in owners}
    return {module for module in owners if not hasattr(module.ngram_embedding, "_vp_plan")}, children


def register_fsdpturbo_ep_spec(model_type: str) -> None:
    if model_type != "qwen4_moe":
        return

    from ...plugins.trainer_plugins.distributed.fsdpturbo.model_specs import FSDPTurboEPModelSpec

    experts = ["model.language_model.layers.{*}.mlp.experts"]

    @FSDPTurboEPModelSpec.register(model_type, ep_modules=experts, ep_fsdp_modules=experts.copy())
    def prepare(model: HFModel) -> HFModel:
        return model
