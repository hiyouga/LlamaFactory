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

from torch import nn

from ...utils.types import HFModel


def get_fsdp2_wrap_modules(modules: Iterable[nn.Module]) -> tuple[set[nn.Module], set[nn.Module]]:
    """Unshard PLE at the lookup owner before it inspects the embedding weight."""
    owners = {module for module in modules if type(module).__name__ == "Qwen4MoeTextNGramEmbedding"}
    return owners, {module.ngram_embedding for module in owners}


def register_fsdpturbo_ep_spec(model_type: str) -> None:
    if model_type != "qwen4_moe":
        return

    from ...plugins.trainer_plugins.distributed.fsdpturbo.model_specs import FSDPTurboEPModelSpec

    experts = ["model.language_model.layers.{*}.mlp.experts"]

    @FSDPTurboEPModelSpec.register(model_type, ep_modules=experts, ep_fsdp_modules=experts.copy())
    def prepare(model: HFModel) -> HFModel:
        return model
