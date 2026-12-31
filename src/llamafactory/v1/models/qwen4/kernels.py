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

"""Opt-in training kernels for the FSDPTurbo Qwen4 model."""

from functools import wraps

import torch

from ...plugins.model_plugins.kernels.base import BaseKernel, KernelPlugin
from ...utils.constants import IGNORE_INDEX


def _chunk_loss(hidden, weight, bias, labels, weights, chunk_size):
    """Use native sparse supervision only where its scalar denominator is valid."""
    from fsdp_turbo.memory.chunk_loss.chunk_loss import chunk_lm_loss

    from ...plugins.model_plugins.chunk_loss import _ChunkedLinearCrossEntropy

    if bias is not None or ((labels != IGNORE_INDEX) & (weights != 1)).any():
        return _ChunkedLinearCrossEntropy.apply(hidden, weight, bias, labels, weights, chunk_size)

    # v1 has already shifted the targets and normalizes the sum outside the head.
    kwargs = {"shift_labels": labels, "reduction": "sum", "alpha": hidden.new_ones((), dtype=torch.float32)}
    return chunk_lm_loss(hidden, weight, [kwargs], chunk_size)


def _prefetch(model, parallel_state):
    """Install the backend's one-layer lookahead after all FSDP units exist."""
    from fsdp_turbo.distributed.expert_parallel.expert_fully_shard_parallel import set_modules_to_prefetch_efsdp
    from fsdp_turbo.distributed.fully_shard_parallel.fully_shard_parallel import set_modules_to_prefetch
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig

    layers = model.model.language_model.layers
    plan = FSDPPlanConfig(num_to_forward_prefetch=1, num_to_backward_prefetch=1)
    experts = {}
    if parallel_state.ep_size > 1 and parallel_state.efsdp_size > 1:
        experts = {layer: [layer.mlp.experts] for layer in layers}
        set_modules_to_prefetch_efsdp(model, [layer.mlp.experts for layer in layers], plan)
    set_modules_to_prefetch(model, dict.fromkeys(layers), plan, experts)


def _short_context_indexer(indexer):
    """Within the QSA budget every earlier valid key is selected, including the partial tail."""
    original = indexer.forward

    @wraps(original)
    def forward(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        length = hidden_states.size(1)
        if (
            cache is not None
            or length > indexer.token_budget
            or indexer.token_budget % indexer.compress_ratio
            or attention_mask is None
            or attention_mask.ndim != 2
            or attention_mask.size(1) != length + 1
            or kwargs.get("cu_seq_lens_q") is not None
            or kwargs.get("packed_lengths") is not None
        ):
            return original(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

        # Qwen4 passes cumulative token counts, not the original padding mask.
        valid = attention_mask.diff(dim=-1) > 0
        causal = torch.ones((length, length), dtype=torch.bool, device=hidden_states.device).tril_()
        return causal & valid[:, None, None, :] & valid[:, None, :, None]

    return forward


@KernelPlugin("qwen4_fsdpturbo").register()
class Qwen4FSDPTurboKernel(BaseKernel):
    """Keep the optimization local to one native Qwen4 instance."""

    @staticmethod
    def check_device() -> None:
        # The portable paths support any FSDP device.
        pass

    @staticmethod
    def _apply(model, **kwargs):
        from fsdp_turbo.models.qwen.qwen4_moe import Qwen4MoeForConditionalGeneration

        if not isinstance(model, Qwen4MoeForConditionalGeneration):
            raise ValueError("qwen4_fsdpturbo requires a native FSDPTurbo Qwen4 model.")

        model._fsdpturbo_prefetch = _prefetch
        model.lm_head._v1_chunk_loss = _chunk_loss
        if model.config._attn_implementation == "sdpa":
            for layer in model.model.language_model.layers:
                if layer.layer_type == "indexed_attention":
                    indexer = layer.self_attn.indexer
                    indexer.forward = _short_context_indexer(indexer)
        return model
