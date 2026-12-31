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

"""Context parallelism for Qwen4's indexed attention, GDN, and PLE."""

from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ...accelerator.interface import Dim, DistributedInterface
from ...plugins.model_plugins.parallelization.batch import SEQUENCE_PARALLEL_INPUT_KEYS, split_sequence_tensor
from ...plugins.model_plugins.parallelization.gdn_attention import apply_gdn_attention
from ...plugins.model_plugins.parallelization.sequence_parallel import SequenceParallelModelPlugin
from ...plugins.model_plugins.parallelization.ulysses import set_ulysses_sequence_parallel_group
from ...utils.constants import IGNORE_INDEX
from ...utils.types import BatchInput


def _prepare_qwen4_batch(inputs: BatchInput, *, padding_multiple: int) -> BatchInput:
    """Align QSA blocks and let the model assign its native RoPE positions."""
    batch = inputs.copy()
    batch.pop("position_ids", None)
    padding = -batch["input_ids"].shape[-1] % padding_multiple
    if padding:
        for key in SEQUENCE_PARALLEL_INPUT_KEYS | {"labels", "loss_weights"}:
            tensor = batch.get(key)
            if isinstance(tensor, torch.Tensor):
                batch[key] = F.pad(tensor, (0, padding), value=IGNORE_INDEX if key == "labels" else 0)
    return batch


class _ContextParallelKV:
    """Supply local queries with the KV prefix through Qwen4's cache protocol.

    A training forward exchanges current KV tensors without retaining past steps.
    The model owns projection, RoPE, block selection, attention, and output gating.
    """

    def __init__(self, group):
        self.group = group
        self.prefix_shards = dist.get_rank(group) + 1

    def _prefix(self, tensor, dim):
        from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather

        gathered = kv_allgather(tensor, self.group, gather_dim=dim)
        return gathered.narrow(dim, 0, self.prefix_shards * tensor.size(dim))

    def update(self, key, value, layer_idx, **kwargs):
        return self._prefix(key, 2), self._prefix(value, 2)

    def get_compression_tail(self, layer_idx):
        return None  # Each shard starts at a compression block boundary.

    def update_compressed_states(self, keys, *args, **kwargs):
        return self._prefix(keys, 1)

    def prepare_attention(self, module, args, kwargs):
        kwargs["cache"] = self
        kwargs.pop("qsa_block_mask", None)  # The fast mask assumes local queries start at zero.
        return args, kwargs


def _prepend_left_context(tensor, width, group, pad_value):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather

    if width == 0:
        return tensor
    tail = tensor[:, -width:].contiguous()
    gathered = kv_allgather(tail, group, gather_dim=1)
    start = dist.get_rank(group) * tail.shape[1]
    if start:
        prefix = gathered[:, max(start - width, 0) : start]
    else:
        # Keep the exchange in every rank's backward graph.
        first = gathered[:, :width]
        prefix = first.masked_fill(torch.ones_like(first, dtype=torch.bool), pad_value)
    return torch.cat((prefix, tensor), dim=1)


def _install_ple_hooks(ple, group):
    def with_context(forward, width, pad_value):
        def run(tensor, cache, **kwargs):
            extended = _prepend_left_context(tensor, width, group, pad_value)
            return forward(extended, cache, **kwargs)[:, -tensor.shape[1] :]

        return run

    embedding = ple.ple_embedding
    # The native model can prefetch Host VP rows before the decoder calls PLE.
    if hasattr(embedding, "_ngram_ids"):
        embedding._ngram_ids = with_context(embedding._ngram_ids, embedding.context_len, embedding.eos_token_id)
    else:
        embedding.forward = with_context(embedding.forward, embedding.context_len, embedding.eos_token_id)
    ple._short_conv = with_context(ple._short_conv, ple.short_conv_state_len, 0)


@SequenceParallelModelPlugin("qwen4_kv").register()
def install_qwen4_kv_cp(model, cp_size: int) -> None:
    """Install Qwen4 CP after multimodal fusion and before the decoder."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_fn, torch_chunk_gated_delta_rule

    base = model.get_base_model() if callable(getattr(model, "get_base_model", None)) else model
    if base.config.model_type != "qwen4_moe" or base.config._attn_implementation != "sdpa":
        raise ValueError("The qwen4_kv CP mode requires Qwen4-MoE with `flash_attn: sdpa`.")
    language = base.model.language_model
    config = language.config
    if config.linear_num_key_heads % cp_size or config.linear_num_value_heads % cp_size:
        raise ValueError("Qwen4 context parallel size must divide the GDN key and value head counts.")
    if config.indexer_kv_heads != 1:
        raise ValueError("Qwen4 context parallelism requires one indexer KV head.")
    model._cp_preprocess_batch = partial(
        _prepare_qwen4_batch, padding_multiple=cp_size * config.indexer_compress_ratio
    )

    interface = DistributedInterface()
    mesh = interface.get_device_mesh(Dim.CP)
    group = interface.get_group(Dim.CP)
    set_ulysses_sequence_parallel_group(group)
    kv = _ContextParallelKV(group)

    def split_language_input(_module, args, kwargs):
        if kwargs.get("cache") is not None:
            raise ValueError("Qwen4 context parallelism requires an empty KV cache.")
        embeds = kwargs["inputs_embeds"]
        if embeds.shape[0] != 1:
            raise ValueError("Qwen4 context parallelism requires micro_batch_size=1.")
        mask = kwargs.get("attention_mask")
        mask = torch.ones(embeds.shape[:2], dtype=torch.bool, device=embeds.device) if mask is None else mask.bool()
        if mask.shape != embeds.shape[:2] or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Qwen4 context parallelism requires a right-padded validity mask.")
        end = kv.prefix_shards * (embeds.size(1) // cp_size)
        kwargs["attention_mask"] = {
            "indexed_attention": F.pad(mask[:, :end].cumsum(-1), (1, 0)),
            "linear_attention": split_sequence_tensor(mask, mesh),
        }
        positions = kwargs.get("position_ids")
        if positions is None:
            positions = torch.arange(embeds.shape[1], device=embeds.device)[None, :]
        kwargs["position_ids"] = split_sequence_tensor(positions, mesh)
        kwargs["inputs_embeds"] = split_sequence_tensor(embeds, mesh, dim=1)
        if kwargs.get("ple_input_ids") is not None:
            kwargs["ple_input_ids"] = split_sequence_tensor(kwargs["ple_input_ids"], mesh)
        kwargs["use_cache"] = False
        return args, kwargs

    def causal_conv_adapter(*, x, weight, bias, activation, **kwargs):
        return causal_conv1d_fn(x, weight, bias, activation=activation, **kwargs)

    language.register_forward_pre_hook(split_language_input, with_kwargs=True)
    for layer in language.layers[: config.num_hidden_layers]:
        if layer.ple is not None:
            _install_ple_hooks(layer.ple, group)
        if layer.layer_type == "linear_attention":
            layer.linear_attn.causal_conv1d_fn = causal_conv_adapter
            layer.linear_attn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
        else:
            layer.self_attn.register_forward_pre_hook(kv.prepare_attention, with_kwargs=True)
    apply_gdn_attention(base, cp_size)
