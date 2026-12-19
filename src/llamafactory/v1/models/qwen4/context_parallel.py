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
from torch.utils.checkpoint import checkpoint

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


def _indexed_attention_with_cp(attention, group, hidden_states, position_embeddings, attention_mask, **kwargs):
    from fsdp_turbo.distributed.context_parallel.kv_allgather.utils import kv_allgather
    from fsdp_turbo.ops.qsa import qsa_compress_block_keys, qsa_selected_token_mask
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb, repeat_kv

    batch, length, _ = hidden_states.shape
    head_shape = (batch, length, -1, attention.head_dim)
    query, gate = attention.q_proj(hidden_states).view(batch, length, -1, attention.head_dim * 2).chunk(2, dim=-1)
    query = attention.q_norm(query).transpose(1, 2)
    key = attention.k_norm(attention.k_proj(hidden_states).view(head_shape)).transpose(1, 2)
    value = attention.v_proj(hidden_states).view(head_shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
    key = kv_allgather(key, group)
    value = kv_allgather(value, group)

    indexer = attention.indexer
    ratio = indexer.compress_ratio
    cos, sin = position_embeddings
    with torch.no_grad():
        index_width = indexer.index_n_heads * indexer.index_head_dim
        index_query, index_key = indexer.index_qk_proj(hidden_states).split(
            (index_width, indexer.index_head_dim), dim=-1
        )
        index_query = indexer.q_layernorm(index_query.unflatten(-1, (indexer.index_n_heads, indexer.index_head_dim)))
        index_query = apply_rotary_pos_emb(index_query, cos=cos, sin=sin, unsqueeze_dim=2)
        block_keys = qsa_compress_block_keys(
            index_key, cos, sin, indexer.k_layernorm.weight, rms_norm_eps=indexer.k_layernorm.eps, compress_ratio=ratio
        )
        block_keys = kv_allgather(block_keys, group, gather_dim=1)

    offset = dist.get_rank(group) * length
    positions = torch.arange(attention_mask.shape[-1], device=query.device)
    # Align chunks to compressed blocks and bound the per-rank attention mask.
    chunk_size = 128 + (-128 % ratio)

    def attend(query_chunk, full_key, full_value, start, end):
        prefix_end = offset + end
        with torch.no_grad():
            causal = positions[:prefix_end] <= positions[offset + start : prefix_end, None]
            visible = causal & attention_mask[:, None, None, :prefix_end]
            selected = qsa_selected_token_mask(
                index_query[:, start:end],
                None,
                None,
                None,
                visible,
                None,
                rms_norm_eps=indexer.k_layernorm.eps,
                token_budget=indexer.token_budget,
                compress_ratio=ratio,
                validate_prefix_mask=False,
                block_keys=block_keys[:, : prefix_end // ratio],
            )
        return F.scaled_dot_product_attention(
            query_chunk,
            repeat_kv(full_key[:, :, :prefix_end], attention.num_key_value_groups),
            repeat_kv(full_value[:, :, :prefix_end], attention.num_key_value_groups),
            attn_mask=selected,
            dropout_p=attention.attention_dropout if attention.training else 0.0,
            scale=attention.scaling,
        )

    chunks = []
    recompute = torch.is_grad_enabled() and any(tensor.requires_grad for tensor in (query, key, value))
    for start in range(0, length, chunk_size):
        end = min(start + chunk_size, length)
        inputs = (query[:, :, start:end], key, value, start, end)
        chunks.append(checkpoint(attend, *inputs, use_reentrant=False) if recompute else attend(*inputs))

    output = torch.cat(chunks, dim=2).transpose(1, 2).reshape(batch, length, -1)
    return attention.o_proj(output * gate.reshape(batch, length, -1).sigmoid()), None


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
    embedding = ple.ple_embedding
    embed = embedding.forward
    short_conv = ple._short_conv

    def embed_with_context(input_ids, cache, **kwargs):
        extended = _prepend_left_context(input_ids, embedding.context_len, group, embedding.eos_token_id)
        return embed(extended, cache, **kwargs)[:, -input_ids.shape[1] :]

    def convolve_with_context(hidden_states, cache, **kwargs):
        extended = _prepend_left_context(hidden_states, ple.short_conv_state_len, group, 0)
        return short_conv(extended, cache, **kwargs)[:, -hidden_states.shape[1] :]

    embedding.forward = embed_with_context
    ple._short_conv = convolve_with_context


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
        kwargs["attention_mask"] = {
            "indexed_attention": mask,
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
            layer.self_attn.forward = partial(_indexed_attention_with_cp, layer.self_attn, group)
    apply_gdn_attention(base, cp_size)
