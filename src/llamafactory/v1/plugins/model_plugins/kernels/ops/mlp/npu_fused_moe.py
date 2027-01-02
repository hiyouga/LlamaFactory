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

"""The definition of NPU fused MoE kernels.

Init Phase:
1. Define GMM functions.
2. Define NPU fused MoE functions.
3. Register NPU fused MoE kernel.

"""

import math
import types
import weakref

import torch
import torch.nn.functional as F


try:
    import torch_npu
except ImportError as exc:
    _TORCH_NPU_IMPORT_ERROR = exc
else:
    _TORCH_NPU_IMPORT_ERROR = None

from ......accelerator.helper import DeviceType, get_current_accelerator
from ......utils.logging import get_logger
from ......utils.packages import is_transformers_version_greater_than
from ......utils.types import HFModel
from ...base import BaseKernel, KernelPlugin


logger = get_logger(__name__)


class GmmFunction(torch.autograd.Function):
    """Custom autograd function for NPU Grouped Matrix Multiplication (GMM)."""

    @staticmethod
    def forward(ctx, x, weight, group_list):
        """Performs the forward pass of Grouped Matrix Multiplication.

        Args:
            ctx: Context object to save tensors for backward pass.
            x (Tensor): Input tensor.
            weight (Tensor): Weight tensor.
            group_list (Tensor): Number of tokens assigned to each expert.

        Returns:
            Tensor: The result of the grouped matrix multiplication.
        """
        # Input gradients need weights; weight gradients need inputs.
        ctx.save_for_backward(
            x if ctx.needs_input_grad[1] else None,
            weight if ctx.needs_input_grad[0] else None,
        )
        ctx.group_list = group_list

        fwd_output = torch_npu.npu_grouped_matmul(
            [x], [weight], bias=None, group_list=group_list, split_item=2, group_type=0, group_list_type=1
        )[0]
        return fwd_output

    @staticmethod
    def backward(ctx, grad_output):
        """Performs the backward pass of Grouped Matrix Multiplication.

        Args:
            ctx: Context object containing saved tensors.
            grad_output (Tensor): Gradient with respect to the output.

        Returns:
            tuple: Gradients with respect to input, weight, and None for group_list.
        """
        input_tensor, weight = ctx.saved_tensors
        group_list = ctx.group_list

        grad_input = grad_weight = None
        # Frozen experts still propagate input gradients to upstream LoRA layers.
        if ctx.needs_input_grad[0]:
            grad_input = torch_npu.npu_grouped_matmul(
                [grad_output],
                [weight.transpose(1, 2)],
                bias=None,
                group_list=group_list,
                split_item=2,
                group_type=0,
                group_list_type=1,
            )[0]
        if ctx.needs_input_grad[1]:
            grad_weight = torch_npu.npu_grouped_matmul(
                [input_tensor.T],
                [grad_output],
                bias=None,
                group_list=group_list,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]
        return grad_input, grad_weight, None


class HybridGmmFunction(torch.autograd.Function):
    """Custom autograd function for Hybrid Grouped Matrix Multiplication on NPU."""

    @staticmethod
    def forward(ctx, num_experts, *args):
        """Performs the forward pass of Hybrid GMM.

        Args:
            ctx: Context object to save tensors.
            num_experts (int): Number of experts.
            *args: Variable length argument list containing inputs and weights.

        Returns:
            tuple: The outputs of the grouped matrix multiplication.
        """
        x_list = list(args[:num_experts])
        weight_list = list(args[num_experts:])

        split_sizes = [x.shape[0] for x in x_list]
        ctx.split_sizes = split_sizes
        ctx.num_experts = num_experts

        ctx.save_for_backward(
            *(x if ctx.needs_input_grad[1 + num_experts + i] else None for i, x in enumerate(x_list)),
            *(w if ctx.needs_input_grad[1 + i] else None for i, w in enumerate(weight_list)),
        )

        outputs = torch_npu.npu_grouped_matmul(
            x_list, weight_list, bias=None, group_list=None, split_item=0, group_type=-1
        )
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Performs the backward pass of Hybrid GMM.

        Args:
            ctx: Context object containing saved tensors.
            *grad_outputs: Gradients with respect to the outputs.

        Returns:
            tuple: Gradients with respect to inputs and weights.
        """
        saved_tensors = ctx.saved_tensors
        num_experts = ctx.num_experts
        split_sizes = ctx.split_sizes

        x_list = list(saved_tensors[:num_experts])
        weight_list = list(saved_tensors[num_experts:])

        input_indices = [i for i in range(num_experts) if ctx.needs_input_grad[1 + i]]
        weight_indices = [i for i in range(num_experts) if ctx.needs_input_grad[1 + num_experts + i]]
        # Share contiguous gradients across active input and weight backward branches.
        active_indices = sorted(set(input_indices) | set(weight_indices))
        grad_outputs_contiguous = {i: grad_outputs[i].contiguous() for i in active_indices}

        grad_x_list = [None] * num_experts
        if input_indices:
            grad_inputs = torch_npu.npu_grouped_matmul(
                [grad_outputs_contiguous[i] for i in input_indices],
                [weight_list[i].t() for i in input_indices],
                bias=None,
                group_list=None,
                split_item=0,
                group_type=-1,
            )
            for i, grad in zip(input_indices, grad_inputs, strict=True):
                grad_x_list[i] = grad

        grad_w_list = [None] * num_experts
        if weight_indices:
            x_concat = torch.cat([x_list[i] for i in weight_indices], dim=0)
            dy_concat = torch.cat([grad_outputs_contiguous[i] for i in weight_indices], dim=0)
            group_list = torch.tensor(
                [split_sizes[i] for i in weight_indices], device=x_concat.device, dtype=torch.int64
            )
            grad_w_stack = torch_npu.npu_grouped_matmul(
                [x_concat.t()],
                [dy_concat],
                bias=None,
                group_list=group_list,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]

            if grad_w_stack.dim() != 3:
                raise RuntimeError(f"Unexpected grad_w_stack shape: {grad_w_stack.shape}")
            for i, grad in zip(weight_indices, grad_w_stack.unbind(0), strict=True):
                grad_w_list[i] = grad

        return (None, *grad_x_list, *grad_w_list)


class NpuMoeFusedV4:
    """Container for Transformers v4 NPU fused MoE forward functions."""

    @staticmethod
    def stacked_experts_forward(
        self, hidden_states: torch.Tensor, routing_weights: torch.Tensor, router_indices: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass for Transformers v4 MoE experts using NPU fused operations.

        Args:
            self: The MoE layer instance.
            hidden_states (Tensor): Input hidden states.
            routing_weights (Tensor): Routing weights.
            router_indices (Tensor): Router indices.

        Returns:
            Tensor: Output tensor after expert computation.
        """
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(
            hidden_states, router_indices.to(torch.int32)
        )
        tokens_per_expert = torch.histc(
            router_indices.float(), bins=self.num_experts, min=0, max=self.num_experts
        ).long()
        intermediate_hidden_states = GmmFunction.apply(permuted_hidden_states, self.gate_up_proj, tokens_per_expert)
        intermediate_activations = torch_npu.npu_swiglu(intermediate_hidden_states, dim=-1)
        output = GmmFunction.apply(intermediate_activations, self.down_proj, tokens_per_expert)
        next_states = torch_npu.npu_moe_token_unpermute(output, row_ids_map, probs=routing_weights)
        next_states = next_states.view(batch_size, -1, self.hidden_size)
        return next_states

    @staticmethod
    def stacked_sparse_block_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Forward pass for Transformers v4 sparse MoE block using NPU optimization.

        Args:
            self: The MoE sparse block instance.
            hidden_states (Tensor): Input hidden states.

        Returns:
            tuple: A tuple containing the routed output and router logits.
        """
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(-1, self.hidden_size)
        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float)
        routing_weights, router_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        hidden_states = hidden_states.reshape(batch_size, -1, self.hidden_size)
        routed_out = self.experts(hidden_states, routing_weights, router_indices)
        return routed_out, router_logits

    @staticmethod
    def sparse_block_forward(self, hidden_states: torch.Tensor):
        """Forward pass for a Transformers v4 list-backed sparse MoE block using NPU fused operations.

        Args:
            self: The sparse MoE block instance.
            hidden_states (Tensor): Input hidden states.

        Returns:
            tuple: A tuple containing the next states and router logits.
        """
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        router_logits = self.gate(hidden_states)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(hidden_states, selected_experts.int())

        tokens_per_expert = torch.histc(
            selected_experts.float(), bins=self.num_experts, min=0, max=self.num_experts
        ).long()
        split_sizes = tokens_per_expert.tolist()

        input_list = list(torch.split(permuted_hidden_states, split_sizes, dim=0))

        gate_weights = [e.gate_proj.weight.t() for e in self.experts]
        up_weights = [e.up_proj.weight.t() for e in self.experts]
        down_weights = [e.down_proj.weight.t() for e in self.experts]

        gate_out_tuple = HybridGmmFunction.apply(len(input_list), *input_list, *gate_weights)
        up_out_tuple = HybridGmmFunction.apply(len(input_list), *input_list, *up_weights)

        inter_list = [F.silu(g) * u for g, u in zip(gate_out_tuple, up_out_tuple)]

        down_out_tuple = HybridGmmFunction.apply(len(inter_list), *inter_list, *down_weights)

        grouped_output = torch.cat(down_out_tuple, dim=0)

        next_states = torch_npu.npu_moe_token_unpermute(grouped_output, row_ids_map, probs=routing_weights)

        next_states = next_states.view(batch_size, sequence_length, -1)
        return next_states, router_logits

    @staticmethod
    def shared_sparse_block_forward(self, hidden_states: torch.Tensor):
        """Forward pass for a Transformers v4 sparse MoE block with a shared expert."""
        next_states, router_logits = NpuMoeFusedV4.sparse_block_forward(self, hidden_states)

        shared_expert_output = self.shared_expert(hidden_states)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states)) * shared_expert_output
        next_states = next_states + shared_expert_output
        return next_states, router_logits


def _inject_moe_expert_lora(
    module: torch.nn.Module,
    layer_idx: int,
    rank: int,
    alpha: float,
    dropout: float,
    adapter_name: str = "default",
    peft_sentinel: torch.nn.Module | None = None,
) -> int:
    """Attach sparse 3D MoE Expert LoRA parameters to a Transformers v5 experts module."""
    if hasattr(module, "lora_gate_up_A"):
        return 0
    if not (hasattr(module, "gate_up_proj") and hasattr(module, "down_proj")):
        return 0

    num_experts = int(module.num_experts)
    hidden_dim = int(module.hidden_dim)
    inter_dim = int(module.intermediate_dim)
    device = module.gate_up_proj.device

    gen = torch.Generator(device="cpu").manual_seed(42 + layer_idx * 17)
    bound_gu = 1.0 / math.sqrt(hidden_dim)
    bound_dn = 1.0 / math.sqrt(inter_dim)

    a_gu = torch.empty((num_experts, rank, hidden_dim), dtype=torch.float32).uniform_(
        -bound_gu, bound_gu, generator=gen
    )
    b_gu = torch.zeros((num_experts, 2 * inter_dim, rank), dtype=torch.float32)
    a_dn = torch.empty((num_experts, rank, inter_dim), dtype=torch.float32).uniform_(
        -bound_dn, bound_dn, generator=gen
    )
    b_dn = torch.zeros((num_experts, hidden_dim, rank), dtype=torch.float32)

    module.lora_gate_up_A = torch.nn.ParameterDict({adapter_name: torch.nn.Parameter(a_gu.to(device=device))})
    module.lora_gate_up_B = torch.nn.ParameterDict({adapter_name: torch.nn.Parameter(b_gu.to(device=device))})
    module.lora_down_A = torch.nn.ParameterDict({adapter_name: torch.nn.Parameter(a_dn.to(device=device))})
    module.lora_down_B = torch.nn.ParameterDict({adapter_name: torch.nn.Parameter(b_dn.to(device=device))})

    module._moe_lora_adapter = adapter_name
    module._moe_lora_r = rank
    module._moe_lora_alpha = float(alpha)
    module._moe_lora_scaling = float(alpha) / float(rank)
    module._moe_lora_dropout = float(dropout)
    module._peft_sentinel_ref = weakref.ref(peft_sentinel) if peft_sentinel is not None else None
    return int(a_gu.numel() + b_gu.numel() + a_dn.numel() + b_dn.numel())


class NpuMoeFusedV5:
    """Container for Transformers v5 NPU fused MoE forward functions."""

    @staticmethod
    def experts_forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        """Forward pass for Transformers v5+ MoE experts using NPU fused operations.

        Transformers v5 stores expert weights in F.linear layout:
        gate_up_proj: [num_experts, 2 * intermediate_dim, hidden_dim]
        down_proj: [num_experts, hidden_dim, intermediate_dim]
        The NPU grouped matmul path expects matmul layout, so both weights are transposed.
        """
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        permuted_hidden_states, row_ids_map = torch_npu.npu_moe_token_permute(
            hidden_states, top_k_index.to(torch.int32)
        )
        tokens_per_expert = torch.histc(top_k_index.float(), bins=self.num_experts, min=0, max=self.num_experts).long()

        gate_up_proj = self.gate_up_proj.transpose(1, 2)
        down_proj = self.down_proj.transpose(1, 2)
        intermediate_hidden_states = GmmFunction.apply(permuted_hidden_states, gate_up_proj, tokens_per_expert)

        has_moe_lora = hasattr(self, "lora_gate_up_A") and self._moe_lora_adapter in self.lora_gate_up_A
        if has_moe_lora:
            sentinel_ref = getattr(self, "_peft_sentinel_ref", None)
            sentinel = sentinel_ref() if sentinel_ref is not None else None
            if sentinel is not None and getattr(sentinel, "_disable_adapters", False):
                has_moe_lora = False

        if has_moe_lora:
            ad = self._moe_lora_adapter
            scaling = self._moe_lora_scaling
            drop_p = self._moe_lora_dropout
            act_dtype = permuted_hidden_states.dtype
            x_gu = (
                F.dropout(permuted_hidden_states, p=drop_p, training=self.training)
                if drop_p > 0.0
                else permuted_hidden_states
            )
            a_gu = self.lora_gate_up_A[ad].to(act_dtype).transpose(1, 2)
            b_gu = self.lora_gate_up_B[ad].to(act_dtype).transpose(1, 2)
            mid_gu = GmmFunction.apply(x_gu, a_gu, tokens_per_expert)
            delta_gu = GmmFunction.apply(mid_gu, b_gu, tokens_per_expert)
            intermediate_hidden_states = intermediate_hidden_states + delta_gu * scaling

        intermediate_activations = torch_npu.npu_swiglu(intermediate_hidden_states, dim=-1)
        output = GmmFunction.apply(intermediate_activations, down_proj, tokens_per_expert)

        if has_moe_lora:
            x_dn = (
                F.dropout(intermediate_activations, p=drop_p, training=self.training)
                if drop_p > 0.0
                else intermediate_activations
            )
            a_dn = self.lora_down_A[ad].to(act_dtype).transpose(1, 2)
            b_dn = self.lora_down_B[ad].to(act_dtype).transpose(1, 2)
            mid_dn = GmmFunction.apply(x_dn, a_dn, tokens_per_expert)
            delta_dn = GmmFunction.apply(mid_dn, b_dn, tokens_per_expert)
            output = output + delta_dn * scaling

        return torch_npu.npu_moe_token_unpermute(output, row_ids_map, probs=top_k_weights)


_V4_MODEL_TYPE_TO_PATCHES = {
    "qwen3_moe": {
        "Qwen3MoeSparseMoeBlock": NpuMoeFusedV4.sparse_block_forward,
    },
    "qwen3_next": {
        "Qwen3NextSparseMoeBlock": NpuMoeFusedV4.shared_sparse_block_forward,
    },
    "qwen3_omni_moe": {
        "Qwen3OmniMoeThinkerTextSparseMoeBlock": NpuMoeFusedV4.sparse_block_forward,
        "Qwen3OmniMoeTalkerTextSparseMoeBlock": NpuMoeFusedV4.shared_sparse_block_forward,
    },
    "qwen3_omni_moe_thinker": {
        "Qwen3OmniMoeThinkerTextSparseMoeBlock": NpuMoeFusedV4.sparse_block_forward,
    },
    "qwen3_vl_moe": {
        "Qwen3VLMoeTextExperts": NpuMoeFusedV4.stacked_experts_forward,
        "Qwen3VLMoeTextSparseMoeBlock": NpuMoeFusedV4.stacked_sparse_block_forward,
    },
}

_V5_MODEL_TYPE_TO_PATCHES = {
    "qwen3_moe": {
        "Qwen3MoeExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_next": {
        "Qwen3NextExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_omni_moe": {
        "Qwen3OmniMoeThinkerTextExperts": NpuMoeFusedV5.experts_forward,
        "Qwen3OmniMoeTalkerTextExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_omni_moe_thinker": {
        "Qwen3OmniMoeThinkerTextExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_vl_moe": {
        "Qwen3VLMoeTextExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_5_moe": {
        "Qwen3_5MoeExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen3_5_moe_text": {
        "Qwen3_5MoeExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen4_moe": {
        "Qwen4MoeTextExperts": NpuMoeFusedV5.experts_forward,
    },
    "qwen4_moe_text": {
        "Qwen4MoeTextExperts": NpuMoeFusedV5.experts_forward,
    },
}

_MODEL_TYPE_TO_PATCHES = (
    _V5_MODEL_TYPE_TO_PATCHES if is_transformers_version_greater_than("5.0.0") else _V4_MODEL_TYPE_TO_PATCHES
)


@KernelPlugin("npu_fused_moe").register()
class NpuFusedMoEKernel(BaseKernel):
    """NPU Fused MoE Kernel implementation."""

    @staticmethod
    def check_device() -> None:
        current = get_current_accelerator().type
        if current != DeviceType.NPU:
            raise RuntimeError(f"NpuFusedMoEKernel requires NPU, current accelerator is {current}.")

    @staticmethod
    def check_deps() -> None:
        if _TORCH_NPU_IMPORT_ERROR is not None:
            raise RuntimeError("NpuFusedMoEKernel requires torch_npu.") from _TORCH_NPU_IMPORT_ERROR

    @staticmethod
    def _get_patch_forward(model_type: str, module: torch.nn.Module):
        """Return the version-specific NPU forward function for a matched MoE module."""
        model_patches = _MODEL_TYPE_TO_PATCHES.get(model_type, {})
        return model_patches.get(module.__class__.__name__)

    @staticmethod
    def _apply(**kwargs) -> HFModel:
        """Applies the NPU fused MoE kernel to the model.

        Args:
            **kwargs: Keyword arguments containing the model.

        Returns:
            HFModel: The model with patched MoE forward functions.
        """
        model = kwargs["model"]

        model_type = getattr(model.config, "model_type", None)
        if model_type not in _MODEL_TYPE_TO_PATCHES:
            return model

        config = kwargs.get("config") or {}
        moe_lora_r = int(config.get("moe_lora_rank") or 0)
        moe_lora_alpha = float(
            config["moe_lora_alpha"]
            if config.get("moe_lora_alpha") is not None
            else (2 * moe_lora_r if moe_lora_r > 0 else 0)
        )
        moe_lora_dropout = float(config.get("moe_lora_dropout") or 0.0)
        moe_lora_adapter = str(config.get("moe_lora_adapter") or "default")

        peft_sentinel = None
        if moe_lora_r > 0:
            for mod in model.modules():
                if hasattr(mod, "_disable_adapters") and hasattr(mod, "lora_A"):
                    peft_sentinel = mod
                    break

        patched_count = 0
        moe_lora_modules = 0
        moe_lora_params = 0
        for module in model.modules():
            patch_forward = NpuFusedMoEKernel._get_patch_forward(model_type, module)
            if patch_forward is not None:
                module.forward = types.MethodType(patch_forward, module)
                if moe_lora_r > 0 and patch_forward is NpuMoeFusedV5.experts_forward:
                    added = _inject_moe_expert_lora(
                        module=module,
                        layer_idx=patched_count,
                        rank=moe_lora_r,
                        alpha=moe_lora_alpha,
                        dropout=moe_lora_dropout,
                        adapter_name=moe_lora_adapter,
                        peft_sentinel=peft_sentinel,
                    )
                    if added > 0:
                        moe_lora_modules += 1
                        moe_lora_params += added
                patched_count += 1

        if patched_count:
            logger.info_rank0(f"Applied NPU fused MoE kernel to {patched_count} modules for model type: {model_type}.")
        if moe_lora_modules:
            logger.info_rank0(
                f"Injected Sparse 3D MoE Expert LoRA into {moe_lora_modules} expert modules: "
                f"r={moe_lora_r}, alpha={moe_lora_alpha}, scaling={moe_lora_alpha / moe_lora_r:.3f}, "
                f"dropout={moe_lora_dropout}, added_params={moe_lora_params:,}."
            )

        return model
