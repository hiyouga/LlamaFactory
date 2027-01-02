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

"""Flash Linear Attention kernel plugin for FSDPTurbo and Ascend Triton."""

from functools import partial
from types import MethodType

import torch

from ......accelerator.helper import DeviceType, get_current_accelerator
from ......utils import logging
from ......utils.types import HFModel
from ...base import BaseKernel, KernelPlugin


logger = logging.get_logger(__name__)

CHUNK_GATED_DELTA_RULE = "chunk_gated_delta_rule"
FUSED_RECURRENT_GATED_DELTA_RULE = "fused_recurrent_gated_delta_rule"
FLASH_LINEAR_ATTENTION_KERNELS = (
    CHUNK_GATED_DELTA_RULE,
    FUSED_RECURRENT_GATED_DELTA_RULE,
)
FLA_MODULE_ATTRIBUTES = {
    CHUNK_GATED_DELTA_RULE: "chunk_gated_delta_rule",
    FUSED_RECURRENT_GATED_DELTA_RULE: "recurrent_gated_delta_rule",
}
SUPPORTED_CHUNK_SIZES = (16, 32, 64)


@KernelPlugin("flash-linear-attention").register()
class FlashLinearAttentionKernel(BaseKernel):
    """Select the explicit FLA backend or the automatic Ascend training kernel."""

    @staticmethod
    def check_device() -> None:
        current = get_current_accelerator().type
        if current not in (DeviceType.CUDA, DeviceType.NPU):
            raise RuntimeError(f"FlashLinearAttentionKernel requires CUDA or NPU, current accelerator is {current}.")

    @staticmethod
    def _check_fsdp_turbo_deps() -> None:
        try:
            import fla.ops.gated_delta_rule  # noqa: F401
            import fsdp_turbo.ops.gdn  # noqa: F401
            from fsdp_turbo.ops.registry import get_op  # noqa: F401
            from fsdp_turbo.utils.patch import patch_model_members  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Flash Linear Attention and FSDPTurbo are required for this kernel.") from exc

    @staticmethod
    def _apply(**kwargs) -> HFModel:
        model = kwargs["model"]
        if kwargs.get("automatic", False):
            return FlashLinearAttentionKernel._apply_ascend_triton(model)

        FlashLinearAttentionKernel._check_fsdp_turbo_deps()
        config = kwargs.get("config") or {}
        include_kernels = config.get("include_kernels", "auto")
        chunk_size = config.get("chunk_size", 64)

        if include_kernels == "auto" or include_kernels is True:
            selected = list(FLASH_LINEAR_ATTENTION_KERNELS)
        elif isinstance(include_kernels, str):
            selected = [name.strip() for name in include_kernels.split(",") if name.strip()]
        else:
            raise TypeError("kernel_config.include_kernels must be 'auto' or a comma-separated string.")

        if not selected:
            raise ValueError("kernel_config.include_kernels must select at least one FLA kernel.")

        unsupported = set(selected).difference(FLASH_LINEAR_ATTENTION_KERNELS)
        if unsupported:
            raise ValueError(f"Unsupported Flash Linear Attention kernels: {sorted(unsupported)}")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size not in SUPPORTED_CHUNK_SIZES:
            raise ValueError(f"chunk_size must be one of {SUPPORTED_CHUNK_SIZES}, got {chunk_size!r}.")

        from fsdp_turbo.ops.registry import get_op
        from fsdp_turbo.utils.patch import patch_model_members

        patched = 0
        named_modules = tuple(model.named_modules())
        for op_name in selected:
            module_attribute = FLA_MODULE_ATTRIBUTES[op_name]
            op = get_op(op_name)
            configured_op = partial(op, chunk_size=chunk_size) if op_name == CHUNK_GATED_DELTA_RULE else op
            targets = {
                f"{type(module).__module__}.{type(module).__name__}.{module_attribute}"
                for _, module in named_modules
                if callable(getattr(module, module_attribute, None))
            }
            matched = patch_model_members(model, sorted(targets), configured_op) if targets else 0
            if matched == 0:
                raise RuntimeError(f"FLA operator `{op_name}` did not match any model module attributes.")
            patched += matched

        logger.info_rank0(f"Flash Linear Attention kernels updated {patched} module callables: {selected}.")
        return model

    @staticmethod
    def _apply_ascend_triton(model: HFModel) -> HFModel:
        """Apply the local training kernel to compatible Qwen4 layers."""
        if model.config.model_type not in {"qwen4_moe", "qwen4_moe_text"} or not model.training:
            return model

        try:
            from triton.backends import backends
        except ImportError:
            return model
        if "ascend" not in backends:
            logger.warning_rank0("Qwen4 Gated Delta Rule fusion requires the Ascend Triton backend.")
            return model

        def _bind_ascend_gdn(root: torch.nn.Module) -> int:
            count = 0
            for module in root.modules():
                if type(module).__name__ != "Qwen4MoeTextGatedDeltaNet":
                    continue

                # Transformers dispatches the module-level function through this
                # per-layer wrapper. Leave other model instances and kernels alone.
                kernel = getattr(module, "_kernel_funcs", {}).get(CHUNK_GATED_DELTA_RULE)
                if (
                    kernel is not None
                    and getattr(kernel.forward, "__func__", None) is not _ascend_chunk_gated_delta_rule
                ):
                    kernel.forward = MethodType(_ascend_chunk_gated_delta_rule, kernel)
                    count += 1
            return count

        patched = _bind_ascend_gdn(model)
        if patched:
            # transformers>=5.27 PreTrainedModel.train()/eval() re-runs kernelize() when
            # kernels_mode changes, wiping instance-level kernel.forward patches on the
            # first evaluate() call. Wrap every module carrying `use_kernels` so the
            # Ascend Triton GDN binding is immediately restored after mode switches.
            wrapped_targets = 0
            for sub in model.modules():
                if hasattr(sub, "use_kernels") and not getattr(sub, "_reapply_ascend_triton_on_train", False):
                    orig_train = sub.train

                    def _make_wrapped_train(_orig):
                        def _wrapped_train(self_mod, mode: bool = True):
                            res = _orig(mode)
                            _bind_ascend_gdn(self_mod)
                            return res

                        return _wrapped_train

                    sub.train = MethodType(_make_wrapped_train(orig_train), sub)
                    sub._reapply_ascend_triton_on_train = True
                    wrapped_targets += 1

            logger.info_rank0(
                f"Applied Ascend Triton Gated Delta Rule to {patched} Qwen4 layers "
                f"(eval/train persistence hook installed on {wrapped_targets} module(s))."
            )
        return model


def _ascend_chunk_gated_delta_rule(self, query, key, value, g, beta, *args, **kwargs):
    """Expand grouped query and key heads for the existing dense BF16 kernel."""
    if (
        args
        or query.device.type != "npu"
        or query.dtype != torch.bfloat16
        or kwargs.get("initial_state") is not None
        or kwargs.get("output_final_state", False)
        or kwargs.get("chunk_size", 64) != 64
    ):
        return type(self).forward(self, query, key, value, g, beta, *args, **kwargs)

    from llamafactory.third_party.triton.chunk_gated_delta_rule import chunk_gated_delta_rule

    cu_seqlens = kwargs.get("cu_seqlens")
    if cu_seqlens is not None and cu_seqlens.dtype != torch.int64:
        cu_seqlens = cu_seqlens.to(torch.int64)

    repeats = value.size(2) // key.size(2)
    return chunk_gated_delta_rule(
        query.repeat_interleave(repeats, dim=2),
        key.repeat_interleave(repeats, dim=2),
        value,
        g,
        beta,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=kwargs.get("use_qk_l2norm_in_kernel", False),
    )
