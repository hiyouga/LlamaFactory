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

"""Model-specific HyperParallel plans owned by the LlamaFactory backend."""

from collections.abc import Callable
from functools import partial
from typing import Any

from hyper_parallel import Replicate, Shard
from hyper_parallel.distributed.context_parallel.wrappers import sdpa_hf_cp_wrapper
from hyper_parallel.distributed.recipe_spec import EP, TP, ModuleShardingSpec
from hyper_parallel.models.adapter_spec import ModelAdapterSpec
from torch import nn

from .batching import pad_inputs_for_model_cp, shard_inputs_for_cp


ParallelPlan = list[dict[str, Any]]
ParallelPlanProvider = Callable[[Any], ParallelPlan]


def _get_qwen3_moe_parallel_plan(hp_args: Any) -> ParallelPlan:
    attention = (
        [
            {
                "match": "*.self_attn",
                "replace": {
                    "kind": "module",
                    "implementation": {
                        "_target_": "hyper_parallel.components.modules.GroupedQueryAttention",
                        "fuse_qkv": False,
                        "ulysses_cp_size": hp_args.cp_size,
                        "cp_comm_overlap": True,
                    },
                },
            },
        ]
        if hp_args.cp_size > 1
        else []
    )
    return [
        *attention,
        {
            "match": "*.mlp.forward",
            "when": "ep",
            "region_dispatch": False,
            "replace": {
                "kind": "method",
                "implementation": {
                    "_target_": (
                        "hyper_parallel.models.qwen3_moe.adapter.distributed.expert_parallel.qwen3moe_ep_compute_fn"
                    ),
                    "use_grouped_gemm": True,
                },
            },
        },
    ]


def _get_qwen3_vl_moe_parallel_plan(_hp_args: Any) -> ParallelPlan:
    replicated_vision_wrapper = (
        "hyper_parallel.models.qwen3_vl_moe.adapter.distributed.context_parallel."
        "qwen3_vl_moe_replicated_vision_cp_wrapper"
    )
    return [
        *[
            {
                "match": f"{match}.forward",
                "when": "cp",
                "params": {},
                "region_dispatch": False,
                "replace": {
                    "kind": "method",
                    "implementation": {"_target_": replicated_vision_wrapper},
                },
            }
            for match in (
                "model.visual.blocks.*.attn",
                "model.visual.merger",
                "model.visual.deepstack_merger_list",
            )
        ],
        {
            "match": "model.language_model.forward",
            "when": "cp",
            "params": {},
            "region_dispatch": False,
            "replace": {
                "kind": "method",
                "implementation": {
                    "_target_": (
                        "hyper_parallel.models.qwen3_vl_moe.adapter.distributed.context_parallel."
                        "qwen3_vl_moe_text_input_cp_wrapper"
                    )
                },
            },
        },
        {
            "match": "model.language_model.layers.*.self_attn.forward",
            "when": "cp",
            "region_dispatch": False,
            "replace": {
                "kind": "method",
                "implementation": {
                    "_target_": (
                        "hyper_parallel.models.qwen3_vl_moe.adapter.distributed.context_parallel."
                        "qwen3_vl_moe_async_ulysses_cp_wrapper"
                    )
                },
            },
        },
        {
            "match": "model.language_model.layers.*.mlp.forward",
            "when": "ep",
            "region_dispatch": False,
            "replace": {
                "kind": "method",
                "implementation": {
                    "_target_": (
                        "hyper_parallel.models.qwen3_vl_moe.adapter.distributed.expert_parallel."
                        "qwen3_vl_moe_ep_compute_fn"
                    ),
                    "use_grouped_gemm": True,
                },
            },
        },
    ]


def _get_qwen4_moe_parallel_plan(hp_args: Any) -> ParallelPlan:
    if hp_args.ep_size <= 1:
        return []

    expert_match = "model.language_model.layers.*.mlp.experts"
    for override in hp_args.plan_overrides or ():
        matches = override.get("match")
        replace = override.get("replace") or {}
        if (
            override.get("when") is None
            and replace.get("kind") == "module"
            and (matches == expert_match or isinstance(matches, list) and expert_match in matches)
        ):
            return []

    return [
        {
            "match": expert_match,
            "replace": {
                "kind": "module",
                "implementation": {"_target_": "hyper_parallel.components.modules.GroupedExperts"},
            },
        }
    ]


MODEL_PARALLEL_PLAN_REGISTRY: dict[str, ParallelPlanProvider] = {
    "qwen3_moe": _get_qwen3_moe_parallel_plan,
    "qwen3_vl_moe": _get_qwen3_vl_moe_parallel_plan,
    "qwen4_moe": _get_qwen4_moe_parallel_plan,
}


def _get_qwen4_moe_sharding_layouts(*, model: nn.Module, context):
    """Use feature-parallel PLE and replicate other native computations across TP."""
    use_tp = context.axis_sizes.get(TP, 1) > 1
    use_ep = context.axis_sizes.get(EP, 1) > 1
    layouts: dict[str, ModuleShardingSpec] = {}
    found_ple = False
    for fqn, module in model.named_modules():
        # Let the routed expert family and its parent keep their existing EP contract.
        if use_ep and "mlp" in fqn.split(".") and not fqn.startswith("model.visual."):
            continue
        if context.loss_parallel and fqn == "lm_head":
            continue
        if use_tp and fqn.endswith(".ple.ple_embedding.ngram_embedding"):
            if not isinstance(module, nn.Embedding):
                raise TypeError(f"Qwen4 PLE target {fqn!r} must be torch.nn.Embedding")
            found_ple = True
            layouts[fqn] = ModuleShardingSpec(
                params={"weight": {TP: Shard(1)}},
                in_src={"input": {TP: Replicate()}},
                in_dst={"input": {TP: Replicate()}},
                out_src={TP: Shard(-1)},
                out_dst={TP: Replicate()},
            )
        else:
            params = {name: {TP: Replicate()} for name, _ in module.named_parameters(recurse=False)}
            if params:
                layouts[fqn] = ModuleShardingSpec(params=params, in_src={}, in_dst={}, is_boundary=False)
    if use_tp and not found_ple:
        raise ValueError("Qwen4 TP requires a PLE ngram_embedding module")
    return layouts


_MODEL_LAYOUTS = {
    "qwen4_moe": ModelAdapterSpec(
        architecture="Qwen4MoeForConditionalGeneration",
        model_type="qwen4_moe",
        sharding=_get_qwen4_moe_sharding_layouts,
    ),
    "qwen4_moe_text": ModelAdapterSpec(
        architecture="Qwen4MoeForCausalLM",
        model_type="qwen4_moe_text",
        sharding=_get_qwen4_moe_sharding_layouts,
    ),
}


def get_cp_input_preparer(model, cp_mesh) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Select the batch preparation required by the current model's CP path."""
    if any(getattr(module, "_hp_cp_shards_inputs", False) for module in model.modules()):
        return partial(pad_inputs_for_model_cp, cp_mesh=cp_mesh)

    return partial(
        shard_inputs_for_cp,
        cp_mesh=cp_mesh,
        prepare_4d_attention_mask=getattr(model.config, "model_type", None) == "qwen3_moe",
    )


def apply_model_parallel_plan(hp_args: Any, model_type: str | None) -> None:
    """Prepend LlamaFactory defaults while preserving explicit user overrides."""
    provider = MODEL_PARALLEL_PLAN_REGISTRY.get(model_type or "")
    if provider is None:
        return

    hp_args.plan_overrides = [*provider(hp_args), *(hp_args.plan_overrides or [])]


def build_model_distributed_setup(hp_args: Any, model_type: str | None) -> Any:
    """Build the model plan while leaving family-owned attention free of fallback CP hooks."""
    user_overrides = hp_args.plan_overrides or []
    apply_model_parallel_plan(hp_args, model_type)
    setup = hp_args.build_distributed_setup()
    if model_type != "qwen3_moe" or hp_args.cp_size == 1:
        return setup

    explicit_attention_hook = any(
        entry.get("match") in ("*.self_attn", "*.self_attn.forward")
        and ((entry.get("replace") or {}).get("kind") == "method" or entry.get("region_dispatch") is not None)
        for entry in user_overrides
    )
    spec = setup.plan_overrides.get("*.self_attn")
    if not explicit_attention_hook and spec is not None and spec.inner_wrapper is not None:
        if spec.inner_wrapper.callable is sdpa_hf_cp_wrapper:
            # Hyper's native-attention fallback cannot wrap a family that already owns CP.
            # Keep any user layout fields and explicit hooks for the planner to validate.
            spec.inner_wrapper = None
            spec.inner_target = None
            spec.region_dispatch = None
    return setup


def get_model_layout(model: nn.Module) -> ModelAdapterSpec | None:
    """Return the optional layout for this LlamaFactory model instance."""
    return _MODEL_LAYOUTS.get(getattr(model.config, "model_type", None))


def apply_replicated_vision_plan(model: Any, setup: Any) -> None:
    """Declare Qwen3-VL-MoE vision parameters without changing explicit user overrides."""
    if getattr(model.config, "model_type", None) != "qwen3_vl_moe":
        return
    mesh = setup.mesh_context
    if mesh.cp_size == mesh.ep_size == 1:
        return

    defaults = {}
    for name, module in model.named_modules():
        if name != "model.visual" and not name.startswith("model.visual."):
            continue
        params = {
            parameter_name: {"tp": Replicate(), "cp": Replicate(), "ep": Replicate()}
            for parameter_name, _ in module.named_parameters(recurse=False)
        }
        if params:
            # Parameter-only leaves avoid overlapping ownership with vision attention/merger hooks.
            defaults[name] = ModuleShardingSpec(params=params, is_boundary=False)
    setup.plan_overrides = {**defaults, **setup.plan_overrides}
