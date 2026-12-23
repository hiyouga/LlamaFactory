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

"""Host vocabulary parallelism at the v1 FSDP2 initialization boundary."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch.distributed.device_mesh import init_device_mesh

from .....models import get_model_adapter


def create_host_vocab_optimizer(model, args):
    """Use FSDPTurbo's optimizer factory to route trainable rows to SparseAdam."""
    from fsdp_turbo.fsdp_turbo_config import OptimizerConfig
    from fsdp_turbo.training.factories.optimizer_factory import create_optimizer

    options = dict(args.optim_config or {})
    name = options.pop("name", "AdamW")
    options["lr"] = args.learning_rate
    return create_optimizer(model, config=OptimizerConfig(optimizer_type=name, **options))


@torch.no_grad()
def prepare_host_vocab(model, engine) -> set[str]:
    """Load owner-local rows and return the original keys consumed by VP."""
    from fsdp_turbo.distributed.vocab_parallel import vocab_fully_shard_modules, vocab_parallelize_modules
    from fsdp_turbo.distributed.vocab_parallel.frozen import _collective_io, _index_checkpoint, _load_frozen_tables
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig

    vp_size = engine.dist_config["host_vp_size"]
    freeze = engine.dist_config["freeze_host_vocab"]
    if engine.world_size % vp_size or (vp_size == 1 and not freeze):
        raise ValueError("host_vp_size must divide world size and be greater than one for trainable tables.")
    if getattr(model, "_init_mode", None) != "init_on_meta":
        raise ValueError("Host VP requires init_config.name: init_on_meta.")

    adapter = get_model_adapter(model.config.model_type)
    get_modules = getattr(adapter, "get_host_vocab_modules", None)
    names = get_modules(model) if get_modules else []
    if not names:
        raise ValueError(f"No Host VP embeddings found for {model.config.model_type}.")
    tables = [model.get_submodule(name) for name in names]
    directory = Path(engine._resolve_hf_checkpoint_dir(model.config.name_or_path))
    # Use the backend's indexed shard reader without loading the rest of the model
    # on rank zero. v1 already streams ordinary tensors into FSDP and EP shards.
    with _collective_io("vocabulary index"):
        _, parts = _index_checkpoint(directory, set(names))
        for name, table in zip(names, tables, strict=True):
            if not freeze and not table.weight.requires_grad:
                raise ValueError("Trainable Host VP requires a trainable embedding.")
            table._vp_frozen_parts = parts[name]
            if freeze:
                shape = table.weight.shape
                del table.weight
                table.weight = torch.empty(shape, dtype=torch.bfloat16, device="meta")
            else:
                # Match the FP32 sparse gradients. Mixed-dtype CPU SparseAdam
                # can promote entire dense shards on every active-row update.
                table.float()

    mesh = init_device_mesh(
        engine.dist_interface.current_device.type,
        (engine.world_size // vp_size, 1, vp_size),
        mesh_dim_names=("vdp", "vfsdp", "vp"),
    )
    plan = VPPlanConfig(
        apply_modules=names,
        host_by_cpu=True,
        freeze=freeze,
        prefetch=True,
        # Ascend integer argsort falls back to AI CPU. Coalesce on the row owner instead.
        device_merge=engine.dist_interface.current_device.type != "npu",
        # Older PyTorch builds lack the generic stream API used for asynchronous D2H.
        async_offload=hasattr(torch.accelerator, "Stream") and hasattr(torch.accelerator, "stream"),
        gradient_divide_factor=float(engine.world_size),
    )
    vocab_parallelize_modules(model, mesh["vp"], plan)
    if not freeze:
        _load_frozen_tables(tables)
        for table in tables:
            del table._vp_frozen_parts
    policy = FSDPPlanConfig(param_dtype=engine.mixed_precision)
    vocab_fully_shard_modules(model, mesh["vfsdp"], plan, policy)
    return {key for entries in parts.values() for _, key in entries}


@contextmanager
def preserve_host_weights(model):
    """Keep already loaded CPU parameters out of recursive to_empty()."""
    tables = getattr(model, "_vocab_embeddings", ())
    weights = [(module, module.weight) for module in tables if isinstance(module.weight, torch.nn.Parameter)]
    try:
        for module, _ in weights:
            del module.weight
        yield
    finally:
        for module, weight in weights:
            module.register_parameter("weight", weight)


def export_host_vocab(model, state_dict) -> None:
    """Keep the original BF16 table format in HF exports. DCP retains FP32 master rows."""
    from fsdp_turbo.distributed.vocab_parallel.frozen import _iter_frozen_weights

    state_dict.update(_iter_frozen_weights(model))
    for name, table in model.named_modules():
        if hasattr(table, "_vp_row_grad") and table.weight.requires_grad:
            key = f"{name}.weight"
            state_dict[key] = state_dict[key].bfloat16()


def load_host_vocab_checkpoint(model, optimizer, ckpt_dir) -> None:
    """Restore the dense optimizer and any host-side moments through their DCP interfaces."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict

    options = StateDictOptions(cpu_offload=True, strict=False)
    if hasattr(optimizer, "dcp_state_dict"):
        state = optimizer.dcp_state_dict(model)
    else:
        model_state, optim_state = get_state_dict(model, optimizer, options=options)
        state = {"model": model_state, "optim": optim_state}

    dcp.load(state["model"], checkpoint_id=Path(ckpt_dir) / "model")
    # A text-only step creates no Adam slots for the vision tower. A fresh
    # optimizer's DCP template includes them, so request only initialized slots.
    reader = dcp.FileSystemReader(Path(ckpt_dir) / "optimizer")
    saved = {key[1] for key in reader.read_metadata().planner_data.values() if key[0] == "state"}
    slots = state["optim"]["state"]
    state["optim"]["state"] = {name: values for name, values in slots.items() if name in saved}
    dcp.load(state["optim"], storage_reader=reader)
    if hasattr(optimizer, "load_dcp_state_dict"):
        optimizer.load_dcp_state_dict(state, model, strict=False)
    else:
        set_state_dict(
            model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"], options=options
        )
