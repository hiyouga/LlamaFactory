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

import copy
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from transformers import AutoModelForImageTextToText

from llamafactory.v1.accelerator import helper
from llamafactory.v1.accelerator.interface import DistributedInterface
from llamafactory.v1.config import ModelArguments, TrainingArguments
from llamafactory.v1.core.model_engine import ModelEngine
from llamafactory.v1.models.qwen4 import context_parallel, distributed
from llamafactory.v1.plugins.model_plugins.chunk_loss import ChunkLoss
from llamafactory.v1.plugins.model_plugins.kernels.interface import apply_kernels
from llamafactory.v1.plugins.model_plugins.parallelization import sequence_parallel
from llamafactory.v1.plugins.trainer_plugins.distributed import fsdp2
from llamafactory.v1.plugins.trainer_plugins.distributed.fsdp2 import FSDP2Engine
from llamafactory.v1.plugins.trainer_plugins.distributed.interface import DistributedPlugin
from llamafactory.v1.trainers.sft_trainer import SFTTrainer
from llamafactory.v1.utils.constants import IGNORE_INDEX
from llamafactory.v1.utils.env import find_available_port
from llamafactory.v1.utils.pytest import dist_env


qwen4_config = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")


@pytest.fixture
def tiny_qwen4():
    torch.manual_seed(42)
    config = qwen4_config.Qwen4MoeConfig(
        text_config={
            "vocab_size": 128,
            "eos_token_id": 0,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "num_experts": 11,  # Include double-digit indices to exercise natural sorting.
            "num_experts_per_tok": 2,
            "hc_count": 2,
            "hc_lowrank": 8,
            "indexer_n_heads": 2,
            "indexer_head_dim": 8,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "ple_layer_ids": [1],
            "ple_embed_dim": 32,
            "ngram_vocab_size_base": 32,
            "heads_per_ngram": 2,
            "make_ngram_vocab_size_divisible_by": 8,
            "split_ngram_parts": 2,
            "num_mtp_layers": 0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [1, 1, 2],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    return AutoModelForImageTextToText.from_config(config, attn_implementation="eager")


@pytest.mark.parametrize("checkpoint_format", ["safetensors", "bin"])
def test_qwen4_fsdp2_checkpoint_tensors(tiny_qwen4, tmp_path, checkpoint_format):
    expected = tiny_qwen4.state_dict()
    checkpoint = {}
    # Reproduce official per-expert weights and sharded PLE n-gram embeddings.
    for name, value in expected.items():
        if name.endswith("experts.gate_up_proj"):
            prefix = name.removesuffix("gate_up_proj")
            for i, expert in enumerate(value):
                gate, up = expert.chunk(2, dim=0)
                checkpoint[f"{prefix}{i}.gate_proj.weight"] = gate.clone()
                checkpoint[f"{prefix}{i}.up_proj.weight"] = up.clone()
        elif name.endswith("experts.down_proj"):
            prefix = name.removesuffix("down_proj")
            for i, expert in enumerate(value):
                checkpoint[f"{prefix}{i}.down_proj.weight"] = expert.clone()
        elif name.endswith("ngram_embedding.weight"):
            prefix = name.removesuffix("weight")
            for i, shard in enumerate(value.chunk(2, dim=0)):
                checkpoint[f"{prefix}shard_{i}.weight"] = shard.clone()
        else:
            checkpoint[name] = value.clone()
    if checkpoint_format == "safetensors":
        # Split experts across files to exercise deferred conversion across checkpoint shards.
        items = list(checkpoint.items())
        save_file(dict(items[::2]), str(tmp_path / "model-00001.safetensors"))
        save_file(dict(items[1::2]), str(tmp_path / "model-00002.safetensors"))
    else:
        torch.save(checkpoint, tmp_path / "pytorch_model.bin")

    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(tiny_qwen4.config, attn_implementation="eager")
    model.to_empty(device="cpu")
    engine = FSDP2Engine.__new__(FSDP2Engine)
    engine.rank = 0
    engine._load_weights_from_hf_checkpoint(model, str(tmp_path))
    actual = model.state_dict()
    # Includes the persistent PLE hash buffers as well as every language/vision parameter.
    for name, value in expected.items():
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}")


def _wrap_qwen4_ple(rank, path, config_dict):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, store=dist.FileStore(path, 2), timeout=timedelta(seconds=90)
    )
    try:
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(qwen4_config.Qwen4MoeConfig(**config_dict))
        engine = FSDP2Engine.__new__(FSDP2Engine)
        engine.fsdp_mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        engine.rank = rank
        engine.mixed_precision = "fp32"
        engine.reshard_after_forward = True
        engine.offload_params = False
        engine.prepare_model(model)
        embedding = model.model.language_model.layers[0].ple.ple_embedding
        assert isinstance(embedding, FSDPModule)
        assert type(embedding.ngram_embedding) is torch.nn.Embedding
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo.")
def test_qwen4_fsdp2_shards_ple_at_lookup_owner(tiny_qwen4, tmp_path):
    mp.spawn(_wrap_qwen4_ple, args=(str(tmp_path / "qwen4-ple"), tiny_qwen4.config.to_dict()), nprocs=2, join=True)


_PLE_TABLE = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"


@pytest.mark.parametrize("length", [7, 8, 12])
@pytest.mark.parametrize("supervision", ["uniform", "weighted", "empty"])
def test_qwen4_turbo_kernels_match_reference(tiny_qwen4, length, supervision):
    module = pytest.importorskip("fsdp_turbo.models.qwen.qwen4_moe")
    config = tiny_qwen4.config
    config.text_config.indexer_budget = 8
    model = module.Qwen4MoeForConditionalGeneration._from_config(config, attn_implementation="sdpa")
    fast = apply_kernels(copy.deepcopy(model), {"name": "qwen4_fsdpturbo"})
    assert not hasattr(model, "_fsdpturbo_prefetch")
    ids = torch.randint(1, 110, (2, length))
    mask = torch.ones_like(ids)
    mask[0, -2:] = 0
    mask[1, :2] = 0
    inputs = {"input_ids": ids, "attention_mask": mask, "use_cache": False}
    labels = ids.masked_fill(mask == 0, IGNORE_INDEX)
    labels[:, :3] = IGNORE_INDEX
    weights = (labels != IGNORE_INDEX).float()
    if supervision == "weighted":
        weights[0] *= 0.25
    elif supervision == "empty":
        labels.fill_(IGNORE_INDEX)
        weights.zero_()

    losses = []
    for candidate in (model, fast):
        loss = ChunkLoss(candidate, chunk_size=3)(candidate, inputs, labels, weights)
        loss.backward()
        losses.append(loss.detach())
    torch.testing.assert_close(*losses)
    for (name, expected), (_, actual) in zip(model.named_parameters(), fast.named_parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, msg=lambda msg: f"{name}: {msg}")


def test_qwen4_turbo_kernels_require_native_model(tiny_qwen4):
    pytest.importorskip("fsdp_turbo.models.qwen.qwen4_moe")
    with pytest.raises(ValueError, match="native FSDPTurbo Qwen4"):
        apply_kernels(tiny_qwen4, {"name": "qwen4_fsdpturbo"})
    assert not hasattr(tiny_qwen4.lm_head, "_v1_chunk_loss")


def test_qwen4_native_ulysses(tiny_qwen4):
    pytest.importorskip("fsdp_turbo.models.qwen.qwen4_moe")
    interface = SimpleNamespace(current_device=SimpleNamespace(type="npu"))
    args = SimpleNamespace(cp_size=2, cp_mode="ulysses", bf16=True)
    with (
        patch.object(distributed, "DistributedInterface", return_value=interface),
        patch.object(distributed, "find_spec", return_value=True),
        torch.device("meta"),
    ):
        cls = distributed.get_fsdpturbo_model_class(tiny_qwen4.config, args)
        model = cls._from_config(tiny_qwen4.config, attn_implementation="sdpa")
    group = SimpleNamespace(size=lambda: 2)
    with patch.object(
        sequence_parallel, "DistributedInterface", return_value=SimpleNamespace(get_group=lambda _: group)
    ):
        sequence_parallel.SequenceParallelModelPlugin("ulysses")(model, 2)
    linear, indexed = model.model.language_model.layers
    assert linear.linear_attn.ulysses_group is indexed.self_attn.ulysses_group is group
    assert linear.linear_attn.gdn_implementation == "ascendc"
    assert indexed.self_attn.config.qsa_implementation == "flash_attention_2"


def _check_host_vp(rank, port, root, frozen):
    torch.set_num_threads(1)
    args = TrainingArguments(
        bf16=True,
        learning_rate=1e-3,
        dist_config={"name": "fsdpturbo", "host_vp_size": 2, "freeze_host_vocab": frozen, "pure_bf16": True},
    )
    plugin = DistributedPlugin("fsdpturbo")

    def build():
        model_args = ModelArguments(
            model=str(root),
            init_config={"name": "init_on_meta"},
            flash_attn="sdpa",
            kernel_config={"name": "qwen4_fsdpturbo"} if not frozen else None,
        )
        with patch.object(ModelEngine, "_init_processor", return_value=None):
            model = ModelEngine(model_args, is_train=True, training_args=args).model
        assert type(model).__module__.startswith("fsdp_turbo.models.qwen.qwen4_moe")
        trainer = SFTTrainer.__new__(SFTTrainer)
        trainer.args = args
        trainer.model = plugin.shard_model(model, args.dist_config, bf16=True)
        trainer._init_optimizer()
        return trainer.model, trainer.optimizer

    def step(model, optimizer):
        ids = torch.randint(1, 110, (1, 36), generator=torch.Generator().manual_seed(123 + rank))
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
        torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:]).backward()
        plugin.synchronize_gradients(model)
        assert 0 < plugin.clip_grad_norm(model, 0.5) < 1e4
        optimizer.step()
        optimizer.zero_grad()

    with (
        dist_env(local_rank=rank, world_size=2, master_port=port),
        patch.object(helper, "get_current_accelerator", return_value=torch.device("cpu")),
        patch.object(fsdp2, "get_current_accelerator", return_value=torch.device("cpu")),
    ):
        interface = DistributedInterface(args)
        try:
            model, optimizer = build()
            weight = model.get_submodule(_PLE_TABLE).weight
            local = weight.detach().to_local()
            assert local.device.type == "cpu" and local.size(0) == 84
            assert local.dtype == (torch.bfloat16 if frozen else torch.float32)
            assert weight.requires_grad != frozen
            assert (f"{_PLE_TABLE}.weight" in model.state_dict()) != frozen
            before = local.clone()
            step(model, optimizer)
            assert torch.equal(before, local) == frozen
            checkpoint = str(root / "dcp")
            plugin.save_checkpoint(model, optimizer, checkpoint)
            step(model, optimizer)
            resumed, optimizer = build()
            plugin.load_checkpoint(resumed, optimizer, checkpoint)
            step(resumed, optimizer)
            for name in (_PLE_TABLE, "lm_head"):
                torch.testing.assert_close(
                    resumed.get_submodule(name).weight.to_local(), model.get_submodule(name).weight.to_local()
                )
            plugin.save_model(resumed, str(root / "hf"), resumed.config)
            expected = weight.detach().full_tensor()
            if rank == 0:
                exported = AutoModelForImageTextToText.from_pretrained(root / "hf", dtype="auto")
                torch.testing.assert_close(
                    exported.get_submodule(_PLE_TABLE).weight, expected.bfloat16(), rtol=0, atol=0
                )
        finally:
            interface.destroy()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo.")
@pytest.mark.parametrize("frozen", [True, False])
def test_qwen4_host_vp(tiny_qwen4, tmp_path, frozen):
    pytest.importorskip("fsdp_turbo.distributed.vocab_parallel")
    tiny_qwen4.config.save_pretrained(tmp_path)
    state = tiny_qwen4.bfloat16().state_dict()
    weight = state.pop(f"{_PLE_TABLE}.weight")
    index = dict.fromkeys(state, "model.safetensors")
    save_file(state, tmp_path / "model.safetensors")
    # Neither the file order nor the original shard boundaries match VP ownership.
    parts = weight.split([39, 55, 74])
    for i in (2, 0, 1):
        key = f"{_PLE_TABLE}.shard_{i}.weight"
        index[key] = f"part-{2 - i}.safetensors"
        save_file({key: parts[i]}, tmp_path / index[key])
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    mp.spawn(_check_host_vp, args=(find_available_port(), tmp_path, frozen), nprocs=2, join=True)


def _compare_qwen4_cp(rank, path, config_dict, state_dict, native):
    torch.set_num_threads(2)
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, store=dist.FileStore(path, 2), timeout=timedelta(seconds=90)
    )
    mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("cp",))
    interface = SimpleNamespace(
        current_device=torch.device("cpu"), get_device_mesh=lambda dim: mesh, get_group=lambda dim: mesh.get_group()
    )
    context_parallel.DistributedInterface = lambda: interface
    sequence_parallel.DistributedInterface = lambda: interface
    try:
        model = AutoModelForImageTextToText.from_config(
            qwen4_config.Qwen4MoeConfig(**config_dict), attn_implementation="sdpa"
        )
        model.load_state_dict(state_dict)
        if native:
            from fsdp_turbo.models.utils import get_model_by_name

            local_model = get_model_by_name("qwen4_moe")._from_config(
                copy.deepcopy(model.config), attn_implementation="sdpa"
            )
            local_model.load_state_dict(state_dict)
        else:
            local_model = copy.deepcopy(model)
        generator = torch.Generator().manual_seed(42)
        ids = torch.randint(1, 110, (1, 280), generator=generator)
        ids[0, 138] = 0  # EOS close to the CP split exercises the PLE halo.
        mask = torch.arange(280)[None, :] < 267
        reference = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        denominator = mask.sum() * reference.shape[-1]
        (reference.square().mul(mask.unsqueeze(-1)).sum() / denominator).backward()

        sequence_parallel.SequenceParallelModelPlugin("qwen4_kv")(local_model, 2)
        local = local_model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        parts = [torch.empty_like(local) for _ in range(2)]
        dist.all_gather(parts, local.detach())
        torch.testing.assert_close(torch.cat(parts, dim=1)[mask], reference.detach()[mask], rtol=5e-4, atol=5e-5)

        local_mask = mask.chunk(2, dim=1)[rank].unsqueeze(-1)
        (local.square().mul(local_mask).sum() / denominator).backward()
        for (name, expected), (_, actual) in zip(
            model.named_parameters(), local_model.named_parameters(), strict=True
        ):
            if expected.grad is None:
                assert actual.grad is None, name
                continue
            assert actual.grad is not None, name
            dist.all_reduce(actual.grad)
            torch.testing.assert_close(actual.grad, expected.grad, rtol=1e-3, atol=1e-6, msg=lambda e: f"{name}: {e}")

        # Even length alone does not align the QSA blocks on both CP ranks.
        length = ids.shape[-1] - 2
        labels = ids[:, :length].masked_fill(~mask[:, :length], IGNORE_INDEX)
        batch = {
            "input_ids": ids[:, :length],
            "attention_mask": mask[:, :length],
            "position_ids": 2 * torch.arange(length)[None, :],
            "labels": labels,
            "loss_weights": (labels != IGNORE_INDEX).float(),
        }
        local_model.config.use_cache = False
        local_model.config.get_text_config().use_cache = False
        with torch.no_grad():
            loss = sequence_parallel.SequenceParallelLossPlugin("sequence_parallel_loss")(local_model, batch)
            expected_loss = torch.nn.functional.cross_entropy(reference[0, : length - 1], labels[0, 1:])
        torch.testing.assert_close(loss, expected_loss, rtol=5e-4, atol=5e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires Gloo.")
@pytest.mark.parametrize("native", [False, True])
def test_qwen4_cp_preserves_valid_outputs_and_gradients(tiny_qwen4, tmp_path, native):
    pytest.importorskip("fsdp_turbo.ops.qsa")
    mp.spawn(
        _compare_qwen4_cp,
        args=(str(tmp_path / "qwen4-cp"), tiny_qwen4.config.to_dict(), tiny_qwen4.state_dict(), native),
        nprocs=2,
        join=True,
    )
