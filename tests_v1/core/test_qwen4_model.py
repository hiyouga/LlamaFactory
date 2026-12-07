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

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from accelerate import init_empty_weights
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from transformers import AutoConfig, AutoModelForImageTextToText

from llamafactory.v1.accelerator.interface import DistributedInterface
from llamafactory.v1.config import ModelArguments, TrainingArguments
from llamafactory.v1.core.model_engine import ModelEngine
from llamafactory.v1.plugins.trainer_plugins.distributed.fsdp2 import (
    FSDP2Engine,
    get_transformer_layer_cls,
    load_checkpoint,
    save_checkpoint,
)
from llamafactory.v1.trainers.sft_trainer import SFTTrainer
from llamafactory.v1.utils.env import find_available_port
from llamafactory.v1.utils.helper import model_uses_mrope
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


@pytest.mark.parametrize("activation_checkpointing", [False, True])
@pytest.mark.parametrize("with_image", [False, True])
def test_qwen4_model_engine_training(tiny_qwen4, tmp_path, activation_checkpointing, with_image):
    tiny_qwen4.save_pretrained(tmp_path)
    # Exercise v1's real config/AutoModel selection and HF checkpoint loading on CPU.
    engine = ModelEngine.__new__(ModelEngine)
    engine.args = ModelArguments(model=str(tmp_path), flash_attn="eager", init_config={"name": "init_on_rank0"})
    engine.is_train = True
    engine._deepspeed_zero3_enabled = False
    engine.model_config = engine._init_model_config()
    model = engine._init_model()
    assert type(model).__name__ == "Qwen4MoeForConditionalGeneration"
    assert {cls.__name__ for cls in get_transformer_layer_cls(model)} == {
        "Qwen4MoeTextDecoderLayer",
        "Qwen4MoeVisionBlock",
    }
    if activation_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    model.train()
    if with_image:
        ids = torch.tensor([[1, 122, 120, 120, 120, 120, 123, 2, 3, 4]])
        inputs = {"pixel_values": torch.randn(16, 3 * 2 * 16 * 16), "image_grid_thw": torch.tensor([[1, 4, 4]])}
        inputs["mm_token_type_ids"] = (ids == 120).long()
        prompt_length = 8
    else:
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        inputs = {}
        prompt_length = 4
    labels = ids.clone()
    labels[:, :prompt_length] = -100
    expected_loss = model(input_ids=ids, labels=labels, use_cache=False, **inputs).loss.detach()
    trainer = SFTTrainer.__new__(SFTTrainer)
    trainer.model = model
    trainer.device = torch.device("cpu")
    trainer.cp_size = 1
    trainer._chunk_loss = None
    trainer._uses_mrope = model_uses_mrope(model.config)
    loss = trainer.compute_loss(
        {
            "input_ids": ids,
            "labels": labels,
            "loss_weights": (labels != -100).float(),
            "position_ids": torch.arange(1, ids.shape[1] + 1).unsqueeze(0),
            **inputs,
        }
    )
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=1e-5)
    loss.backward()
    grads = [param.grad for param in model.parameters() if param.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    if with_image:
        assert model.model.visual.patch_embed.proj.weight.grad is not None
    before = model.lm_head.weight.detach().clone()
    torch.optim.AdamW(model.parameters(), lr=1e-3).step()
    assert not torch.equal(model.lm_head.weight, before)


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


def _wrap_qwen4_nested_embedding(rank, rendezvous, config_dict):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        config = qwen4_config.Qwen4MoeConfig(**config_dict)
        with torch.device("meta"):
            model = AutoModelForImageTextToText.from_config(config, attn_implementation="eager")
        engine = FSDP2Engine.__new__(FSDP2Engine)
        engine.fsdp_mesh = init_device_mesh("cpu", (1, 2), mesh_dim_names=("mp_replicate", "mp_shard"))
        engine.rank = rank
        engine.mixed_precision = "fp32"
        engine.reduce_dtype = torch.float32
        engine.reshard_after_forward = True
        engine.offload_params = False
        engine.pin_memory = False
        model = engine.prepare_model(model)
        layer = model.model.language_model.layers[0]
        assert isinstance(model, FSDPModule)
        assert isinstance(layer, FSDPModule)
        assert isinstance(layer.ple.ple_embedding, FSDPModule)
        assert not isinstance(layer.ple.ple_embedding.ngram_embedding, FSDPModule)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Requires the CPU Gloo backend.")
def test_qwen4_fsdp2_nested_ple_embedding(tiny_qwen4, tmp_path):
    mp.spawn(
        _wrap_qwen4_nested_embedding,
        args=(str(tmp_path / "rendezvous"), tiny_qwen4.config.to_dict()),
        nprocs=2,
        join=True,
    )


def _qwen4_offload_worker(rank, port, checkpoint_dir, output_dir):
    with dist_env(rank, 2, port):
        args = TrainingArguments(dist_config={"name": "fsdp2", "offload_params": True})
        interface = DistributedInterface(args)
        try:
            config = AutoConfig.from_pretrained(checkpoint_dir)
            with init_empty_weights():
                model = AutoModelForImageTextToText.from_config(config, attn_implementation="eager")
            model._init_mode = "init_on_meta"
            model = FSDP2Engine(args.dist_config, bf16=True).shard_model(model)
            assert all(param.device.type == "cpu" for param in model.parameters())
            assert model.model.language_model.layers[0].ple.ple_embedding.layer_multipliers.device.type == "cuda"
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            model.train()
            ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=interface.current_device)
            loss = model(input_ids=ids, labels=ids, use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
            grads = [param.grad for param in model.parameters() if param.grad is not None]
            total_norm = torch.nn.utils.get_total_norm(grads).full_tensor()
            expected_norm = torch.nn.utils.get_total_norm([grad.full_tensor() for grad in grads])
            torch.testing.assert_close(total_norm, expected_norm)
            assert torch.isfinite(total_norm) and total_norm > 0
            torch.nn.utils.clip_grads_with_norm_(model.parameters(), 1.0, total_norm)
            before = model.lm_head.weight.to_local().detach().clone()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            saved = model.lm_head.weight.to_local().detach().clone()
            assert not torch.equal(before, saved)
            save_checkpoint(model, optimizer, output_dir)
            with torch.no_grad():
                model.lm_head.weight.to_local().zero_()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            load_checkpoint(model, optimizer, output_dir)
            torch.testing.assert_close(model.lm_head.weight.to_local(), saved, rtol=0, atol=0)
            assert model.model.visual.patch_embed.proj.weight not in optimizer.state
        finally:
            interface.destroy()


@pytest.mark.runs_on(["cuda"])
@pytest.mark.require_distributed(2)
def test_qwen4_fsdp2_cpu_offload(tiny_qwen4, tmp_path):
    tiny_qwen4.save_pretrained(tmp_path / "model")
    mp.spawn(
        _qwen4_offload_worker,
        args=(find_available_port(), str(tmp_path / "model"), str(tmp_path / "checkpoint")),
        nprocs=2,
        join=True,
    )
