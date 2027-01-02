# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import nullcontext
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import pytest


if find_spec("hyper_parallel") is None:
    pytest.skip("HyperParallel is an optional dependency and is not installed.", allow_module_level=True)
else:
    import torch
    from hyper_parallel.core.optimizer import ChainedOptimizer
    from hyper_parallel.core.tensor_parallel.loss_parallel import _get_loss_parallel_mesh

    from llamafactory.train.hyper_parallel.batching import ModelParallelBatchSampler
    from llamafactory.train.hyper_parallel.loader import load_hyper_parallel_model
    from llamafactory.train.hyper_parallel.model_registry import (
        apply_model_parallel_plan,
        apply_replicated_vision_plan,
        build_model_distributed_setup,
        get_cp_input_preparer,
    )
    from llamafactory.train.hyper_parallel.trainer import (
        HyperParallelTrainer,
        _build_cp_shift_labels,
        _create_hyper_muon_optimizer,
        _enable_cp_causal_lm_loss,
    )
    from llamafactory.train.hyper_parallel.workflow import _prepare_hp_args


@pytest.mark.parametrize("state_dict_type", ["FULL_STATE_DICT", "SHARDED_STATE_DICT"])
def test_hyper_save_model_respects_fsdp_state_dict_type(tmp_path, state_dict_type):
    from torch.distributed.fsdp import StateDictType

    trainer = object.__new__(HyperParallelTrainer)
    trainer.model = object()
    trainer.processing_class = object()
    trainer.args = SimpleNamespace(output_dir=str(tmp_path / "final"))
    trainer.accelerator = SimpleNamespace(
        state=SimpleNamespace(fsdp_plugin=SimpleNamespace(state_dict_type=StateDictType[state_dict_type]))
    )
    checkpoint_dir = str(tmp_path / "checkpoint-1")

    with patch("llamafactory.train.hyper_parallel.trainer.export_to_hf_format") as export:
        trainer.save_model(checkpoint_dir, _internal_call=True)
        trainer.save_model()

    if state_dict_type == "FULL_STATE_DICT":
        assert [call.args for call in export.call_args_list] == [
            (trainer.model, trainer.processing_class, checkpoint_dir),
            (trainer.model, trainer.processing_class, trainer.args.output_dir),
        ]
    else:
        export.assert_not_called()


def test_load_best_model_uses_hyper_checkpoint():
    trainer = object.__new__(HyperParallelTrainer)
    trainer.model = object()
    trainer.state = SimpleNamespace(best_model_checkpoint="checkpoint-10")
    with (
        patch("llamafactory.train.hyper_parallel.trainer.load_hsdp_model", return_value=True) as load,
        patch("llamafactory.train.hyper_parallel.trainer.CustomSeq2SeqTrainer._load_best_model") as fallback,
    ):
        trainer._load_best_model()
        load.assert_called_once_with(trainer.model, "checkpoint-10")
        fallback.assert_not_called()
        load.return_value = False
        trainer._load_best_model()
        fallback.assert_called_once_with()


def test_gather_tp_metrics_ignores_repeated_ranks_and_last_batch_padding():
    trainer = object.__new__(HyperParallelTrainer)
    trainer._tp_size = 2
    trainer.args = SimpleNamespace(eval_batch_size=2, dataloader_drop_last=False)
    trainer.accelerator = SimpleNamespace(
        gather=lambda values: torch.tensor([0, 1, 0, 1, 2, 0, 2, 0]),
        gradient_state=SimpleNamespace(end_of_dataloader=True),
    )
    torch.testing.assert_close(trainer._gather_tp_metrics(None, num_examples=3), torch.arange(3))


def test_create_hyper_muon_optimizer_preserves_llamafactory_parameter_split():
    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(8, 4)
            self.proj = torch.nn.Linear(4, 4)
            self.norm = torch.nn.LayerNorm(4)
            self.lm_head = torch.nn.Linear(4, 8, bias=False)

    model = _Model()
    training_args = SimpleNamespace(
        learning_rate=3.0e-4,
        weight_decay=0.1,
        adam_beta1=0.8,
        adam_beta2=0.95,
        adam_epsilon=1.0e-8,
    )
    expected_optimizer = ChainedOptimizer(
        model,
        {"adamw": torch.optim.AdamW(model.parameters(), lr=training_args.learning_rate)},
    )

    with patch(
        "llamafactory.train.hyper_parallel.trainer.get_hyper_optimizer",
        return_value=expected_optimizer,
    ) as get_optimizer:
        optimizer = _create_hyper_muon_optimizer(model, training_args)

    assert isinstance(optimizer, torch.optim.Optimizer)
    assert optimizer.optimizer is expected_optimizer
    call_kwargs = get_optimizer.call_args.kwargs
    assert call_kwargs["muon_params"][0]["params"] == [model.proj.weight]
    assert set(call_kwargs["adamw_params"][0]["params"]) == {
        model.embed_tokens.weight,
        model.proj.bias,
        model.norm.weight,
        model.norm.bias,
        model.lm_head.weight,
    }
    assert call_kwargs["muon_kwargs"] == {"muon_lr": 3.0e-4, "muon_weight_decay": 0.1}
    assert call_kwargs["adamw_kwargs"] == {
        "adamw_lr": 3.0e-4,
        "adamw_weight_decay": 0.1,
        "adamw_betas": (0.8, 0.95),
        "adamw_eps": 1.0e-8,
    }
    optimizer.param_groups[0]["lr"] = 1.0e-4
    assert expected_optimizer.chained_optimizers[0].param_groups[0]["lr"] == 1.0e-4


def test_cp_batch_adapter_keeps_global_mask_and_generates_local_positions():
    class _CPMesh:
        @staticmethod
        def size():
            return 2

        @staticmethod
        def get_local_rank():
            return 1

    inputs = {
        "input_ids": torch.arange(8).unsqueeze(0),
        "labels": torch.arange(8).unsqueeze(0),
        "attention_mask": torch.ones(1, 8, dtype=torch.long),
    }

    model = SimpleNamespace(config=SimpleNamespace(model_type="llama"), modules=lambda: [])
    sharded = get_cp_input_preparer(model, _CPMesh())(inputs)

    torch.testing.assert_close(sharded["input_ids"], torch.arange(4, 8).unsqueeze(0))
    torch.testing.assert_close(sharded["labels"], inputs["labels"])
    torch.testing.assert_close(sharded["position_ids"], torch.arange(4, 8).unsqueeze(0))
    torch.testing.assert_close(sharded["attention_mask"], inputs["attention_mask"])
    assert "attention_mask_kind" not in sharded

    model.config.model_type = "qwen3_moe"
    broadcast = get_cp_input_preparer(model, _CPMesh())(inputs)
    torch.testing.assert_close(broadcast["attention_mask"], inputs["attention_mask"].bool()[:, None, None, :])
    assert broadcast["attention_mask_kind"] == "padding"

    visibility = {"input_ids": inputs["input_ids"], "attention_mask": broadcast["attention_mask"]}
    sharded_visibility = get_cp_input_preparer(model, _CPMesh())(visibility)
    torch.testing.assert_close(sharded_visibility["attention_mask"], visibility["attention_mask"])
    assert "attention_mask_kind" not in sharded_visibility


def test_cp_shift_labels_preserve_cross_rank_causal_boundary():
    labels = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])

    rank0_labels = _build_cp_shift_labels(labels, local_seq_len=4, cp_rank=0, ignore_index=-100)
    rank1_labels = _build_cp_shift_labels(labels, local_seq_len=4, cp_rank=1, ignore_index=-100)

    torch.testing.assert_close(rank0_labels, torch.tensor([[11, 12, 13, 14]]))
    torch.testing.assert_close(rank1_labels, torch.tensor([[15, 16, 17, -100]]))


class _FakeCPMesh:
    def __init__(self, cp_size: int, rank: int = 0):
        self._size = cp_size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank

    def get_group(self):
        return None


@pytest.mark.parametrize("model_type", ["llama", "qwen3_moe"])
@pytest.mark.parametrize("seq_len,cp_size", [(6, 2), (5, 2), (7, 4), (2, 2)])
def test_cp_batch_adapter_pads_global_labels_and_masks(model_type, seq_len, cp_size):
    batch_size = 2
    pad_len = (-seq_len) % (cp_size * 2)
    padded_len = seq_len + pad_len
    local_seq_len = padded_len // cp_size

    input_ids = torch.arange(batch_size * seq_len).reshape(batch_size, seq_len)
    labels = input_ids.clone()
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    orig_labels = labels.clone()
    model_stub = SimpleNamespace(config=SimpleNamespace(model_type=model_type), modules=lambda: [])

    for rank in range(cp_size):
        inputs = {
            "input_ids": input_ids.clone(),
            "labels": labels.clone(),
            "attention_mask": attention_mask.clone(),
        }
        sharded = get_cp_input_preparer(model_stub, _FakeCPMesh(cp_size, rank))(inputs)
        assert sharded["input_ids"].shape == (batch_size, local_seq_len)
        assert sharded["labels"].shape == (batch_size, padded_len)
        torch.testing.assert_close(sharded["labels"][:, :seq_len], orig_labels)
        torch.testing.assert_close(
            sharded["labels"][:, seq_len:],
            torch.full((batch_size, pad_len), -100, dtype=labels.dtype),
        )
        torch.testing.assert_close(inputs["labels"], orig_labels)

        if model_type == "qwen3_moe":
            assert sharded["attention_mask"].shape == (batch_size, 1, 1, padded_len)
            assert sharded["attention_mask"].dtype == torch.bool
            assert sharded["attention_mask"][:, :, :, :seq_len].all()
            assert not sharded["attention_mask"][:, :, :, seq_len:].any()
            assert sharded["attention_mask_kind"] == "padding"
        else:
            assert sharded["attention_mask"].shape == (batch_size, padded_len)
            torch.testing.assert_close(sharded["attention_mask"][:, :seq_len], attention_mask)
            torch.testing.assert_close(
                sharded["attention_mask"][:, seq_len:], torch.zeros(batch_size, pad_len, dtype=torch.long)
            )
            assert "attention_mask_kind" not in sharded

    if model_type == "qwen3_moe":
        no_mask = get_cp_input_preparer(model_stub, _FakeCPMesh(cp_size, 0))(
            {"input_ids": input_ids.clone(), "labels": labels.clone()}
        )
        assert no_mask["attention_mask"].shape == (batch_size, 1, 1, padded_len)
        assert not no_mask["attention_mask"][:, :, :, seq_len:].any()
        assert no_mask["labels"].shape == (batch_size, padded_len)


@pytest.mark.parametrize("use_explicit_items", [False, True])
@pytest.mark.parametrize("seq_len,cp_size", [(6, 2), (5, 2), (7, 4), (2, 2), (1, 2)])
def test_cp_loss_matches_unsharded_causal_lm_loss_when_padded(seq_len, cp_size, use_explicit_items):
    from transformers.loss.loss_utils import ForCausalLMLoss

    gen = torch.Generator().manual_seed(42 + seq_len * 10 + cp_size)
    batch_size = 2
    vocab_size = 16
    pad_len = (-seq_len) % (cp_size * 2)
    padded_len = seq_len + pad_len
    local_seq_len = padded_len // cp_size

    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len), generator=gen)
    if seq_len >= 3:
        labels[0, :2] = -100  # prompt tokens masked with IGNORE_INDEX
    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

    # Full logits across padded length; unsharded reference sees only real [:seq_len] tokens.
    base_logits = torch.randn(batch_size, padded_len, vocab_size, generator=gen)
    ref_logits = base_logits[:, :seq_len, :].clone().requires_grad_(True)
    ref_loss = ForCausalLMLoss(logits=ref_logits, labels=labels, vocab_size=vocab_size)
    if torch.isnan(ref_loss):
        # All shifted labels ignored (seq_len == 1): CP loss clamps denominator to 1 -> 0.0.
        expected_loss = torch.tensor(0.0)
        expected_grad = torch.zeros_like(ref_logits)
    else:
        ref_loss.backward()
        expected_loss = ref_loss.detach()
        expected_grad = ref_logits.grad.detach()

    num_items = int((labels[:, 1:] != -100).sum().item())
    model_stub = SimpleNamespace(config=SimpleNamespace(model_type="llama"), modules=lambda: [])
    sharded_per_rank = [
        (
            _FakeCPMesh(cp_size, rank),
            get_cp_input_preparer(model_stub, _FakeCPMesh(cp_size, rank))(
                {"input_ids": input_ids.clone(), "labels": labels.clone(), "attention_mask": attention_mask.clone()}
            ),
        )
        for rank in range(cp_size)
    ]

    # Pass 1 (all_reduce path only): collect the actual tensors each rank sends to dist.all_reduce.
    reduced_payloads: list[torch.Tensor] = []
    if not use_explicit_items:
        per_rank_sent: list[list[torch.Tensor]] = []
        for rank, (mesh, sharded) in enumerate(sharded_per_rank):
            loss_model = torch.nn.Module()
            loss_model.loss_function = ForCausalLMLoss
            _enable_cp_causal_lm_loss(loss_model, mesh)
            sent: list[torch.Tensor] = []

            def _record_all_reduce(tensor, group=None, _sent=sent):
                del group
                _sent.append(tensor.detach().clone())

            local_logits = base_logits[:, rank * local_seq_len : (rank + 1) * local_seq_len, :]
            with (
                torch.no_grad(),
                patch("llamafactory.train.hyper_parallel.trainer.dist.all_reduce", side_effect=_record_all_reduce),
            ):
                loss_model.loss_function(
                    logits=local_logits,
                    labels=sharded["labels"],
                    vocab_size=vocab_size,
                    num_items_in_batch=None,
                )
            assert len(sent) == 2
            per_rank_sent.append(sent)
        reduced_payloads = [sum(rank_vals[i] for rank_vals in per_rank_sent) for i in range(2)]

    # Pass 2: run real forward + backward on each rank with the exact reduced sums.
    rank_losses = []
    rank_grads = []
    for rank, (mesh, sharded) in enumerate(sharded_per_rank):
        loss_model = torch.nn.Module()
        loss_model.loss_function = ForCausalLMLoss
        _enable_cp_causal_lm_loss(loss_model, mesh)

        local_logits = (
            base_logits[:, rank * local_seq_len : (rank + 1) * local_seq_len, :].clone().requires_grad_(True)
        )
        replay_iter = iter(reduced_payloads)
        all_reduce_calls = 0

        def _replay_all_reduce(tensor, group=None):
            nonlocal all_reduce_calls
            del group
            all_reduce_calls += 1
            reduced = next(replay_iter, None)
            if reduced is None:
                raise AssertionError(f"Unexpected dist.all_reduce call #{all_reduce_calls}")
            tensor.copy_(reduced.to(dtype=tensor.dtype))

        with patch("llamafactory.train.hyper_parallel.trainer.dist.all_reduce", side_effect=_replay_all_reduce):
            loss = loss_model.loss_function(
                logits=local_logits,
                labels=sharded["labels"],
                vocab_size=vocab_size,
                num_items_in_batch=num_items if use_explicit_items else None,
            )
        assert all_reduce_calls == (0 if use_explicit_items else 2)

        # Hyper FSDP averages gradients across cp_size ranks; divide by cp_size to match mean grad.
        (loss / cp_size).backward()
        rank_losses.append(loss.detach())
        rank_grads.append(local_logits.grad.detach())

    full_grad = torch.cat(rank_grads, dim=1)
    if use_explicit_items:
        torch.testing.assert_close(sum(rank_losses) / cp_size, expected_loss, rtol=1e-5, atol=1e-5)
    else:
        for loss_r in rank_losses:
            torch.testing.assert_close(loss_r, expected_loss, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(full_grad[:, :seq_len, :], expected_grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        full_grad[:, seq_len:, :],
        torch.zeros(batch_size, pad_len, vocab_size),
        rtol=0,
        atol=0,
    )


def test_cp_preparers_do_not_pad_when_cp_size_is_one():
    mesh = _FakeCPMesh(1, 0)
    inputs = {
        "input_ids": torch.arange(5).unsqueeze(0),
        "labels": torch.arange(5).unsqueeze(0),
        "attention_mask": torch.ones(1, 5, dtype=torch.long),
    }

    text_model = SimpleNamespace(config=SimpleNamespace(model_type="llama"), modules=lambda: [])
    sharded = get_cp_input_preparer(text_model, mesh)(inputs)
    assert sharded["input_ids"].shape == (1, 5)
    assert sharded["attention_mask"].shape == (1, 5)
    assert sharded["labels"].shape == (1, 5)

    qwen3_model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_moe"), modules=lambda: [])
    qwen3_no_mask = get_cp_input_preparer(qwen3_model, mesh)(
        {"input_ids": inputs["input_ids"], "labels": inputs["labels"]}
    )
    assert qwen3_no_mask["input_ids"].shape == (1, 5)
    assert qwen3_no_mask["attention_mask"].shape == (1, 1, 1, 5)
    assert qwen3_no_mask["labels"].shape == (1, 5)

    vlm_model = SimpleNamespace(modules=lambda: [SimpleNamespace(_hp_cp_shards_inputs=True)])
    padded = get_cp_input_preparer(vlm_model, mesh)(inputs)
    assert padded["input_ids"].shape == (1, 5)
    assert padded["attention_mask"].shape == (1, 5)
    assert padded["labels"].shape == (1, 5)


def test_model_parallel_batch_sampler_repeats_each_batch_for_tp_and_cp_peers():
    sampler = torch.utils.data.SequentialSampler(range(8))
    batch_sampler = ModelParallelBatchSampler(
        sampler,
        batch_size=2,
        drop_last=False,
        repeat_factor=4,
        logical_group_size=2,
    )

    batches = list(batch_sampler)
    assert len(batches) == 16
    assert batches[:4] == [[0, 1]] * 4
    assert batches[4:8] == [[2, 3]] * 4
    assert batches[8:12] == [[4, 5]] * 4
    assert batches[12:] == [[6, 7]] * 4


def test_model_cp_padding_preserves_multimodal_fields():
    class _CPMesh:
        @staticmethod
        def size():
            return 2

    pixel_values = torch.randn(6, 12)
    image_grid_thw = torch.tensor([[1, 2, 3]])
    inputs = {
        "input_ids": torch.arange(6).unsqueeze(0),
        "labels": torch.arange(6).unsqueeze(0),
        "attention_mask": torch.ones(1, 6, dtype=torch.long),
        "mm_token_type_ids": torch.zeros(1, 6, dtype=torch.long),
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }

    model = SimpleNamespace(modules=lambda: [SimpleNamespace(_hp_cp_shards_inputs=True)])
    padded = get_cp_input_preparer(model, _CPMesh())(inputs)

    assert padded["input_ids"].shape[-1] == 8
    torch.testing.assert_close(padded["labels"][..., -2:], torch.full((1, 2), -100))
    torch.testing.assert_close(padded["attention_mask"][..., -2:], torch.zeros(1, 2, dtype=torch.long))
    assert padded["pixel_values"] is pixel_values
    assert padded["image_grid_thw"] is image_grid_thw


def test_accelerate_patches_skip_torch_auto_wrap_for_prepared_hyper_model():
    class _FSDPPlugin:
        def __init__(self):
            self.calls = []

        def set_auto_wrap_policy(self, model):
            self.calls.append(model)

    plugin = _FSDPPlugin()
    original_clip = object()
    trainer = object.__new__(HyperParallelTrainer)
    trainer.accelerator = SimpleNamespace(
        state=SimpleNamespace(fsdp_plugin=plugin),
        clip_grad_norm_=original_clip,
    )
    trainer._orig_accelerator_clip_grad_norm = original_clip
    trainer._orig_fsdp2_prepare_model = None
    trainer._orig_fsdp2_set_auto_wrap_policy = None
    trainer._accelerator_patches_active = False
    prepared_models = []
    trainer._prepare_model_for_hyper_parallel = lambda model: prepared_models.append(model) or model

    trainer._activate_accelerator_patches()
    model = object()
    plugin.set_auto_wrap_policy(model)
    trainer._restore_accelerator_patches()

    assert prepared_models == [model]
    assert plugin.calls == []
    assert plugin.set_auto_wrap_policy == trainer._orig_fsdp2_set_auto_wrap_policy


def test_training_step_compensates_accelerate_gradient_accumulation_scaling():
    for model_accepts_loss_kwargs, expected_loss in ((True, 8.0), (False, 4.0)):
        model = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(model.weight)
        trainer = object.__new__(HyperParallelTrainer)
        trainer._cp_size = 1
        trainer._loss_parallel = False
        trainer.args = SimpleNamespace(n_gpu=1, gradient_accumulation_steps=2)
        trainer.current_gradient_accumulation_steps = 2
        trainer.model_accepts_loss_kwargs = model_accepts_loss_kwargs
        trainer.compute_loss_func = None
        trainer._prepare_inputs = lambda inputs: inputs
        trainer.compute_loss_context_manager = nullcontext
        trainer.compute_loss = lambda model, inputs, num_items_in_batch=None: model.weight.sum() * 8
        trainer.accelerator = SimpleNamespace(
            sync_gradients=True,
            gradient_accumulation_steps=2,
            backward=lambda loss: (loss / 2).backward(),
        )

        logged_loss = trainer.training_step(model, {}, num_items_in_batch=1)

        torch.testing.assert_close(logged_loss, torch.tensor(expected_loss))
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, expected_loss))


def test_training_step_normalizes_single_element_loss_for_trainer_accounting():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    trainer = object.__new__(HyperParallelTrainer)
    trainer._cp_size = 1
    trainer._loss_parallel = False
    trainer.args = SimpleNamespace(n_gpu=1, gradient_accumulation_steps=1)
    trainer.model_accepts_loss_kwargs = True
    trainer.compute_loss_func = None
    trainer._prepare_inputs = lambda inputs: inputs
    trainer.compute_loss_context_manager = nullcontext
    trainer.compute_loss = lambda model, inputs, num_items_in_batch=None: model.weight.reshape(1)
    trainer.accelerator = SimpleNamespace(
        sync_gradients=True,
        gradient_accumulation_steps=1,
        backward=lambda loss: loss.backward(),
    )

    logged_loss = trainer.training_step(model, {}, num_items_in_batch=1)

    assert logged_loss.shape == torch.Size([])
    torch.testing.assert_close(logged_loss, torch.tensor(1.0))
    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))


def test_training_step_keeps_loss_parallel_active_through_backward():
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    tp_mesh = object()
    trainer = object.__new__(HyperParallelTrainer)
    trainer._cp_size = 1
    trainer._loss_parallel = True
    trainer._tp_mesh = tp_mesh
    trainer.args = SimpleNamespace(n_gpu=1, gradient_accumulation_steps=1)
    trainer.model_accepts_loss_kwargs = True
    trainer.compute_loss_func = None
    trainer._prepare_inputs = lambda inputs: inputs
    trainer.compute_loss_context_manager = nullcontext

    def _compute_loss(model, inputs, num_items_in_batch=None):
        assert _get_loss_parallel_mesh() is tp_mesh
        return model.weight.sum()

    def _backward(loss):
        assert _get_loss_parallel_mesh() is tp_mesh
        loss.backward()

    trainer.compute_loss = _compute_loss
    trainer.accelerator = SimpleNamespace(
        sync_gradients=True,
        gradient_accumulation_steps=1,
        backward=_backward,
    )

    trainer.training_step(model, {}, num_items_in_batch=1)

    torch.testing.assert_close(model.weight.grad, torch.ones_like(model.weight))
    assert _get_loss_parallel_mesh() is None


@pytest.mark.parametrize("activation_checkpoint", [None, SimpleNamespace(mode="full")])
def test_hyper_model_loader_uses_meta_then_parallelize_path(activation_checkpoint):
    config = SimpleNamespace(model_type="test")
    model = torch.nn.Linear(2, 2, device="meta")
    model.config = config
    calls = []

    def _apply_v1_kernels(input_model, use_v1_kernels):
        assert input_model is model
        assert use_v1_kernels is True
        calls.append("v1")
        return input_model

    def _parallelize_model(input_model, *args, **kwargs):
        assert input_model is model
        calls.append("parallelize")
        return input_model

    class _AutoModel:
        @staticmethod
        def from_config(input_config, trust_remote_code=False, dtype=None):
            assert input_config is config
            assert trust_remote_code is False
            assert dtype is torch.bfloat16
            return model

    model_args = SimpleNamespace(
        model_name_or_path="checkpoint",
        train_from_scratch=False,
        trust_remote_code=False,
        use_kt=False,
        use_v1_kernels=True,
        ple_embedding_on_cpu=True,
        print_param_status=False,
        compute_dtype=torch.bfloat16,
    )
    finetuning_args = SimpleNamespace(stage="sft")
    hp_args = SimpleNamespace(activation_checkpoint=activation_checkpoint)
    distributed_setup = object()

    with (
        patch("llamafactory.train.hyper_parallel.loader._get_init_kwargs", return_value={}),
        patch("llamafactory.train.hyper_parallel.loader.load_config", return_value=config),
        patch("llamafactory.train.hyper_parallel.loader.patch_config"),
        patch("llamafactory.train.hyper_parallel.loader.apply_liger_kernel"),
        patch("llamafactory.train.hyper_parallel.loader._get_model_class", return_value=_AutoModel),
        patch("llamafactory.train.hyper_parallel.loader._get_no_init_weights", return_value=nullcontext),
        patch("llamafactory.train.hyper_parallel.loader.init_empty_weights", return_value=nullcontext()),
        patch("llamafactory.train.hyper_parallel.loader.patch_model"),
        patch("llamafactory.train.hyper_parallel.loader.register_autoclass"),
        patch("llamafactory.train.hyper_parallel.loader.init_adapter", return_value=model),
        patch(
            "llamafactory.v1.plugins.model_plugins.kernels.interface.apply_v1_kernels",
            side_effect=_apply_v1_kernels,
        ) as apply_v1_kernels,
        patch(
            "llamafactory.train.hyper_parallel.loader.parallelize_model",
            side_effect=_parallelize_model,
        ) as parallelize,
        patch("llamafactory.train.hyper_parallel.loader._validate_conv3d_compatibility"),
    ):
        result = load_hyper_parallel_model(
            tokenizer=object(),
            model_args=model_args,
            finetuning_args=finetuning_args,
            distributed_setup=distributed_setup,
            hp_args=hp_args,
            is_trainable=True,
        )

    assert result is model
    assert calls == ["v1", "parallelize"]
    apply_v1_kernels.assert_called_once_with(model, use_v1_kernels=True)
    parallelize.assert_called_once_with(
        model,
        distributed_setup,
        pretrained_path="checkpoint",
        activation_checkpoint=activation_checkpoint,
    )


def _make_hyper_workflow_args(finetuning_type="full"):
    finetuning_args = SimpleNamespace(
        hyper_parallel_args=None,
        hyper_parallel_cp_size=None,
        hyper_parallel_ep_size=None,
        hyper_parallel_efsdp_size=None,
        hyper_parallel_token_dispatcher="all_to_all",
        finetuning_type=finetuning_type,
        use_asft_loss=False,
    )
    model_args = SimpleNamespace(
        disable_gradient_checkpointing=False,
        quantization_bit=None,
        use_unsloth=False,
        mixture_of_depths=None,
    )
    return finetuning_args, model_args


def test_prepare_hp_args_accepts_supported_full_tuning():
    finetuning_args, model_args = _make_hyper_workflow_args()
    finetuning_args.hyper_parallel_ep_size = 4
    training_args = SimpleNamespace(bf16=True, fp16=False)

    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=8),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        hp_args = _prepare_hp_args(finetuning_args, model_args, training_args)
        mesh_context = hp_args.build_distributed_setup().mesh_context

    assert hp_args.cp_size == 1
    assert hp_args.ep_size == 4
    assert hp_args.efsdp_size is None
    assert mesh_context.edp_shard_size == 2
    assert hp_args.param_dtype == "bfloat16"


def test_prepare_hp_args_preserves_inline_parallel_sizes_unless_explicitly_overridden():
    finetuning_args, model_args = _make_hyper_workflow_args()
    finetuning_args.hyper_parallel_args = {"tp_size": 4, "ep_size": 4, "efsdp_size": 4}
    training_args = SimpleNamespace(bf16=True, fp16=False)

    with patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=16):
        hp_args = _prepare_hp_args(finetuning_args, model_args, training_args)

    assert (hp_args.tp_size, hp_args.ep_size, hp_args.efsdp_size) == (4, 4, 4)

    finetuning_args.hyper_parallel_ep_size = 2
    finetuning_args.hyper_parallel_efsdp_size = 8
    with patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=16):
        hp_args = _prepare_hp_args(finetuning_args, model_args, training_args)

    assert (hp_args.tp_size, hp_args.ep_size, hp_args.efsdp_size) == (4, 2, 8)


def test_prepare_hp_args_rejects_parameter_efficient_tuning():
    finetuning_args, model_args = _make_hyper_workflow_args(finetuning_type="lora")
    training_args = SimpleNamespace(bf16=True, fp16=False)

    try:
        _prepare_hp_args(finetuning_args, model_args, training_args)
    except ValueError as exc:
        assert "requires full fine-tuning" in str(exc)
    else:
        raise AssertionError("Expected HyperParallel to reject LoRA tuning.")


def test_qwen3_moe_parallel_plan_resolves_through_hyper_builder():
    from hyper_parallel.integration.llamafactory import HyperParallelArguments

    hp_args = HyperParallelArguments(
        cp_size=2,
        ep_size=4,
        device_type="npu",
        plan_overrides=[{"match": "*.mlp", "region_dispatch": True}],
    )
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=8),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, "qwen3_moe")

    cp_spec = setup.plan_overrides["*.self_attn"]
    ep_spec = setup.plan_overrides["*.mlp"]
    assert cp_spec.inner_wrapper is None
    assert cp_spec.inner_target is None
    assert cp_spec.region_dispatch is None
    assert ep_spec.local_compute_fn.callable.__name__ == "qwen3moe_ep_compute_fn"
    assert ep_spec.local_compute_fn.use_grouped_gemm is True
    assert ep_spec.region_dispatch is True
    assert setup.module_replacements[0].replacement_target == "hyper_parallel.components.modules.GroupedQueryAttention"


def test_qwen3_vl_moe_parallel_plan_only_uses_its_model_adapter():
    hp_args = SimpleNamespace(plan_overrides=None, cp_size=1)

    apply_model_parallel_plan(hp_args, "qwen3_vl_moe")

    targets = str(hp_args.plan_overrides)
    assert "hyper_parallel.models.qwen3_vl_moe.adapter" in targets
    assert "hyper_parallel.models.qwen3_moe.adapter" not in targets
    assert {entry["match"] for entry in hp_args.plan_overrides} == {
        "model.visual.blocks.*.attn.forward",
        "model.visual.merger.forward",
        "model.visual.deepstack_merger_list.forward",
        "model.language_model.forward",
        "model.language_model.layers.*.self_attn.forward",
        "model.language_model.layers.*.mlp.forward",
    }
    for entry in hp_args.plan_overrides:
        if entry["match"] in {"model.visual.merger.forward", "model.visual.deepstack_merger_list.forward"}:
            assert entry["params"] == {}


def test_qwen3_cp_family_reaches_real_sharding_planner_without_legacy_hooks():
    from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
    from hyper_parallel.distributed import ShardingPlanner
    from hyper_parallel.integration.llamafactory import HyperParallelArguments
    from hyper_parallel.models.module_build import build_module_context, prepare_model_components
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    hp_args = HyperParallelArguments(cp_size=2, device_type="cpu")
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=4),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        legacy_setup = hp_args.build_distributed_setup()
        setup = build_model_distributed_setup(hp_args, "qwen3_moe")

    mesh = init_device_mesh(
        "cpu", (2, 2, 1), mesh_dim_names=("dp", "cp", "tp"), rank_list=(0, 1, 2, 3), init_backend=False
    )
    setup.mesh_context.device_mesh = mesh
    config = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
    )
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(config)
        model, _ = prepare_model_components(model, build_module_context(setup))

    with pytest.raises(ValueError, match="module-owned layouts cannot install legacy compute injection"):
        ShardingPlanner(legacy_setup.plan_overrides).plan(model, mesh, cp_size=2)
    plan = ShardingPlanner(setup.plan_overrides).plan(model, mesh, cp_size=2)
    assert "model.layers.0.self_attn" in plan.parallel_modules
    assert model.model.layers[0].self_attn.q_proj.weight.is_meta


def test_qwen3_cp_preserves_explicit_attention_hook_for_planner_validation():
    from hyper_parallel.distributed.context_parallel.wrappers import sdpa_hf_cp_wrapper
    from hyper_parallel.integration.llamafactory import HyperParallelArguments

    hp_args = HyperParallelArguments(
        cp_size=2,
        plan_overrides=[
            {
                "match": "*.self_attn.forward",
                "when": "cp",
                "replace": {
                    "kind": "method",
                    "implementation": ("hyper_parallel.distributed.context_parallel.wrappers.sdpa_hf_cp_wrapper"),
                },
            }
        ],
    )
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=4),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, "qwen3_moe")
    assert setup.plan_overrides["*.self_attn"].inner_wrapper.callable is sdpa_hf_cp_wrapper


def test_qwen3_cp_keeps_user_layout_fields_without_the_fallback_hook():
    from hyper_parallel.integration.llamafactory import HyperParallelArguments

    hp_args = HyperParallelArguments(
        cp_size=2, plan_overrides=[{"match": "*.self_attn", "params": {}, "region_dispatch": None}]
    )
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=4),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, "qwen3_moe")
    spec = setup.plan_overrides["*.self_attn"]
    assert spec.params == {}
    assert spec.inner_wrapper is None
    assert spec.inner_target is None
    assert spec.region_dispatch is None


@pytest.mark.parametrize("ep_size,explicit_rule", [(1, False), (4, False), (4, True)])
def test_qwen4_ep_replacement_resolves_from_model_registry(ep_size, explicit_rule):
    from hyper_parallel.integration.llamafactory import HyperParallelArguments

    match = "model.language_model.layers.*.mlp.experts"
    target = "hyper_parallel.components.modules.GroupedExperts"
    plan_overrides = (
        [{"match": match, "replace": {"kind": "module", "implementation": {"_target_": target}}}]
        if explicit_rule
        else None
    )
    hp_args = HyperParallelArguments(
        tp_size=4, ep_size=ep_size, loss_parallel=True, device_type="npu", plan_overrides=plan_overrides
    )
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=16),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, "qwen4_moe")

    if ep_size == 1:
        assert not setup.module_replacements
    else:
        (replacement,) = setup.module_replacements
        assert replacement.match == (match,)
        assert replacement.replacement_target == target


@pytest.mark.parametrize("model_type", ["qwen3_moe", "qwen3_vl_moe"])
@pytest.mark.parametrize("cp_size,ep_size,world_size", [(1, 1, 2), (1, 4, 8), (2, 1, 8), (2, 4, 8)])
def test_model_parallel_plans_resolve_with_current_hyper_schema(model_type, cp_size, ep_size, world_size):
    """Validate inactive as well as active CP/EP rules through the real Hyper resolver."""
    from hyper_parallel.integration.llamafactory import HyperParallelArguments

    hp_args = HyperParallelArguments(cp_size=cp_size, ep_size=ep_size, device_type="npu")
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=world_size),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, model_type)

    if model_type == "qwen3_moe" and cp_size > 1:
        replacement = setup.module_replacements[0]
        assert replacement.replacement_target == "hyper_parallel.components.modules.GroupedQueryAttention"
        assert replacement.static_arguments["fuse_qkv"] is False
        assert replacement.static_arguments["ulysses_cp_size"] == cp_size
        assert replacement.static_arguments["cp_comm_overlap"] is True
    else:
        assert not setup.module_replacements
    if cp_size == ep_size == 1:
        assert not setup.plan_overrides
        return

    prefix = "*" if model_type == "qwen3_moe" else "model.language_model.layers.*"
    if cp_size > 1:
        cp_spec = setup.plan_overrides[f"{prefix}.self_attn"]
        if model_type == "qwen3_moe":
            assert cp_spec.inner_target is None
            assert cp_spec.inner_wrapper is None
            assert cp_spec.region_dispatch is None
        else:
            assert cp_spec.inner_target == "self"
            assert cp_spec.inner_wrapper.callable.__name__ == "qwen3_vl_moe_async_ulysses_cp_wrapper"
    if ep_size > 1:
        ep_spec = setup.plan_overrides[f"{prefix}.mlp"]
        expected_ep = "qwen3moe_ep_compute_fn" if model_type == "qwen3_moe" else "qwen3_vl_moe_ep_compute_fn"
        assert ep_spec.local_compute_fn.callable.__name__ == expected_ep
        assert ep_spec.local_compute_fn.use_grouped_gemm is True
        assert ep_spec.region_dispatch is False
    if model_type == "qwen3_vl_moe" and cp_size > 1:
        for match in ("model.visual.blocks.*.attn", "model.visual.merger", "model.visual.deepstack_merger_list"):
            spec = setup.plan_overrides[match]
            assert spec.params == {}
            assert spec.inner_wrapper.callable.__name__ == "qwen3_vl_moe_replicated_vision_cp_wrapper"
        language_spec = setup.plan_overrides["model.language_model"]
        assert language_spec.params == {}
        assert language_spec.inner_wrapper.callable.__name__ == "qwen3_vl_moe_text_input_cp_wrapper"


@pytest.mark.parametrize("mode", ["off", "full"])
def test_prepare_hp_args_uses_structured_activation_checkpoint(mode):
    finetuning_args, model_args = _make_hyper_workflow_args()
    checkpoint = {"mode": mode}
    if mode == "full":
        checkpoint["full"] = {"recompute_layer": [0]}
    finetuning_args.hyper_parallel_args = {"activation_checkpoint": checkpoint}
    model_args.disable_gradient_checkpointing = False

    with patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=1):
        hp_args = _prepare_hp_args(finetuning_args, model_args, SimpleNamespace(bf16=True, fp16=False))

    assert hp_args.activation_checkpoint.mode == mode
    assert model_args.disable_gradient_checkpointing is (mode == "full")


@pytest.mark.parametrize("cp_size,ep_size", [(2, 1), (1, 2), (2, 2)])
def test_vl_moe_parallel_plan_covers_trainable_vision(cp_size, ep_size):
    from hyper_parallel.core.dtensor.device_mesh import init_device_mesh
    from hyper_parallel.distributed import ShardingPlanner
    from hyper_parallel.integration.llamafactory import HyperParallelArguments
    from hyper_parallel.models.module_build import build_module_context, prepare_model_components
    from transformers import Qwen3VLMoeConfig, Qwen3VLMoeForConditionalGeneration

    hp_args = HyperParallelArguments(cp_size=cp_size, ep_size=ep_size, device_type="cpu")
    world_size = 2 * cp_size * ep_size
    with (
        patch("hyper_parallel.integration.llamafactory.utils.dist.get_world_size", return_value=world_size),
        patch("hyper_parallel.integration.llamafactory.utils.MeshContext.build_meshs"),
    ):
        setup = build_model_distributed_setup(hp_args, "qwen3_vl_moe")
    mesh = init_device_mesh(
        "cpu",
        (2, cp_size, 1, ep_size),
        mesh_dim_names=("dp", "cp", "tp", "ep"),
        rank_list=tuple(range(world_size)),
        init_backend=False,
    )
    setup.mesh_context.device_mesh = mesh
    config = Qwen3VLMoeConfig(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0, 1],
        },
        image_token_id=3,
        video_token_id=4,
    )
    with torch.device("meta"):
        model = Qwen3VLMoeForConditionalGeneration(config)
        model, _ = prepare_model_components(model, build_module_context(setup))
    with pytest.raises(ValueError, match="plan-time coverage check failed"):
        ShardingPlanner(setup.plan_overrides).plan(model, mesh, cp_size=cp_size, ep_size=ep_size)
    apply_replicated_vision_plan(model, setup)
    plan = ShardingPlanner(setup.plan_overrides).plan(model, mesh, cp_size=cp_size, ep_size=ep_size)
    covered = {f"{name}.{parameter}" for name, spec in plan.modules.items() for parameter in spec.params}
    vision = {
        name
        for name, parameter in model.named_parameters()
        if name.startswith("model.visual.") and parameter.requires_grad
    }
    assert vision
    assert vision <= covered


def test_vl_vision_replication_defaults_preserve_explicit_override():
    from hyper_parallel.distributed.recipe_spec import ModuleShardingSpec

    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_vl_moe")
    model.model = torch.nn.Module()
    model.model.visual = torch.nn.Linear(4, 4)
    explicit = ModuleShardingSpec(params={})
    setup = SimpleNamespace(
        mesh_context=SimpleNamespace(cp_size=2, ep_size=1),
        plan_overrides={"model.visual": explicit},
    )
    apply_replicated_vision_plan(model, setup)
    assert setup.plan_overrides["model.visual"] is explicit
