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

"""Gradient accumulation must average preference losses over pairs, not label tokens."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from llamafactory.v1.core import base_trainer
from llamafactory.v1.trainers.dpo_trainer import DPOTrainer
from llamafactory.v1.trainers.rm_trainer import RMTrainer
from llamafactory.v1.utils import helper


class _Batches(list):
    def set_epoch(self, epoch):
        pass


def _make_pair(prompt_len: int, response_len: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randint(1, 32, (prompt_len + response_len,), generator=generator)
    rejected = torch.randint(1, 32, (prompt_len + response_len,), generator=generator)
    chosen_labels, rejected_labels = chosen.clone(), rejected.clone()
    chosen_labels[:prompt_len] = -100
    rejected_labels[:prompt_len] = -100
    return {
        "input_ids": torch.cat([chosen, rejected]).unsqueeze(0),
        "labels": torch.cat([chosen_labels, rejected_labels]).unsqueeze(0),
        "token_type_ids": torch.tensor([1] * len(chosen) + [2] * len(rejected)).unsqueeze(0),
    }


def _make_dpo_trainer(model, ref_model):
    trainer = object.__new__(DPOTrainer)
    trainer.__dict__.update(
        model=model,
        ref_model=ref_model,
        device=torch.device("cpu"),
        pref_loss="sigmoid",
        pref_beta=0.5,
        pref_ftx=0.0,
        ld_alpha=None,
        dpo_label_smoothing=0.0,
        simpo_gamma=0.0,
    )
    return trainer


def test_dpo_accumulation_averages_over_pairs(monkeypatch):
    context = SimpleNamespace(
        current_device=torch.device("cpu"), all_reduce=lambda value, **_: value, sync=lambda: None
    )
    monkeypatch.setattr(base_trainer, "DistributedInterface", lambda: context)
    monkeypatch.setattr(helper, "DistributedInterface", lambda: context)

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    policy = LlamaForCausalLM(config)
    ref_model = copy.deepcopy(policy).eval().requires_grad_(False)
    with torch.no_grad():
        for param in policy.parameters():
            param.add_(0.05 * torch.randn_like(param))

    # One short pair and one long pair, accumulated as two micro batches.
    micro_batches = [_make_pair(3, 2, seed=1), _make_pair(3, 40, seed=2)]

    expected_model = copy.deepcopy(policy)
    expected_trainer = _make_dpo_trainer(expected_model, ref_model)
    expected_loss = torch.stack([expected_trainer.compute_loss(batch) for batch in micro_batches]).mean()
    expected_loss.backward()

    model = copy.deepcopy(policy)
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    trainer = _make_dpo_trainer(model, ref_model)
    trainer.__dict__.update(
        args=SimpleNamespace(dist_config=None, max_grad_norm=1e9, logging_steps=10**9, save_steps=None),
        optimizer=optimizer,
        lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
        callback_handler=Mock(),
        state=SimpleNamespace(),
        global_step=0,
        num_training_steps=1,
        _resume_epoch=0,
        _deepspeed_engine=None,
        dp_size=1,
        train_batch_generator=_Batches([micro_batches]),
    )
    trainer.fit()

    assert trainer.state.loss == pytest.approx(expected_loss.item(), rel=1e-5)
    for param, start, expected in zip(model.parameters(), policy.parameters(), expected_model.parameters()):
        torch.testing.assert_close(start.detach() - param.detach(), expected.grad, rtol=1e-4, atol=1e-6)


def test_rm_counts_valid_pairs():
    batch = {
        "input_ids": torch.zeros(3, 6, dtype=torch.long),
        "token_type_ids": torch.tensor([[1, 1, 1, 2, 2, 2], [1, 1, 2, 0, 0, 0], [1, 1, 1, 1, 0, 0]]),
    }
    assert RMTrainer.count_loss_units(None, batch) == 2
