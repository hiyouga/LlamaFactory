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

from types import SimpleNamespace

import pytest
import torch

from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.train.dpo.trainer import CustomDPOTrainer
from llamafactory.train.kto.trainer import CustomKTOTrainer
from llamafactory.train.trainer_utils import get_batch_logps


class _DummyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 16):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, vocab_size)

    def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(logits=self.embed(input_ids))


@pytest.mark.parametrize("loss_type", ["sigmoid", "ipo", "orpo", "simpo"])
def test_dpo_concatenated_forward_zero_valid_length(loss_type: str):
    torch.manual_seed(0)
    model = _DummyCausalLM()
    trainer = CustomDPOTrainer.__new__(CustomDPOTrainer)
    trainer.finetuning_args = SimpleNamespace(use_ref_model=False)
    trainer.ld_alpha = None
    trainer.loss_type = loss_type

    input_ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [0, 2, 3, 4],
            [0, 2, 3, 4],
        ]
    )
    labels = torch.tensor(
        [
            [IGNORE_INDEX, 1, 2, 3],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            [IGNORE_INDEX, 2, 3, 4],
        ]
    )
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }

    with torch.no_grad():
        ref_logits = model(input_ids).logits.to(torch.float32)
        ref_logps, ref_lengths = get_batch_logps(logits=ref_logits, labels=labels)

    out = trainer.concatenated_forward(model, batch)

    assert torch.isfinite(out["chosen_logps"]).all()
    assert torch.isfinite(out["rejected_logps"]).all()
    assert torch.isfinite(out["chosen_logps_avg"]).all()
    assert out["chosen_logps"][1].item() == 0.0
    assert out["chosen_logps_avg"][1].item() == 0.0
    assert out["rejected_logps"][0].item() == 0.0

    if loss_type in ["ipo", "orpo", "simpo"]:
        assert torch.allclose(out["chosen_logps"][0], ref_logps[0] / ref_lengths[0])
        assert torch.allclose(out["rejected_logps"][1], ref_logps[3] / ref_lengths[3])
        assert torch.allclose(out["chosen_logps_avg"][0], ref_logps[0] / ref_lengths[0])
    else:
        assert torch.allclose(out["chosen_logps"][0], ref_logps[0])
        assert torch.allclose(out["rejected_logps"][1], ref_logps[3])
        assert torch.allclose(out["chosen_logps_avg"][0], ref_logps[0] / ref_lengths[0])

    loss = out["chosen_logps"].sum() + out["rejected_logps"].sum() + out["chosen_logps_avg"].sum()
    loss.backward()
    assert model.embed.weight.grad is not None
    assert torch.isfinite(model.embed.weight.grad).all()


def test_kto_forward_zero_valid_length():
    torch.manual_seed(0)
    model = _DummyCausalLM()
    trainer = CustomKTOTrainer.__new__(CustomKTOTrainer)

    input_ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 3],
        ]
    )
    labels = torch.tensor(
        [
            [IGNORE_INDEX, 1, 2, 3],
            [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
        ]
    )
    batch = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }

    _, logps, logps_avg = trainer.forward(model, batch)

    assert torch.isfinite(logps).all()
    assert torch.isfinite(logps_avg).all()
    assert logps[1].item() == 0.0
    assert logps_avg[1].item() == 0.0
    assert torch.allclose(logps_avg[0], logps[0] / 3.0)

    loss = logps.sum() + logps_avg.sum()
    loss.backward()
    assert model.embed.weight.grad is not None
    assert torch.isfinite(model.embed.weight.grad).all()
