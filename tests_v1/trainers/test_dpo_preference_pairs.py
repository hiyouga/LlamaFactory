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
from unittest.mock import Mock

import pytest
import torch

from llamafactory.v1.core.utils.batching import _collate_micro_batch
from llamafactory.v1.trainers.dpo_trainer import DPOTrainer
from llamafactory.v1.utils.constants import IGNORE_INDEX


@pytest.mark.parametrize("cutoff_len", [3, 4, 5])
def test_preference_loss_requires_a_supervised_response_on_each_side(cutoff_len):
    # Both sides include the prompt. At length 4 the rejected prompt survives,
    # but its response does not, even though the shorter pair fits.
    pair = {
        "input_ids": [1, 2, 3, 1, 4],
        "labels": [IGNORE_INDEX, 2, 3, IGNORE_INDEX, 4],
        "token_type_ids": [1, 1, 1, 2, 2],
    }
    short_pair = {
        "input_ids": [1, 2, 1, 4],
        "labels": [IGNORE_INDEX, 2, IGNORE_INDEX, 4],
        "token_type_ids": [1, 1, 2, 2],
    }
    batch = _collate_micro_batch([short_pair, pair], cutoff_len)
    trainer = object.__new__(DPOTrainer)
    trainer.device = torch.device("cpu")
    trainer.pref_loss = "orpo"
    trainer.pref_beta = 0.1
    trainer.pref_ftx = 0.0
    trainer.ld_alpha = None
    logits = torch.zeros(2, cutoff_len, 5, requires_grad=True)
    trainer.model = Mock(return_value=SimpleNamespace(logits=logits))

    if cutoff_len < 5:
        with pytest.raises(ValueError, match="chosen and rejected"):
            trainer.compute_loss(batch)
    else:
        loss = trainer.compute_loss(batch)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(logits.grad).all()
