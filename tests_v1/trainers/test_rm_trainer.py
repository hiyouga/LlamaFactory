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
import torch.nn.functional as F

from llamafactory.v1.core.utils.batching import _collate_micro_batch
from llamafactory.v1.trainers.rm_trainer import RMTrainer
from llamafactory.v1.utils.constants import IGNORE_INDEX


def _pair(prompt, chosen, rejected):
    return {
        "input_ids": [*prompt, chosen, *prompt, rejected],
        "labels": [IGNORE_INDEX] * len(prompt) + [chosen] + [IGNORE_INDEX] * len(prompt) + [rejected],
        "token_type_ids": [1] * (len(prompt) + 1) + [2] * (len(prompt) + 1),
    }


def _token_rewards(input_ids, **kwargs):
    return SimpleNamespace(logits=input_ids.float().unsqueeze(-1))


def test_rm_rejects_prompt_only_response():
    trainer = SimpleNamespace(device=torch.device("cpu"), model=_token_rewards)
    # The final token of the rejected prompt survives, but its response does not.
    batch = _collate_micro_batch([_pair([1, 2], 5, 8)], cutoff_len=5)
    with pytest.raises(ValueError, match="No valid RM pairs"):
        RMTrainer.compute_loss(trainer, batch)


def test_rm_ignores_incomplete_pairs_in_mixed_batch():
    trainer = SimpleNamespace(device=torch.device("cpu"), model=_token_rewards)
    batch = _collate_micro_batch([_pair([1, 2], 5, 8), _pair([1], 3, 4)], cutoff_len=5)
    loss = RMTrainer.compute_loss(trainer, batch)
    torch.testing.assert_close(loss, -F.logsigmoid(torch.tensor(3.0 - 4.0)))
