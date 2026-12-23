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

from types import SimpleNamespace

import torch
from trl.trainer import RunningMoments

from llamafactory.train.dpo.trainer import CustomDPOTrainer


def test_bco_evaluation_preserves_training_baseline():
    trainer = CustomDPOTrainer.__new__(CustomDPOTrainer)
    trainer.model = torch.nn.Identity()
    trainer.beta = 1.0
    trainer.running = RunningMoments(SimpleNamespace(use_distributed=False))
    ref = torch.tensor([-4.0])
    train_pair = (torch.tensor([-1.0]), torch.tensor([-3.0]), ref, ref)
    train_loss = trainer.bco_loss(*train_pair)
    assert trainer.running.mean == 2.0

    trainer.model.eval()
    with torch.no_grad():
        trainer.bco_loss(torch.tensor([-8.0]), torch.tensor([-10.0]), ref, ref)
    assert trainer.running.count == 1
    assert trainer.running.mean == 2.0

    trainer.model.train()
    torch.testing.assert_close(trainer.bco_loss(*train_pair), train_loss)
    assert trainer.running.count == 2
