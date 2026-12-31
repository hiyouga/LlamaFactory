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


import math
from types import SimpleNamespace

import pytest
import torch

from llamafactory.train.dpo.trainer import CustomDPOTrainer


@pytest.mark.parametrize(("mode", "prefix"), [("train", ""), ("eval", "eval_")])
def test_orpo_metric_excludes_ftx_loss(mode, prefix):
    trainer = CustomDPOTrainer.__new__(CustomDPOTrainer)
    trainer.loss_type = "orpo"
    trainer.beta = 0.1
    trainer.ftx_gamma = 0.5
    trainer.ld_alpha = None
    trainer.finetuning_args = SimpleNamespace(use_ref_model=False)
    trainer.accelerator = SimpleNamespace(device="cpu")

    # Equal odds and a uniform two-token vocabulary give log(2) for both components.
    def model(**kwargs):
        return SimpleNamespace(logits=torch.zeros(2, 2, 2))

    ids = torch.tensor([[0, 1], [0, 0]])
    loss, metrics = trainer.get_batch_loss_metrics(model, {"input_ids": ids, "labels": ids}, train_eval=mode)
    assert loss.item() == pytest.approx((1 + trainer.beta + trainer.ftx_gamma) * math.log(2))
    assert metrics[f"{prefix}sft_loss"] == pytest.approx(math.log(2))
    assert metrics[f"{prefix}odds_ratio_loss"] == pytest.approx(math.log(2))
