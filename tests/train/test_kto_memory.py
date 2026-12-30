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

import weakref
from types import SimpleNamespace

import pytest
import torch

from llamafactory.train.kto.trainer import CustomKTOTrainer


@pytest.mark.parametrize("tags", [[True, False], [False, False], [True, True]])
def test_kto_releases_target_logits_before_kl(tags):
    trainer = CustomKTOTrainer.__new__(CustomKTOTrainer)
    trainer.beta = 0.1
    trainer.ftx_gamma = 0.0
    trainer.calculate_KL = True
    trainer.desirable_weight = trainer.undesirable_weight = 1.0
    trainer.loss_type = "kto"
    trainer.accelerator = SimpleNamespace(gather_for_metrics=lambda x: x, device="cpu")
    ids = torch.tensor([[0, 1, 2], [2, 1, 0]])
    batch = {prefix + k: ids for prefix in ("", "kl_") for k in ("input_ids", "labels")}
    batch.update(
        attention_mask=torch.ones_like(ids), kl_attention_mask=torch.ones_like(ids), kto_tags=torch.tensor(tags)
    )
    weights = torch.arange(9, dtype=torch.float32).reshape(3, 3).requires_grad_()
    previous = []

    def model(input_ids, **kwargs):
        # The next forward must not overlap the previous full-vocabulary logits.
        assert not previous or previous[-1]() is None
        logits = weights[input_ids]
        previous.append(weakref.ref(logits))
        return SimpleNamespace(logits=logits)

    trainer.ref_model = model
    loss, metrics = trainer.get_batch_loss_metrics(model, batch)
    assert len(previous) == 4
    assert loss.item() == pytest.approx(0.5)
    loss.backward()
    assert torch.isfinite(weights.grad).all() and weights.grad.abs().sum() > 0
    for tag, name in ((True, "chosen"), (False, "rejected")):
        rows = batch["kto_tags"] == tag
        if rows.any():
            assert metrics[f"logits/{name}_sum"] == weights.detach()[ids[rows]].sum().item()
        else:
            assert f"logits/{name}_sum" not in metrics
