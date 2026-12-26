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
from safetensors.torch import save_file

from llamafactory.v1.config import TrainingArguments
from llamafactory.v1.core.utils.checkpoint import save_metadata
from llamafactory.v1.trainers.dpo_trainer import DPOTrainer


def test_dpo_resume_keeps_initial_reference(tmp_path, monkeypatch):
    """Resume the policy without changing the frozen reference used to score the next pair."""
    model = torch.nn.Linear(2, 2, bias=False, device="meta")
    model.config = SimpleNamespace()
    initial = torch.eye(2)
    updated = initial + 1

    # Simulate init_on_meta, where the initial weights only become available during sharding.
    def materialize(trainer):
        trainer.model.to_empty(device="cpu")
        trainer.model.load_state_dict({"weight": initial})

    monkeypatch.setattr(DPOTrainer, "_shard_model", materialize)
    (tmp_path / "model").mkdir()
    save_file({"weight": updated}, tmp_path / "model" / "model.safetensors")
    save_metadata(tmp_path, global_step=1, epoch=0)

    args = TrainingArguments(
        resume_from_checkpoint=str(tmp_path), enable_activation_checkpointing=False, batching_workers=0
    )
    renderer = SimpleNamespace(processor=SimpleNamespace(model_input_names=[]), process_samples=list)
    trainer = DPOTrainer(args, model, renderer, train_dataset=[{}])

    assert trainer.global_step == 1
    torch.testing.assert_close(trainer.model.weight, updated)
    torch.testing.assert_close(trainer.ref_model.weight, initial)
    assert not trainer.ref_model.training
    assert not trainer.ref_model.weight.requires_grad
