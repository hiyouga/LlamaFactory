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

import pytest
import torch
from transformers import PreTrainedConfig

from llamafactory.hparams import FinetuningArguments, TrainingArguments
from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer


class TinyVisionLanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = PreTrainedConfig()
        self.config.model_type = "qwen3_omni_moe_thinker"
        self.visual = torch.nn.Module()
        self.visual.blocks = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
        self.visual.patch_embed = torch.nn.Linear(4, 4).requires_grad_(False)
        self.visual.pos_embed = torch.nn.Embedding(4, 4)
        self.visual.merger = torch.nn.Linear(4, 4)
        self.visual.deepstack_merger_list = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        self.audio_tower = torch.nn.Linear(4, 4)
        self.language_model = torch.nn.Linear(4, 4)

    def forward(self, input_ids):
        return self.language_model(input_ids)


def _make_trainer(model, tmp_path, vision_tower_lr=None):
    return CustomSeq2SeqTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(tmp_path),
            learning_rate=5e-5,
            weight_decay=0.1,
            optim="adamw_torch",
            lr_scheduler_type="linear",
            report_to="none",
        ),
        finetuning_args=FinetuningArguments(vision_tower_lr=vision_tower_lr, freeze_vision_tower=False),
        processor=None,
        tokenizer=None,
    )


def _parameter_groups(optimizer):
    groups = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            assert parameter not in groups
            groups[parameter] = (group["lr"], group["weight_decay"])
    return groups


@pytest.mark.parametrize("vision_tower_lr", [1e-5, 0.0])
def test_vision_tower_learning_rate_with_trainer_and_scheduler(tmp_path, vision_tower_lr):
    model = TinyVisionLanguageModel()
    default_trainer = _make_trainer(model, tmp_path)
    default_groups = _parameter_groups(default_trainer.create_optimizer())
    assert all(lr == 5e-5 for lr, _ in default_groups.values())

    trainer = _make_trainer(model, tmp_path, vision_tower_lr)
    trainer.create_optimizer_and_scheduler(num_training_steps=4)
    vision_parameters = set(model.visual.blocks.parameters()) | set(model.visual.pos_embed.parameters())
    expected_groups = {
        parameter: (vision_tower_lr if parameter in vision_parameters else lr, decay)
        for parameter, (lr, decay) in default_groups.items()
    }
    assert _parameter_groups(trainer.optimizer) == expected_groups
    assert set(expected_groups) == {parameter for parameter in model.parameters() if parameter.requires_grad}

    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    assert _parameter_groups(trainer.optimizer) == {
        parameter: (lr * 0.75, decay) for parameter, (lr, decay) in expected_groups.items()
    }


def test_vision_tower_learning_rate_requires_trainable_vision_encoder(tmp_path):
    model = TinyVisionLanguageModel()
    model.visual.requires_grad_(False)
    trainer = _make_trainer(model, tmp_path, vision_tower_lr=1e-5)
    with pytest.raises(ValueError, match="requires trainable vision encoder parameters"):
        trainer.create_optimizer()


@pytest.mark.parametrize("vision_tower_lr", [-1e-5, float("nan"), float("inf")])
def test_invalid_vision_tower_learning_rate(vision_tower_lr):
    with pytest.raises(ValueError, match="finite and non-negative"):
        FinetuningArguments(vision_tower_lr=vision_tower_lr)


def test_vision_tower_learning_rate_rejects_custom_optimizers():
    with pytest.raises(ValueError, match="cannot be combined with a custom LlamaFactory optimizer"):
        FinetuningArguments(vision_tower_lr=1e-5, loraplus_lr_ratio=2.0)
