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

import pytest
import torch
from transformers.modeling_outputs import CausalLMOutput

from llamafactory.train.sft.trainer import CustomSeq2SeqTrainer
from llamafactory.train.trainer_utils import asft_loss_func


class _RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 8)

    def forward(self, **inputs):
        self.inputs = inputs
        self.grad_enabled = torch.is_grad_enabled()
        return CausalLMOutput(logits=self.embedding(inputs["input_ids"]))


@pytest.mark.parametrize("modality", ["text", "image", "video", "mixed"])
def test_asft_reference_inputs(modality):
    inputs = {
        "input_ids": torch.tensor([[1, 3, 4, 2]]),
        "attention_mask": torch.ones(1, 4, dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 4, 2]]),
    }
    if modality != "text":
        inputs["position_ids"] = torch.arange(4).view(1, 1, 4).expand(3, 1, 4)
        inputs["mm_token_type_ids"] = torch.zeros_like(inputs["input_ids"])
    if modality in ("image", "mixed"):
        inputs["mm_token_type_ids"][0, 0] = 1
        inputs["pixel_values"] = torch.ones(4, 8)
        inputs["image_grid_thw"] = torch.tensor([[1, 2, 2]])
    if modality in ("video", "mixed"):
        inputs["mm_token_type_ids"][0, 1] = 2
        inputs["pixel_values_videos"] = torch.ones(4, 8)
        inputs["video_grid_thw"] = torch.tensor([[1, 2, 2]])

    model = _RecordingModel()
    trainer = object.__new__(CustomSeq2SeqTrainer)
    trainer.finetuning_args = SimpleNamespace(use_asft_loss=True)
    trainer.ref_model = _RecordingModel()
    trainer.compute_loss_func = asft_loss_func
    original = inputs.copy()
    loss = trainer.compute_loss(model, inputs)
    loss.backward()

    torch.testing.assert_close(inputs, original)
    torch.testing.assert_close(model.inputs, original)
    assert trainer.ref_model.inputs.keys() == original.keys() - {"labels"}
    for key, value in trainer.ref_model.inputs.items():
        torch.testing.assert_close(value, original[key])
    assert not trainer.ref_model.grad_enabled
    assert trainer.ref_model.embedding.weight.grad is None
    assert model.grad_enabled
    assert model.embedding.weight.grad is not None
