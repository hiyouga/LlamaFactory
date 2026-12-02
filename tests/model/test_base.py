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

import os

import pytest
import torch
from transformers import AutoTokenizer

from llamafactory.chat.hf_engine import HuggingfaceEngine
from llamafactory.train.test_utils import compare_model, load_infer_model, load_reference_model


TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TINY_LLAMA_VALUEHEAD = os.getenv("TINY_LLAMA_VALUEHEAD", "llamafactory/tiny-random-Llama-3-valuehead")

INFER_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "template": "llama3",
    "infer_dtype": "float16",
}


def test_base():
    model = load_infer_model(**INFER_ARGS)
    ref_model = load_reference_model(TINY_LLAMA3)
    compare_model(model, ref_model)


@pytest.mark.usefixtures("fix_valuehead_cpu_loading")
def test_valuehead():
    model = load_infer_model(add_valuehead=True, **INFER_ARGS)
    ref_model = load_reference_model(TINY_LLAMA_VALUEHEAD, add_valuehead=True)
    compare_model(model, ref_model)


@pytest.mark.usefixtures("fix_valuehead_cpu_loading")
def test_reward_scores_with_padded_inputs(monkeypatch):
    model = load_infer_model(add_valuehead=True, **INFER_ARGS)
    tokenizer = AutoTokenizer.from_pretrained(TINY_LLAMA3, padding_side="right")
    tokenizer.pad_token = tokenizer.eos_token
    texts = ["Hi", "This is a longer reply."]
    backbone = model.pretrained_model
    original_forward = backbone.forward
    positions = []

    def record_positions(module, args):
        positions.append(args[0].shape[1])

    def full_forward(*args, **kwargs):
        assert "logits_to_keep" not in kwargs
        return original_forward(*args, **kwargs)

    with backbone.get_output_embeddings().register_forward_pre_hook(record_positions):
        scores = HuggingfaceEngine._get_scores(model, tokenizer, texts)
        monkeypatch.setattr(backbone, "forward", full_forward)
        reference = HuggingfaceEngine._get_scores(model, tokenizer, texts)

    torch.testing.assert_close(scores, reference, rtol=0, atol=0)
    assert positions[0] == 1
    assert positions[1] > 1
