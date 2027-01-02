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

"""Regression tests for the preference-pair attention mask (RM / DPO).

A preference row packs the chosen and the rejected document back to back. The rejected
answer must not be able to attend to the chosen one, otherwise the pair rewards are coupled.
"""

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from llamafactory.v1.core.utils.attention import make_document_attention_mask


def _position_ids(token_type_ids: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len = token_type_ids.shape
    arange = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
    chosen, rejected = token_type_ids == 1, token_type_ids == 2
    position_ids = torch.zeros_like(token_type_ids)
    position_ids[chosen] = arange[chosen]
    position_ids[rejected] = (arange - chosen.sum(dim=1, keepdim=True))[rejected]
    return position_ids


def _tiny_model(attn_implementation: str) -> LlamaForCausalLM:
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attn_implementation=attn_implementation,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).eval()


def _preference_row() -> tuple[torch.Tensor, torch.Tensor]:
    # [chosen 7 | pad 1 | rejected 7 | pad 1]
    input_ids = torch.arange(1, 17).reshape(1, -1)
    token_type_ids = torch.tensor([[1] * 7 + [0] + [2] * 7 + [0]])
    return input_ids, token_type_ids


def _hidden(model, input_ids, attention_mask, position_ids):
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
    return outputs.hidden_states[-1]


def test_document_mask_is_block_diagonal():
    _, token_type_ids = _preference_row()
    mask = make_document_attention_mask(token_type_ids)

    assert mask.shape == (1, 1, 16, 16)
    allowed = mask[0, 0] == 0
    # every query attends to itself
    assert torch.equal(allowed, allowed & torch.ones(16, 16, dtype=torch.bool).tril())
    # no chosen token is visible from the rejected document and vice versa
    assert not allowed[8:15, :8].any()
    assert not allowed[:7, 8:15].any()
    # padding positions are masked out
    assert not allowed[:, 7].any()
    assert not allowed[:, 15].any()
    assert not allowed[7].any()
    assert not allowed[15].any()


def test_rejected_hidden_states_do_not_depend_on_chosen_tokens():
    """The core of issue #11251: editing the chosen answer must not move the rejected states."""
    input_ids, token_type_ids = _preference_row()
    position_ids = _position_ids(token_type_ids)
    rejected_positions = (token_type_ids[0] == 2).nonzero().flatten()

    edited = input_ids.clone()
    edited[0, token_type_ids[0] == 1] = torch.arange(100, 107)

    for attn_implementation in ("sdpa", "eager"):
        model = _tiny_model(attn_implementation)
        mask = make_document_attention_mask(token_type_ids)
        base = _hidden(model, input_ids, mask, position_ids)
        changed = _hidden(model, edited, mask, position_ids)

        torch.testing.assert_close(base[0, rejected_positions], changed[0, rejected_positions], rtol=0, atol=0)


def test_two_dimensional_mask_does_not_isolate_documents():
    """Guards the regression itself: a 2D document mask is read as a padding mask only."""
    input_ids, token_type_ids = _preference_row()
    position_ids = _position_ids(token_type_ids)
    rejected_positions = (token_type_ids[0] == 2).nonzero().flatten()

    edited = input_ids.clone()
    edited[0, token_type_ids[0] == 1] = torch.arange(100, 107)

    model = _tiny_model("sdpa")
    base = _hidden(model, input_ids, token_type_ids, position_ids)
    changed = _hidden(model, edited, token_type_ids, position_ids)

    delta = (base[0, rejected_positions] - changed[0, rejected_positions]).abs().max()
    assert delta > 1e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_document_mask_is_dtype_independent(dtype):
    input_ids, token_type_ids = _preference_row()
    position_ids = _position_ids(token_type_ids)
    rejected_positions = (token_type_ids[0] == 2).nonzero().flatten()

    edited = input_ids.clone()
    edited[0, token_type_ids[0] == 1] = torch.arange(100, 107)

    model = _tiny_model("sdpa").to(dtype)
    mask = make_document_attention_mask(token_type_ids).to(dtype)
    base = _hidden(model, input_ids, mask, position_ids)
    changed = _hidden(model, edited, mask, position_ids)

    torch.testing.assert_close(base[0, rejected_positions], changed[0, rejected_positions], rtol=0, atol=0)
