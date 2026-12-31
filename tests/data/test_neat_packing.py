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
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
from llamafactory.extras.constants import IGNORE_INDEX


@pytest.mark.parametrize(
    "attn_implementation,neat_packing,block_diag_attn,attention_mask,expected_labels",
    [
        ("sdpa", True, True, [1, 1, 2, 2, 0], [2, 3, IGNORE_INDEX, 5, IGNORE_INDEX]),
        ("flash_attention_2", True, True, [1, 1, 2, 2, 0], [2, 3, IGNORE_INDEX, 5]),
        ("sdpa", False, True, [1, 1, 2, 2, 0], [2, 3, IGNORE_INDEX, 5, IGNORE_INDEX]),
        ("sdpa", False, False, [1, 1, 1, 1, 1], [2, 3, 4, 5, IGNORE_INDEX]),
    ],
)
def test_neat_packing_masks_cross_sequence_targets(
    attn_implementation, neat_packing, block_diag_attn, attention_mask, expected_labels
):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
    )
    text_plugin = SimpleNamespace(image_token=None, audio_token=None, get_mm_inputs=lambda *args: {})
    collator = SFTDataCollatorWith4DAttentionMask(
        tokenizer=tokenizer,
        template=SimpleNamespace(mm_plugin=text_plugin),
        block_diag_attn=block_diag_attn,
        attn_implementation=attn_implementation,
        neat_packing=neat_packing,
    )
    batch = collator(
        [
            {
                "input_ids": [2, 3, 4, 5, 0],
                "attention_mask": attention_mask,
                "position_ids": [0, 1, 0, 1, 0],
                "labels": [2, 3, 4, 5, IGNORE_INDEX],
            }
        ]
    )

    assert batch["labels"].tolist() == [expected_labels]
