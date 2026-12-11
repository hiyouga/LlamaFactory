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

from llamafactory.data.processor.feedback import FeedbackDatasetProcessor
from llamafactory.data.processor.pairwise import PairwiseDatasetProcessor
from llamafactory.data.processor.processor_utils import infer_seqlen, mask_thinking_tokens
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    "test_input,test_output",
    [
        ((3000, 2000, 1000), (600, 400)),
        ((2000, 3000, 1000), (400, 600)),
        ((1000, 100, 1000), (900, 100)),
        ((100, 1000, 1000), (100, 900)),
        ((100, 500, 1000), (100, 500)),
        ((500, 100, 1000), (500, 100)),
        ((10, 10, 1000), (10, 10)),
    ],
)
def test_infer_seqlen(test_input: tuple[int, int, int], test_output: tuple[int, int]):
    assert test_output == infer_seqlen(*test_input)


class _DummyTokenizer:
    eos_token_id = 99

    def __init__(self, vocab: dict[str, list[int]]):
        self._vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._vocab.get(text, []))


class _DummyMMPlugin:
    def process_messages(self, messages, images, videos, audios, processor):
        return messages

    def process_token_ids(self, source_ids, target_ids, images, videos, audios, tokenizer, processor):
        return source_ids, target_ids


def test_mask_thinking_tokens_masks_until_closing_marker():
    tokenizer = _DummyTokenizer({"</think>": [101]})
    template = SimpleNamespace(thought_words=("<think>", "</think>"))

    target_ids = [100, 10, 11, 101, 20, 21, 99]
    labels = mask_thinking_tokens(target_ids, template, tokenizer)
    assert labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 20, 21, 99]


def test_mask_thinking_tokens_falls_back_to_stripped_marker():
    tokenizer = _DummyTokenizer({"\n</think>\n\n": [50, 101, 51], "</think>": [101]})
    template = SimpleNamespace(thought_words=("<think>\n", "\n</think>\n\n"))

    # Preceding newline merged into token 12, so only stripped "</think>" matches.
    target_ids = [100, 12, 101, 51, 20, 21]
    labels = mask_thinking_tokens(target_ids, template, tokenizer)
    assert labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 51, 20, 21]


def test_mask_thinking_tokens_preserves_unmasked_when_missing_or_empty_answer():
    tokenizer = _DummyTokenizer({"\n</think>\n\n": [50, 101, 51], "</think>": [101]})
    template = SimpleNamespace(thought_words=("<think>\n", "\n</think>\n\n"))

    # No closing marker -> keep all target tokens.
    no_marker = [10, 11, 12]
    assert mask_thinking_tokens(no_marker, template, tokenizer) == no_marker

    # Closing marker ends the sequence with zero answer tokens -> do not mask everything to IGNORE_INDEX.
    empty_answer = [100, 10, 50, 101, 51]
    assert mask_thinking_tokens(empty_answer, template, tokenizer) == empty_answer


def test_mask_thinking_loss_in_processors_and_data_args():
    tokenizer = _DummyTokenizer({"</think>": [101]})

    class _DummyTemplate:
        thought_words = ("<think>", "</think>")
        preserve_thinking = False
        efficient_eos = False
        mm_plugin = _DummyMMPlugin()

        def encode_multiturn(self, tok, messages, system, tools, discarding_history_cot=False):
            return [([1, 2], [100, 10, 101, 20, 21])]

        def encode_oneturn(self, tok, messages, system, tools):
            if messages[-1]["content"] == "chosen":
                return [1, 2], [100, 10, 101, 30, 31]
            return [1, 2], [100, 11, 12, 101, 40, 41]

    template = _DummyTemplate()
    data_args = DataArguments(cutoff_len=128, mask_thinking_loss=True)

    sft_proc = SupervisedDatasetProcessor(template=template, tokenizer=tokenizer, processor=None, data_args=data_args)
    input_ids, labels = sft_proc._encode_data_example(
        prompt=[{"role": "user", "content": "q"}],
        response=[{"role": "assistant", "content": "a"}],
        system=None,
        tools=None,
        images=[],
        videos=[],
        audios=[],
    )
    assert input_ids == [1, 2, 100, 10, 101, 20, 21]
    assert labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 20, 21]

    dpo_proc = PairwiseDatasetProcessor(template=template, tokenizer=tokenizer, processor=None, data_args=data_args)
    c_ids, c_labels, r_ids, r_labels = dpo_proc._encode_data_example(
        prompt=[{"role": "user", "content": "q"}],
        response=[{"role": "assistant", "content": "chosen"}, {"role": "assistant", "content": "rejected"}],
        system=None,
        tools=None,
        images=[],
        videos=[],
        audios=[],
    )
    assert c_ids == [1, 2, 100, 10, 101, 30, 31]
    assert c_labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 30, 31]
    assert r_ids == [1, 2, 100, 11, 12, 101, 40, 41]
    assert r_labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 40, 41]

    kto_proc = FeedbackDatasetProcessor(template=template, tokenizer=tokenizer, processor=None, data_args=data_args)
    k_ids, k_labels, kl_ids, kl_labels, tag = kto_proc._encode_data_example(
        prompt=[{"role": "user", "content": "q"}],
        response=[{"role": "assistant", "content": "chosen"}, {"role": "assistant", "content": ""}],
        kl_response=[{"role": "assistant", "content": ""}, {"role": "assistant", "content": "rejected"}],
        system=None,
        tools=None,
        images=[],
        videos=[],
        audios=[],
    )
    assert tag is True
    assert k_ids == [1, 2, 100, 10, 101, 30, 31]
    assert k_labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 30, 31]
    assert kl_ids == [1, 2, 100, 11, 12, 101, 40, 41]
    assert kl_labels == [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 40, 41]

    with pytest.raises(ValueError, match="mask_thinking_loss"):
        DataArguments(mask_thinking_loss=True, train_on_prompt=True)
