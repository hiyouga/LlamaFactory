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
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor

from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.data.collator import PairwiseDataCollatorWithPadding
from llamafactory.data.processor.pairwise import PairwiseDatasetProcessor
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments


def _make_pairwise_processor(with_video_token=True):
    special_tokens = [
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    if not with_video_token:
        special_tokens.remove("<|video_pad|>")
    vocab = ["[PAD]", "[UNK]", *special_tokens, "user", "assistant", "system", "text", "yes", "no"]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        additional_special_tokens=special_tokens,
    )
    image_processor = Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=112 * 112)
    processor = SimpleNamespace(image_processor=image_processor)
    data_args = DataArguments(template="qwen2_vl", cutoff_len=128)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    return PairwiseDatasetProcessor(template, tokenizer, processor, data_args)


@pytest.fixture
def pairwise_processor():
    return _make_pairwise_processor()


def _examples(with_images=True):
    images = [Image.new("RGB", (56, 56)), Image.new("RGB", (112, 112))] if with_images else []
    prefix = "<image> text <image> " if with_images else ""
    return {
        "_prompt": [[{"role": "user", "content": prefix + "text " * 32}]],
        "_response": [[{"role": "assistant", "content": "yes"}, {"role": "assistant", "content": "no no"}]],
        "_system": [None],
        "_tools": [None],
        "_images": [images],
        "_videos": [None],
        "_audios": [None],
    }


@pytest.mark.parametrize("removed_media_tokens", [1, 2, 16, 18])
def test_pairwise_rejects_truncated_visual_span(pairwise_processor, removed_media_tokens):
    examples = _examples()
    full = pairwise_processor.preprocess_dataset(examples)
    tokenizer = pairwise_processor.tokenizer
    end_token = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    last_media_end = max(i for i, token in enumerate(full["chosen_input_ids"][0]) if token == end_token) + 1
    target_len = max(
        sum(label != IGNORE_INDEX for label in full[f"{key}_labels"][0]) for key in ("chosen", "rejected")
    )
    pairwise_processor.data_args.cutoff_len = last_media_end + target_len - removed_media_tokens

    with pytest.raises(ValueError, match="cutoff_len.*image_max_pixels"):
        pairwise_processor.preprocess_dataset(examples)


def test_pairwise_preserves_media_when_only_text_is_truncated(pairwise_processor):
    examples = _examples()
    full = pairwise_processor.preprocess_dataset(examples)
    tokenizer = pairwise_processor.tokenizer
    end_token = tokenizer.convert_tokens_to_ids("<|vision_end|>")
    image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    last_media_end = max(i for i, token in enumerate(full["chosen_input_ids"][0]) if token == end_token) + 1
    target_len = max(
        sum(label != IGNORE_INDEX for label in full[f"{key}_labels"][0]) for key in ("chosen", "rejected")
    )
    cutoff = last_media_end + target_len
    pairwise_processor.data_args.cutoff_len = cutoff
    result = pairwise_processor.preprocess_dataset(examples)
    row = {key: value[0] for key, value in result.items()}

    for key in ("chosen", "rejected"):
        assert row[f"{key}_input_ids"][:last_media_end] == full[f"{key}_input_ids"][0][:last_media_end]
        assert row[f"{key}_labels"][:last_media_end] == [IGNORE_INDEX] * last_media_end
        assert list(filter(lambda label: label != IGNORE_INDEX, row[f"{key}_labels"])) == list(
            filter(lambda label: label != IGNORE_INDEX, full[f"{key}_labels"][0])
        )
        assert len(row[f"{key}_input_ids"]) <= cutoff

    collator = PairwiseDataCollatorWithPadding(
        tokenizer=tokenizer, template=pairwise_processor.template, processor=pairwise_processor.processor
    )
    batch = collator([row])
    # Both candidates retain the complete 4-token and 16-token image grids.
    assert batch["image_grid_thw"].prod(dim=-1).tolist() == [16, 64, 16, 64]
    assert batch["input_ids"].eq(image_token).sum(dim=-1).tolist() == [20, 20]


def test_pairwise_text_only_truncation_unchanged(pairwise_processor):
    examples = _examples(with_images=False)
    pairwise_processor.data_args.cutoff_len = 24
    result = pairwise_processor.preprocess_dataset(examples)
    assert len(result["rejected_input_ids"][0]) == pairwise_processor.data_args.cutoff_len
    assert len(result["chosen_input_ids"][0]) < pairwise_processor.data_args.cutoff_len


@pytest.mark.parametrize("swapped", [False, True])
def test_pairwise_rejects_media_cut_from_only_one_response(pairwise_processor, swapped):
    examples = _examples()
    examples["_prompt"] = [[{"role": "user", "content": "text"}]]
    early_images = "<image> <image> yes " + "text " * 32
    late_images = "text " * 32 + "<image> <image> no"
    examples["_response"] = [
        [
            {"role": "assistant", "content": early_images},
            {"role": "assistant", "content": late_images},
        ]
    ]
    if swapped:
        examples["_response"][0].reverse()

    full = pairwise_processor.preprocess_dataset(examples)
    early_key = "rejected" if swapped else "chosen"
    end_token = pairwise_processor.tokenizer.convert_tokens_to_ids("<|vision_end|>")
    last_media_end = max(i for i, token in enumerate(full[f"{early_key}_input_ids"][0]) if token == end_token) + 1
    pairwise_processor.data_args.cutoff_len = last_media_end + 2

    with pytest.raises(ValueError, match="cutoff_len.*image_max_pixels"):
        pairwise_processor.preprocess_dataset(examples)


def test_pairwise_preserves_media_when_only_response_text_is_truncated(pairwise_processor):
    examples = _examples()
    examples["_prompt"] = [[{"role": "user", "content": "<image> text <image>"}]]
    examples["_response"] = [
        [
            {"role": "assistant", "content": "yes " * 64},
            {"role": "assistant", "content": "no " * 64},
        ]
    ]
    full = pairwise_processor.preprocess_dataset(examples)
    prompt_len = sum(label == IGNORE_INDEX for label in full["chosen_labels"][0])
    cutoff = 2 * prompt_len + 1
    pairwise_processor.data_args.cutoff_len = cutoff
    result = pairwise_processor.preprocess_dataset(examples)
    for key in ("chosen", "rejected"):
        assert result[f"{key}_input_ids"][0] == full[f"{key}_input_ids"][0][:cutoff]
        assert result[f"{key}_labels"][0] == full[f"{key}_labels"][0][:cutoff]


def test_pairwise_preserves_visual_tokens_when_video_token_is_unknown():
    pairwise_processor = _make_pairwise_processor(with_video_token=False)
    examples = _examples()
    # Unknown text in the truncated suffix must not be mistaken for visual tokens.
    examples["_prompt"][0][0]["content"] += " unknown " * 16
    pairwise_processor.data_args.cutoff_len = 56
    result = pairwise_processor.preprocess_dataset(examples)
    image_token = pairwise_processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    assert result["chosen_input_ids"][0].count(image_token) == 20
    assert result["rejected_input_ids"][0].count(image_token) == 20


def test_pairwise_rejects_truncated_video_span(pairwise_processor):
    video_module = pytest.importorskip("transformers.models.qwen2_vl.video_processing_qwen2_vl")
    pairwise_processor.processor.video_processor = video_module.Qwen2VLVideoProcessor(
        min_pixels=56 * 56, max_pixels=56 * 56, min_frames=2
    )
    pairwise_processor.processor.model_input_names = []
    examples = _examples()
    examples["_prompt"][0][0]["content"] = "<image> text <image> <video> " + "text " * 32
    examples["_videos"] = [[[Image.new("RGB", (56, 56)) for _ in range(2)]]]
    full = pairwise_processor.preprocess_dataset(examples)
    tokenizer = pairwise_processor.tokenizer
    video_token = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    target_len = max(
        sum(label != IGNORE_INDEX for label in full[f"{key}_labels"][0]) for key in ("chosen", "rejected")
    )
    last_video_token = max(i for i, token in enumerate(full["chosen_input_ids"][0]) if token == video_token)
    pairwise_processor.data_args.cutoff_len = last_video_token + 2 + target_len
    result = pairwise_processor.preprocess_dataset(examples)
    row = {key: value[0] for key, value in result.items()}
    collator = PairwiseDataCollatorWithPadding(
        tokenizer=tokenizer, template=pairwise_processor.template, processor=pairwise_processor.processor
    )
    batch = collator([row])
    assert batch["input_ids"].eq(video_token).sum(dim=-1).tolist() == [4, 4]
    assert batch["video_grid_thw"].prod(dim=-1).tolist() == [16, 16]

    pairwise_processor.data_args.cutoff_len = last_video_token + target_len
    with pytest.raises(ValueError, match="cutoff_len.*video_max_pixels"):
        pairwise_processor.preprocess_dataset(examples)
