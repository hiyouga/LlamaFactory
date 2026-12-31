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

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import Idefics3ImageProcessor, Idefics3Processor, PreTrainedTokenizerFast

from llamafactory.v1.core.rendering import Renderer
from llamafactory.v1.core.utils.batching import _collate_micro_batch, _inject_dummy_into_collated
from llamafactory.v1.utils.constants import IGNORE_INDEX


@pytest.fixture
def renderer():
    backend = Tokenizer(WordLevel({"[UNK]": 0, "1": 1, ">": 2, "Example": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.add_special_tokens(["<doctag>", "</doctag>", "<loc_", "<|im_start|>", "<end_of_utterance>"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    image_processor = Idefics3ImageProcessor(size={"longest_edge": 64}, max_image_size={"longest_edge": 32})
    chat_template = (
        "<|im_start|>{% for message in messages %}{{ message.role | capitalize }}: "
        "{% for block in message.content %}"
        "{% if block.type == 'image' %}<image>{% elif block.type == 'text' %}{{ block.text }}{% endif %}"
        "{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}Assistant: {% endif %}"
    )
    processor = Idefics3Processor(image_processor, tokenizer, image_seq_len=4, chat_template=chat_template)
    return Renderer(processor)


def test_doc_tags_are_supervised_and_control_tokens_are_escaped(renderer):
    result = renderer.render_messages(
        [
            {"role": "user", "content": [{"type": "text", "value": "Region <loc_1> <image>"}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "value": "<doctag><loc_1>Example</doctag><|im_start|>"}],
            },
        ]
    )
    tokenizer = renderer.processor.tokenizer
    labels = [token for token in result["labels"] if token != IGNORE_INDEX]
    expected = tokenizer.encode("<doctag><loc_1>Example</doctag>", add_special_tokens=False)
    assert labels[: len(expected)] == expected
    assert labels[-1] == tokenizer.convert_tokens_to_ids("<end_of_utterance>")
    assert result["input_ids"].count(tokenizer.convert_tokens_to_ids("<loc_")) == 2
    assert result["input_ids"].count(tokenizer.convert_tokens_to_ids("<|im_start|>")) == 1
    assert renderer.processor.image_token_id not in result["input_ids"]


def _render_image(renderer, size=None):
    content = [{"type": "text", "value": "Convert the page."}]
    if size is not None:
        content.insert(0, {"type": "image_url", "value": Image.new("RGB", size, "red")})
    return renderer.render_messages(
        [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "value": "<doctag>Example</doctag>"}]},
        ]
    )


def test_tiled_images_follow_text_rows(renderer):
    wide, text, square = (_render_image(renderer, size) for size in [(64, 16), None, (64, 64)])
    batch = _collate_micro_batch([wide, text, square], cutoff_len=128)
    wide_tiles = wide["pixel_values"].size(1)
    square_tiles = square["pixel_values"].size(1)
    assert wide_tiles < square_tiles
    assert batch["pixel_values"].shape[:2] == (3, square_tiles)
    assert batch["mm_token_type_ids"].sum(dim=1).tolist() == [wide_tiles * 4, 0, square_tiles * 4]
    for key in ("pixel_values", "pixel_attention_mask"):
        torch.testing.assert_close(batch[key][0, :wide_tiles], wide[key][0])
        torch.testing.assert_close(batch[key][2], square[key][0])
        assert not batch[key][0, wide_tiles:].any()
        assert not batch[key][1].any()
    with pytest.raises(ValueError, match="Truncation would remove image placeholder tokens"):
        _collate_micro_batch([square], cutoff_len=10)


def test_tiled_dummy_image_keeps_text_batch_dimension(renderer):
    text = _render_image(renderer)
    batch = _collate_micro_batch([text, text], cutoff_len=128)
    fragment = renderer.get_dummy_media_fragment("image")
    _inject_dummy_into_collated(batch, fragment, marker=1)
    for key in ("pixel_values", "pixel_attention_mask"):
        torch.testing.assert_close(batch[key][:1], fragment[key])
        assert not batch[key][1].any()
    assert (batch["labels"][:, -len(fragment["input_ids"]) :] == IGNORE_INDEX).all()
