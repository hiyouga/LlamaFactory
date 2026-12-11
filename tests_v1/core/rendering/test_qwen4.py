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

import json
import os

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from llamafactory.v1.core.rendering import Renderer
from llamafactory.v1.core.rendering.format import _to_hf_messages
from llamafactory.v1.utils.constants import IGNORE_INDEX
from llamafactory.v1.utils.packages import is_transformers_version_greater_than


pytestmark = pytest.mark.skipif(
    not is_transformers_version_greater_than("5.26.0"), reason="Qwen4 requires Transformers >= 5.26.0"
)


@pytest.fixture(scope="module", params=[AutoTokenizer, AutoProcessor], ids=["tokenizer", "processor"])
def qwen4_encoder(request):
    pytest.importorskip("xgrammar", reason="Required by the official Qwen4 tokenizer.")
    return request.param.from_pretrained(
        os.getenv("QWEN4_TEST_MODEL", "Qwen/Qwen4-35B-A3B"),
        revision="849378c8db0d4537b7c6731738147378729d8920",
        trust_remote_code=True,
    )


def _native_encoding(encoder, messages, *, generate=False, **kwargs):
    return encoder.apply_chat_template(
        _to_hf_messages(messages, is_multimodal=hasattr(encoder, "tokenizer")),
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=generate,
        **kwargs,
    )


def test_qwen4_text_and_tools(qwen4_encoder):
    tools = [{"type": "function", "function": {"name": "echo", "parameters": {"type": "object"}}}]
    messages = [
        {"role": "user", "content": [{"type": "text", "value": "Echo <think> literally."}]},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_call", "value": json.dumps({"name": "echo", "arguments": {"text": "<think>"}})}
            ],
        },
        {"role": "tool", "content": [{"type": "text", "value": "<think>"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "reasoning", "value": "The tool returned the literal string."},
                {"type": "text", "value": "Done."},
            ],
            "loss_weight": 0.5,
        },
    ]
    options = {"reasoning_effort": "high", "preserve_thinking": True}
    expected = _native_encoding(qwen4_encoder, messages, tools=tools, **options)["input_ids"][0].tolist()
    expected_prompt = _native_encoding(qwen4_encoder, messages[:-1], tools=tools, generate=True, **options)[
        "input_ids"
    ][0].tolist()

    renderer = Renderer(qwen4_encoder)
    rendered = renderer.render_messages(messages, tools=json.dumps(tools), **options)
    prompt = renderer.render_messages(messages[:-1], tools=json.dumps(tools), is_generate=True, **options)
    assert rendered["input_ids"] == expected
    assert prompt["input_ids"] == expected_prompt
    assert prompt["labels"] == [IGNORE_INDEX] * len(expected_prompt)
    assert rendered["labels"] == [IGNORE_INDEX] * len(expected_prompt) + expected[len(expected_prompt) :]
    assert rendered["loss_weights"] == [0.0] * len(expected_prompt) + [0.5] * (len(expected) - len(expected_prompt))
    assert getattr(qwen4_encoder, "chat_template", None) is None


@pytest.mark.parametrize("media_type", ["image", "video"])
def test_qwen4_media(qwen4_encoder, media_type):
    media = Image.new("RGB", (64, 64), "red") if media_type == "image" else np.zeros((2, 64, 64, 3), dtype=np.uint8)
    messages = [
        {"role": "user", "content": [{"type": f"{media_type}_url", "value": media}]},
        {"role": "assistant", "content": [{"type": "text", "value": "A square."}]},
    ]
    renderer = Renderer(qwen4_encoder)
    if not hasattr(qwen4_encoder, "tokenizer"):
        with pytest.raises(ValueError, match="native processor"):
            renderer.render_messages(messages)
        return

    expected = _native_encoding(qwen4_encoder, messages, enable_thinking=False)
    rendered = renderer.render_messages(messages)
    assert rendered["input_ids"] == expected["input_ids"][0].tolist()
    assert rendered["mm_token_type_ids"] == expected["mm_token_type_ids"][0].tolist()
    pixels = "pixel_values" if media_type == "image" else "pixel_values_videos"
    for key in (pixels, f"{media_type}_grid_thw"):
        torch.testing.assert_close(rendered[key], expected[key])


def test_qwen4_rejects_custom_jinja(qwen4_encoder, monkeypatch):
    monkeypatch.setattr(qwen4_encoder, "chat_template", "{{ messages }}", raising=False)
    with pytest.raises(ValueError, match="Python chat encoder"):
        Renderer(qwen4_encoder).render_messages(
            [{"role": "user", "content": [{"type": "text", "value": "Hello"}]}], is_generate=True
        )
