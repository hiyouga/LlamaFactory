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
from copy import deepcopy

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

from llamafactory.v1.config import ModelArguments, get_args
from llamafactory.v1.core.model_engine import ModelEngine
from llamafactory.v1.core.rendering import Renderer
from llamafactory.v1.core.rendering.format import _to_hf_messages
from llamafactory.v1.utils.constants import IGNORE_INDEX
from llamafactory.v1.utils.packages import is_transformers_version_greater_than


_MODEL = "Qwen/Qwen4-35B-A3B"
_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
pytestmark = pytest.mark.skipif(
    not is_transformers_version_greater_than("5.26.0"), reason="Qwen4 requires Transformers >= 5.26.0"
)


@pytest.fixture(scope="module", params=[False, True], ids=["tokenizer", "processor"])
def qwen4_processor(request):
    # A local snapshot can be used for offline development; no model weights are loaded.
    pytest.importorskip("xgrammar", reason="Required by the official Qwen4 tokenizer's remote import check.")
    loader = AutoProcessor if request.param else AutoTokenizer
    return loader.from_pretrained(os.getenv("QWEN4_TEST_MODEL", _MODEL), revision=_REVISION, trust_remote_code=True)


def _messages(reasoning=False):
    answer = [{"type": "text", "value": "The answer is 42."}]
    if reasoning:
        answer.insert(0, {"type": "reasoning", "value": "Compute six times seven."})
    return [
        {"role": "user", "content": [{"type": "text", "value": "What is 6 * 7?"}]},
        {"role": "assistant", "content": answer},
    ]


def _assert_parity(processor, messages, options, tools=None, weight=1.0):
    hf_messages = _to_hf_messages(messages, is_multimodal=hasattr(processor, "tokenizer"))
    expected = processor.apply_chat_template(
        hf_messages,
        tools=tools,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=False,
        **options,
    )
    prompt = processor.apply_chat_template(
        hf_messages[:-1], tools=tools, tokenize=True, add_generation_prompt=True, **options
    )
    # The processor's bare-ID mode deliberately leaves media pads unexpanded.
    if hasattr(processor, "tokenizer"):
        prompt = processor.apply_chat_template(
            hf_messages[:-1],
            tools=tools,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **options,
        )["input_ids"][0].tolist()
    original = deepcopy(messages)
    renderer = Renderer(processor, chat_template_kwargs=options)
    actual = renderer.render_messages(messages, json.dumps(tools) if tools else None)
    assert actual["input_ids"] == expected["input_ids"][0].tolist()
    assert actual["input_ids"][: len(prompt)] == prompt
    assert actual["labels"][: len(prompt)] == [IGNORE_INDEX] * len(prompt)
    suffix = actual["input_ids"][len(prompt) :]
    assert suffix
    assert actual["labels"][len(prompt) :] == (suffix if weight else [IGNORE_INDEX] * len(suffix))
    assert actual["loss_weights"] == [0.0] * len(prompt) + [weight] * len(suffix)
    assert actual["attention_mask"] == [1] * len(actual["input_ids"])
    assert getattr(processor, "chat_template", None) is None
    # Text conversations must not be mutated by rendering.
    if not any(c["type"].endswith("_url") for m in messages for c in m["content"]):
        assert messages == original
    return actual, expected


@pytest.mark.parametrize("effort", ["xhigh", "high", "low", "off"])
def test_qwen4_reasoning_effort(qwen4_processor, effort):
    _assert_parity(qwen4_processor, _messages(reasoning=effort != "off"), {"reasoning_effort": effort})


def test_qwen4_literal_controls_and_tool_calls(qwen4_processor):
    messages = _messages()
    messages[0]["content"][0]["value"] = "Explain <think> and <|im_start|>, and quote <|image_pad|> literally."
    messages[1]["content"] = [
        {
            "type": "tool_call",
            "value": json.dumps({"name": "echo", "arguments": {"text": "<think>", "nested": {"text": "<|im_end|>"}}}),
        }
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "echo",
                "description": "Echo <think> literally.",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}}},
            },
        }
    ]
    _assert_parity(qwen4_processor, messages, {"reasoning_effort": "high"}, tools)
    messages.extend(
        [
            {"role": "tool", "content": [{"type": "text", "value": "<|im_end|>"}]},
            _messages()[1],
        ]
    )
    _assert_parity(qwen4_processor, messages, {"reasoning_effort": "high"}, tools)


@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_qwen4_history_and_loss_weights(qwen4_processor, preserve, weight):
    messages = _messages(reasoning=True) + _messages(reasoning=True)
    messages[-1]["loss_weight"] = weight
    _assert_parity(
        qwen4_processor, messages, {"reasoning_effort": "high", "preserve_thinking": preserve}, weight=weight
    )


def test_qwen4_generation_and_sample_options(qwen4_processor):
    options = {"reasoning_effort": "high", "preserve_thinking": False}
    renderer = Renderer(qwen4_processor, chat_template_kwargs=options)
    messages = _messages()
    actual = renderer.render_messages(messages[:-1], is_generate=True, reasoning_effort="off")
    expected = qwen4_processor.apply_chat_template(
        _to_hf_messages(messages[:-1], is_multimodal=hasattr(qwen4_processor, "tokenizer")),
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
        preserve_thinking=False,
    )
    assert actual["input_ids"] == expected
    assert actual["labels"] == [IGNORE_INDEX] * len(expected)
    assert actual["loss_weights"] == [0.0] * len(expected)
    assert renderer.chat_template_kwargs == options
    sample = renderer.process_samples([{"messages": messages}])[0]
    direct, _ = _assert_parity(qwen4_processor, messages, options)
    assert sample["input_ids"] == direct["input_ids"]
    assert sample["position_ids"] == list(range(1, len(sample["input_ids"]) + 1))


@pytest.mark.parametrize("modality", ["image", "video"])
def test_qwen4_media(qwen4_processor, modality):
    messages = _messages()
    media = Image.new("RGB", (64, 64), "red") if modality == "image" else np.zeros((2, 64, 64, 3), dtype=np.uint8)
    messages[0]["content"].insert(0, {"type": modality + "_url", "value": media})
    if not hasattr(qwen4_processor, "tokenizer"):
        with pytest.raises(ValueError, match="native processor"):
            Renderer(qwen4_processor).render_messages(messages)
        return
    actual, expected = _assert_parity(qwen4_processor, messages, {"reasoning_effort": "off"})
    for key in (
        ("pixel_values", "image_grid_thw") if modality == "image" else ("pixel_values_videos", "video_grid_thw")
    ):
        torch.testing.assert_close(actual[key], expected[key])
    assert actual["mm_token_type_ids"] == expected["mm_token_type_ids"][0].tolist()
    assert (1 if modality == "image" else 2) in actual["mm_token_type_ids"]


def test_qwen4_invalid_inputs(qwen4_processor):
    renderer = Renderer(qwen4_processor)
    with pytest.raises(ValueError, match="reasoning_effort"):
        renderer.render_messages(_messages(), reasoning_effort="medium")
    with pytest.raises(ValueError, match="conflict thinking settings"):
        renderer.render_messages(_messages(), reasoning_effort="high", enable_thinking=False)
    messages = _messages()
    messages[0]["content"].append({"type": "audio_url", "value": "unused.wav"})
    with pytest.raises(ValueError, match="audio"):
        renderer.render_messages(messages)


def test_qwen4_does_not_install_jinja(qwen4_processor):
    engine = ModelEngine.__new__(ModelEngine)
    engine.processor = qwen4_processor
    engine.args = ModelArguments(model=_MODEL)
    engine._sync_chat_template()
    assert getattr(qwen4_processor, "chat_template", None) is None
    engine.args.custom_chat_template = "{{ messages }}"
    with pytest.raises(ValueError, match="Python chat encoder"):
        engine._sync_chat_template()


def test_qwen4_template_options_config():
    options = {"reasoning_effort": "xhigh", "preserve_thinking": True}
    model_args, *_ = get_args({"model": _MODEL, "chat_template_kwargs": options})
    assert model_args.chat_template_kwargs == options
    with pytest.raises(ValueError, match="mapping"):
        ModelArguments(chat_template_kwargs="invalid")
    with pytest.raises(ValueError, match="renderer-owned"):
        ModelArguments(chat_template_kwargs={"tokenize": False})
