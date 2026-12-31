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

from llamafactory.data import Role
from llamafactory.data.converter import get_dataset_converter
from llamafactory.data.parser import DatasetAttr
from llamafactory.hparams import DataArguments


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_alpaca_converter():
    dataset_attr = DatasetAttr("hf_hub", "llamafactory/tiny-supervised-dataset")
    data_args = DataArguments()
    example = {
        "instruction": "Solve the math problem.",
        "input": "3 + 4",
        "output": "The answer is 7.",
    }
    dataset_converter = get_dataset_converter("alpaca", dataset_attr, data_args)
    assert dataset_converter(example) == {
        "_prompt": [{"role": Role.USER.value, "content": "Solve the math problem.\n3 + 4"}],
        "_response": [{"role": Role.ASSISTANT.value, "content": "The answer is 7."}],
        "_system": "",
        "_tools": "",
        "_images": None,
        "_videos": None,
        "_audios": None,
    }


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_sharegpt_converter():
    dataset_attr = DatasetAttr("hf_hub", "llamafactory/tiny-supervised-dataset")
    data_args = DataArguments()
    example = {
        "conversations": [
            {"from": "system", "value": "You are a helpful assistant."},
            {"from": "human", "value": "Solve the math problem.\n3 + 4"},
            {"from": "gpt", "value": "The answer is 7."},
        ]
    }
    dataset_converter = get_dataset_converter("sharegpt", dataset_attr, data_args)
    assert dataset_converter(example) == {
        "_prompt": [{"role": Role.USER.value, "content": "Solve the math problem.\n3 + 4"}],
        "_response": [{"role": Role.ASSISTANT.value, "content": "The answer is 7."}],
        "_system": "You are a helpful assistant.",
        "_tools": "",
        "_images": None,
        "_videos": None,
        "_audios": None,
    }


def _make_openai_attr() -> DatasetAttr:
    """Create a DatasetAttr configured for OpenAI-format messages."""
    attr = DatasetAttr("hf_hub", "test", formatting="openai")
    attr.messages = "messages"
    attr.role_tag = "role"
    attr.content_tag = "content"
    attr.user_tag = "user"
    attr.assistant_tag = "assistant"
    attr.system_tag = "system"
    attr.observation_tag = "tool"
    attr.function_tag = "function"
    return attr


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_default_thinking():
    """When enable_thinking is True (default), system prompt should not be modified."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()  # enable_thinking defaults to True
    example = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert result["_system"] == "", f"Expected empty system, got: {result['_system']!r}"


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_thinking_disabled():
    """When enable_thinking is False, 'detailed thinking off' should be injected."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()
    data_args.enable_thinking = False
    example = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert result["_system"] == "detailed thinking off", (
        f"Expected 'detailed thinking off', got: {result['_system']!r}"
    )


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_thinking_disabled_with_existing_system():
    """When enable_thinking is False and system is set, should append 'detailed thinking off'."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()
    data_args.enable_thinking = False
    example = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert "detailed thinking off" in result["_system"], (
        f"Expected 'detailed thinking off' in system, got: {result['_system']!r}"
    )
    assert "You are a helpful assistant." in result["_system"]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_thinking_disabled_preserves_existing_directive():
    """When system already contains 'detailed thinking on/off', should not duplicate."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()
    data_args.enable_thinking = False
    example = {
        "messages": [
            {"role": "system", "content": "You are helpful. detailed thinking on"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert result["_system"] == "You are helpful. detailed thinking on", f"Got: {result['_system']!r}"


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_thinking_none():
    """When enable_thinking is None, system prompt should not be modified."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()
    data_args.enable_thinking = None
    example = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert result["_system"] == "", f"Expected empty system, got: {result['_system']!r}"


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_converter_default_thinking_with_system():
    """When enable_thinking is True and system is set, should not inject thinking directive."""
    dataset_attr = _make_openai_attr()
    data_args = DataArguments()  # enable_thinking defaults to True
    example = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
    }
    dataset_converter = get_dataset_converter("openai", dataset_attr, data_args)
    result = dataset_converter(example)
    assert result["_system"] == "You are a helpful assistant.", f"Got: {result['_system']!r}"
