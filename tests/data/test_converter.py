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

import json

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


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_preference_tool_calls():
    dataset_attr = DatasetAttr(
        "file",
        "preferences.json",
        formatting="openai",
        ranking=True,
        messages="messages",
        chosen="chosen",
        rejected="rejected",
        role_tag="role",
        content_tag="content",
        user_tag="user",
        assistant_tag="assistant",
    )
    converter = get_dataset_converter("openai", dataset_attr, DataArguments())
    chosen = {"name": "tap", "arguments": '{"button":"Save"}'}
    rejected = {"name": "tap", "arguments": '{"button":"Cancel"}'}
    example = {
        "messages": [{"role": "user", "content": "Save this draft."}],
        "chosen": {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": chosen}]},
        "rejected": {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": rejected}]},
    }

    result = converter(example)
    assert result["_response"] == [
        {"role": Role.FUNCTION.value, "content": json.dumps([chosen])},
        {"role": Role.FUNCTION.value, "content": json.dumps([rejected])},
    ]

    example["rejected"] = {"role": "assistant", "content": "I cannot do that."}
    assert converter(example)["_response"] == [
        {"role": Role.FUNCTION.value, "content": json.dumps([chosen])},
        {"role": Role.ASSISTANT.value, "content": "I cannot do that."},
    ]
