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
def test_openai_ranking_converter_preserves_tool_calls():
    dataset_attr = DatasetAttr(
        "file",
        "pairs.json",
        formatting="openai",
        ranking=True,
        messages="messages",
        chosen="chosen",
        rejected="rejected",
        role_tag="role",
        content_tag="content",
        user_tag="user",
        assistant_tag="assistant",
        observation_tag="tool",
    )
    data_args = DataArguments()
    converter = get_dataset_converter("openai", dataset_attr, data_args)

    def tool_call(city: str) -> dict:
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    "function": {"name": "weather", "arguments": json.dumps({"city": city}, ensure_ascii=False)},
                }
            ],
        }

    chosen_call = tool_call("Oslo")
    rejected_call = tool_call("München")
    row = converter(
        {
            "messages": [{"role": "user", "content": "Weather?"}],
            "chosen": chosen_call,
            "rejected": rejected_call,
        }
    )
    assert row["_response"] == [
        {
            "role": Role.FUNCTION.value,
            "content": json.dumps([chosen_call["tool_calls"][0]["function"]], ensure_ascii=False),
        },
        {
            "role": Role.FUNCTION.value,
            "content": json.dumps([rejected_call["tool_calls"][0]["function"]], ensure_ascii=False),
        },
    ]

    plain_row = converter(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "chosen": chosen_call,
            "rejected": {"role": "assistant", "content": "No tool needed."},
        }
    )
    assert plain_row["_response"] == [
        {
            "role": Role.FUNCTION.value,
            "content": json.dumps([chosen_call["tool_calls"][0]["function"]], ensure_ascii=False),
        },
        {"role": Role.ASSISTANT.value, "content": "No tool needed."},
    ]

    empty_calls_row = converter(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "chosen": {"role": "assistant", "content": "Hello", "tool_calls": []},
            "rejected": {"role": "assistant", "content": "Bye"},
        }
    )
    assert empty_calls_row["_response"] == [
        {"role": Role.ASSISTANT.value, "content": "Hello"},
        {"role": Role.ASSISTANT.value, "content": "Bye"},
    ]

    # Match history-loop serialization for tool_calls.
    non_ranking_attr = DatasetAttr(
        "file",
        "sft.json",
        formatting="openai",
        messages="messages",
        role_tag="role",
        content_tag="content",
        user_tag="user",
        assistant_tag="assistant",
        observation_tag="tool",
    )
    sft_row = get_dataset_converter("openai", non_ranking_attr, data_args)(
        {"messages": [{"role": "user", "content": "Weather?"}, chosen_call]}
    )
    assert row["_response"][0] == sft_row["_response"][0]
