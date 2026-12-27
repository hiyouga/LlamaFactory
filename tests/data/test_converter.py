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


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    "call_ids, response_ids, expected",
    [
        (("b", "a"), ("a", "b"), ("second", "first")),
        (("b", "a"), ("b", "a"), ("first", "second")),
        ((None, None), (None, None), ("first", "second")),
        (("b", ""), ("", "b"), ("first", "second")),
        (("b", "a"), ("a", None), ("first", "second")),
        (("b", "a"), ("a", "other"), ("first", "second")),
        (("b", "a"), ("a", "a"), ("first", "second")),
        (("a", "a"), ("b", "a"), ("first", "second")),
    ],
)
def test_openai_parallel_tool_responses(call_ids, response_ids, expected):
    dataset_attr = DatasetAttr(
        "hf_hub",
        "test",
        formatting="openai",
        messages="messages",
        role_tag="role",
        content_tag="content",
        user_tag="user",
        assistant_tag="assistant",
        observation_tag="tool",
    )
    converter = get_dataset_converter("openai", dataset_attr, DataArguments())
    calls = [
        {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": args}}
        for call_id, args in zip(call_ids, ('{"city":"Paris"}', '{"city":"Rome"}'))
    ]
    messages = [
        {"role": "user", "content": "Compare temperatures."},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": response_ids[0], "content": "first"},
        {"role": "tool", "tool_call_id": response_ids[1], "content": "second"},
        {"role": "assistant", "content": "", "tool_calls": list(reversed(calls))},
        {"role": "tool", "tool_call_id": "a", "content": "third"},
        {"role": "tool", "tool_call_id": "b", "content": "fourth"},
        {"role": "assistant", "content": "Done."},
    ]
    prompt = converter({"messages": messages})["_prompt"]
    assert prompt[2] == {
        "role": Role.OBSERVATION.value,
        "content": "\n</tool_response>\n<tool_response>\n".join(expected),
    }
    assert prompt[4] == {"role": Role.OBSERVATION.value, "content": "third\n</tool_response>\n<tool_response>\nfourth"}
