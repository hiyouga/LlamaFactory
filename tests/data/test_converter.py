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


def _make_openai_ranking_attr() -> DatasetAttr:
    return DatasetAttr(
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


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_ranking_converter_tool_calls():
    oslo_fn = {"name": "weather", "arguments": json.dumps({"city": "Oslo"})}
    rome_fn = {"name": "weather", "arguments": json.dumps({"city": "Rome"})}
    convert = get_dataset_converter("openai", _make_openai_ranking_attr(), DataArguments())
    row = convert(
        {
            "messages": [{"role": "user", "content": "Weather in Oslo?"}],
            "chosen": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "id": "call_1", "function": oslo_fn}],
            },
            # Omit "content" key to verify optional content handling alongside tool_calls.
            "rejected": {
                "role": "assistant",
                "tool_calls": [{"type": "function", "id": "call_1", "function": rome_fn}],
            },
        }
    )
    assert row["_response"] == [
        {"role": Role.FUNCTION.value, "content": json.dumps([oslo_fn], ensure_ascii=False)},
        {"role": Role.FUNCTION.value, "content": json.dumps([rome_fn], ensure_ascii=False)},
    ]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_ranking_converter_mixed_tool_call_and_text():
    hist_fn = {"name": "search", "arguments": json.dumps({"q": "Oslo weather"})}
    chosen_fn = {"name": "weather", "arguments": json.dumps({"city": "Oslo"})}
    convert = get_dataset_converter("openai", _make_openai_ranking_attr(), DataArguments())
    row = convert(
        {
            "messages": [
                {"role": "user", "content": "Check Oslo weather."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"type": "function", "id": "call_0", "function": hist_fn}],
                },
                {"role": "tool", "content": "Found city Oslo."},
                {"role": "assistant", "content": "I found Oslo. Would you like the forecast?"},
                {"role": "user", "content": "Yes, please."},
            ],
            "chosen": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "id": "call_1", "function": chosen_fn}],
            },
            "rejected": {"role": "assistant", "content": "I cannot check the weather."},
        }
    )
    assert row["_prompt"] == [
        {"role": Role.USER.value, "content": "Check Oslo weather."},
        {"role": Role.FUNCTION.value, "content": json.dumps([hist_fn], ensure_ascii=False)},
        {"role": Role.OBSERVATION.value, "content": "Found city Oslo."},
        {"role": Role.ASSISTANT.value, "content": "I found Oslo. Would you like the forecast?"},
        {"role": Role.USER.value, "content": "Yes, please."},
    ]
    assert row["_response"] == [
        {"role": Role.FUNCTION.value, "content": json.dumps([chosen_fn], ensure_ascii=False)},
        {"role": Role.ASSISTANT.value, "content": "I cannot check the weather."},
    ]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_openai_ranking_converter_invalid_role():
    convert = get_dataset_converter("openai", _make_openai_ranking_attr(), DataArguments())
    row = convert(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            "chosen": {"role": "user", "content": "bad chosen"},
            "rejected": {"role": "assistant", "content": "valid rejected"},
        }
    )
    assert row["_prompt"] == []
    assert row["_response"] == []
