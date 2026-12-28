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

from pathlib import Path

import pytest

from llamafactory.data import Role
from llamafactory.data.converter import get_dataset_converter
from llamafactory.data.parser import DatasetAttr, get_dataset_list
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


def test_o55_agent_converter_resolves_relative_item(tmp_path):
    dataset_attr = DatasetAttr(
        "file",
        "nested/agent.jsonl",
        formatting="o55_agent",
        agent_item="agent_item",
    )
    data_args = DataArguments(dataset_dir=str(tmp_path))
    dataset_converter = get_dataset_converter("o55_agent", dataset_attr, data_args)
    item = dataset_converter({"agent_item": "fixtures/agent.pt"})
    assert item["_agent_item"] == str(tmp_path / "nested/fixtures/agent.pt")
    with pytest.raises(ValueError, match="messages"):
        dataset_converter({"agent_item": "fixtures/agent.pt", "messages": []})
    assert item["_prompt"] == []
    assert item["_response"] == []


def test_o55_agent_default_column(tmp_path):
    attr = DatasetAttr("file", "agent.jsonl", formatting="o55_agent")
    convert = get_dataset_converter("o55_agent", attr, DataArguments(dataset_dir=str(tmp_path)))
    assert convert({"agent_item": "file.pt"})["_agent_item"] == str(tmp_path / "file.pt")
    with pytest.raises(ValueError, match="agent_item"):
        convert({"agent_item": ""})


def test_minicpmo55_system_tag():
    example_dir = Path(__file__).resolve().parents[2] / "examples" / "minicpmo5_5"
    (attr,) = get_dataset_list(["mixed"], str(example_dir))
    convert = get_dataset_converter("sharegpt", attr, DataArguments(dataset_dir=str(example_dir)))
    messages = [
        {"role": "system", "content": "Use one word."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ]
    row = convert({"messages": messages, "images": [], "videos": [], "audios": []})
    assert row["_system"] == "Use one word."
    assert row["_prompt"] == messages[1:2]
    assert row["_response"] == messages[2:]
