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
from types import SimpleNamespace

import pytest

from llamafactory.data import TEMPLATES, Role
from llamafactory.data.converter import get_dataset_converter
from llamafactory.data.parser import DatasetAttr
from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
from llamafactory.extras.constants import IGNORE_INDEX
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
def test_sharegpt_parallel_tool_calls():
    calls = [{"name": "weather", "arguments": {"city": city}} for city in ("Paris", "Rome")]
    messages = [
        {"from": "system", "value": "Use tools."},
        {"from": "human", "value": "Weather in Paris and Rome?"},
        *[{"from": "function_call", "value": json.dumps(call)} for call in calls],
        {"from": "observation", "value": "rain"},
        {"from": "observation", "value": "sun"},
        {"from": "gpt", "value": "Bring an umbrella in Paris."},
    ]
    dataset_attr = DatasetAttr("file", "weather")
    data_args = DataArguments()
    converter = get_dataset_converter("sharegpt", dataset_attr, data_args)
    skipped = converter({"conversations": messages})
    assert skipped["_prompt"] == skipped["_response"] == []

    separator = "\n</tool_response>\n<tool_response>\n"
    dataset_attr.join({"formatting": "sharegpt", "parallel_tool_response_separator": separator})
    aligned = converter({"conversations": messages})
    assert aligned["_system"] == "Use tools."
    assert aligned["_prompt"] == [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {"role": "function", "content": json.dumps(calls)},
        {"role": "observation", "content": f"rain{separator}sun"},
    ]
    assert aligned["_response"] == [{"role": "assistant", "content": "Bring an umbrella in Paris."}]

    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(text.encode()))
    processor = SupervisedDatasetProcessor(TEMPLATES["qwen"], tokenizer, None, data_args)
    batch = processor.preprocess_dataset({key: [value] for key, value in aligned.items()})
    inputs = bytes(batch["input_ids"][0]).decode()
    assert "<tool_response>\nrain\n</tool_response>\n<tool_response>\nsun\n</tool_response>" in inputs
    targets = bytes(token for token in batch["labels"][0] if token != IGNORE_INDEX).decode()
    assert targets == (
        f"<tool_call>\n{json.dumps(calls[0])}\n</tool_call>\n<tool_call>\n{json.dumps(calls[1])}\n</tool_call>"
        "<|im_end|>\nBring an umbrella in Paris.<|im_end|>\n"
    )


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("separator", [None, "\n"])
def test_sharegpt_single_tool_call(separator):
    dataset_attr = DatasetAttr("file", "weather", parallel_tool_response_separator=separator)
    converter = get_dataset_converter("sharegpt", dataset_attr, DataArguments())
    call = '{"name":"weather","arguments":{}}'
    messages = [
        {"from": "human", "value": "Weather?"},
        {"from": "function_call", "value": call},
        {"from": "observation", "value": "rain"},
        {"from": "gpt", "value": "Bring an umbrella."},
    ]
    aligned = converter({"conversations": messages})
    assert aligned["_prompt"] == [
        {"role": "user", "content": "Weather?"},
        {"role": "function", "content": call},
        {"role": "observation", "content": "rain"},
    ]
    assert aligned["_response"] == [{"role": "assistant", "content": "Bring an umbrella."}]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    ("second_call", "results"),
    [
        ('{"name":"b","arguments":{}}', []),
        ('{"name":"b","arguments":{}}', ["one"]),
        ('{"name":"b","arguments":{}}', ["one", "two", "extra"]),
        ('{"name":"b","arguments":{}}', ["one", None]),
        ("invalid JSON", ["one", "two"]),
        ('{"name":"b"}', ["one", "two"]),
        ("[]", ["one", "two"]),
    ],
)
def test_sharegpt_invalid_parallel_tool_calls(second_call, results):
    dataset_attr = DatasetAttr("file", "tools", parallel_tool_response_separator="\n")
    converter = get_dataset_converter("sharegpt", dataset_attr, DataArguments())
    messages = [
        {"from": "human", "value": "Run both."},
        {"from": "function_call", "value": '{"name":"a","arguments":{}}'},
        {"from": "function_call", "value": second_call},
        *[{"from": "observation", "value": result} for result in results],
        {"from": "gpt", "value": "Done."},
    ]
    aligned = converter({"conversations": messages})
    assert aligned["_prompt"] == aligned["_response"] == []
