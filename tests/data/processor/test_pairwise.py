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

import os
import random

import pytest
from datasets import load_dataset
from transformers import AutoTokenizer

from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.extras.packages import is_transformers_version_greater_than
from llamafactory.train.test_utils import load_dataset_module


DEMO_DATA = os.getenv("DEMO_DATA", "llamafactory/demo_data")

TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "stage": "rm",
    "do_train": True,
    "finetuning_type": "full",
    "dataset": "dpo_en_demo",
    "dataset_dir": "REMOTE:" + DEMO_DATA,
    "template": "llama3",
    "cutoff_len": 8192,
    "output_dir": "dummy_dir",
    "overwrite_output_dir": True,
    "fp16": True,
}


def _convert_sharegpt_to_openai(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    role_mapping = {"human": "user", "gpt": "assistant", "system": "system"}
    new_messages = []
    for message in messages:
        new_messages.append({"role": role_mapping[message["from"]], "content": message["value"]})

    return new_messages


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("num_samples", [16])
def test_pairwise_data(num_samples: int):
    train_dataset = load_dataset_module(**TRAIN_ARGS)["train_dataset"]
    ref_tokenizer = AutoTokenizer.from_pretrained(TINY_LLAMA3)
    original_data = load_dataset(DEMO_DATA, name="dpo_en_demo", split="train")
    indexes = random.choices(range(len(original_data)), k=num_samples)
    for index in indexes:
        chosen_messages = original_data["conversations"][index] + [original_data["chosen"][index]]
        rejected_messages = original_data["conversations"][index] + [original_data["rejected"][index]]
        chosen_messages = _convert_sharegpt_to_openai(chosen_messages)
        rejected_messages = _convert_sharegpt_to_openai(rejected_messages)

        ref_chosen_input_ids = ref_tokenizer.apply_chat_template(chosen_messages)
        ref_chosen_prompt_ids = ref_tokenizer.apply_chat_template(chosen_messages[:-1], add_generation_prompt=True)
        ref_rejected_input_ids = ref_tokenizer.apply_chat_template(rejected_messages)
        ref_rejected_prompt_ids = ref_tokenizer.apply_chat_template(rejected_messages[:-1], add_generation_prompt=True)

        if is_transformers_version_greater_than("5.0.0"):
            ref_chosen_input_ids = ref_chosen_input_ids["input_ids"]
            ref_rejected_input_ids = ref_rejected_input_ids["input_ids"]
            ref_chosen_prompt_ids = ref_chosen_prompt_ids["input_ids"]
            ref_rejected_prompt_ids = ref_rejected_prompt_ids["input_ids"]

        chosen_prompt_len = len(ref_chosen_prompt_ids)
        rejected_prompt_len = len(ref_rejected_prompt_ids)
        ref_chosen_labels = [IGNORE_INDEX] * chosen_prompt_len + ref_chosen_input_ids[chosen_prompt_len:]
        ref_rejected_labels = [IGNORE_INDEX] * rejected_prompt_len + ref_rejected_input_ids[rejected_prompt_len:]
        assert train_dataset["chosen_input_ids"][index] == ref_chosen_input_ids
        assert train_dataset["chosen_labels"][index] == ref_chosen_labels
        assert train_dataset["rejected_input_ids"][index] == ref_rejected_input_ids
        assert train_dataset["rejected_labels"][index] == ref_rejected_labels


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_pairwise_mixed_thinking():
    from llamafactory.data.processor import PairwiseDatasetProcessor
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    data_args = DataArguments(template="qwen3", cutoff_len=1024, enable_thinking=None)
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    dataset_processor = PairwiseDatasetProcessor(
        template=template, tokenizer=tokenizer, processor=None, data_args=data_args
    )
    prompt = [{"role": "user", "content": "2+2?"}]
    cot_response = {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n4"}
    plain_response = {"role": "assistant", "content": "5"}
    for response in ([cot_response, plain_response], [plain_response, cot_response]):
        chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels = dataset_processor._encode_data_example(
            prompt, response, None, None, [], [], []
        )
        for input_ids, labels, message in (
            (chosen_input_ids, chosen_labels, response[0]),
            (rejected_input_ids, rejected_labels, response[1]),
        ):  # each sequence must match the sample encoded on its own
            ref_prompt_ids, ref_response_ids = template.encode_oneturn(tokenizer, prompt + [message])
            assert input_ids == ref_prompt_ids + ref_response_ids
            assert labels == [IGNORE_INDEX] * len(ref_prompt_ids) + ref_response_ids
