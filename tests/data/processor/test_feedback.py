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
from types import SimpleNamespace

import pytest
from datasets import load_dataset
from transformers import AutoTokenizer

from llamafactory.data.processor.feedback import FeedbackDatasetProcessor
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.extras.packages import is_transformers_version_greater_than
from llamafactory.train.test_utils import load_dataset_module


DEMO_DATA = os.getenv("DEMO_DATA", "llamafactory/demo_data")

TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

TRAIN_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "stage": "kto",
    "do_train": True,
    "finetuning_type": "full",
    "dataset": "kto_en_demo",
    "dataset_dir": "REMOTE:" + DEMO_DATA,
    "template": "llama3",
    "cutoff_len": 8192,
    "output_dir": "dummy_dir",
    "overwrite_output_dir": True,
    "fp16": True,
}


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("num_samples", [16])
def test_feedback_data(num_samples: int):
    train_dataset = load_dataset_module(**TRAIN_ARGS)["train_dataset"]
    ref_tokenizer = AutoTokenizer.from_pretrained(TINY_LLAMA3)
    original_data = load_dataset(DEMO_DATA, name="kto_en_demo", split="train")
    indexes = random.choices(range(len(original_data)), k=num_samples)
    for index in indexes:
        messages = original_data["messages"][index]
        ref_input_ids = ref_tokenizer.apply_chat_template(messages)
        ref_prompt_ids = ref_tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True)
        if is_transformers_version_greater_than("5.0.0"):
            ref_input_ids = ref_input_ids["input_ids"]
            ref_prompt_ids = ref_prompt_ids["input_ids"]

        prompt_len = len(ref_prompt_ids)
        ref_labels = [IGNORE_INDEX] * prompt_len + ref_input_ids[prompt_len:]
        assert train_dataset["input_ids"][index] == ref_input_ids
        assert train_dataset["labels"][index] == ref_labels
        assert train_dataset["kto_tags"][index] == original_data["label"][index]


def _build_offline_feedback_processor() -> FeedbackDatasetProcessor:
    class _DummyMMPlugin:
        def process_messages(self, messages, images, videos, audios, processor):
            return messages

        def process_token_ids(self, input_ids, labels, images, videos, audios, tokenizer, processor):
            return input_ids, labels

    class _DummyTemplate:
        efficient_eos = False
        mm_plugin = _DummyMMPlugin()

        def encode_oneturn(self, tokenizer, messages, system=None, tools=None):
            prompt_ids = [ord(c) for c in messages[0]["content"]]
            response_ids = [ord(c) for c in messages[-1]["content"]]
            return prompt_ids, response_ids

    return FeedbackDatasetProcessor(
        template=_DummyTemplate(),
        tokenizer=SimpleNamespace(eos_token_id=0),
        processor=None,
        data_args=SimpleNamespace(cutoff_len=128),
    )


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_feedback_preprocess_empty_batch():
    processor = _build_offline_feedback_processor()
    examples = {
        "_prompt": [],
        "_response": [],
        "_system": [],
        "_tools": [],
        "_images": [],
        "_videos": [],
        "_audios": [],
    }
    assert processor.preprocess_dataset(examples) == {}


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_feedback_preprocess_skips_invalid_without_crashing_neighbor():
    processor = _build_offline_feedback_processor()
    examples = {
        "_prompt": [
            [{"role": "user", "content": "bad"}],
            [{"role": "user", "content": "p1"}],
            [{"role": "user", "content": "p2"}],
        ],
        "_response": [
            [],  # invalid (< 2 responses) and must be dropped without breaking valid neighbors
            [{"role": "assistant", "content": "good1"}, {"role": "assistant", "content": ""}],
            [{"role": "assistant", "content": ""}, {"role": "assistant", "content": "bad2"}],
        ],
        "_system": [None, None, None],
        "_tools": [None, None, None],
        "_images": [None, None, None],
        "_videos": [None, None, None],
        "_audios": [None, None, None],
    }

    outputs = processor.preprocess_dataset(examples)
    assert outputs["kto_tags"] == [True, False]
    assert outputs["input_ids"] == [
        [ord(c) for c in "p1good1"],
        [ord(c) for c in "p2bad2"],
    ]
    assert outputs["kl_input_ids"] == [
        [ord(c) for c in "p1bad2"],
        [ord(c) for c in "p2good1"],
    ]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_feedback_preprocess_all_invalid_examples():
    processor = _build_offline_feedback_processor()
    examples = {
        "_prompt": [
            [{"role": "user", "content": "p1"}, {"role": "assistant", "content": "extra"}],
            [{"role": "user", "content": "p2"}],
        ],
        "_response": [
            [{"role": "assistant", "content": "ok"}, {"role": "assistant", "content": ""}],
            [{"role": "assistant", "content": "only_one"}],
        ],
        "_system": [None, None],
        "_tools": [None, None],
        "_images": [None, None],
        "_videos": [None, None],
        "_audios": [None, None],
    }
    assert processor.preprocess_dataset(examples) == {}
