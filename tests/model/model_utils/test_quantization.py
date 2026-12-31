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
from unittest.mock import patch

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from llamafactory.hparams import ModelArguments
from llamafactory.model.model_utils import quantization


@pytest.mark.parametrize("text,expected_ids", [("a b c", [1, 2, 3]), ("a b c d", [2, 3, 4])])
def test_quantization_dataset_includes_last_window(tmp_path, text, expected_ids):
    data_file = tmp_path / "calibration.jsonl"
    data_file.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    model_args = ModelArguments(
        model_name_or_path="local",
        export_quantization_dataset=str(data_file),
        export_quantization_maxlen=3,
        export_quantization_nsamples=1,
        cache_dir=str(tmp_path / "cache"),
    )
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")

    with patch.object(quantization, "random") as rng:
        rng.randint.side_effect = lambda low, high: high
        samples = quantization._get_quantization_dataset(tokenizer, model_args)

    assert samples == [{"input_ids": [expected_ids], "attention_mask": [[1, 1, 1]]}]
