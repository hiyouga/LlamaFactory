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

import fsspec
import pytest
from datasets import Dataset, IterableDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Seq2SeqTrainingArguments

from llamafactory.data import data_utils, get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments


@pytest.mark.parametrize(("streaming", "num_workers"), [(True, 0), (True, 2), (True, 8), (False, 2)])
def test_load_cloud_file_dataset(tmp_path, monkeypatch, streaming, num_workers):
    cloud_path = "s3://test-bucket/cloud-file-streaming.jsonl"
    fs = fsspec.filesystem("memory")
    rows = [{"instruction": "question", "input": "", "output": answer} for answer in ("one", "two", "three")]
    fs.pipe(cloud_path, "".join(f"{json.dumps(row)}\n" for row in rows).encode())
    monkeypatch.setattr(data_utils, "setup_fs", lambda path, anon=False: fs)
    (tmp_path / "dataset_info.json").write_text(
        json.dumps({"cloud": {"cloud_file_name": cloud_path}}), encoding="utf-8"
    )

    vocab = {"[UNK]": 0, "[PAD]": 1, "[EOS]": 2, "question": 3, "one": 4, "two": 5, "three": 6}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    data_args = DataArguments(
        dataset="cloud", dataset_dir=str(tmp_path), template="empty", streaming=streaming, val_size=1
    )
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(tmp_path / "output"), dataloader_num_workers=num_workers, use_cpu=True, report_to=[]
    )
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    result = get_dataset(
        template, ModelArguments(model_name_or_path="unused"), data_args, training_args, "sft", tokenizer
    )
    dataset_type = IterableDataset if streaming else Dataset
    train_dataset = result["train_dataset"]
    eval_dataset = result["eval_dataset"]
    assert isinstance(train_dataset, dataset_type)
    assert isinstance(eval_dataset, dataset_type)

    train_rows, eval_rows = list(train_dataset), list(eval_dataset)
    assert len(train_rows) == 2
    assert len(eval_rows) == 1
    assert sorted(token for row in train_rows + eval_rows for token in row["labels"] if token in (4, 5, 6)) == [
        4,
        5,
        6,
    ]
