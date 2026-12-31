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
from datasets import __version__ as datasets_version
from packaging.version import Version
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast, Seq2SeqTrainingArguments

from llamafactory.data import data_utils, get_dataset, get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments, ModelArguments


@pytest.mark.parametrize(
    ("streaming", "num_workers", "val_size"),
    [(True, 0, 1), (True, 2, 1), (True, 4, 1), (True, 2, 0), (False, 2, 1)],
)
def test_load_cloud_file_dataset(tmp_path, monkeypatch, streaming, num_workers, val_size):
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
        dataset="cloud", dataset_dir=str(tmp_path), template="empty", streaming=streaming, val_size=val_size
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
    eval_dataset = result.get("eval_dataset")
    assert isinstance(train_dataset, dataset_type)
    if val_size:
        assert isinstance(eval_dataset, dataset_type)
    else:
        assert eval_dataset is None

    if streaming:
        # Direct iteration alone does not exercise worker sharding.
        # In particular, more workers than rows must not create empty shards.
        expected_shards = max(1, min(num_workers, len(rows)))
        assert train_dataset.n_shards == expected_shards
        if eval_dataset is not None:
            assert eval_dataset.n_shards == expected_shards

    if streaming and val_size and num_workers and Version(datasets_version) < Version("2.21.0"):
        # Older Datasets cannot shard the iterable produced by skip/take across workers.
        # Still exercise multiworker streaming without a validation split in the case above.
        train_rows = list(train_dataset)
        eval_rows = list(eval_dataset)
    else:
        train_rows = list(DataLoader(train_dataset, batch_size=None, num_workers=num_workers))
        eval_rows = list(DataLoader(eval_dataset, batch_size=None, num_workers=num_workers)) if val_size else []
    assert len(train_rows) == len(rows) - val_size
    assert len(eval_rows) == val_size
    assert sorted(token for row in train_rows + eval_rows for token in row["labels"] if token in (4, 5, 6)) == [
        4,
        5,
        6,
    ]
