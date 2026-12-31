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

from datasets import Dataset

from llamafactory.data.data_utils import split_dataset
from llamafactory.hparams import DataArguments


def test_streaming_holdout_stays_out_of_training_across_epochs():
    row_ids = set(range(12))
    source = Dataset.from_dict({"id": list(range(12))}).to_iterable_dataset()
    args = DataArguments(dataset="demo", streaming=True, val_size=3, buffer_size=12)
    train_dict, eval_dict = split_dataset(source, None, args, seed=42)
    train = train_dict["train"]
    validation = eval_dict["validation"]
    held_out = {row["id"] for row in validation}
    assert len(held_out) == 3

    first_order = [row["id"] for row in train]
    train.set_epoch(1)
    next_order = [row["id"] for row in train]

    assert set(first_order) == set(next_order) == row_ids - held_out
    assert next_order != first_order
    assert {row["id"] for row in validation} == held_out
