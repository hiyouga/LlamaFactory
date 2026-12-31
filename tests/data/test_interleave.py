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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from datasets import Dataset, IterableDataset

from llamafactory.data import loader
from llamafactory.hparams import DataArguments, get_train_args


def _load_mix(monkeypatch, *, streaming=False, resample=False, strategy="interleave_under", seed=42):
    sources = {
        "a": Dataset.from_dict({"source": [0] * 10}),
        "b": Dataset.from_dict({"source": [1] * 24}),
    }

    def load_source(attr, *args):
        source = sources[attr.dataset_name]
        return source.to_iterable_dataset() if streaming else source

    processor = SimpleNamespace(preprocess_dataset=lambda batch: {"input_ids": batch["source"]})
    monkeypatch.setattr(loader, "_load_single_dataset", load_source)
    monkeypatch.setattr(loader, "_get_dataset_processor", lambda *args, **kwargs: processor)
    data_args = DataArguments(
        dataset="a,b",
        eval_dataset="a,b",
        dataset_dir="ONLINE",
        mix_strategy=strategy,
        interleave_probs="0.5,0.5",
        streaming=streaming,
        buffer_size=1,  # Only the choice of source can change the order.
        resample_per_epoch=resample,
    )
    training_args = SimpleNamespace(
        seed=seed,
        dataloader_num_workers=0,
        predict_with_generate=False,
        should_log=False,
        main_process_first=lambda **kwargs: nullcontext(),
    )
    return loader.get_dataset(None, None, data_args, training_args, "pt", None)


def _source_order(dataset, epoch):
    dataset.set_epoch(epoch)
    return [row["input_ids"] for row in dataset]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("strategy", ["interleave_under", "interleave_over"])
def test_resample_per_epoch(monkeypatch, streaming, strategy):
    module = _load_mix(monkeypatch, streaming=streaming, resample=True, strategy=strategy)
    train = module["train_dataset"]
    assert isinstance(train, IterableDataset)
    validation = list(module["eval_dataset"])

    first = _source_order(train, 0)
    second = _source_order(train, 1)
    assert first != second
    assert _source_order(train, 0) == first
    assert list(module["eval_dataset"]) == validation
    assert isinstance(module["eval_dataset"], IterableDataset if streaming else Dataset)
    for order in (first, second):
        exhausted = (order.count(0) >= 10, order.count(1) >= 24)
        assert sum(exhausted) == (2 if strategy == "interleave_over" else 1)

    replay = _load_mix(monkeypatch, streaming=streaming, resample=True, strategy=strategy)
    assert _source_order(replay["train_dataset"], 1) == second
    other = _load_mix(monkeypatch, streaming=streaming, resample=True, strategy=strategy, seed=7)
    assert _source_order(other["train_dataset"], 1) != second


def test_default_interleave_stays_materialized(monkeypatch):
    module = _load_mix(monkeypatch)
    train = module["train_dataset"]
    assert isinstance(train, Dataset)
    assert list(train) == list(module["eval_dataset"])
    assert list(train) == list(_load_mix(monkeypatch, resample=True)["train_dataset"])


@pytest.mark.parametrize("num_workers", [0, 4])
def test_iterable_shards(num_workers):
    dataset = Dataset.from_dict({"source": [0, 1]})
    assert list(loader._to_iterable_dataset(dataset, num_workers)) == list(dataset)


def test_resampling_requires_step_limit(tmp_path):
    with pytest.raises(ValueError, match="max_steps"):
        get_train_args(
            dict(
                model_name_or_path="dummy",
                output_dir=str(tmp_path),
                use_cpu=True,
                do_train=True,
                dataset="a,b",
                mix_strategy="interleave_under",
                interleave_probs="0.5,0.5",
                resample_per_epoch=True,
            )
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mix_strategy": "concat"}, "interleave"),
        ({"dataset": "a", "interleave_probs": "1.0"}, "multiple datasets"),
        ({"interleave_probs": None}, "interleave_probs"),
        ({"val_size": 2}, "val_size"),
        ({"tokenized_path": "cached"}, "tokenized_path"),
    ],
)
def test_invalid_resampling_arguments(kwargs, message):
    args = dict(dataset="a,b", mix_strategy="interleave_under", interleave_probs="0.5,0.5")
    with pytest.raises(ValueError, match=message):
        DataArguments(resample_per_epoch=True, **(args | kwargs))
