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
from pathlib import Path
from typing import Any

import pytest
from datasets import load_from_disk
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

import llamafactory.train.tuner as tuner
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.extras.misc import has_tokenized_data
from llamafactory.hparams import get_train_args


def _base_train_args(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "model_name_or_path": "dummy-model",
        "stage": "pt",
        "do_train": True,
        "finetuning_type": "full",
        "template": "default",
        "dataset": "dummy_ds",
        "dataset_dir": str(tmp_path),
        "output_dir": str(tmp_path / "out"),
        "overwrite_output_dir": True,
        "tokenized_path": str(tmp_path / "tokenized"),
        "tokenize_only": True,
    }
    args.update(overrides)
    return args


def _build_offline_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "</s>": 1, "<pad>": 2, "hello": 3, "world": 4, "test": 5}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="</s>",
        pad_token="<pad>",
    )


def test_tokenize_only_requires_tokenized_path(tmp_path: Path):
    args = _base_train_args(tmp_path, tokenized_path=None)
    with pytest.raises(ValueError, match="tokenized_path"):
        get_train_args(args)


def test_tokenize_only_rejects_streaming(tmp_path: Path):
    args = _base_train_args(tmp_path, streaming=True, max_steps=10)
    with pytest.raises(ValueError, match="streaming"):
        get_train_args(args)


def test_tokenize_only_requires_dataset_or_eval_dataset(tmp_path: Path):
    args = _base_train_args(tmp_path, do_train=False, dataset=None, eval_dataset=None)
    with pytest.raises(ValueError, match="dataset"):
        get_train_args(args)


def test_tokenize_only_rejects_decision_stage(tmp_path: Path):
    args = _base_train_args(tmp_path, stage="decision")
    with pytest.raises(ValueError, match="decision"):
        get_train_args(args)


def test_tokenize_only_allows_ppo_without_do_train(tmp_path: Path):
    args = _base_train_args(tmp_path, stage="ppo", do_train=False, reward_model="dummy-rm", reward_model_type="full")
    _, data_args, training_args, finetuning_args, _ = get_train_args(args)
    assert training_args.tokenize_only is True
    assert finetuning_args.stage == "ppo"
    assert data_args.tokenized_path == str(tmp_path / "tokenized")


@pytest.mark.parametrize(
    ("stage", "expected_dataset_stage"),
    [
        ("pt", "pt"),
        ("sft", "sft"),
        ("rm", "rm"),
        ("dpo", "rm"),
        ("ppo", "ppo"),
        ("kto", "kto"),
    ],
)
def test_training_function_tokenize_only_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
    expected_dataset_stage: str,
):
    recorded: dict[str, Any] = {}
    dummy_tokenizer = _build_offline_tokenizer()

    def fake_load_tokenizer(model_args):
        recorded["loaded_tokenizer_for"] = model_args.model_name_or_path
        return {"tokenizer": dummy_tokenizer, "processor": None}

    def fake_get_template(tokenizer, data_args):
        recorded["template_args"] = (tokenizer, data_args.template)
        return "dummy-template"

    def fake_get_dataset(template, model_args, data_args, training_args, stage, **kwargs):
        recorded["get_dataset_stage"] = stage
        recorded["tokenized_path"] = data_args.tokenized_path
        return {"train_dataset": None}

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Training runner or load_model must not be called in tokenize_only mode.")

    monkeypatch.setattr(tuner, "load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(tuner, "get_template_and_fix_tokenizer", fake_get_template)
    monkeypatch.setattr(tuner, "get_dataset", fake_get_dataset)
    monkeypatch.setattr(tuner, "load_model", fail_if_called)
    for runner_name in ("run_pt", "run_sft", "run_rm", "run_ppo", "run_dpo", "run_kto"):
        monkeypatch.setattr(tuner, runner_name, fail_if_called)

    callbacks: list[Any] = []
    extra_args = {"reward_model": "dummy-rm", "reward_model_type": "full"} if stage == "ppo" else {}
    args = _base_train_args(tmp_path, stage=stage, do_train=False, **extra_args)
    tuner._training_function({"args": args, "callbacks": callbacks})

    assert recorded["loaded_tokenizer_for"] == "dummy-model"
    assert recorded["get_dataset_stage"] == expected_dataset_stage
    assert recorded["tokenized_path"] == str(tmp_path / "tokenized")
    assert callbacks == []


def test_tokenize_only_persists_dataset_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_file = tmp_path / "pt_sample.json"
    data_file.write_text(
        json.dumps([{"text": "hello world test hello world test hello world test"}]),
        encoding="utf-8",
    )
    (tmp_path / "dataset_info.json").write_text(
        json.dumps({"local_pt": {"file_name": "pt_sample.json", "columns": {"prompt": "text"}}}),
        encoding="utf-8",
    )

    tokenizer = _build_offline_tokenizer()
    monkeypatch.setattr(tuner, "load_tokenizer", lambda model_args: {"tokenizer": tokenizer, "processor": None})
    monkeypatch.setattr(
        tuner,
        "load_model",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("load_model should not run")),
    )

    tokenized_dir = tmp_path / "saved_tokenized"
    args = _base_train_args(
        tmp_path,
        stage="pt",
        dataset="local_pt",
        cutoff_len=4,
        tokenized_path=str(tokenized_dir),
    )

    # Verify template helper works offline with the synthetic tokenizer before running the full pipeline.
    assert get_template_and_fix_tokenizer(tokenizer, get_train_args(args)[1]) is not None

    tuner._training_function({"args": args, "callbacks": []})

    assert has_tokenized_data(str(tokenized_dir))
    loaded = load_from_disk(str(tokenized_dir))
    assert "train" in loaded
    assert len(loaded["train"]) > 0
    assert "input_ids" in loaded["train"].column_names
