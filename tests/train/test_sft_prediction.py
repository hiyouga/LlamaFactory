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

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from llamafactory.hparams import get_train_args, parser
from llamafactory.train.sft import workflow


@pytest.fixture(scope="module")
def prediction_inputs(tmp_path_factory):
    path = tmp_path_factory.mktemp("prediction-inputs")
    vocab = {token: idx for idx, token in enumerate(["<pad>", "<unk>", "</s>", "one", "two", "yes"])}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="</s>"
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=None,
        )
    )
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    dataset_info = {}
    for name in ("one", "two"):
        (path / f"{name}.json").write_text(
            json.dumps([{"instruction": name, "input": "", "output": "yes"}]), encoding="utf-8"
        )
        dataset_info[name] = {"file_name": f"{name}.json"}

    (path / "dataset_info.json").write_text(json.dumps(dataset_info), encoding="utf-8")
    return path


@pytest.mark.parametrize("eval_on_each_dataset", [False, True])
def test_sft_predict_eval_datasets(prediction_inputs, tmp_path, eval_on_each_dataset, monkeypatch):
    # This test exercises prediction plumbing without the optional text-similarity packages.
    monkeypatch.setattr(parser, "_check_extra_dependencies", lambda *args: None)
    monkeypatch.setattr(workflow, "ComputeSimilarity", lambda **kwargs: lambda predictions: {"score": 1.0})
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    prediction_path = output_dir / "generated_predictions.jsonl"
    prediction_path.write_text('{"prompt": "stale"}\n', encoding="utf-8")
    workflow.run_sft(
        *get_train_args(
            {
                "model_name_or_path": str(prediction_inputs),
                "stage": "sft",
                "finetuning_type": "full",
                "dataset_dir": str(prediction_inputs),
                "eval_dataset": "one,two",
                "eval_on_each_dataset": eval_on_each_dataset,
                "template": "empty",
                "do_predict": True,
                "predict_with_generate": True,
                "output_dir": str(output_dir),
                "report_to": "none",
                "use_cpu": True,
                "do_sample": False,
                "max_new_tokens": 1,
            }
        )
    )

    rows = [json.loads(line) for line in prediction_path.read_text(encoding="utf-8").splitlines()]
    metrics = json.loads((output_dir / "predict_results.json").read_text(encoding="utf-8"))
    assert [row["prompt"] for row in rows] == ["one", "two"]
    assert [row["label"] for row in rows] == ["yes", "yes"]
    if eval_on_each_dataset:
        assert [row["dataset"] for row in rows] == ["one", "two"]
        assert {"predict_one_score", "predict_two_score"} <= metrics.keys()
    else:
        assert set(rows[0]) == {"prompt", "predict", "label"}
        assert "predict_score" in metrics
