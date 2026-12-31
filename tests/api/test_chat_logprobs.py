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


import math
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from llamafactory.api.app import create_app
from llamafactory.chat.base_engine import GeneratedTokenLogprob, Response, TokenLogprobsUnavailableError
from llamafactory.chat.hf_engine import HuggingfaceEngine
from llamafactory.chat.logprobs import extract_token_logprobs
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.extras.constants import EngineName
from llamafactory.hparams import DataArguments, GeneratingArguments


VOCABULARY = {"[UNK]": 0, "[EOS]": 1, "[PAD]": 2, "Prompt": 3, "Apple": 4, "Peach": 5}


@pytest.fixture
def tokenizer():
    tokenizer = Tokenizer(WordLevel(VOCABULARY, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]", pad_token="[PAD]")


def test_align_beam_scores_and_ignore_padding(tokenizer):
    token_ids = torch.tensor([[4, 5, 1], [5, 1, 2]])
    beam_indices = torch.tensor([[0, 1, 1], [1, 0, -1]])
    scores = (
        torch.tensor([[0.0, 0.0, 0.0, 0.0, 3.0, 1.0], [0.0, 0.0, 0.0, 0.0, 1.0, 3.0]]),
        torch.tensor([[0.0, 2.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 2.0]]),
        torch.tensor([[0.0, 1.0, 0.0, 0.0, 1.0, 0.0], [0.0, 2.0, 0.0, 0.0, 0.0, 0.0]]),
    )
    first, second = extract_token_logprobs(tokenizer, token_ids, scores, beam_indices, [1], 2, True)
    assert [entry.token for entry in first] == ["Apple", "Peach"]
    assert [entry.token for entry in second] == ["Peach"]
    assert first[0].logprob == pytest.approx(scores[0][0].log_softmax(dim=0)[4].item())
    assert first[1].logprob == pytest.approx(scores[1][1].log_softmax(dim=0)[5].item())
    assert second[0].logprob == pytest.approx(scores[0][1].log_softmax(dim=0)[5].item())
    assert [entry.token for entry in first[0].top_logprobs] == ["Apple", "Peach"]
    assert first[0].bytes == list(b"Apple")


def test_ignore_tokens_after_alternate_eos_and_exclude_filtered_candidates(tokenizer):
    token_ids = torch.tensor([[4, 5, 2]])
    scores = (
        torch.tensor([[-math.inf, -math.inf, -math.inf, -math.inf, math.log(3), 0.0]]),
        torch.tensor([[-math.inf, -math.inf, -math.inf, -math.inf, -math.inf, 0.0]]),
        torch.tensor([[-math.inf, -math.inf, 0.0, -math.inf, -math.inf, -math.inf]]),
    )
    (entries,) = extract_token_logprobs(tokenizer, token_ids, scores, None, [5], 4, False)
    assert [entry.token for entry in entries] == ["Apple", "Peach"]
    assert entries[0].logprob == pytest.approx(math.log(0.75))
    assert [candidate.token for candidate in entries[0].top_logprobs] == ["Apple", "Peach"]
    assert [(entry.token, entry.logprob) for entry in entries[1].top_logprobs] == [("Peach", 0.0)]


@pytest.mark.runs_on(["cpu"])
@pytest.mark.parametrize("num_beams,num_sequences", [(1, 1), (2, 1), (1, 2)])
def test_local_huggingface_model_generates_logprobs(tokenizer, num_beams, num_sequences):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        model = GPT2LMHeadModel(
            GPT2Config(vocab_size=len(VOCABULARY), n_positions=16, n_layer=1, n_head=1, n_embd=8, bos_token_id=None)
        ).eval()
    template = get_template_and_fix_tokenizer(tokenizer, DataArguments(template="empty"))
    generating_args = GeneratingArguments(
        do_sample=False, max_new_tokens=3, num_beams=num_beams, skip_special_tokens=False
    )
    kwargs = (model, tokenizer, None, template, generating_args.to_dict(), [{"role": "user", "content": "Prompt"}])
    generation_options = {"num_return_sequences": num_sequences, "seed": 123}
    plain_results = HuggingfaceEngine._chat(*kwargs, input_kwargs=generation_options.copy())
    scored_results = HuggingfaceEngine._chat(
        *kwargs, input_kwargs={**generation_options, "logprobs": True, "top_logprobs": len(VOCABULARY)}
    )
    assert len(scored_results) == len(plain_results) == num_sequences
    for scored, plain in zip(scored_results, plain_results):
        assert plain.token_logprobs is None
        assert scored.response_text == plain.response_text
        assert scored.response_length == plain.response_length
        assert len(scored.token_logprobs) == scored.response_length
        for entry in scored.token_logprobs:
            assert sum(math.exp(candidate.logprob) for candidate in entry.top_logprobs) == pytest.approx(1.0)
            assert entry.logprob == pytest.approx(
                next(candidate.logprob for candidate in entry.top_logprobs if candidate.token == entry.token)
            )


@pytest.fixture
def api(monkeypatch):
    pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    monkeypatch.delenv("API_KEY", raising=False)
    model = SimpleNamespace(
        engine=SimpleNamespace(name=EngineName.HF, can_generate=True),
        achat=AsyncMock(return_value=[Response("Apple", 1, 3, "length")]),
    )
    return TestClient(create_app(model)), model


def post(client, **kwargs):
    return client.post(
        "/v1/chat/completions", json={"model": "test", "messages": [{"role": "user", "content": "Prompt"}], **kwargs}
    )


def test_logprobs_api_serialization(api):
    client, model = api
    plain = post(client, logprobs=None)
    assert plain.status_code == 200
    assert plain.json()["choices"][0]["logprobs"] is None
    assert "logprobs" not in model.achat.call_args.kwargs

    model.achat.return_value[0].token_logprobs = [GeneratedTokenLogprob("Apple", -0.1, list(b"Apple"), [])]
    result = post(client, logprobs=True, top_logprobs=2)
    assert result.status_code == 200
    assert model.achat.call_args.kwargs["logprobs"] is True
    assert model.achat.call_args.kwargs["top_logprobs"] == 2
    assert result.json()["choices"][0]["logprobs"] == {
        "content": [{"token": "Apple", "logprob": -0.1, "bytes": list(b"Apple"), "top_logprobs": []}]
    }


@pytest.mark.parametrize(
    "kwargs,backend,status_code",
    [
        ({"top_logprobs": 1}, EngineName.HF, 400),
        ({"logprobs": True, "top_logprobs": 21}, EngineName.HF, 422),
        ({"stream": True, "logprobs": True}, EngineName.HF, 400),
        ({"logprobs": True, "tools": [{"type": "function"}]}, EngineName.HF, 400),
        ({"logprobs": True}, EngineName.VLLM, 400),
        ({"logprobs": True}, EngineName.SGLANG, 400),
    ],
)
def test_invalid_logprobs_requests_are_rejected_before_inference(api, kwargs, backend, status_code):
    client, model = api
    model.engine.name = backend
    assert post(client, **kwargs).status_code == status_code
    model.achat.assert_not_called()


def test_missing_model_scores_end_with_an_actionable_http_error(api):
    client, model = api
    model.achat.side_effect = TokenLogprobsUnavailableError("This model did not return generation scores.")
    result = post(client, logprobs=True)
    assert result.status_code == 400
    assert result.json()["detail"] == "This model did not return generation scores."
