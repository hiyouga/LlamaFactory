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

import asyncio
import json
import os

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from transformers import LogitsProcessorList

from llamafactory.api.app import create_app
from llamafactory.api.chat import create_stream_chat_completion_response
from llamafactory.api.protocol import ChatCompletionRequest
from llamafactory.chat import ChatModel


TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

INFER_ARGS = {
    "model_name_or_path": TINY_LLAMA3,
    "finetuning_type": "lora",
    "template": "llama3",
    "infer_dtype": "float16",
    "do_sample": False,
    "max_new_tokens": 1,
}

MESSAGES = [
    {"role": "user", "content": "Hi"},
]

EXPECTED_RESPONSE = "_rho"


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_chat():
    chat_model = ChatModel(INFER_ARGS)
    assert chat_model.chat(MESSAGES)[0].response_text == EXPECTED_RESPONSE


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_stream_chat():
    chat_model = ChatModel(INFER_ARGS)
    response = ""
    for token in chat_model.stream_chat(MESSAGES):
        response += token

    assert response == EXPECTED_RESPONSE


@pytest.fixture(scope="module")
def api_chat_model():
    return ChatModel(INFER_ARGS)


def _read_stream(response):
    assert response.status_code == 200
    events = [line[6:] for line in response.iter_lines() if line.startswith("data: ")]
    assert events.pop() == "[DONE]"
    choices = [json.loads(event)["choices"][0] for event in events]
    assert choices[0]["delta"]["role"] == "assistant"
    assert all(choice["index"] == 0 and choice.get("finish_reason") is None for choice in choices[:-1])
    assert not choices[-1]["delta"]
    text = "".join(choice["delta"].get("content") or "" for choice in choices)
    return text, choices[-1]["finish_reason"]


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("max_tokens", [None, 1])
def test_stream_length_limit(api_chat_model, max_tokens):
    body = {"model": "test", "messages": MESSAGES, "temperature": 0, "max_tokens": max_tokens}
    with TestClient(create_app(api_chat_model)) as client:
        ordinary = client.post("/v1/chat/completions", json=body).json()["choices"][0]
        response = client.post("/v1/chat/completions", json={**body, "stream": True})
        assert ordinary["finish_reason"] == "length"
        assert _read_stream(response) == (ordinary["message"]["content"], "length")


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("stop_token", [None, "<|eom_id|>"])
def test_stream_stop_at_limit(api_chat_model, monkeypatch, stop_token):
    engine = api_chat_model.engine
    tokenizer = engine.tokenizer
    stop_id = tokenizer.convert_tokens_to_ids(stop_token) if stop_token else tokenizer.eos_token_id
    assert stop_id in engine.template.get_stop_token_ids(tokenizer)
    if stop_token:
        assert stop_id != tokenizer.eos_token_id

    generate = engine.model.generate

    def generate_with_stop(**kwargs):
        prompt_length = kwargs["inputs"].shape[-1]

        def force_stop(input_ids, scores):
            if input_ids.shape[-1] == prompt_length + 1:
                scores.fill_(float("-inf"))
                scores[:, stop_id] = 0
            return scores

        return generate(**kwargs, logits_processor=LogitsProcessorList([force_stop]))

    monkeypatch.setattr(engine.model, "generate", generate_with_stop)
    with TestClient(create_app(api_chat_model)) as client:
        body = {"model": "test", "messages": MESSAGES, "temperature": 0, "stream": True}
        for max_tokens, finish_reason in [(2, "stop"), (1, "length"), (3, "stop"), (2, "stop")]:
            response = client.post("/v1/chat/completions", json={**body, "max_tokens": max_tokens})
            assert _read_stream(response) == (EXPECTED_RESPONSE, finish_reason)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    ("extra", "detail"),
    [
        ({"n": 2}, "Cannot stream multiple responses."),
        (
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "weather",
                            "description": "Get weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ]
            },
            "Cannot stream function calls.",
        ),
    ],
    ids=["multiple-choices", "tools"],
)
def test_stream_rejects_unsupported_requests(api_chat_model, extra, detail):
    request = ChatCompletionRequest(model="test", messages=MESSAGES, stream=True, **extra)

    async def get_first_chunk():
        return await anext(create_stream_chat_completion_response(request, api_chat_model))

    with pytest.raises(HTTPException, match=detail) as exc_info:
        asyncio.run(get_first_chunk())

    assert exc_info.value.status_code == 400
