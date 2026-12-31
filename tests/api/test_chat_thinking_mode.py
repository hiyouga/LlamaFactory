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
import string
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast

from llamafactory.api.app import create_app
from llamafactory.chat import sglang_engine, vllm_engine
from llamafactory.chat.base_engine import Response
from llamafactory.chat.hf_engine import HuggingfaceEngine
from llamafactory.data import get_template_and_fix_tokenizer
from llamafactory.extras.constants import EngineName
from llamafactory.hparams import DataArguments, GeneratingArguments


@pytest.fixture
def tokenizer():
    vocab = {character: index for index, character in enumerate(string.printable)}
    return PreTrainedTokenizerFast(tokenizer_object=Tokenizer(BPE(vocab=vocab, merges=[])))


@pytest.mark.parametrize("backend", ["hf", "vllm", "sglang"])
@pytest.mark.parametrize("server_default", [True, False, None])
def test_thinking_mode_is_applied_to_each_prompt(monkeypatch, tokenizer, backend, server_default):
    template = get_template_and_fix_tokenizer(
        tokenizer, DataArguments(template="qwen3", enable_thinking=server_default)
    )
    generating_args = GeneratingArguments().to_dict()
    messages = [{"role": "user", "content": "Hello"}]
    if backend == "hf":
        model = SimpleNamespace(device=torch.device("cpu"), config=SimpleNamespace())
    else:
        engine = SimpleNamespace(
            template=template, tokenizer=tokenizer, processor=None, generating_args=generating_args, lora_request=None
        )
        if backend == "vllm":
            monkeypatch.setattr(vllm_engine, "SamplingParams", dict, raising=False)
            engine.model = SimpleNamespace(generate=lambda prompt, **kwargs: (prompt["prompt_token_ids"], kwargs))
        else:
            engine.base_url = "http://localhost:30000"

            def post(url, *, json, stream):
                response = SimpleNamespace(status_code=200)
                response.iter_lines = lambda **kwargs: iter([b"data: " + str(json["input_ids"]).encode()])
                assert "enable_thinking" not in json["sampling_params"]
                return response

            monkeypatch.setattr(sglang_engine.requests, "post", post)

    async def get_prompt(**kwargs):
        if backend == "hf":
            output, _ = HuggingfaceEngine._process_args(
                model, tokenizer, None, template, generating_args, messages, input_kwargs=kwargs
            )
            assert not hasattr(output["generation_config"], "enable_thinking")
            return output["inputs"][0].tolist()
        if backend == "vllm":
            prompt, call = await vllm_engine.VllmEngine._generate(engine, messages, **kwargs)
            assert "enable_thinking" not in call["sampling_params"]
            return prompt

        output = await sglang_engine.SGLangEngine._generate(engine, messages, **kwargs)
        return next(output)

    async def get_prompts():
        return await asyncio.gather(
            get_prompt(enable_thinking=False),
            get_prompt(enable_thinking=True),
            get_prompt(),
            get_prompt(enable_thinking=None),
        )

    disabled, enabled, default, null = asyncio.run(get_prompts())
    assistant_prefix = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    empty_thought = tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    assert enabled[-len(assistant_prefix) :] == assistant_prefix
    assert disabled == enabled + empty_thought
    assert default == null == (enabled if server_default else disabled)
    assert template.enable_thinking is server_default


@pytest.fixture
def api(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.delenv("API_KEY", raising=False)

    async def stream():
        yield "Hi"

    model = SimpleNamespace(
        engine=SimpleNamespace(name=EngineName.HF, can_generate=True),
        achat=AsyncMock(return_value=[Response("Hi", 1, 2, "stop")]),
        astream_chat=Mock(side_effect=lambda *args, **kwargs: stream()),
    )
    with TestClient(create_app(model)) as client:
        yield client, model


def post(client, **kwargs):
    return client.post(
        "/v1/chat/completions", json={"model": "test", "messages": [{"role": "user", "content": "Hello"}], **kwargs}
    )


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enable_thinking", [True, False, None])
def test_api_forwards_thinking_mode(api, stream, enable_thinking):
    client, model = api
    response = post(client, chat_template_kwargs={"enable_thinking": enable_thinking}, stream=stream)
    assert response.status_code == 200
    chat = model.astream_chat if stream else model.achat
    assert chat.call_args.kwargs["enable_thinking"] is enable_thinking
    if stream:
        assert "data: [DONE]" in response.text


def test_api_rejects_non_boolean_thinking_mode(api):
    client, model = api
    response = post(client, chat_template_kwargs={"enable_thinking": "false"})
    assert response.status_code == 422
    model.achat.assert_not_called()
