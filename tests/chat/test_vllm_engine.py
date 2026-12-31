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
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llamafactory.chat import vllm_engine


def _request_output(*completions):
    outputs = [SimpleNamespace(text=text, token_ids=[0], finish_reason=reason) for text, reason in completions]
    return SimpleNamespace(prompt_token_ids=[1, 2], outputs=outputs)


async def _fake_generate(prompt, sampling_params, **kwargs):
    """Mimic the outputs of AsyncLLMEngine, output_kind does not exist in vllm < 0.6.2."""
    final = [(f"answer {i}", "stop") for i in range(sampling_params.n)]
    output_kind = getattr(sampling_params, "output_kind", "cumulative")
    if output_kind == "cumulative" and sys.modules["vllm"].__version__ != "0.6.1":
        for completion in final:  # every output only contains the sequence that just advanced
            yield _request_output(completion)
    else:
        yield _request_output(*final)


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=request.param))
    if request.param != "0.6.1":
        output_kind = SimpleNamespace(FINAL_ONLY="final_only")
        monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=output_kind))

    monkeypatch.setattr(vllm_engine, "SamplingParams", SimpleNamespace, raising=False)
    engine = vllm_engine.VllmEngine.__new__(vllm_engine.VllmEngine)
    engine.model = SimpleNamespace(generate=_fake_generate)
    engine.lora_request = engine.tokenizer = engine.processor = None
    engine.template = MagicMock()
    engine.template.mm_plugin.process_messages.return_value = []
    engine.template.encode_oneturn.return_value = ([1, 2], [])
    engine.generating_args = dict(
        max_new_tokens=8, repetition_penalty=1.0, temperature=1.0, top_p=1.0, top_k=50, skip_special_tokens=True
    )
    return engine


@pytest.mark.parametrize("engine", ["0.6.1", "0.8.4"], indirect=True)
@pytest.mark.parametrize("n", [1, 3])
def test_chat_returns_all_sequences(engine, n: int):
    responses = asyncio.run(engine.chat([{"role": "user", "content": "hi"}], num_return_sequences=n))
    assert [response.response_text for response in responses] == [f"answer {i}" for i in range(n)]
