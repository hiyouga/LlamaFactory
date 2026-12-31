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
from unittest.mock import Mock, patch

import pytest

from llamafactory.chat import ChatModel
from llamafactory.extras.packages import is_sglang_available
from llamafactory.hparams import GeneratingArguments


MODEL_NAME = "Qwen/Qwen2.5-0.5B"


INFER_ARGS = {
    "model_name_or_path": MODEL_NAME,
    "finetuning_type": "lora",
    "template": "llama3",
    "infer_dtype": "float16",
    "infer_backend": "sglang",
    "do_sample": False,
    "max_new_tokens": 1,
}


MESSAGES = [
    {"role": "user", "content": "Hi"},
]


@pytest.mark.parametrize("seed", [None, 0, 42])
def test_stream_chat_sampling_seed(seed):
    """Check the native /generate payload without starting an SGLang server."""
    from llamafactory.chat.sglang_engine import SGLangEngine

    engine = object.__new__(SGLangEngine)
    engine.base_url = "http://localhost"
    engine.lora_request = False
    engine.generating_args = GeneratingArguments().to_dict()
    engine.tokenizer = engine.processor = None
    engine.template = Mock()
    engine.template.mm_plugin.process_messages.return_value = MESSAGES
    engine.template.encode_oneturn.return_value = ([1, 2], [])
    engine.template.get_stop_token_ids.return_value = [3]

    with patch("llamafactory.chat.sglang_engine.requests.post") as post:
        post.return_value.status_code = 200
        post.return_value.iter_lines.return_value = [b'data: {"text": "Hi"}', b"data: [DONE]"]
        assert asyncio.run(anext(engine.stream_chat(MESSAGES, seed=seed))) == "Hi"

    params = post.call_args.kwargs["json"]["sampling_params"]
    assert "seed" not in params
    if seed is None:
        assert "sampling_seed" not in params
    else:
        assert type(params["sampling_seed"]) is int
        assert params["sampling_seed"] == seed


@pytest.mark.runs_on(["cuda"])
@pytest.mark.skipif(not is_sglang_available(), reason="SGLang is not installed")
def test_chat():
    r"""Test the SGLang engine's basic chat functionality."""
    chat_model = ChatModel(INFER_ARGS)
    response = chat_model.chat(MESSAGES)[0]
    # TODO: Change to EXPECTED_RESPONSE
    print(response.response_text)


@pytest.mark.runs_on(["cuda"])
@pytest.mark.skipif(not is_sglang_available(), reason="SGLang is not installed")
def test_stream_chat():
    r"""Test the SGLang engine's streaming chat functionality."""
    chat_model = ChatModel(INFER_ARGS)

    response = ""
    for token in chat_model.stream_chat(MESSAGES):
        response += token

    print("Complete response:", response)
    assert response, "Should receive a non-empty response"


# Run tests if executed directly
if __name__ == "__main__":
    if not is_sglang_available():
        print("SGLang is not available. Please install it.")
        sys.exit(1)

    test_chat()
    test_stream_chat()
