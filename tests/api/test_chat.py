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


import asyncio
from unittest.mock import AsyncMock

import pytest

from llamafactory.api.chat import create_chat_completion_response
from llamafactory.api.protocol import ChatCompletionRequest


@pytest.mark.parametrize(
    "content, expected",
    [
        ([], ""),
        ([{"type": "text", "text": "Answer "}, {"type": "text", "text": "briefly."}], "Answer briefly."),
    ],
)
def test_system_content_parts(content, expected):
    request = ChatCompletionRequest(
        model="test",
        messages=[{"role": "system", "content": content}, {"role": "user", "content": "Hi"}],
    )
    chat_model = AsyncMock()
    chat_model.achat.return_value = []

    asyncio.run(create_chat_completion_response(request, chat_model))

    assert chat_model.achat.await_args.args[1] == expected
