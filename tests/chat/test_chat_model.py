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

import gc
from unittest.mock import AsyncMock

import pytest

from llamafactory.chat import ChatModel, hf_engine


@pytest.mark.parametrize("reload_engine", [False, True])
def test_chat_model_background_loop_lifetime(monkeypatch, reload_engine):
    monkeypatch.setattr(hf_engine, "HuggingfaceEngine", lambda *_: AsyncMock())
    model = ChatModel({"model_name_or_path": "first"})
    loop, thread = model._loop, model._thread

    if reload_engine:
        # WebChatModel calls the base constructor again after unloading the previous engine.
        model.engine = None
        ChatModel.__init__(model, {"model_name_or_path": "second"})
        assert model._thread is thread

    model.engine.get_scores.return_value = [0.5]
    assert model.get_scores(["hello"]) == [0.5]

    del model
    gc.collect()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert loop.is_closed()
