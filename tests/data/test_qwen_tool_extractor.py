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

import pytest

from llamafactory.data.tool_utils import QwenToolUtils


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("payload", ["42", "null", "true", "[1, 2]", '"text"'])
def test_qwen_tool_extractor_returns_content_for_non_dict_json(payload: str):
    content = f"<tool_call>{payload}</tool_call>"
    assert QwenToolUtils.tool_extractor(content) == content


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_qwen_tool_extractor_valid_call():
    content = '<tool_call>{"name": "lookup", "arguments": {"q": "test"}}</tool_call>'
    assert QwenToolUtils.tool_extractor(content) == [("lookup", '{"q": "test"}')]
