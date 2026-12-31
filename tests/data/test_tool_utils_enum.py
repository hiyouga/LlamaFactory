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

from llamafactory.data.tool_utils import DefaultToolUtils


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_default_tool_formatter_non_string_enum():
    tools = [
        {
            "name": "set_level",
            "description": "Set numeric level",
            "parameters": {
                "type": "object",
                "properties": {
                    "level": {"type": "integer", "enum": [1, 2, 3], "description": "level"},
                    "flag": {"type": "boolean", "enum": [True, False], "description": "flag"},
                },
                "required": ["level"],
            },
        }
    ]
    formatted = DefaultToolUtils.tool_formatter(tools)
    assert "should be one of [1, 2, 3]" in formatted
    assert "should be one of [True, False]" in formatted
