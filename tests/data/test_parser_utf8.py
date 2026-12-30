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

import json
from pathlib import Path

import pytest

from llamafactory.data.parser import get_dataset_list
from llamafactory.extras.constants import DATA_CONFIG


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_get_dataset_list_reads_utf8_config(tmp_path: Path):
    config = {"cn_demo": {"file_name": "中文数据.json"}}
    (tmp_path / DATA_CONFIG).write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    attrs = get_dataset_list(["cn_demo"], str(tmp_path))
    assert len(attrs) == 1
    assert attrs[0].dataset_name == "中文数据.json"
