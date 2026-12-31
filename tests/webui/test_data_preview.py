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

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from llamafactory.webui.components.data import can_preview, get_preview


@pytest.mark.parametrize("file_name", ["samples.parquet", "shards"])
def test_parquet_preview(tmp_path, file_name):
    (tmp_path / "dataset_info.json").write_text(json.dumps({"demo": {"file_name": file_name}}), encoding="utf-8")
    rows = [{"messages": [{"role": "user", "content": f"问题 {i}"}]} for i in range(3)]
    table = pa.Table.from_pylist(rows)
    path = tmp_path / file_name
    if file_name == "shards":
        path.mkdir()
        pq.write_table(table.slice(1), path / "part-1.parquet")
        pq.write_table(table.slice(0, 1), path / "part-0.parquet")
    else:
        pq.write_table(table, path, row_group_size=1)

    assert can_preview(str(tmp_path), ["demo"]).interactive
    assert get_preview(str(tmp_path), ["demo"], 0)[:2] == (3, rows[:2])
    assert get_preview(str(tmp_path), ["demo"], 1)[:2] == (3, rows[2:])
