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

from pathlib import Path

from llamafactory.webui.components.data import _load_data_file


def test_csv_preview_reads_records_not_physical_lines(tmp_path: Path):
    path = tmp_path / "samples.csv"
    path.write_bytes(b'instruction,output\r\n"one, two","first\r\nsecond"\r\nthree,last\r\n')

    assert _load_data_file(str(path)) == [
        {"instruction": "one, two", "output": "first\r\nsecond"},
        {"instruction": "three", "output": "last"},
    ]
