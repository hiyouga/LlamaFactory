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

from llamafactory.data.converter import SharegptDatasetConverter
from llamafactory.data.parser import DatasetAttr
from llamafactory.hparams import DataArguments


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("bad_role", ["human", "unknown_role"])
def test_sharegpt_pairwise_invalid_role_skips_example(bad_role: str):
    attr = DatasetAttr(
        load_from="file",
        dataset_name="demo",
        formatting="sharegpt",
        ranking=True,
        chosen="chosen",
        rejected="rejected",
    )
    converter = SharegptDatasetConverter(dataset_attr=attr, data_args=DataArguments())
    example = {
        "conversations": [{"from": "human", "value": "hi"}],
        "chosen": {"from": bad_role, "value": "yes"},
        "rejected": {"from": "gpt", "value": "no"},
    }
    output = converter(example)
    assert output["_prompt"] == []
    assert output["_response"] == []
