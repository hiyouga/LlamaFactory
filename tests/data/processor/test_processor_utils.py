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


import pytest

from llamafactory.data.processor.processor_utils import greedy_knapsack, infer_seqlen


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize(
    "test_input,test_output",
    [
        ((3000, 2000, 1000), (600, 400)),
        ((2000, 3000, 1000), (400, 600)),
        ((1000, 100, 1000), (900, 100)),
        ((100, 1000, 1000), (100, 900)),
        ((100, 500, 1000), (100, 500)),
        ((500, 100, 1000), (500, 100)),
        ((10, 10, 1000), (10, 10)),
    ],
)
def test_infer_seqlen(test_input: tuple[int, int, int], test_output: tuple[int, int]):
    assert test_output == infer_seqlen(*test_input)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("lengths,capacity", [([6], 5), ([6, 2], 5), ([1], 0)])
def test_greedy_knapsack_rejects_oversized_sequences(lengths: list[int], capacity: int):
    with pytest.raises(ValueError, match="Cannot pack sequence"):
        greedy_knapsack(lengths, capacity)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_greedy_knapsack_exact_fit():
    assert greedy_knapsack([2, 5, 3], 5) == [[5], [3, 2]]
    assert greedy_knapsack([], 5) == []
