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

import numpy as np
import torch
from transformers import EvalPrediction

from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.train.sft.metric import ComputeAccuracy


def test_accuracy_skips_examples_without_shifted_labels():
    predictions = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    labels = np.array([[IGNORE_INDEX, 1, IGNORE_INDEX], [IGNORE_INDEX, 4, 6], [7, IGNORE_INDEX, IGNORE_INDEX]])

    # Average the two scorable examples (1/1 and 1/2) with equal weight.
    assert ComputeAccuracy()(EvalPrediction(predictions, labels)) == {"accuracy": 0.75}


def test_accuracy_handles_fully_masked_batches():
    metric = ComputeAccuracy()
    predictions = torch.tensor([[1, 2]])
    valid = EvalPrediction(predictions, torch.tensor([[IGNORE_INDEX, 1]]))
    masked = EvalPrediction(predictions, torch.full_like(predictions, IGNORE_INDEX))

    assert metric(valid, compute_result=False) is None
    assert metric(masked) == {"accuracy": 1.0}
    assert metric(masked) == {"accuracy": 0.0}
