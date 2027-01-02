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

import json
from unittest.mock import Mock

import numpy as np
from transformers.trainer_utils import PredictionOutput

from llamafactory.train.rm.trainer import PairwiseTrainer


def test_save_predictions_preserves_reward_precision(tmp_path):
    trainer = Mock()
    trainer.args.output_dir = tmp_path
    trainer.is_world_process_zero.return_value = True
    chosen = np.array([0.124, -0.124, 0.5], dtype=np.float32)
    rejected = np.array([0.121, -0.121, 0.5], dtype=np.float32)
    output = PredictionOutput(predictions=(chosen, rejected), label_ids=None, metrics={})

    PairwiseTrainer.save_predictions(trainer, output)

    rows = (tmp_path / "generated_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(row) for row in rows] == [
        {"chosen": float(c), "rejected": float(r)} for c, r in zip(chosen, rejected)
    ]
