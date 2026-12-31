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
import torch
from transformers.optimization import get_scheduler

from llamafactory.hparams import TrainingArguments
from llamafactory.train.trainer_utils import create_custom_scheduler


@pytest.mark.parametrize(
    "overrides, expected_decay_steps",
    [
        ({}, 6),
        ({"num_decay_steps": 4}, 4),
        ({"num_stable_steps": 4}, 4),
        ({"num_stable_steps": 0}, 8),
        ({"num_stable_steps": 6, "num_decay_steps": 2}, 2),
    ],
)
def test_wsd_schedule(tmp_path, overrides: dict[str, int], expected_decay_steps: int):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to="none",
        warmup_steps=2,
        lr_scheduler_type="warmup_stable_decay",
        lr_scheduler_kwargs={"decay_type": "linear", **overrides},
    )
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1.0)
    create_custom_scheduler(args, num_training_steps=10, optimizer=optimizer)
    scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer,
        num_warmup_steps=args.get_warmup_steps(10),
        num_training_steps=10,
        scheduler_specific_kwargs=args.lr_scheduler_kwargs,
    )

    rates = [scheduler.get_last_lr()[0]]
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        rates.append(scheduler.get_last_lr()[0])

    expected = [0.0, 0.5] + [1.0] * (8 - expected_decay_steps)
    expected += [i / expected_decay_steps for i in range(expected_decay_steps, -1, -1)]
    assert rates == pytest.approx(expected)
