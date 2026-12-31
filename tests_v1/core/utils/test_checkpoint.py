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

import os

import pytest

from llamafactory.v1.config.training_args import TrainingArguments
from llamafactory.v1.core.utils.checkpoint import CHECKPOINT_COMPLETE_MARKER, rotate_checkpoints


def _make_checkpoint(output_dir, step):
    path = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(path)
    open(os.path.join(path, CHECKPOINT_COMPLETE_MARKER), "w").close()
    return path


@pytest.mark.parametrize("limit", [0, -1])
def test_rotate_checkpoints_rejects_non_positive_limit(tmp_path, limit):
    # limit=0 used to delete every complete checkpoint, including the one just saved.
    # limit=-1 deleted them all and then raised IndexError from popping an empty list.
    _make_checkpoint(str(tmp_path), 100)
    _make_checkpoint(str(tmp_path), 200)

    with pytest.raises(ValueError, match="save_total_limit.*must be positive"):
        rotate_checkpoints(str(tmp_path), limit)

    assert sorted(os.listdir(tmp_path)) == ["checkpoint-100", "checkpoint-200"]


def test_rotate_checkpoints_keeps_latest(tmp_path):
    _make_checkpoint(str(tmp_path), 100)
    _make_checkpoint(str(tmp_path), 200)

    rotate_checkpoints(str(tmp_path), 1)

    assert os.listdir(tmp_path) == ["checkpoint-200"]


@pytest.mark.parametrize("limit", [0, -1])
def test_training_arguments_reject_non_positive_save_total_limit(limit):
    with pytest.raises(ValueError, match="save_total_limit.*must be positive"):
        TrainingArguments(save_total_limit=limit)
