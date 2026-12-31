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

"""Tests for the v1 RM dataset format check."""

from types import SimpleNamespace

import pytest

from llamafactory.v1.trainers.rm_trainer import _validate_rm_dataset_format


def test_streaming_dataset_is_not_validated():
    # A streaming DataEngine has no length and cannot be indexed, so the check is skipped.
    class StreamingDataEngine(SimpleNamespace):
        def __len__(self) -> int:
            return -1

        def __getitem__(self, index):
            raise AssertionError("a streaming dataset must not be indexed")

    _validate_rm_dataset_format(StreamingDataEngine(streaming=True), "streaming_pairs")


def test_empty_dataset_is_rejected():
    class EmptyDataEngine(SimpleNamespace):
        def __len__(self) -> int:
            return 0

    with pytest.raises(ValueError, match="empty"):
        _validate_rm_dataset_format(EmptyDataEngine(streaming=False), "pairs")


def test_non_pair_sample_is_rejected():
    class SftDataEngine(SimpleNamespace):
        def __len__(self) -> int:
            return 1

        def __getitem__(self, index):
            return {"_dataset_name": "sft", "messages": []}

    with pytest.raises(ValueError, match="pair-format"):
        _validate_rm_dataset_format(SftDataEngine(streaming=False), "sft")
