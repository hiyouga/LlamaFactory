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

from types import SimpleNamespace

import pytest
import torch

from llamafactory.model.loader import _use_qwen35_linear_patch_projection


def _patch_embedding(groups=1):
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5")
    model.visual = torch.nn.Module()
    model.visual.patch_embed = torch.nn.Module()
    model.visual.patch_embed.proj = torch.nn.Conv3d(2, 4, (2, 3, 3), stride=(2, 3, 3), groups=groups)
    return model, model.visual.patch_embed.proj


def test_qwen35_linear_patch_projection_matches_conv3d():
    model, proj = _patch_embedding()
    inputs = torch.arange(72, dtype=torch.float32).reshape(2, 2, 2, 3, 3) / 71
    expected = proj(inputs)
    assert _use_qwen35_linear_patch_projection(model, [proj])
    torch.testing.assert_close(proj(inputs), expected)

    with pytest.raises(ValueError, match="one pre-extracted patch"):
        proj(torch.ones(1, 2, 4, 3, 3))


def test_qwen35_linear_patch_projection_preserves_guard_for_grouped_conv3d():
    model, proj = _patch_embedding(groups=2)
    assert not _use_qwen35_linear_patch_projection(model, [proj])
