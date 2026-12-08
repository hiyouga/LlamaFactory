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

from llamafactory.extras.ploting import gen_loss_plot, smooth


def test_smooth_empty():
    assert smooth([]) == []


def test_smooth_single():
    assert smooth([1.0]) == [1.0]


def test_smooth_multiple():
    result = smooth([1.0, 2.0, 3.0])
    assert len(result) == 3
    assert result[0] == 1.0


def test_gen_loss_plot_includes_zero_loss():
    """Verify that data points with loss=0.0 are not dropped (issue #11060)."""
    pytest.importorskip("matplotlib")
    trainer_log = [
        {"current_steps": 0, "loss": 0.0},
        {"current_steps": 1, "loss": 0.5},
        {"current_steps": 2, "loss": 0.3},
    ]
    fig = gen_loss_plot(trainer_log)
    ax = fig.get_axes()[0]
    # original line is the first line (alpha=0.4)
    original_x = list(ax.lines[0].get_xdata())
    assert len(original_x) == 3, f"Expected 3 data points, got {len(original_x)}"
    assert original_x == [0, 1, 2]


def test_gen_loss_plot_skips_entries_without_loss():
    """Entries without a 'loss' key should still be skipped."""
    pytest.importorskip("matplotlib")
    trainer_log = [
        {"current_steps": 0, "loss": 0.1},
        {"current_steps": 1},  # no loss key
        {"current_steps": 2, "loss": 0.2},
    ]
    fig = gen_loss_plot(trainer_log)
    ax = fig.get_axes()[0]
    original_x = list(ax.lines[0].get_xdata())
    assert len(original_x) == 2, f"Expected 2 data points, got {len(original_x)}"
    assert original_x == [0, 2]


def test_gen_loss_plot_empty_log():
    """Empty trainer log should produce an empty plot without error."""
    pytest.importorskip("matplotlib")
    fig = gen_loss_plot([])
    ax = fig.get_axes()[0]
    assert len(ax.lines) == 2  # original + smoothed
    assert len(ax.lines[0].get_xdata()) == 0
