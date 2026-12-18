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
from pathlib import Path

import pytest

from llamafactory.v1.core.utils.checkpoint import (
    _parse_checkpoint_step,
    find_latest_checkpoint,
    mark_checkpoint_complete,
    rotate_checkpoints,
)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tmp/out/checkpoint-0", 0),
        ("/tmp/out/checkpoint-100", 100),
        ("/tmp/out/checkpoint-100/", 100),
        ("/tmp/out/checkpoint-backup-100", -1),
        ("/tmp/out/checkpoint--5", -1),
        ("/tmp/out/checkpoint-+5", -1),
        ("/tmp/out/checkpoint- 5", -1),
        ("/tmp/out/checkpoint-1_000", -1),
        ("/tmp/out/checkpoint-abc", -1),
        ("/tmp/out/other-100", -1),
    ],
)
def test_parse_checkpoint_step(path: str, expected: int) -> None:
    assert _parse_checkpoint_step(path) == expected


def test_find_latest_checkpoint_ignores_invalid_entries_and_files(tmp_path: Path) -> None:
    ckpt_20 = tmp_path / "checkpoint-20"
    ckpt_100 = tmp_path / "checkpoint-100"
    ckpt_200_incomplete = tmp_path / "checkpoint-200"
    unrelated_dir = tmp_path / "checkpoint-backup-999"
    regular_file = tmp_path / "checkpoint-500"

    for d in (ckpt_20, ckpt_100, ckpt_200_incomplete, unrelated_dir):
        d.mkdir()

    mark_checkpoint_complete(str(ckpt_20))
    mark_checkpoint_complete(str(ckpt_100))
    mark_checkpoint_complete(str(unrelated_dir))
    regular_file.write_text("not a directory")

    assert find_latest_checkpoint(str(tmp_path)) == str(ckpt_100)


def test_find_latest_checkpoint_with_glob_metacharacters_in_output_dir(tmp_path: Path) -> None:
    output_dir = tmp_path / "run[exp1]"
    ckpt_50 = output_dir / "checkpoint-50"
    ckpt_50.mkdir(parents=True)
    mark_checkpoint_complete(str(ckpt_50))

    assert find_latest_checkpoint(str(output_dir)) == str(ckpt_50)


def test_rotate_checkpoints_preserves_unrelated_dirs_and_files(tmp_path: Path) -> None:
    ckpt_10 = tmp_path / "checkpoint-10"
    ckpt_20 = tmp_path / "checkpoint-20"
    ckpt_30 = tmp_path / "checkpoint-30"
    ckpt_incomplete = tmp_path / "checkpoint-25"
    unrelated_dir = tmp_path / "checkpoint-backup-99"
    regular_file = tmp_path / "checkpoint-50"

    for d in (ckpt_10, ckpt_20, ckpt_30, ckpt_incomplete, unrelated_dir):
        d.mkdir()

    for d in (ckpt_10, ckpt_20, ckpt_30):
        mark_checkpoint_complete(str(d))

    regular_file.write_text("not a directory")

    rotate_checkpoints(str(tmp_path), limit=2)

    assert not ckpt_10.exists()
    assert not ckpt_incomplete.exists()
    assert ckpt_20.exists()
    assert ckpt_30.exists()
    assert unrelated_dir.exists()
    assert regular_file.exists()


def test_rotate_checkpoints_skips_symlinks(tmp_path: Path) -> None:
    target_dir = tmp_path / "external_backup"
    target_dir.mkdir()
    symlink_ckpt = tmp_path / "checkpoint-50"
    try:
        os.symlink(target_dir, symlink_ckpt, target_is_directory=True)
    except OSError:
        pytest.skip("Symlinks are not supported in this environment")

    ckpt_100 = tmp_path / "checkpoint-100"
    ckpt_100.mkdir()
    mark_checkpoint_complete(str(ckpt_100))

    rotate_checkpoints(str(tmp_path), limit=1)

    assert symlink_ckpt.is_symlink()
    assert target_dir.exists()
    assert ckpt_100.exists()


def test_rotate_checkpoints_with_glob_metacharacters_in_output_dir(tmp_path: Path) -> None:
    output_dir = tmp_path / "run[exp1]"
    ckpt_10 = output_dir / "checkpoint-10"
    ckpt_20 = output_dir / "checkpoint-20"
    for d in (ckpt_10, ckpt_20):
        d.mkdir(parents=True)
        mark_checkpoint_complete(str(d))

    rotate_checkpoints(str(output_dir), limit=1)

    assert not ckpt_10.exists()
    assert ckpt_20.exists()
