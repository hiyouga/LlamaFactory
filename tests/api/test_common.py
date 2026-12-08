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

import os

import pytest

from llamafactory.api.common import SAFE_MEDIA_PATH, _is_safe_local_file, check_lfi_path, check_ssrf_url


def test_check_lfi_path_allows_safe_file():
    safe_dir = os.path.realpath(SAFE_MEDIA_PATH)
    os.makedirs(safe_dir, exist_ok=True)
    safe_file = os.path.join(safe_dir, "test.txt")
    with open(safe_file, "w", encoding="utf-8") as f:
        f.write("hello")

    try:
        check_lfi_path(safe_file)
    finally:
        os.remove(safe_file)


def test_check_lfi_path_rejects_same_prefix_directory():
    r"""Ensure that a sibling directory sharing the same string prefix is rejected."""
    safe_dir = os.path.realpath(SAFE_MEDIA_PATH)
    parent = os.path.dirname(safe_dir)
    evil_dir = os.path.join(parent, os.path.basename(safe_dir) + "_evil")
    os.makedirs(evil_dir, exist_ok=True)
    evil_file = os.path.join(evil_dir, "secret.txt")

    try:
        with pytest.raises(Exception) as exc_info:
            check_lfi_path(evil_file)

        # Should be a 403, not a 400
        assert exc_info.value.status_code == 403
    finally:
        os.rmdir(evil_dir)


def test_check_lfi_path_preserves_403_status():
    r"""HTTPException(403) must not be swallowed and converted to 400."""
    safe_dir = os.path.realpath(SAFE_MEDIA_PATH)
    parent = os.path.dirname(safe_dir)
    evil_file = os.path.join(parent, "outside_safe.txt")

    with pytest.raises(Exception) as exc_info:
        check_lfi_path(evil_file)

    assert exc_info.value.status_code == 403


def test_is_safe_local_file_returns_true_for_safe_file():
    safe_dir = os.path.realpath(SAFE_MEDIA_PATH)
    os.makedirs(safe_dir, exist_ok=True)
    safe_file = os.path.join(safe_dir, "local.txt")
    with open(safe_file, "w", encoding="utf-8") as f:
        f.write("content")

    try:
        assert _is_safe_local_file(safe_file) is True
    finally:
        os.remove(safe_file)


def test_is_safe_local_file_returns_false_for_outside_file():
    r"""Even if the file exists outside the safe directory, must return False without raising."""
    # Use a known system path that likely exists
    outside_file = os.path.join(os.path.dirname(os.path.realpath(SAFE_MEDIA_PATH)), "outside_test.txt")
    with open(outside_file, "w", encoding="utf-8") as f:
        f.write("secret")

    try:
        assert _is_safe_local_file(outside_file) is False
    finally:
        os.remove(outside_file)


def test_is_safe_local_file_returns_false_for_nonexistent_safe_path():
    safe_dir = os.path.realpath(SAFE_MEDIA_PATH)
    nonexistent = os.path.join(safe_dir, "does_not_exist.txt")
    assert _is_safe_local_file(nonexistent) is False


def test_check_ssrf_url_rejects_private_ip():
    with pytest.raises(Exception) as exc_info:
        check_ssrf_url("http://127.0.0.1/test")

    assert exc_info.value.status_code == 403


def test_check_ssrf_url_rejects_localhost():
    with pytest.raises(Exception) as exc_info:
        check_ssrf_url("http://localhost/test")

    assert exc_info.value.status_code in (403, 400)


def test_check_ssrf_url_rejects_non_http_scheme():
    with pytest.raises(Exception) as exc_info:
        check_ssrf_url("file:///etc/passwd")

    assert exc_info.value.status_code == 400


def test_check_ssrf_url_rejects_missing_hostname():
    with pytest.raises(Exception) as exc_info:
        check_ssrf_url("http://")

    assert exc_info.value.status_code == 400
