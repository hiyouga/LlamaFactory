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

import importlib
from pathlib import Path

import pytest

from llamafactory.webui import common


@pytest.fixture(autouse=True)
def _restore_common_module(monkeypatch: pytest.MonkeyPatch):
    yield
    monkeypatch.undo()
    importlib.reload(common)


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_default_cache_dir_fallback(monkeypatch: pytest.MonkeyPatch, env_value: str | None):
    if env_value is None:
        monkeypatch.delenv("LLAMABOARD_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("LLAMABOARD_CACHE_DIR", env_value)

    importlib.reload(common)
    assert common.DEFAULT_CACHE_DIR == "llamaboard_cache"


def test_default_cache_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    cache_dir = tmp_path / "custom_llamaboard_cache"
    monkeypatch.setenv("LLAMABOARD_CACHE_DIR", f"  {cache_dir}  ")

    importlib.reload(common)
    assert common.DEFAULT_CACHE_DIR == str(cache_dir)

    common.save_config(lang="en", hub_name="huggingface", model_name="demo", model_path="/models/demo")
    assert (cache_dir / common.USER_CONFIG).is_file()

    loaded = common.load_config()
    assert loaded["lang"] == "en"
    assert loaded["hub_name"] == "huggingface"
    assert loaded["last_model"] == "demo"
    assert loaded["path_dict"]["demo"] == "/models/demo"

    common.create_ds_config()
    for filename in (
        "ds_z2_config.json",
        "ds_z2_offload_config.json",
        "ds_z3_config.json",
        "ds_z3_offload_config.json",
    ):
        assert (cache_dir / filename).is_file()
