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

import logging
from contextlib import closing

import pytest

from llamafactory.extras.constants import RUNNING_LOG
from llamafactory.extras.logging import LoggerHandler


@pytest.mark.parametrize(
    "env,preserve",
    [
        ({}, False),
        ({"RANK": "0", "LOCAL_RANK": "0"}, False),
        ({"RANK": "1", "LOCAL_RANK": "1"}, True),
        ({"RANK": "8", "LOCAL_RANK": "0"}, True),
        ({"LOCAL_RANK": "1"}, True),
    ],
)
def test_llamaboard_running_log(tmp_path, monkeypatch, env, preserve):
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    log_path = tmp_path / RUNNING_LOG
    log_path.write_text("existing entry\n", encoding="utf-8")
    with closing(LoggerHandler(str(tmp_path))) as handler:
        logger = logging.Logger("llamafactory.test")
        logger.addHandler(handler)
        logger.info("new entry")

    contents = log_path.read_text(encoding="utf-8")
    assert ("existing entry" in contents) == preserve
    assert "new entry" in contents
