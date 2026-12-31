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

import pytest

from llamafactory.webui import runner as runner_module
from llamafactory.webui.locales import ALERTS
from llamafactory.webui.runner import Runner


class _Manager:
    def get_elem_by_id(self, elem_id: str) -> str:
        return elem_id


class _FinishedProcess:
    pid = 0

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode

    def communicate(self, timeout: float) -> tuple[None, None]:
        return None, None


@pytest.fixture
def eval_runner(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_module, "get_save_dir", lambda *args: str(tmp_path))
    monkeypatch.setattr(runner_module, "abort_process", lambda pid: None)
    monkeypatch.setattr(runner_module.gr, "Info", lambda *args, **kwargs: None)
    runner = Runner(_Manager())
    runner.do_train = False
    runner.running_data = {
        "top.lang": "en",
        "top.model_name": "model",
        "top.finetuning_type": "lora",
        "eval.output_dir": "eval",
    }
    return runner


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("has_old_results", [False, True])
@pytest.mark.parametrize("returncode", [0, -6])  # aborted in the prediction loop or before it
def test_abort_evaluation(eval_runner, tmp_path, returncode: int, has_old_results: bool):
    if has_old_results:
        (tmp_path / "all_results.json").write_text(json.dumps({"predict_loss": 0.25}), encoding="utf-8")

    eval_runner.trainer = _FinishedProcess(returncode)
    monitor = eval_runner.monitor()
    next(monitor)
    eval_runner.set_abort()
    outputs = list(monitor)

    assert outputs[-1]["eval.output_box"].startswith(ALERTS["info_finished"]["en"])
    assert "predict_loss" not in outputs[-1]["eval.output_box"]
    assert not eval_runner.running
    assert not eval_runner.aborted


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_abort_evaluation_and_reload_page(eval_runner):
    eval_runner.trainer = _FinishedProcess(returncode=0)
    next(eval_runner.monitor())
    eval_runner.set_abort()
    outputs = list(eval_runner.monitor())  # started by the reloaded page

    assert outputs[-1]["eval.output_box"].startswith(ALERTS["info_finished"]["en"])
    assert not eval_runner.running
    assert not eval_runner.aborted


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("next_run_started", [False, True])
def test_second_monitor_leaves_finished_run_alone(eval_runner, next_run_started: bool):
    eval_runner.trainer = _FinishedProcess(returncode=0)
    monitors = [eval_runner.monitor(), eval_runner.monitor()]
    for monitor in monitors:
        next(monitor)

    eval_runner.set_abort()
    assert list(monitors[1])[-1]["eval.output_box"].startswith(ALERTS["info_finished"]["en"])

    next_trainer = _FinishedProcess(returncode=0) if next_run_started else None
    eval_runner.trainer, eval_runner.running = next_trainer, next_run_started
    assert list(monitors[0]) == []
    assert eval_runner.trainer is next_trainer
    assert eval_runner.running == next_run_started


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_finish_evaluation_shows_results(eval_runner, tmp_path):
    (tmp_path / "all_results.json").write_text(json.dumps({"predict_loss": 0.25}), encoding="utf-8")
    eval_runner.trainer = _FinishedProcess(returncode=0)
    outputs = list(eval_runner.monitor())

    assert '"predict_loss": 0.25' in outputs[-1]["eval.output_box"]
    assert not eval_runner.running
