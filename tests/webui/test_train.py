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

import gradio as gr

from llamafactory.webui.components.top import create_top
from llamafactory.webui.components.train import create_train_tab
from llamafactory.webui.engine import Engine
from llamafactory.webui.locales import ALERTS, LOCALES


def test_training_abort_requires_confirmation():
    engine = Engine(demo_mode=True)
    with gr.Blocks() as demo:
        engine.manager.add_elems("top", create_top())
        train = create_train_tab(engine)

    stop = train["stop_btn"]
    handler = next(fn for fn in demo.fns.values() if (stop._id, "click") in fn.targets)
    assert handler.js
    assert ALERTS["confirm_abort"].keys() == LOCALES["stop_btn"].keys()

    handler.fn("en", False)
    assert not engine.runner.aborted
    handler.fn("en", True)
    assert engine.runner.aborted
