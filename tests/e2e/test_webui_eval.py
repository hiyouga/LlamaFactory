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

import gradio as gr

from llamafactory.webui.components.eval import create_eval_tab
from llamafactory.webui.components.top import create_top
from llamafactory.webui.engine import Engine


def test_eval_thinking_setting():
    engine = Engine(demo_mode=True)
    with gr.Blocks() as demo:
        engine.manager.add_elems("top", create_top())
        engine.manager.add_elems("eval", create_eval_tab(engine))

    elem = engine.manager.get_elem_by_id
    thinking = elem("eval.enable_thinking")
    assert thinking.value is True
    inputs = {event.fn: event.inputs for event in demo.fns.values()}
    assert thinking in inputs[engine.runner.preview_eval]
    assert thinking in inputs[engine.runner.run_eval]

    data = {component: component.value for component in inputs[engine.runner.preview_eval]}
    data[elem("top.model_name")] = "Qwen3-8B"
    data[elem("top.model_path")] = "Qwen/Qwen3-8B"
    data[elem("eval.dataset")] = ["example"]
    data[elem("eval.output_dir")] = "eval"
    for enabled in (True, False):
        data[thinking] = enabled
        preview = next(engine.runner.preview_eval(data))[elem("eval.output_box")]
        assert f"--enable_thinking {enabled}" in preview
