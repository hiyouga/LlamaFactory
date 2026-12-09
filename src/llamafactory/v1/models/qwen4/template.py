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

"""Render Qwen4 messages with the checkpoint's native chat encoder."""

from ...core.rendering.format import _count_media_in_messages, _to_hf_messages
from ...core.rendering.rendering import _parse_tools, _render_model_input
from ...utils.helper import is_tokenizer
from ...utils.types import Message, ModelInput, Processor


def render_messages(
    processor: Processor,
    messages: list[Message],
    tools: str | None = None,
    is_generate: bool = False,
    **kwargs,
) -> ModelInput:
    is_multimodal = not is_tokenizer(processor)
    if getattr(processor, "chat_template", None) is not None or kwargs.get("chat_template") is not None:
        raise ValueError("Qwen4 uses its Python chat encoder. Remove the custom Jinja chat template.")
    n_images, n_videos, n_audios = _count_media_in_messages(messages)
    if n_audios:
        raise ValueError("Qwen4-35B-A3B supports image and video inputs. Remove audio inputs.")
    if (n_images or n_videos) and not is_multimodal:
        raise ValueError("Qwen4 media inputs require its native processor.")

    # The native encoder separates control segments from user data.
    hf_messages = _to_hf_messages(messages, is_multimodal=is_multimodal)
    tools_parsed = _parse_tools(tools)
    explicit_thinking = any(kwargs.get(key) is not None for key in ("enable_thinking", "reasoning_effort"))
    if not is_generate and hf_messages and hf_messages[-1]["role"] == "assistant" and not explicit_thinking:
        kwargs["enable_thinking"] = bool(hf_messages[-1].get("reasoning_content"))

    def encode(hf_msgs, _src_msgs, add_generation_prompt):
        outputs = processor.apply_chat_template(
            hf_msgs,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=add_generation_prompt,
            tools=tools_parsed,
            **kwargs,
        )
        return outputs["input_ids"][0].tolist(), outputs if is_multimodal else None

    return _render_model_input(processor, messages, hf_messages, encode, is_generate)
