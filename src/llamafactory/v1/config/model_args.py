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


from dataclasses import dataclass, field
from typing import Any

from ..utils.types import AttentionFunction
from .arg_utils import ModelClass, PluginConfig, get_plugin_config


@dataclass
class ModelArguments:
    model: str = field(
        default="Qwen/Qwen3-4B-Instruct-2507",
        metadata={"help": "Path to the model or model identifier from Hugging Face."},
    )
    custom_chat_template: str | None = field(
        default=None,
        metadata={"help": "Custom Jinja2 chat template string. Overrides the model's built-in template."},
    )
    chat_template_kwargs: dict[str, Any] | None = field(
        default=None,
        metadata={"help": "Chat encoder options, e.g. reasoning_effort and preserve_thinking for Qwen4."},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Trust remote code from Hugging Face."},
    )
    flash_attn: AttentionFunction = field(
        default=AttentionFunction.SDPA,
        metadata={
            "help": "Attention implementation to use: eager, sdpa, or flash_attention_2. SDPA is the default implementation for models."
        },
    )
    model_class: ModelClass = field(
        default=ModelClass.LLM,
        metadata={"help": "Model class from Hugging Face."},
    )
    init_config: PluginConfig | None = field(
        default=None,
        metadata={"help": "Initialization configuration for the model."},
    )
    peft_config: PluginConfig | None = field(
        default=None,
        metadata={"help": "PEFT configuration for the model."},
    )
    kernel_config: PluginConfig | None = field(
        default=None,
        metadata={"help": "Kernel configuration for the model."},
    )
    quant_config: PluginConfig | None = field(
        default=None,
        metadata={"help": "Quantization configuration for the model."},
    )

    def __post_init__(self) -> None:
        if self.chat_template_kwargs is not None:
            if not isinstance(self.chat_template_kwargs, dict):
                raise ValueError("`chat_template_kwargs` must be a mapping.")
            reserved = {"tokenize", "return_dict", "return_tensors", "add_generation_prompt", "tools", "chat_template"}
            if reserved.intersection(self.chat_template_kwargs):
                raise ValueError("`chat_template_kwargs` cannot override renderer-owned encoding arguments.")

        supported_flash_attn = [item.value for item in AttentionFunction]
        if self.flash_attn not in supported_flash_attn:
            raise ValueError(
                f"Unsupported `flash_attn`: {self.flash_attn}. Supported values are: {supported_flash_attn}."
            )

        self.init_config = get_plugin_config(self.init_config)
        self.peft_config = get_plugin_config(self.peft_config)
        self.kernel_config = get_plugin_config(self.kernel_config)
        self.quant_config = get_plugin_config(self.quant_config)
