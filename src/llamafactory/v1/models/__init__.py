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

"""Resolve model-specific v1 adapters without importing unused model implementations."""

from collections.abc import Callable
from importlib import import_module
from types import ModuleType

from ..utils.helper import get_tokenizer
from ..utils.types import ModelInput, Processor


_MODEL_PACKAGES = {"qwen4_moe": "qwen4", "qwen4_moe_text": "qwen4"}
_NATIVE_TEMPLATES = {"Qwen4Tokenizer": "qwen4.template"}
_CONTEXT_PARALLEL_PLUGINS = {"qwen4_kv": "qwen4.context_parallel"}


def get_model_adapter(model_type: str | None) -> ModuleType | None:
    """Return the architecture adapter, when registered."""
    package = _MODEL_PACKAGES.get(model_type) if model_type is not None else None
    if package is not None:
        return import_module(f".{package}", __name__)
    return None


def get_native_renderer(processor: Processor) -> Callable[..., ModelInput] | None:
    """Select a native message renderer from a processor or tokenizer."""
    for cls in type(get_tokenizer(processor)).__mro__:
        module = _NATIVE_TEMPLATES.get(cls.__name__)
        if module is not None:
            return import_module(f".{module}", __name__).render_messages
    return None


def load_context_parallel_plugin(mode: str | None) -> None:
    """Load the model implementation that registers the requested CP mode."""
    module = _CONTEXT_PARALLEL_PLUGINS.get(mode) if mode is not None else None
    if module is not None:
        import_module(f".{module}", __name__)
