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

"""Qwen4 native rendering and distributed adapters."""

from . import kernels  # noqa: F401
from .distributed import (
    get_fsdp2_wrap_modules,
    get_fsdpturbo_model_class,
    get_host_vocab_modules,
    register_fsdpturbo_ep_spec,
)


__all__ = [
    "get_fsdp2_wrap_modules",
    "get_fsdpturbo_model_class",
    "get_host_vocab_modules",
    "register_fsdpturbo_ep_spec",
]
