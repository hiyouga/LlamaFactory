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

import pytest
from transformers import Qwen2_5OmniConfig

from llamafactory.hparams import ModelArguments
from llamafactory.model.model_utils.kv_cache import configure_kv_cache


@pytest.mark.parametrize(
    "is_trainable,use_kv_cache,expected",
    [(True, True, False), (False, False, False), (False, True, True)],
)
def test_configure_kv_cache_for_thinker(is_trainable, use_kv_cache, expected):
    config = Qwen2_5OmniConfig()
    config.thinker_config.text_config.use_cache = not expected
    model_args = ModelArguments(model_name_or_path="dummy", use_kv_cache=use_kv_cache)

    configure_kv_cache(config, model_args, is_trainable)

    assert config.use_cache is expected
    assert config.thinker_config.text_config.use_cache is expected
    assert config.thinker_config.use_cache is expected
