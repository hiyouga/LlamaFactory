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

from dataclasses import fields

from llamafactory.data.collator import MultiModalDataCollatorForSeq2Seq


def test_multimodal_collator_exposes_add_dummy_image_default_true():
    field_map = {field.name: field for field in fields(MultiModalDataCollatorForSeq2Seq)}
    assert "add_dummy_image" in field_map
    assert field_map["add_dummy_image"].default is True
