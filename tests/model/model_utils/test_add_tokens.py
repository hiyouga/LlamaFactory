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

import os

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llamafactory.hparams import FinetuningArguments, ModelArguments
from llamafactory.model import load_model, load_tokenizer


TINY_LLAMA3 = os.getenv("TINY_LLAMA3", "llamafactory/tiny-random-Llama-3")

UNUSED_TOKEN = "<|UNUSED_TOKEN|>"


@pytest.mark.parametrize("special_tokens", [False, True])
def test_add_tokens(special_tokens: bool):
    if special_tokens:
        model_args = ModelArguments(model_name_or_path=TINY_LLAMA3, add_special_tokens=UNUSED_TOKEN)
    else:
        model_args = ModelArguments(model_name_or_path=TINY_LLAMA3, add_tokens=UNUSED_TOKEN)

    tokenizer = load_tokenizer(model_args)["tokenizer"]
    encoded_ids = tokenizer.encode(UNUSED_TOKEN, add_special_tokens=False)
    assert len(encoded_ids) == 1
    decoded_str = tokenizer.decode(encoded_ids, skip_special_tokens=True)
    if special_tokens:
        assert decoded_str == ""
    else:
        assert decoded_str == UNUSED_TOKEN


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("option", ["add_tokens", "add_special_tokens", "desc_init"])
def test_preserve_existing_embeddings(tmp_path, padded, option):
    tokenizer = AutoTokenizer.from_pretrained(TINY_LLAMA3)
    model = AutoModelForCausalLM.from_pretrained(TINY_LLAMA3)
    if padded:
        model.resize_token_embeddings(len(tokenizer) + 64, mean_resizing=False)

    tokenizer.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    if option == "desc_init":
        config = tmp_path / "tokens.yaml"
        config.write_text(f"hello: greeting\n{UNUSED_TOKEN}: greeting\n")
        kwargs = {"new_special_tokens_config": str(config), "init_special_tokens": option}
    else:
        kwargs = {option: f"hello,{UNUSED_TOKEN}"}

    args = ModelArguments(model_name_or_path=str(tmp_path), **kwargs)
    updated = load_tokenizer(args)["tokenizer"]
    loaded = load_model(updated, args, FinetuningArguments())
    old_id = tokenizer.get_vocab()["hello"]
    new_id = updated.get_vocab()[UNUSED_TOKEN]
    for layer in ("get_input_embeddings", "get_output_embeddings"):
        before = getattr(model, layer)().weight
        after = getattr(loaded, layer)().weight
        assert torch.equal(before[old_id], after[old_id])
        if padded:
            assert not torch.equal(before[new_id], after[new_id])


if __name__ == "__main__":
    pytest.main([__file__])
