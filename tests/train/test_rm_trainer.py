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

from copy import deepcopy

import pytest
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    TrainingArguments,
)
from trl import AutoModelForCausalLMWithValueHead

from llamafactory.hparams import FinetuningArguments, ModelArguments
from llamafactory.model.model_utils.checkpointing import prepare_model_for_training
from llamafactory.model.model_utils.valuehead import RewardModelWithValueHead
from llamafactory.train.rm.trainer import PairwiseTrainer


@pytest.mark.parametrize(
    ("model_type", "with_lora", "expect_hidden_states"),
    [
        ("llama", False, False),
        ("llama", True, False),
        ("qwen3", False, False),
        ("qwen3", True, False),
        ("gpt2", False, True),
    ],
)
@pytest.mark.parametrize("use_reentrant_gc", [None, False, True])
def test_pairwise_reward_values_and_gradients(tmp_path, model_type, with_lora, expect_hidden_states, use_reentrant_gc):
    torch.manual_seed(42)
    cfg = dict(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4)
    if model_type == "llama":
        base_model = LlamaForCausalLM(LlamaConfig(**cfg))
    elif model_type == "qwen3":
        base_model = Qwen3ForCausalLM(Qwen3Config(**cfg, num_key_value_heads=2, head_dim=8))
    else:
        base_model = GPT2LMHeadModel(
            GPT2Config(vocab_size=32, n_embd=32, n_layer=2, n_head=4, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)
        )

    reference_base = deepcopy(base_model)
    if use_reentrant_gc is not None:
        model_args = ModelArguments(model_name_or_path="local-test", use_reentrant_gc=use_reentrant_gc)
        prepare_model_for_training(base_model, model_args)
        prepare_model_for_training(reference_base, model_args)

    if with_lora:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=2,
            lora_alpha=4,
            init_lora_weights=False,
            target_modules=["q_proj", "v_proj"],
        )
        torch.manual_seed(7)
        base_model = get_peft_model(base_model, lora_config)
        torch.manual_seed(7)
        reference_base = get_peft_model(reference_base, lora_config)

    candidate = RewardModelWithValueHead.from_pretrained(base_model, summary_dropout_prob=0)
    baseline = AutoModelForCausalLMWithValueHead.from_pretrained(reference_base, summary_dropout_prob=0)
    candidate.v_head.load_state_dict(baseline.v_head.state_dict())

    inputs = {
        "input_ids": torch.tensor([[3, 5, 7, 11], [2, 3, 5, 0], [7, 9, 4, 0], [3, 2, 0, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 0, 0]]),
    }

    inputs["labels"] = inputs["input_ids"].masked_fill(inputs["attention_mask"] == 0, -100)

    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none")
    finetuning_args = FinetuningArguments(stage="rm")
    original = PairwiseTrainer(
        model=baseline, args=args, finetuning_args=finetuning_args, processor=None, tokenizer=None
    )
    optimized = PairwiseTrainer(
        model=candidate, args=args, finetuning_args=finetuning_args, processor=None, tokenizer=None
    )
    expected_loss, expected_outputs = original.compute_loss(baseline, inputs, return_outputs=True)
    seen = []

    def capture_flag(module, args, kwargs):
        seen.append(kwargs["output_hidden_states"])

    with candidate.pretrained_model.register_forward_pre_hook(capture_flag, with_kwargs=True):
        actual_loss, actual_outputs = optimized.compute_loss(candidate, inputs, return_outputs=True)
    assert seen == [expect_hidden_states]
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_outputs, expected_outputs, rtol=0, atol=0)
    actual_loss.backward()
    expected_loss.backward()
    for (name, parameter), (reference_name, reference) in zip(
        candidate.named_parameters(), baseline.named_parameters(), strict=True
    ):
        assert name == reference_name
        torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)

    assert candidate.state_dict().keys() == baseline.state_dict().keys()
    with torch.no_grad():
        torch.testing.assert_close(
            candidate(**inputs, return_dict=True, use_cache=False),
            baseline(**inputs, return_dict=True, use_cache=False),
            rtol=0,
            atol=0,
        )
