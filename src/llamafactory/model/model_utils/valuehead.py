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

from typing import TYPE_CHECKING

import torch
from transformers.utils import cached_file
from trl import AutoModelForCausalLMWithValueHead

from ...extras import logging
from ...extras.constants import V_HEAD_SAFE_WEIGHTS_NAME, V_HEAD_WEIGHTS_NAME


if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from ...hparams import ModelArguments


logger = logging.get_logger(__name__)


def load_valuehead_params(path_or_repo_id: str, model_args: "ModelArguments") -> dict[str, torch.Tensor]:
    r"""Load value head parameters from Hugging Face Hub or local disk.

    Returns: dict with keys `v_head.summary.weight` and `v_head.summary.bias`.
    """
    kwargs = {"path_or_repo_id": path_or_repo_id, "cache_dir": model_args.cache_dir, "token": model_args.hf_hub_token}
    err_text = ""

    try:
        from safetensors import safe_open

        vhead_file = cached_file(filename=V_HEAD_SAFE_WEIGHTS_NAME, **kwargs)
        with safe_open(vhead_file, framework="pt", device="cpu") as f:
            return {key: f.get_tensor(key) for key in f.keys()}
    except Exception as err:
        err_text = str(err)

    try:
        vhead_file = cached_file(filename=V_HEAD_WEIGHTS_NAME, **kwargs)
        return torch.load(vhead_file, map_location="cpu", weights_only=True)
    except Exception as err:
        err_text = str(err)

    logger.info_rank0(f"Provided path ({path_or_repo_id}) does not contain value head weights: {err_text}.")
    logger.info_rank0("Ignore the above message if you are not resuming the training of a value head model.")
    return None


def prepare_valuehead_model(model: "PreTrainedModel") -> None:
    if getattr(model.config, "model_type", None) == "llava":
        setattr(model, "lm_head", model.language_model.get_output_embeddings())
        setattr(model, "_keys_to_ignore_on_save", ["lm_head.weight"])

    if getattr(model.config, "model_type", None) == "chatglm":
        setattr(model, "lm_head", model.transformer.output_layer)
        setattr(model, "_keys_to_ignore_on_save", ["lm_head.weight"])

    if getattr(model.config, "model_type", None) == "internlm2":
        setattr(model, "lm_head", model.output)
        setattr(model, "_keys_to_ignore_on_save", ["lm_head.weight"])


class RewardModelWithValueHead(AutoModelForCausalLMWithValueHead):
    def forward(
        self,
        input_ids=None,
        past_key_values=None,
        attention_mask=None,
        return_past_key_values=False,
        *,
        reward_values_only=False,
        **kwargs,
    ):
        forward_kwargs = {
            **kwargs,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
        }
        if not reward_values_only or return_past_key_values:
            return super().forward(return_past_key_values=return_past_key_values, **forward_kwargs)

        from transformers import LlamaForCausalLM, Qwen3ForCausalLM

        causal_lm = self.pretrained_model
        if self.is_peft_model:
            from peft import PeftModelForCausalLM, PeftType

            if type(causal_lm) is PeftModelForCausalLM and causal_lm.active_peft_config.peft_type == PeftType.LORA:
                causal_lm = causal_lm.get_base_model()

        # Only use models whose backbone output is the same tensor as hidden_states[-1].
        if type(causal_lm) not in (LlamaForCausalLM, Qwen3ForCausalLM):
            return super().forward(**forward_kwargs)

        last_hidden_state = None

        def capture_last_hidden_state(module, inputs, output):
            nonlocal last_hidden_state
            last_hidden_state = output.last_hidden_state

        forward_kwargs["output_hidden_states"] = False
        with causal_lm.base_model.register_forward_hook(capture_last_hidden_state):
            self.pretrained_model(**forward_kwargs)

        if last_hidden_state is None:
            raise RuntimeError("The reward model did not produce a final hidden state.")

        value = self.v_head(last_hidden_state.to(self.v_head.summary.weight.device)).squeeze(-1)
        return None, None, value
