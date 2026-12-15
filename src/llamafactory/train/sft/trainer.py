# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/src/transformers/trainer_seq2seq.py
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

import json
import os
import re
from functools import partial
from types import MethodType
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from transformers import Seq2SeqTrainer
from typing_extensions import override

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from ..callbacks import SaveProcessorCallback
from ..fp8_utils import configure_fp8_environment, patch_accelerator_for_fp8, verify_fp8_status
from ..trainer_utils import create_custom_optimizer, create_custom_scheduler
from .mtp_utils import MtpHiddenStateHook, compute_mtp_loss, extend_layer_types, get_base_lm_model


if TYPE_CHECKING:
    from torch.utils.data import Dataset
    from transformers import ProcessorMixin
    from transformers.trainer import PredictionOutput

    from ...hparams import FinetuningArguments, ModelArguments, TrainingArguments


logger = logging.get_logger(__name__)


class CustomSeq2SeqTrainer(Seq2SeqTrainer):
    r"""Inherits Seq2SeqTrainer to compute generative metrics such as BLEU and ROUGE."""

    @override
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False) -> None:
        if not self._shared_cpu_ple or self.finetuning_args.finetuning_type != "lora":
            return super().save_model(output_dir, _internal_call)

        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        state = get_model_state_dict(
            self.model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True),
        )
        if self.args.should_save:
            self._save(output_dir, state_dict=state)
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save", revision=self.args.hub_revision)

    def __init__(
        self,
        finetuning_args: "FinetuningArguments",
        processor: Optional["ProcessorMixin"],
        model_args: Optional["ModelArguments"] = None,
        gen_kwargs: Optional[dict[str, Any]] = None,
        ref_model: Optional["torch.nn.Module"] = None,
        **kwargs,
    ) -> None:
        kwargs["processing_class"] = kwargs.pop("tokenizer")
        # Configure FP8 environment if enabled
        training_args: TrainingArguments = kwargs.get("args")
        if training_args.fp8:
            configure_fp8_environment(training_args)
            if getattr(training_args, "fp8_backend", "auto") == "te":
                patch_accelerator_for_fp8()

        super().__init__(**kwargs)
        modules = []
        if (
            model_args is not None
            and model_args.ple_embedding_on_cpu
            and getattr(getattr(self.model, "config", None), "model_type", None) in {"qwen4_moe", "qwen4_moe_text"}
        ):
            from ...model.model_utils.embedding import QWEN4_PLE_EMBEDDING_NAME, SharedCPUEmbedding

            modules = [
                (name, module) for name, module in self.model.named_modules() if isinstance(module, SharedCPUEmbedding)
            ]
        self._shared_cpu_ple = bool(modules)
        if self._shared_cpu_ple:
            plugin = self.accelerator.state.fsdp_plugin
            if not self.accelerator.is_fsdp2 or plugin.cpu_ram_efficient_loading:
                raise ValueError("Shared CPU PLE requires native FSDP2 with CPU RAM-efficient loading disabled.")

            name, module = modules[0]
            if (
                len(modules) != 1
                or not name.endswith("." + QWEN4_PLE_EMBEDDING_NAME)
                or any(param.requires_grad for param in module.parameters())
            ):
                raise ValueError("The Qwen4 PLE embedding must be frozen and excluded from the LoRA targets.")

            ignored = plugin.ignored_modules
            if isinstance(ignored, str):
                ignored = [
                    module.to(self.accelerator.device)
                    for name, module in self.model.named_modules()
                    if re.fullmatch(ignored, name)
                ]
            plugin.ignored_modules = list(ignored or ()) + [module]
        if processor is not None:
            # avoid wrong loss under gradient accumulation
            # https://github.com/huggingface/transformers/pull/36044#issuecomment-2746657112
            self.model_accepts_loss_kwargs = False

        self.finetuning_args = finetuning_args
        if gen_kwargs is not None:
            # https://github.com/huggingface/transformers/blob/v4.45.0/src/transformers/trainer_seq2seq.py#L287
            self._gen_kwargs = gen_kwargs

        if processor is not None:
            self.add_callback(SaveProcessorCallback(processor))

        if finetuning_args.use_badam:
            from badam import BAdamCallback, clip_grad_norm_old_version  # type: ignore

            self.accelerator.clip_grad_norm_ = MethodType(clip_grad_norm_old_version, self.accelerator)
            self.add_callback(BAdamCallback)

        self.ref_model = ref_model

        if ref_model is not None:
            from trl.models.utils import prepare_deepspeed, prepare_fsdp

            if getattr(self.accelerator.state, "deepspeed_plugin", None) is not None:
                if not (
                    getattr(ref_model, "is_loaded_in_8bit", False) or getattr(ref_model, "is_loaded_in_4bit", False)
                ):  # quantized models are already set on the correct device
                    self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            elif getattr(self.accelerator.state, "fsdp_plugin", None) is not None:
                if self.accelerator.is_fsdp2:
                    from accelerate.utils.fsdp_utils import fsdp2_prepare_model

                    self.ref_model = fsdp2_prepare_model(self.accelerator, self.ref_model)
                else:
                    self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
                self.ref_model.eval()

        # ------------------------------------------------------------------
        # Non-intrusive Multi-Token Prediction (MTP) setup.
        # Attach MtpModel to the base model before any distributed wrapping.
        # ------------------------------------------------------------------
        self.mtp_hook = None
        self.mtp_loss_weight = 0.0
        if finetuning_args.num_mtp_layers > 0:
            if finetuning_args.use_asft_loss:
                raise ValueError("MTP training is currently incompatible with ASFT loss.")

            try:
                from transformers.modeling_layers import MtpModel
            except ImportError as e:
                raise ImportError(
                    "MTP training requires `transformers>=5.14.0`, "
                    'please install it via `pip install "transformers>=5.14.0"`.'
                ) from e

            base_model_for_mtp = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            extend_layer_types(base_model_for_mtp.config, finetuning_args.num_mtp_layers)
            self.model.mtp = MtpModel(base_model_for_mtp, finetuning_args.num_mtp_layers)
            self.mtp_loss_weight = finetuning_args.mtp_loss_weight
            text_model = get_base_lm_model(base_model_for_mtp)
            self.mtp_hook = MtpHiddenStateHook(text_model.norm)
            logger.info_rank0(
                f"Attached external MtpModel with {finetuning_args.num_mtp_layers} layers, "
                f"loss weight {self.mtp_loss_weight}."
            )

        if finetuning_args.use_dft_loss:
            from ..trainer_utils import dft_loss_func

            self.compute_loss_func = dft_loss_func

        elif finetuning_args.use_eaft_loss:
            from ..trainer_utils import eaft_loss_func

            self.compute_loss_func = lambda outputs, labels, num_items_in_batch=None: eaft_loss_func(
                outputs, labels, num_items_in_batch, finetuning_args.eaft_alpha
            )
        elif finetuning_args.use_asft_loss:
            from ..trainer_utils import asft_loss_func

            self.compute_loss_func = partial(
                asft_loss_func,
                asft_alpha=finetuning_args.asft_alpha,
            )

        if training_args.fp8 and hasattr(self, "accelerator"):  # verify FP8 status after trainer initialization
            verify_fp8_status(self.accelerator, training_args)

    @override
    def create_optimizer(self, *args, **kwargs) -> "torch.optim.Optimizer":
        if self.optimizer is None:
            self.optimizer = create_custom_optimizer(self.model, self.args, self.finetuning_args)
        return super().create_optimizer(*args, **kwargs)

    @override
    def create_scheduler(
        self, num_training_steps: int, optimizer: Optional["torch.optim.Optimizer"] = None
    ) -> "torch.optim.lr_scheduler.LRScheduler":
        create_custom_scheduler(self.args, num_training_steps, optimizer)
        return super().create_scheduler(num_training_steps, optimizer)

    @override
    def _get_train_sampler(self, *args, **kwargs) -> Optional["torch.utils.data.Sampler"]:
        if self.finetuning_args.disable_shuffling:
            return torch.utils.data.SequentialSampler(self.train_dataset)

        return super()._get_train_sampler(*args, **kwargs)

    @override
    def compute_loss(self, model, inputs, *args, **kwargs):
        if self.finetuning_args.use_asft_loss:
            with torch.no_grad():
                ref_outputs = self.ref_model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask", None),
                )
                ref_logits = ref_outputs.logits
            outputs = model(**inputs)
            return self.compute_loss_func(outputs, inputs["labels"], ref_logits)

        base_loss = super().compute_loss(model, inputs, *args, **kwargs)

        if self.mtp_hook is not None and "labels" in inputs:
            hidden = self.mtp_hook.hidden
            self.mtp_hook.hidden = None
            if hidden is not None:
                unwrapped_model = self.accelerator.unwrap_model(model)
                mtp_model = getattr(unwrapped_model, "mtp", None)
                if mtp_model is not None:
                    mtp_loss = compute_mtp_loss(
                        mtp_model,
                        input_ids=inputs["input_ids"],
                        main_hidden_states=hidden,
                        labels=inputs["labels"],
                        attention_mask=inputs.get("attention_mask"),
                    )
                    return base_loss + self.mtp_loss_weight * mtp_loss

        return base_loss

    @override
    def prediction_step(
        self,
        model: "torch.nn.Module",
        inputs: dict[str, Union["torch.Tensor", Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
        **gen_kwargs,
    ) -> tuple[Optional[float], Optional["torch.Tensor"], Optional["torch.Tensor"]]:
        r"""Remove the prompt part in the generated tokens.

        Subclass and override to inject custom behavior.
        """
        if self.args.predict_with_generate:  # do not pass labels to model when generate
            labels = inputs.pop("labels", None)
        else:
            labels = inputs.get("labels")

        loss, generated_tokens, _ = super().prediction_step(
            model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys, **gen_kwargs
        )
        if generated_tokens is not None and self.args.predict_with_generate:
            generated_tokens[:, : inputs["input_ids"].size(-1)] = self.processing_class.pad_token_id
            generated_tokens = generated_tokens.contiguous()

        return loss, generated_tokens, labels

    @override
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        r"""Save the base model as usual, plus an `mtp/` sub-directory if MTP is enabled."""
        super().save_model(output_dir, _internal_call)
        if output_dir is None:
            return

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        mtp_model = getattr(unwrapped_model, "mtp", None)
        if mtp_model is not None:
            state_dict = self.accelerator.get_state_dict(mtp_model)
            if self.is_world_process_zero():
                mtp_dir = os.path.join(output_dir, "mtp")
                mtp_model.save_pretrained(mtp_dir, state_dict=state_dict)
                logger.info_rank0(f"Saved external MTP weights to {mtp_dir}")

    def save_predictions(
        self, dataset: "Dataset", predict_results: "PredictionOutput", skip_special_tokens: bool = True
    ) -> None:
        r"""Save model predictions to `output_dir`.

        A custom behavior that not contained in Seq2SeqTrainer.
        """
        if not self.is_world_process_zero():
            return

        output_prediction_file = os.path.join(self.args.output_dir, "generated_predictions.jsonl")
        logger.info_rank0(f"Saving prediction results to {output_prediction_file}")

        labels = np.where(
            predict_results.label_ids != IGNORE_INDEX, predict_results.label_ids, self.processing_class.pad_token_id
        )
        preds = np.where(
            predict_results.predictions != IGNORE_INDEX,
            predict_results.predictions,
            self.processing_class.pad_token_id,
        )

        for i in range(len(preds)):
            pad_len = np.nonzero(preds[i] != self.processing_class.pad_token_id)[0]
            if len(pad_len):  # move pad token to last
                preds[i] = np.concatenate((preds[i][pad_len[0] :], preds[i][: pad_len[0]]), axis=-1)

        input_ids_column = dataset["input_ids"]
        try:
            input_ids_list = input_ids_column.to_pylist()
        except AttributeError:
            input_ids_list = list(input_ids_column)

        decoded_inputs = self.processing_class.batch_decode(input_ids_list, skip_special_tokens=False)
        decoded_preds = self.processing_class.batch_decode(preds, skip_special_tokens=skip_special_tokens)
        decoded_labels = self.processing_class.batch_decode(labels, skip_special_tokens=skip_special_tokens)

        with open(output_prediction_file, "w", encoding="utf-8") as f:
            for text, pred, label in zip(decoded_inputs, decoded_preds, decoded_labels):
                f.write(json.dumps({"prompt": text, "predict": pred, "label": label}, ensure_ascii=False) + "\n")
