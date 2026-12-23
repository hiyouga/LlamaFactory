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

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Optional

from ...extras import logging
from ...extras.constants import IGNORE_INDEX
from .processor_utils import DatasetProcessor, greedy_knapsack, infer_seqlen


if TYPE_CHECKING:
    from ..mm_plugin import AudioInput, ImageInput, VideoInput


logger = logging.get_logger(__name__)


class PairwiseDatasetProcessor(DatasetProcessor):
    def _encode_data_example(
        self,
        prompt: list[dict[str, str]],
        response: list[dict[str, str]],
        system: Optional[str],
        tools: Optional[str],
        images: list["ImageInput"],
        videos: list["VideoInput"],
        audios: list["AudioInput"],
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        chosen_messages = self.template.mm_plugin.process_messages(
            prompt + [response[0]], images, videos, audios, self.processor
        )
        rejected_messages = self.template.mm_plugin.process_messages(
            prompt + [response[1]], images, videos, audios, self.processor
        )
        prompt_ids, chosen_ids = self.template.encode_oneturn(self.tokenizer, chosen_messages, system, tools)
        _, rejected_ids = self.template.encode_oneturn(self.tokenizer, rejected_messages, system, tools)

        if self.template.efficient_eos:
            chosen_ids += [self.tokenizer.eos_token_id]
            rejected_ids += [self.tokenizer.eos_token_id]

        prompt_ids, _ = self.template.mm_plugin.process_token_ids(
            prompt_ids, None, images, videos, audios, self.tokenizer, self.processor
        )
        # consider the response is more important
        source_len, target_len = infer_seqlen(
            len(prompt_ids), max(len(chosen_ids), len(rejected_ids)), self.data_args.cutoff_len
        )
        prompt_ids = prompt_ids[:source_len]
        chosen_ids = chosen_ids[:target_len]
        rejected_ids = rejected_ids[:target_len]

        chosen_input_ids = prompt_ids + chosen_ids
        chosen_labels = [IGNORE_INDEX] * source_len + chosen_ids
        rejected_input_ids = prompt_ids + rejected_ids
        rejected_labels = [IGNORE_INDEX] * source_len + rejected_ids
        return chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        # build input pairs with format `<bos> X`, `Y1 <eos>` and `Y2 <eos>`
        model_inputs = defaultdict(list)
        for i in range(len(examples["_prompt"])):
            if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) < 2:
                logger.warning_rank0(
                    "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
                )
                continue

            chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels = self._encode_data_example(
                prompt=examples["_prompt"][i],
                response=examples["_response"][i],
                system=examples["_system"][i],
                tools=examples["_tools"][i],
                images=examples["_images"][i] or [],
                videos=examples["_videos"][i] or [],
                audios=examples["_audios"][i] or [],
            )
            model_inputs["chosen_input_ids"].append(chosen_input_ids)
            model_inputs["chosen_attention_mask"].append([1] * len(chosen_input_ids))
            model_inputs["chosen_labels"].append(chosen_labels)
            model_inputs["rejected_input_ids"].append(rejected_input_ids)
            model_inputs["rejected_attention_mask"].append([1] * len(rejected_input_ids))
            model_inputs["rejected_labels"].append(rejected_labels)
            model_inputs["images"].append(examples["_images"][i])
            model_inputs["videos"].append(examples["_videos"][i])
            model_inputs["audios"].append(examples["_audios"][i])

        return model_inputs

    def print_data_example(self, example: dict[str, list[int]]) -> None:
        valid_chosen_labels = list(filter(lambda x: x != IGNORE_INDEX, example["chosen_labels"]))
        valid_rejected_labels = list(filter(lambda x: x != IGNORE_INDEX, example["rejected_labels"]))
        print("chosen_input_ids:\n{}".format(example["chosen_input_ids"]))
        print(
            "chosen_inputs:\n{}".format(self.tokenizer.decode(example["chosen_input_ids"], skip_special_tokens=False))
        )
        print("chosen_label_ids:\n{}".format(example["chosen_labels"]))
        print(f"chosen_labels:\n{self.tokenizer.decode(valid_chosen_labels, skip_special_tokens=False)}")
        print("rejected_input_ids:\n{}".format(example["rejected_input_ids"]))
        print(
            "rejected_inputs:\n{}".format(
                self.tokenizer.decode(example["rejected_input_ids"], skip_special_tokens=False)
            )
        )
        print("rejected_label_ids:\n{}".format(example["rejected_labels"]))
        print(f"rejected_labels:\n{self.tokenizer.decode(valid_rejected_labels, skip_special_tokens=False)}")


class PackedPairwiseDatasetProcessor(PairwiseDatasetProcessor):
    r"""Dataset processor that packs multiple preference pairs into one sequence."""

    def _pack_sequences(
        self,
        input_ids_list: list[list[int]],
        labels_list: list[list[int]],
    ) -> tuple[list[int], list[int], list[int], list[int]]:
        r"""Concatenate sequences, reset position_ids per sequence and pad to `cutoff_len + 1`."""
        packed_input_ids: list[int] = []
        packed_attention_masks: list[int] = []
        packed_position_ids: list[int] = []
        packed_labels: list[int] = []
        for i, (input_ids, labels) in enumerate(zip(input_ids_list, labels_list)):
            packed_input_ids.extend(input_ids)
            # reset position_ids for each sequence so sequence boundaries can be recovered after packing
            packed_position_ids.extend(range(len(input_ids)))
            packed_labels.extend(labels)
            if self.data_args.neat_packing:
                packed_attention_masks.extend([i + 1] * len(input_ids))  # start from 1
            else:
                packed_attention_masks.extend([1] * len(input_ids))

        # pad to `cutoff_len + 1` (DataArguments already subtracts 1 from cutoff_len when packing is enabled)
        if len(packed_input_ids) < self.data_args.cutoff_len + 1:
            pad_length = self.data_args.cutoff_len - len(packed_input_ids) + 1
            packed_input_ids.extend([self.tokenizer.pad_token_id] * pad_length)
            packed_position_ids.extend([0] * pad_length)
            packed_labels.extend([IGNORE_INDEX] * pad_length)
            if self.data_args.neat_packing:
                packed_attention_masks.extend([0] * pad_length)
            else:
                packed_attention_masks.extend([1] * pad_length)  # more efficient flash_attn

        if len(packed_input_ids) != self.data_args.cutoff_len + 1:
            raise ValueError("The length of packed example should be identical to the cutoff length.")

        return packed_input_ids, packed_attention_masks, packed_position_ids, packed_labels

    def preprocess_dataset(self, examples: dict[str, list[Any]]) -> dict[str, list[Any]]:
        # build packed preference pairs where chosen/rejected sequences share the same pair order
        model_inputs = defaultdict(list)
        valid_num = 0
        batch_chosen_input_ids: list[list[int]] = []
        batch_chosen_labels: list[list[int]] = []
        batch_rejected_input_ids: list[list[int]] = []
        batch_rejected_labels: list[list[int]] = []
        batch_images, batch_videos, batch_audios = [], [], []
        costs: list[int] = []
        cost2indexes = defaultdict(list)
        for i in range(len(examples["_prompt"])):
            if len(examples["_prompt"][i]) % 2 != 1 or len(examples["_response"][i]) < 2:
                logger.warning_rank0(
                    "Dropped invalid example: {}".format(examples["_prompt"][i] + examples["_response"][i])
                )
                continue

            chosen_input_ids, chosen_labels, rejected_input_ids, rejected_labels = self._encode_data_example(
                prompt=examples["_prompt"][i],
                response=examples["_response"][i],
                system=examples["_system"][i],
                tools=examples["_tools"][i],
                images=examples["_images"][i] or [],
                videos=examples["_videos"][i] or [],
                audios=examples["_audios"][i] or [],
            )
            cost = max(len(chosen_input_ids), len(rejected_input_ids))
            if cost > self.data_args.cutoff_len:
                logger.warning_rank0(f"Dropped lengthy example with length {cost} > {self.data_args.cutoff_len}.")
                continue

            costs.append(cost)
            cost2indexes[cost].append(valid_num)
            batch_chosen_input_ids.append(chosen_input_ids)
            batch_chosen_labels.append(chosen_labels)
            batch_rejected_input_ids.append(rejected_input_ids)
            batch_rejected_labels.append(rejected_labels)
            batch_images.append(examples["_images"][i] or [])
            batch_videos.append(examples["_videos"][i] or [])
            batch_audios.append(examples["_audios"][i] or [])
            valid_num += 1

        # group pairs by `max(chosen_len, rejected_len)` so chosen and rejected are packed with the same pair order
        knapsacks = greedy_knapsack(costs, self.data_args.cutoff_len)
        for knapsack in knapsacks:
            chosen_input_ids_list, chosen_labels_list = [], []
            rejected_input_ids_list, rejected_labels_list = [], []
            packed_images, packed_videos, packed_audios = [], [], []
            for cost in knapsack:
                # pop the same pair index for both chosen and rejected to keep them aligned
                index = cost2indexes[cost].pop()
                chosen_input_ids_list.append(batch_chosen_input_ids[index])
                chosen_labels_list.append(batch_chosen_labels[index])
                rejected_input_ids_list.append(batch_rejected_input_ids[index])
                rejected_labels_list.append(batch_rejected_labels[index])
                packed_images += batch_images[index]
                packed_videos += batch_videos[index]
                packed_audios += batch_audios[index]

            # pack chosen and rejected separately, using the same pair order and sequence count
            chosen_input_ids, chosen_attention_mask, chosen_position_ids, chosen_labels = self._pack_sequences(
                chosen_input_ids_list, chosen_labels_list
            )
            rejected_input_ids, rejected_attention_mask, rejected_position_ids, rejected_labels = self._pack_sequences(
                rejected_input_ids_list, rejected_labels_list
            )

            model_inputs["chosen_input_ids"].append(chosen_input_ids)
            model_inputs["chosen_attention_mask"].append(chosen_attention_mask)
            model_inputs["chosen_position_ids"].append(chosen_position_ids)
            model_inputs["chosen_labels"].append(chosen_labels)
            model_inputs["rejected_input_ids"].append(rejected_input_ids)
            model_inputs["rejected_attention_mask"].append(rejected_attention_mask)
            model_inputs["rejected_position_ids"].append(rejected_position_ids)
            model_inputs["rejected_labels"].append(rejected_labels)
            model_inputs["images"].append(packed_images or None)
            model_inputs["videos"].append(packed_videos or None)
            model_inputs["audios"].append(packed_audios or None)

        return model_inputs
