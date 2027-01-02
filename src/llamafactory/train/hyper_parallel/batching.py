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

"""Prepare and distribute LlamaFactory batches for HyperParallel training."""

from functools import partial
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from hyper_parallel.data.parallel import shard_batch_for_cp

from ...extras.constants import IGNORE_INDEX


def _compute_cp_pad_len(seq_len: int, cp_size: int) -> int:
    return 0 if cp_size <= 1 else (-seq_len) % (cp_size * 2)


def shard_inputs_for_cp(inputs: dict[str, Any], cp_mesh, *, prepare_4d_attention_mask: bool = False) -> dict[str, Any]:
    """Adapt HuggingFace batches to Hyper's existing CP batch contract."""
    inputs = dict(inputs)
    seq_len = inputs["input_ids"].shape[1]
    if "position_ids" not in inputs:
        position_ids = torch.arange(
            seq_len,
            device=inputs["input_ids"].device,
            dtype=torch.long,
        ).unsqueeze(0)
        inputs["position_ids"] = position_ids.expand(inputs["input_ids"].shape[0], -1)

    global_attention_mask = inputs.get("attention_mask")
    if prepare_4d_attention_mask and global_attention_mask is None:
        global_attention_mask = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
    global_labels = inputs.get("labels")
    preserve_attention_mask = (
        isinstance(global_attention_mask, torch.Tensor)
        and global_attention_mask.ndim == 2
        and global_attention_mask.shape[-1] == seq_len
    )
    sharded = shard_batch_for_cp(inputs, cp_mesh)
    pad_len = _compute_cp_pad_len(seq_len, cp_mesh.size())
    if preserve_attention_mask:
        if pad_len > 0:
            global_attention_mask = F.pad(global_attention_mask, (0, pad_len), value=0)
        if prepare_4d_attention_mask:
            # HF passes 4D masks through. GQA consumes this broadcast padding mask
            # after Ulysses restores the global query and key sequences.
            global_attention_mask = global_attention_mask.to(torch.bool)[:, None, None, :]
            sharded["attention_mask_kind"] = "padding"
        sharded["attention_mask"] = global_attention_mask
    elif (
        prepare_4d_attention_mask
        and isinstance(global_attention_mask, torch.Tensor)
        and global_attention_mask.ndim == 4
    ):
        if pad_len > 0:
            pad_value = (
                False if global_attention_mask.dtype == torch.bool else torch.finfo(global_attention_mask.dtype).min
            )
            query_pad = pad_len if global_attention_mask.shape[-2] == seq_len else 0
            global_attention_mask = F.pad(global_attention_mask, (0, pad_len, 0, query_pad), value=pad_value)
        sharded["attention_mask"] = global_attention_mask
    if isinstance(global_labels, torch.Tensor) and global_labels.ndim >= 1 and global_labels.shape[-1] == seq_len:
        if pad_len > 0:
            global_labels = F.pad(global_labels, (0, pad_len), value=IGNORE_INDEX)
        sharded["labels"] = global_labels
    return sharded


def pad_inputs_for_model_cp(inputs: dict[str, Any], cp_mesh) -> dict[str, Any]:
    """Pad only token-aligned fields when a multimodal model shards internally."""
    inputs = dict(inputs)
    seq_len = inputs["input_ids"].shape[1]
    pad_len = _compute_cp_pad_len(seq_len, cp_mesh.size())
    if pad_len == 0:
        return inputs

    pad_values = {
        "input_ids": 0,
        "labels": IGNORE_INDEX,
        "attention_mask": 0,
        "mm_token_type_ids": 0,
    }
    for name in ("input_ids", "labels", "attention_mask", "mm_token_type_ids", "position_ids"):
        value = inputs.get(name)
        if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[-1] != seq_len:
            continue
        if name == "position_ids":
            increment = torch.arange(1, pad_len + 1, device=value.device, dtype=value.dtype)
            increment = increment.reshape(*([1] * (value.ndim - 1)), pad_len)
            pad = value[..., -1:] + increment
            pad = pad.expand(*value.shape[:-1], pad_len)
        else:
            pad = value.new_full((*value.shape[:-1], pad_len), pad_values[name])
        inputs[name] = torch.cat((value, pad), dim=-1)
    return inputs


class ModelParallelBatchSampler(torch.utils.data.BatchSampler):
    """Repeat logical batches so Accelerate gives TP and CP peers the same samples."""

    def __init__(self, sampler, batch_size: int, drop_last: bool, repeat_factor: int, logical_group_size: int):
        super().__init__(sampler, batch_size, drop_last)
        self.repeat_factor = repeat_factor
        self.logical_group_size = logical_group_size

    def __len__(self):
        logical_length = super().__len__()
        if not self.drop_last and logical_length > 0:
            logical_length = _ceil_div(logical_length, self.logical_group_size) * self.logical_group_size
        return logical_length * self.repeat_factor

    def __iter__(self):
        initial_data = []
        logical_count = 0
        pad_cursor = 0
        max_initial_data = self.batch_size * self.logical_group_size

        def collect_initial_data(batch):
            if len(initial_data) < max_initial_data:
                initial_data.extend(batch[: max_initial_data - len(initial_data)])

        def get_padding_item():
            nonlocal pad_cursor
            item = initial_data[pad_cursor % len(initial_data)]
            pad_cursor += 1
            return item

        def pad_batch(batch):
            batch = list(batch)
            if self.drop_last or len(batch) == self.batch_size:
                return batch

            while len(batch) < self.batch_size:
                batch.append(get_padding_item())
            return batch

        def make_padding_batch():
            return [get_padding_item() for _ in range(self.batch_size)]

        def repeat_batch(batch):
            for _ in range(self.repeat_factor):
                yield list(batch)

        for batch in super().__iter__():
            collect_initial_data(batch)
            batch = pad_batch(batch)
            logical_count += 1
            yield from repeat_batch(batch)

        if self.drop_last or logical_count == 0:
            return

        while logical_count % self.logical_group_size != 0:
            logical_count += 1
            yield from repeat_batch(make_padding_batch())


class _LogicalLengthDataLoader:
    """Keep baseline logical dataloader length while yielding rank-local batches."""

    def __init__(self, dataloader, logical_length: int):
        self._dataloader = dataloader
        self._logical_length = logical_length

    def __iter__(self):
        return iter(self._dataloader)

    def __len__(self):
        return self._logical_length

    def __getattr__(self, name):
        return getattr(self._dataloader, name)


def _ceil_div(numerator: int, denominator: int) -> int:
    return (numerator + denominator - 1) // denominator


def build_model_parallel_dataloader(
    dataset, sampler, collate_fn, *, batch_size: int, model_parallel_size: int, training_args, accelerator
):
    """Build an Accelerate loader that shares logical batches across TP and CP peers."""
    dp_size = max(1, dist.get_world_size() // model_parallel_size)
    batch_sampler = ModelParallelBatchSampler(
        sampler,
        batch_size=batch_size,
        drop_last=training_args.dataloader_drop_last,
        repeat_factor=model_parallel_size,
        logical_group_size=dp_size,
    )
    logical_batches = len(batch_sampler) // model_parallel_size
    logical_length = (
        logical_batches // dp_size if training_args.dataloader_drop_last else _ceil_div(logical_batches, dp_size)
    )

    dataloader_params = {
        "batch_sampler": batch_sampler,
        "collate_fn": collate_fn,
        "num_workers": training_args.dataloader_num_workers,
        "pin_memory": training_args.dataloader_pin_memory,
        "persistent_workers": training_args.dataloader_persistent_workers
        if training_args.dataloader_num_workers > 0
        else False,
    }
    if training_args.dataloader_num_workers > 0:
        dataloader_params["prefetch_factor"] = training_args.dataloader_prefetch_factor

    from transformers.trainer import seed_worker  # pylint: disable=C0415

    dataloader_params["worker_init_fn"] = partial(
        seed_worker,
        num_workers=training_args.dataloader_num_workers,
        rank=training_args.process_index,
    )

    dataloader = accelerator.prepare(torch.utils.data.DataLoader(dataset, **dataloader_params))
    return _LogicalLengthDataLoader(dataloader, logical_length)
