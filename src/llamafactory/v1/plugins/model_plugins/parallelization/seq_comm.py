# Copyright 2025 Bytedance Ltd. and/or its affiliates. and the LlamaFactory team.
#
# This code is inspired by the Bytedance's verl library.
# https://github.com/verl-project/verl/blob/77476af84cc074edf5a6437f8d5ea418d7a54916/verl/utils/ulysses.py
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

from typing import Any, Optional

import torch
import torch.distributed as dist
from torch import Tensor


def all_to_all_tensor(
    local_input: Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: Optional[dist.ProcessGroup] = None,
) -> Tensor:
    seq_world_size = dist.get_world_size(group)
    if seq_world_size == 1:
        return local_input.contiguous()

    ndim = local_input.ndim
    scatter_dim %= ndim
    gather_dim %= ndim

    if local_input.shape[scatter_dim] % seq_world_size == 0:
        send_buf = (
            local_input.unflatten(scatter_dim, (seq_world_size, local_input.shape[scatter_dim] // seq_world_size))
            .movedim(scatter_dim, 0)
            .contiguous()
        )
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        del send_buf
        return recv_buf.movedim(0, gather_dim).flatten(gather_dim, gather_dim + 1).contiguous()

    input_list = [t.contiguous() for t in torch.tensor_split(local_input, seq_world_size, scatter_dim)]
    output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
    dist.all_to_all(output_list, input_list, group=group)
    return torch.cat(output_list, dim=gather_dim).contiguous()


def _all_to_all_packed_4d(
    tensors: tuple[Tensor, ...],
    scatter_dim: int,
    gather_dim: int,
    group: Optional[dist.ProcessGroup] = None,
) -> tuple[Tensor, ...]:
    seq_world_size = dist.get_world_size(group)
    if (
        seq_world_size == 1
        or len(tensors) <= 1
        or scatter_dim not in (1, 2)
        or gather_dim not in (1, 2)
        or scatter_dim == gather_dim
    ):
        return tuple(all_to_all_tensor(t, scatter_dim, gather_dim, group) for t in tensors)

    batch_size = tensors[0].shape[0]
    seq_len = tensors[0].shape[1]
    if any(
        t.ndim != 4 or t.shape[0] != batch_size or t.shape[1] != seq_len or t.shape[scatter_dim] % seq_world_size != 0
        for t in tensors
    ):
        return tuple(all_to_all_tensor(t, scatter_dim, gather_dim, group) for t in tensors)

    # Pack tensors of the same dtype together so mixed-dtype callers never lose precision.
    if len({t.dtype for t in tensors}) > 1:
        results: list[Optional[Tensor]] = [None] * len(tensors)
        by_dtype: dict[torch.dtype, list[int]] = {}
        for idx, t in enumerate(tensors):
            by_dtype.setdefault(t.dtype, []).append(idx)
        for indices in by_dtype.values():
            grouped = _all_to_all_packed_4d(tuple(tensors[i] for i in indices), scatter_dim, gather_dim, group)
            for idx, out in zip(indices, grouped):
                results[idx] = out
        return tuple(results)  # type: ignore[return-value]

    out_shapes: list[tuple[int, int, int, int]] = []
    split_sizes: list[int] = []
    packed_parts: list[Tensor] = []

    if scatter_dim == 2:
        # (B, S/P, H_i, D_i) -> (B, S, H_i/P, D_i)
        full_seq = seq_len * seq_world_size
        for t in tensors:
            h_local = t.shape[2] // seq_world_size
            head_dim = t.shape[3]
            c_i = h_local * head_dim
            out_shapes.append((batch_size, full_seq, h_local, head_dim))
            split_sizes.append(c_i)
            # Permute views before cat so torch.cat writes directly into a contiguous [P, B, S/P, C] buffer.
            packed_parts.append(t.reshape(batch_size, seq_len, seq_world_size, c_i).permute(2, 0, 1, 3))

        send_buf = torch.cat(packed_parts, dim=-1)
        del packed_parts
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        del send_buf
        recv_buf = recv_buf.permute(1, 0, 2, 3)
        return tuple(
            part.contiguous().reshape(shape)
            for part, shape in zip(torch.split(recv_buf, split_sizes, dim=-1), out_shapes)
        )

    # scatter_dim == 1, gather_dim == 2: (B, S, H_i/P, D_i) -> (B, S/P, H_i, D_i)
    local_seq = seq_len // seq_world_size
    for t in tensors:
        h_local = t.shape[2]
        head_dim = t.shape[3]
        c_i = h_local * head_dim
        out_shapes.append((batch_size, local_seq, h_local * seq_world_size, head_dim))
        split_sizes.append(c_i)
        packed_parts.append(t.reshape(batch_size, seq_world_size, local_seq, c_i).permute(1, 0, 2, 3))

    send_buf = torch.cat(packed_parts, dim=-1)
    del packed_parts
    recv_buf = torch.empty_like(send_buf)
    dist.all_to_all_single(recv_buf, send_buf, group=group)
    del send_buf
    recv_buf = recv_buf.permute(1, 2, 0, 3)
    return tuple(
        part.contiguous().reshape(shape) for part, shape in zip(torch.split(recv_buf, split_sizes, dim=-1), out_shapes)
    )


class SeqAllToAll4D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        local_input: Tensor,
        scatter_dim: int,
        gather_dim: int,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        return all_to_all_tensor(local_input, scatter_dim, gather_dim, group)

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> tuple[None, Tensor, None, None]:
        return (
            None,
            all_to_all_tensor(grad_output[0], ctx.gather_dim, ctx.scatter_dim, ctx.group),
            None,
            None,
        )


class SeqAllToAllPacked4D(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        scatter_dim: int,
        gather_dim: int,
        *tensors: Tensor,
    ) -> tuple[Tensor, ...]:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        return _all_to_all_packed_4d(tensors, scatter_dim, gather_dim, group)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Optional[Tensor]) -> tuple[Optional[Tensor], ...]:
        active_indices = [idx for idx, grad in enumerate(grad_outputs) if grad is not None]
        if not active_indices:
            return (None, None, None, *([None] * len(grad_outputs)))

        active_grads = tuple(grad_outputs[idx] for idx in active_indices)
        comm_grads = _all_to_all_packed_4d(active_grads, ctx.gather_dim, ctx.scatter_dim, ctx.group)
        grad_inputs: list[Optional[Tensor]] = [None] * len(grad_outputs)
        for idx, grad in zip(active_indices, comm_grads):
            grad_inputs[idx] = grad
        return (None, None, None, *grad_inputs)
