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

"""Attention helpers shared by the v1 reinforcement-learning trainers."""

import torch

from ...utils.types import Tensor


def make_document_attention_mask(token_type_ids: Tensor) -> Tensor:
    r"""Build a block-diagonal causal mask from per-document ``token_type_ids``.

    A preference row stores two independent documents back to back::

        [chosen prompt | chosen response | rejected prompt | rejected response]

    marked by ``token_type_ids`` (1 = chosen, 2 = rejected, 0 = padding). Transformers only
    interprets a 2D mask as a padding mask, so passing ``token_type_ids`` directly to the model
    lets both documents share one causal context (the rejected answer attends to the chosen
    one). This function instead returns a 4D mask of shape ``(batch, 1, seq_len, seq_len)`` in
    which a token may only attend to earlier tokens of its own document::

        mask[b, 0, i, j] = (ids[b, i] == ids[b, j] != 0) and j <= i

    The result is returned as a floating-point additive mask (0.0 for allowed positions and
    ``torch.finfo(dtype).min`` elsewhere) so it can be passed as ``attention_mask`` to every
    Transformers attention backend that accepts a prepared 4D mask (``sdpa`` and ``eager``).
    """
    if token_type_ids.dim() != 2:
        raise ValueError(f"token_type_ids must be 2D, got shape {tuple(token_type_ids.shape)}")

    batch_size, seq_len = token_type_ids.shape
    document_ids = token_type_ids.unsqueeze(-1)
    same_document = document_ids == document_ids.transpose(1, 2)
    same_document = same_document & (document_ids > 0)
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=token_type_ids.device).tril()
    allowed = same_document & causal
    mask = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=torch.float32, device=token_type_ids.device)
    return mask.masked_fill(~allowed.unsqueeze(1), torch.finfo(mask.dtype).min)
