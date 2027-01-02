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

from types import SimpleNamespace

import torch

from llamafactory.v1.plugins.model_plugins.kernels.ops.rope import npu_rope


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _fake_npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mode: str) -> torch.Tensor:
    assert mode == "half"
    return (x.float() * cos.float()) + (_rotate_half(x.float()) * sin.float())


def test_qwen4_registered_in_npu_rope_patches():
    assert "qwen4_moe" in npu_rope._MODEL_TYPE_TO_PATCHES
    assert "qwen4_moe_text" in npu_rope._MODEL_TYPE_TO_PATCHES
    assert npu_rope._MODEL_TYPE_TO_PATCHES["qwen4_moe"] == npu_rope._MODEL_TYPE_TO_PATCHES["qwen4_moe_text"]


def test_npu_rope_partial_and_optional_k(monkeypatch):
    monkeypatch.setattr(npu_rope, "torch_npu", SimpleNamespace(npu_rotary_mul=_fake_npu_rotary_mul), raising=False)

    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 8, 64, dtype=torch.bfloat16)
    cos = torch.randn(2, 8, 16, dtype=torch.bfloat16)
    sin = torch.randn(2, 8, 16, dtype=torch.bfloat16)

    q_emb, k_emb = npu_rope._apply_rotary_pos_emb(q, k, cos, sin, 1)
    assert q_emb.shape == q.shape and q_emb.dtype == q.dtype
    assert k_emb.shape == k.shape and k_emb.dtype == k.dtype
    assert torch.equal(q_emb[..., 16:], q[..., 16:])
    assert torch.equal(k_emb[..., 16:], k[..., 16:])

    q_only = npu_rope._apply_rotary_pos_emb(q, k=None, cos=cos, sin=sin, unsqueeze_dim=1)
    assert torch.equal(q_only, q_emb)
