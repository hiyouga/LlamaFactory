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

import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from llamafactory.data.collator import SFTDataCollatorWith4DAttentionMask
from llamafactory.v1.plugins.model_plugins.kernels.ops.linear_attention import fla


class _DummyKernel:
    def forward(self, *args, **kwargs):
        return "fallback"


class Qwen4MoeTextGatedDeltaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self._kernel_funcs = {fla.CHUNK_GATED_DELTA_RULE: _DummyKernel()}


class _DummyQwen4Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen4_moe")
        self.use_kernels = True
        self.gdn = Qwen4MoeTextGatedDeltaNet()

    def train(self, mode: bool = True):
        super().train(mode)
        # Simulate transformers>=5.27 re-running kernelize() on mode switch.
        self.gdn._kernel_funcs[fla.CHUNK_GATED_DELTA_RULE] = _DummyKernel()
        return self


def test_ascend_triton_gdn_persists_across_eval_and_train():
    model = _DummyQwen4Model()
    model.train(True)
    fake_triton_backends = SimpleNamespace(backends={"ascend": object()})

    with patch.dict(sys.modules, {"triton": SimpleNamespace(), "triton.backends": fake_triton_backends}):
        fla.FlashLinearAttentionKernel._apply_ascend_triton(model)

    assert (
        getattr(model.gdn._kernel_funcs[fla.CHUNK_GATED_DELTA_RULE].forward, "__func__", None)
        is fla._ascend_chunk_gated_delta_rule
    )

    model.eval()
    assert (
        getattr(model.gdn._kernel_funcs[fla.CHUNK_GATED_DELTA_RULE].forward, "__func__", None)
        is fla._ascend_chunk_gated_delta_rule
    )

    model.train(True)
    assert (
        getattr(model.gdn._kernel_funcs[fla.CHUNK_GATED_DELTA_RULE].forward, "__func__", None)
        is fla._ascend_chunk_gated_delta_rule
    )


def test_ascend_chunk_gated_delta_rule_passes_int64_cu_seqlens():
    captured = {}

    def _fake_kernel(q, k, v, g, beta, cu_seqlens=None, use_qk_l2norm_in_kernel=False):
        captured["q_shape"] = tuple(q.shape)
        captured["k_shape"] = tuple(k.shape)
        captured["cu_seqlens"] = cu_seqlens
        captured["use_qk_l2norm_in_kernel"] = use_qk_l2norm_in_kernel
        return "ok"

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    q = torch.randn(1, 8, 2, 16, dtype=torch.bfloat16).as_subclass(_FakeNpuTensor)
    k = torch.randn(1, 8, 2, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
    g = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    beta = torch.randn(1, 8, 4, dtype=torch.bfloat16)
    cu = torch.tensor([0, 3, 8], dtype=torch.int32)

    fake_mod = SimpleNamespace(chunk_gated_delta_rule=_fake_kernel)
    with patch.dict(sys.modules, {"llamafactory.third_party.triton.chunk_gated_delta_rule": fake_mod}):
        out = fla._ascend_chunk_gated_delta_rule(
            _DummyKernel(), q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True
        )

    assert out == "ok"
    assert captured["q_shape"] == (1, 8, 4, 16)
    assert captured["k_shape"] == (1, 8, 4, 16)
    assert captured["cu_seqlens"].dtype == torch.int64
    assert captured["cu_seqlens"].tolist() == [0, 3, 8]
    assert captured["use_qk_l2norm_in_kernel"] is True


def test_qwen4_neat_packing_collator_emits_cu_seq_lens_q():
    collator = SFTDataCollatorWith4DAttentionMask.__new__(SFTDataCollatorWith4DAttentionMask)
    collator.neat_packing = True
    collator.block_diag_attn = True
    collator.attn_implementation = "sdpa"
    collator.compute_dtype = torch.bfloat16
    collator.model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe"))

    sample = {
        "input_ids": torch.tensor([[10, 11, 12, 20, 21, 0, 0]], dtype=torch.long),
        "labels": torch.tensor([[10, 11, 12, 20, 21, -100, -100]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 2, 2, 0, 0]], dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2, 0, 1, 0, 0]], dtype=torch.long),
        "has_dummy_image": False,
    }

    with patch("llamafactory.data.collator.MultiModalDataCollatorForSeq2Seq.__call__", return_value=sample):
        out = collator([sample])

    assert out["attention_mask"] is None
    assert out["input_ids"].shape == (1, 5)
    assert out["cu_seq_lens_q"].dtype == torch.int32
    assert out["cu_seq_lens_q"].tolist() == [0, 3, 5]
