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

import importlib.metadata
import sys
import types
from contextlib import contextmanager

import pytest
import torch

from llamafactory.model.patcher import patch_qwen4_forward_npu


class _FakeNpuTensor:
    def __init__(self, tensor: torch.Tensor, device_index: int = 2):
        self._tensor = tensor
        self.device = types.SimpleNamespace(type="npu", index=device_index)
        self.dtype = tensor.dtype
        self.shape = tensor.shape

    def repeat_interleave(self, repeats: int, dim: int) -> "_FakeNpuTensor":
        return _FakeNpuTensor(self._tensor.repeat_interleave(repeats, dim=dim), device_index=self.device.index)


def _install_fake_modules(monkeypatch, orig_fn, npu_fn, device_name="Ascend910B2", has_triton_ascend=True):
    entered_devices = []

    @contextmanager
    def _fake_npu_device(dev):
        entered_devices.append(dev)
        yield

    fake_npu = types.SimpleNamespace(
        get_device_name=lambda idx=0: device_name,
        device=_fake_npu_device,
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    orig_version = importlib.metadata.version

    def _fake_version(name: str) -> str:
        if name == "triton_ascend":
            if has_triton_ascend:
                return "3.6.0"
            raise importlib.metadata.PackageNotFoundError("triton_ascend")
        return orig_version(name)

    monkeypatch.setattr(importlib.metadata, "version", _fake_version)

    q4_pkg = types.ModuleType("transformers.models.qwen4_moe")
    q4_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    q4_mod.torch_chunk_gated_delta_rule = orig_fn
    q4_pkg.modeling_qwen4_moe = q4_mod
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe", q4_pkg)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", q4_mod)

    triton_gdn_mod = types.ModuleType("llamafactory.third_party.triton.chunk_gated_delta_rule")
    triton_gdn_mod.chunk_gated_delta_rule = npu_fn
    monkeypatch.setitem(sys.modules, "llamafactory.third_party.triton.chunk_gated_delta_rule", triton_gdn_mod)

    return q4_mod, entered_devices


def test_patch_qwen4_forward_npu_skips_unsupported_device(monkeypatch):
    def orig_fn(*args, **kwargs):
        return "orig"

    q4_mod, _ = _install_fake_modules(monkeypatch, orig_fn, lambda *a, **k: "npu", device_name="Ascend310P")
    patch_qwen4_forward_npu()

    assert q4_mod.torch_chunk_gated_delta_rule is orig_fn
    assert not getattr(q4_mod, "_npu_triton_gdn_patched", False)


def test_patch_qwen4_forward_npu_skips_without_triton_ascend(monkeypatch):
    def orig_fn(*args, **kwargs):
        return "orig"

    q4_mod, _ = _install_fake_modules(monkeypatch, orig_fn, lambda *a, **k: "npu", has_triton_ascend=False)
    patch_qwen4_forward_npu()

    assert q4_mod.torch_chunk_gated_delta_rule is orig_fn
    assert not getattr(q4_mod, "_npu_triton_gdn_patched", False)


def test_patch_qwen4_forward_npu_skips_when_qwen4_missing(monkeypatch):
    fake_npu = types.SimpleNamespace(get_device_name=lambda idx=0: "Ascend910B2")
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    orig_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: "3.6.0" if name == "triton_ascend" else orig_version(name),
    )
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe", None)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", None)

    patch_qwen4_forward_npu()


def test_patch_qwen4_forward_npu_expands_gqa_and_sets_device_context(monkeypatch):
    orig_calls = []
    npu_calls = []

    def orig_fn(*args, **kwargs):
        orig_calls.append((args, kwargs))
        return "orig_out", None

    def npu_fn(q, k, v, **kwargs):
        npu_calls.append((q, k, v, kwargs))
        return "npu_out", None

    q4_mod, entered_devices = _install_fake_modules(monkeypatch, orig_fn, npu_fn)

    patch_qwen4_forward_npu()
    patched_fn = q4_mod.torch_chunk_gated_delta_rule
    assert getattr(q4_mod, "_npu_triton_gdn_patched", False) is True

    # Calling a second time must be idempotent.
    patch_qwen4_forward_npu()
    assert q4_mod.torch_chunk_gated_delta_rule is patched_fn

    # NPU bfloat16 with GQA (16 key heads -> 32 value heads) dispatches to Triton-Ascend on query's NPU device.
    q = _FakeNpuTensor(torch.randn(1, 8, 16, 4, dtype=torch.bfloat16), device_index=2)
    k = _FakeNpuTensor(torch.randn(1, 8, 16, 4, dtype=torch.bfloat16), device_index=2)
    v = _FakeNpuTensor(torch.randn(1, 8, 32, 4, dtype=torch.bfloat16), device_index=2)
    g = _FakeNpuTensor(torch.randn(1, 8, 32, dtype=torch.float32), device_index=2)
    beta = _FakeNpuTensor(torch.randn(1, 8, 32, dtype=torch.bfloat16), device_index=2)

    out, state = q4_mod.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    assert out == "npu_out"
    assert state is None
    assert len(npu_calls) == 1
    assert npu_calls[0][0].shape == (1, 8, 32, 4)
    assert npu_calls[0][1].shape == (1, 8, 32, 4)
    assert entered_devices == [q.device]
    assert orig_calls == []

    # FP32 NPU tensors fall back to the original PyTorch implementation.
    q_fp32 = _FakeNpuTensor(torch.randn(1, 8, 16, 4, dtype=torch.float32), device_index=2)
    out_fp32, _ = q4_mod.torch_chunk_gated_delta_rule(q_fp32, k, v, g=g, beta=beta)
    assert out_fp32 == "orig_out"
    assert len(orig_calls) == 1

    # CPU tensors fall back to the original PyTorch implementation.
    q_cpu = torch.randn(1, 8, 16, 4, dtype=torch.bfloat16)
    k_cpu = torch.randn(1, 8, 16, 4, dtype=torch.bfloat16)
    v_cpu = torch.randn(1, 8, 32, 4, dtype=torch.bfloat16)
    g_cpu = torch.randn(1, 8, 32, dtype=torch.float32)
    b_cpu = torch.randn(1, 8, 32, dtype=torch.bfloat16)
    out_cpu, _ = q4_mod.torch_chunk_gated_delta_rule(q_cpu, k_cpu, v_cpu, g=g_cpu, beta=b_cpu)
    assert out_cpu == "orig_out"
    assert len(orig_calls) == 2

    # Non-divisible GQA head count raises ValueError.
    v_bad = _FakeNpuTensor(torch.randn(1, 8, 24, 4, dtype=torch.bfloat16), device_index=2)
    with pytest.raises(ValueError, match="multiple of key heads"):
        q4_mod.torch_chunk_gated_delta_rule(q, k, v_bad, g=g, beta=beta)
