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

import pytest
import torch

from llamafactory.extras import misc


def _mock_accelerators(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda: bool = False,
    npu: bool = False,
    xpu: bool = False,
    mps: bool = False,
    supa: bool = False,
) -> None:
    monkeypatch.setattr(misc, "is_torch_cuda_available", lambda: cuda)
    monkeypatch.setattr(misc, "is_torch_npu_available", lambda: npu)
    monkeypatch.setattr(misc, "is_torch_xpu_available", lambda: xpu)
    monkeypatch.setattr(misc, "is_torch_mps_available", lambda: mps)
    monkeypatch.setattr(misc, "is_torch_supa_available", lambda: supa)


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_detect_fp16_available_on_mps(monkeypatch: pytest.MonkeyPatch):
    _mock_accelerators(monkeypatch, mps=True)
    assert misc._detect_fp16_available()


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
@pytest.mark.parametrize("device", ["cuda", "npu", "xpu", "supa"])
def test_detect_fp16_available_on_existing_accelerators(monkeypatch: pytest.MonkeyPatch, device: str):
    _mock_accelerators(monkeypatch, **{device: True})
    assert misc._detect_fp16_available()


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_detect_fp16_unavailable_on_cpu(monkeypatch: pytest.MonkeyPatch):
    _mock_accelerators(monkeypatch)
    assert not misc._detect_fp16_available()


@pytest.mark.runs_on(["cpu", "mps", "xpu"])
def test_infer_optim_dtype_fp16_checkpoint_on_mps(monkeypatch: pytest.MonkeyPatch):
    _mock_accelerators(monkeypatch, mps=True)
    monkeypatch.setattr(misc, "_is_fp16_available", misc._detect_fp16_available())
    monkeypatch.setattr(misc, "_is_bf16_available", False)
    assert misc.infer_optim_dtype(torch.float16) == torch.float16
