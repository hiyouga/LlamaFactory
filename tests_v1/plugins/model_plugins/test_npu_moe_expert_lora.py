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
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict
from torch import nn
from transformers import PretrainedConfig

from llamafactory.v1.plugins.model_plugins.kernels.ops.mlp import npu_fused_moe


def _fake_moe_token_permute(hidden_states: torch.Tensor, top_k_index: torch.Tensor):
    flat_idx = top_k_index.reshape(-1)
    token_ids = torch.arange(hidden_states.size(0), device=hidden_states.device).repeat_interleave(top_k_index.size(1))
    order = torch.argsort(flat_idx, stable=True)
    permuted = hidden_states.index_select(0, token_ids.index_select(0, order))
    return permuted, (order, token_ids, hidden_states.size(0), top_k_index.size(1))


def _fake_moe_token_unpermute(output: torch.Tensor, row_ids_map, probs: torch.Tensor):
    order, token_ids, num_tokens, top_k = row_ids_map
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=order.device)
    restored = output.index_select(0, inv).view(num_tokens, top_k, -1)
    return (restored * probs.unsqueeze(-1)).sum(dim=1)


def _fake_swiglu(x: torch.Tensor, dim: int = -1):
    gate, up = x.chunk(2, dim=dim)
    return F.silu(gate) * up


class _CpuGmmFunction:
    @staticmethod
    def apply(x: torch.Tensor, weight: torch.Tensor, group_list: torch.Tensor) -> torch.Tensor:
        outs = []
        offset = 0
        for e, count in enumerate(group_list.tolist()):
            if count > 0:
                outs.append(x[offset : offset + count] @ weight[e])
                offset += count
        return torch.cat(outs, dim=0)


class _DummyConfig(PretrainedConfig):
    model_type = "qwen4_moe_text"

    def __init__(self):
        super().__init__(tie_word_embeddings=False)
        self.num_experts = 8
        self.hidden_size = 32
        self.moe_intermediate_size = 16


class Qwen4MoeTextExperts(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.randn(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim) * 0.02
        )
        self.down_proj = nn.Parameter(torch.randn(self.num_experts, self.hidden_dim, self.intermediate_dim) * 0.02)


class _DummyMoEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = _DummyConfig()
        self.q_proj = nn.Linear(32, 32, bias=False)
        self.experts = Qwen4MoeTextExperts(self.config)

    def forward(self, x, top_k_index, top_k_weights):
        return self.experts(self.q_proj(x), top_k_index, top_k_weights)


def test_sparse_3d_moe_expert_lora_forward_backward_disable_save_and_merge(monkeypatch):
    fake_npu = SimpleNamespace(
        npu_moe_token_permute=_fake_moe_token_permute,
        npu_moe_token_unpermute=_fake_moe_token_unpermute,
        npu_swiglu=_fake_swiglu,
    )
    monkeypatch.setattr(npu_fused_moe, "torch_npu", fake_npu, raising=False)
    monkeypatch.setattr(npu_fused_moe, "GmmFunction", _CpuGmmFunction)
    monkeypatch.setattr(npu_fused_moe, "_MODEL_TYPE_TO_PATCHES", npu_fused_moe._V5_MODEL_TYPE_TO_PATCHES)

    torch.manual_seed(7)
    base = _DummyMoEModel()
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], bias="none"))
    model = npu_fused_moe.NpuFusedMoEKernel._apply(
        model=model,
        config={"moe_lora_rank": 4, "moe_lora_alpha": 8.0, "moe_lora_dropout": 0.0},
    )
    model.train()

    experts = model.base_model.model.experts
    with torch.no_grad():
        experts.lora_gate_up_B["default"].normal_(std=0.05)
        experts.lora_down_B["default"].normal_(std=0.05)

    x = torch.randn(16, 32)
    # Leave experts 6 and 7 with 0 tokens to verify zero-token experts get exact zero gradients.
    topk_idx = torch.randint(0, 6, (16, 2))
    topk_w = torch.softmax(torch.randn(16, 2), dim=-1)

    y_lora = model(x, topk_idx, topk_w)
    y_lora.pow(2).mean().backward()

    assert experts.gate_up_proj.grad is None
    assert experts.down_proj.grad is None
    for name in ("lora_gate_up_A", "lora_gate_up_B", "lora_down_A", "lora_down_B"):
        grad = getattr(experts, name)["default"].grad
        assert grad is not None and grad[:6].norm().item() > 0.0
        assert grad[6:].abs().max().item() == 0.0

    with torch.no_grad():
        with model.disable_adapter():
            y_disabled = model(x, topk_idx, topk_w)
        y_reenabled = model(x, topk_idx, topk_w)

    assert (y_disabled - y_lora).abs().max().item() > 1e-4
    assert torch.equal(y_reenabled, y_lora)

    sd = get_peft_model_state_dict(model)
    for suffix in ("lora_gate_up_A", "lora_gate_up_B", "lora_down_A", "lora_down_B"):
        assert any(k.endswith(suffix) for k in sd)
    assert not any(".default" in k for k in sd)

    with torch.no_grad():
        sc = experts._moe_lora_scaling
        ql = model.base_model.model.q_proj
        ql.base_layer.weight.add_((ql.lora_B["default"].weight @ ql.lora_A["default"].weight) * ql.scaling["default"])
        experts.gate_up_proj.add_(torch.bmm(experts.lora_gate_up_B["default"], experts.lora_gate_up_A["default"]) * sc)
        experts.down_proj.add_(torch.bmm(experts.lora_down_B["default"], experts.lora_down_A["default"]) * sc)
        with model.disable_adapter():
            y_merged = model(x, topk_idx, topk_w)

    assert torch.allclose(y_merged, y_lora, atol=1e-5, rtol=1e-4)
