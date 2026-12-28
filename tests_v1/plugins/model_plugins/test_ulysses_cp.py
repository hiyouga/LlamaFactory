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

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

import llamafactory.v1.plugins.model_plugins.parallelization.hook as hook_module
from llamafactory.v1.accelerator.interface import DistributedInterface
from llamafactory.v1.config.model_args import ModelArguments
from llamafactory.v1.config.training_args import TrainingArguments
from llamafactory.v1.core.model_engine import ModelEngine
from llamafactory.v1.plugins.model_plugins.parallelization import ulysses
from llamafactory.v1.plugins.model_plugins.parallelization.batch import prepare_sequence_parallel_batch
from llamafactory.v1.plugins.model_plugins.parallelization.seq_comm import SeqAllToAll4D, SeqAllToAllPacked4D
from llamafactory.v1.plugins.model_plugins.parallelization.sequence_parallel import (
    SequenceParallelModelPlugin,
    sequence_parallel_loss,
)
from llamafactory.v1.utils.constants import IGNORE_INDEX
from llamafactory.v1.utils.env import find_available_port
from llamafactory.v1.utils.pytest import dist_env


def test_qwen3_5_broadcast_position_ids_keep_packed_boundaries(monkeypatch: pytest.MonkeyPatch):
    local_position_ids = torch.tensor([[0, 1, 0]])
    remote_position_ids = torch.tensor([[1, 2, 3]])
    mrope_position_ids = local_position_ids.unsqueeze(0).expand(3, -1, -1)
    captured = {}

    monkeypatch.setattr(ulysses.SeqAllToAll4D, "apply", lambda _, tensor, *__: tensor)
    monkeypatch.setattr(ulysses.SeqAllToAllPacked4D, "apply", lambda _g, _s, _ga, *tensors: tensors)
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_world_size", lambda _: 2)

    def fake_all_gather(outputs, tensor, **_):
        outputs[0].copy_(tensor)
        outputs[1].copy_(remote_position_ids if tensor.shape == local_position_ids.shape else tensor)

    def fake_attention(query, _key, _value, _attention_mask, **kwargs):
        captured["position_ids"] = kwargs["position_ids"]
        return query

    monkeypatch.setattr(ulysses.dist, "all_gather", fake_all_gather)
    attention = ulysses.UlyssesAttention(sequence_process_group=object(), attn_fn=fake_attention)
    hidden_states = torch.zeros(1, 3, 2, 4)

    attention(hidden_states, hidden_states, hidden_states, None, 6, position_ids=mrope_position_ids)

    assert captured["position_ids"].tolist() == [[0, 1, 0, 1, 2, 3]]
    assert captured["position_ids"].is_contiguous()


def test_true_mrope_position_ids_are_not_used_as_packed_boundaries():
    mrope_position_ids = torch.tensor([[[0, 1, 2]], [[0, 1, 1]], [[0, 1, 0]]])

    assert ulysses._get_text_position_ids(mrope_position_ids) is None


def _test_sequence_parallel_loss(
    local_rank: int, world_size: int, master_port: int, cp_size: int, dp_size: int, batch_size: int
):
    with dist_env(local_rank, world_size, master_port):
        model_args = ModelArguments(model="llamafactory/tiny-random-qwen3")

        training_args = TrainingArguments(cp_mode="ulysses", cp_size=cp_size, dp_size=dp_size)
        DistributedInterface(training_args)

        # Now create model engine
        model_engine = ModelEngine(model_args=model_args)

        # Apply sequence parallel plugin
        SequenceParallelModelPlugin(training_args.cp_mode)(model_engine.model, training_args.cp_size)

        input_ids = torch.arange(1, batch_size * 5 + 1, dtype=torch.long).view(batch_size, 5)
        model_inputs = {
            "input_ids": input_ids,
            "labels": input_ids.clone(),
            "attention_mask": torch.ones_like(input_ids),
            "position_ids": torch.arange(1, 6, dtype=torch.long).repeat(batch_size, 1),
            "loss_weights": torch.ones(batch_size, 5),
        }

        loss = sequence_parallel_loss(model_engine.model, model_inputs)
        assert loss is not None


@pytest.mark.runs_on(["cuda", "npu", "xpu"])
@pytest.mark.require_distributed(2)
@pytest.mark.parametrize(("cp_size", "dp_size", "batch_size"), [(2, 1, 1), (2, 1, 2)])
def test_sequence_parallel_loss(cp_size, dp_size, batch_size):
    master_port = find_available_port()
    world_size = cp_size * dp_size
    mp.spawn(
        _test_sequence_parallel_loss, args=(world_size, master_port, cp_size, dp_size, batch_size), nprocs=world_size
    )


def test_non_causal_multimodal_encoder_attention_bypasses_ulysses():
    captured_is_causal = None

    def fake_native_attention(query, _key, _value, _attention_mask, **kwargs):
        nonlocal captured_is_causal
        captured_is_causal = kwargs["is_causal"]
        return query + 1

    query = torch.zeros(1, 4, 2, 8)
    output = ulysses.new_flash_attn_forward(query, query, query, None, is_causal=False, attn_fn=fake_native_attention)

    torch.testing.assert_close(output, query + 1)
    assert captured_is_causal is False


def _device_mesh(rank=0, size=2):
    return {"cp": SimpleNamespace(size=lambda: size, get_local_rank=lambda: rank)}


class _RecordingLanguageModel(nn.Module):
    def forward(self, **kwargs):
        return kwargs


def test_multimodal_sequence_parallel_hook(monkeypatch):
    # One shard gets non-contiguous visual rows while the next shard is empty.
    cp_rank = [1]
    device_mesh = {"cp": SimpleNamespace(size=lambda: 3, get_local_rank=lambda: cp_rank[0])}
    distributed = SimpleNamespace(get_device_mesh=lambda _dim: device_mesh)
    monkeypatch.setattr(hook_module, "DistributedInterface", lambda: distributed)

    model = nn.Module()
    model.model = core = nn.Module()
    boundary = _RecordingLanguageModel()
    core.visual = nn.Identity()
    core.language_model = boundary
    hook_module.install_sequence_parallel_hook(SimpleNamespace(get_base_model=lambda: model))

    fused_inputs = torch.arange(24, dtype=torch.float32).view(2, 6, 2)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
    position_ids = torch.arange(36).view(3, 2, 6)
    visual_mask = torch.tensor([[True, False, False, True, False, False], [True, True, True, False, False, False]])
    visual_embeds = torch.arange(10, dtype=torch.float32).view(5, 2).requires_grad_()
    model_inputs = {
        "input_ids": None,
        "inputs_embeds": fused_inputs,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "visual_pos_masks": visual_mask,
        "deepstack_visual_embeds": [visual_embeds],
    }

    outputs = boundary(**model_inputs)
    torch.testing.assert_close(outputs["inputs_embeds"], fused_inputs[:, 2:4])
    torch.testing.assert_close(outputs["attention_mask"], attention_mask[:, 2:4])
    torch.testing.assert_close(outputs["position_ids"], position_ids[..., 2:4])
    torch.testing.assert_close(outputs["visual_pos_masks"], visual_mask[:, 2:4])
    torch.testing.assert_close(outputs["deepstack_visual_embeds"][0], visual_embeds[[1, 4]])
    assert outputs["use_cache"] is False

    outputs["deepstack_visual_embeds"][0].sum().backward()
    expected_grad = torch.zeros_like(visual_embeds)
    expected_grad[[1, 4]] = 1
    torch.testing.assert_close(visual_embeds.grad, expected_grad)

    cp_rank[0] = 2
    visual_embeds.grad = None
    empty_visual_embeds = boundary(**model_inputs)["deepstack_visual_embeds"][0]
    assert empty_visual_embeds.shape == (0, 2)
    empty_visual_embeds.sum().backward()
    torch.testing.assert_close(visual_embeds.grad, torch.zeros_like(visual_embeds))


def test_prepare_multimodal_sequence_parallel_batch_preserves_encoder_inputs_and_shifts_targets():
    pixel_values = torch.arange(12, dtype=torch.float32).view(3, 4)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 1]]),
        "labels": torch.tensor([[1, 2, 3]]),
        "loss_weights": torch.tensor([[9.0, 0.5, 2.0]]),
        "pixel_values": pixel_values,
    }
    for rank in range(2):
        prepared = prepare_sequence_parallel_batch(
            batch, device=torch.device("cpu"), device_mesh=_device_mesh(rank), uses_mrope=True
        )
        assert prepared.model_inputs["input_ids"].tolist() == [[1, 2, 3, 0]]
        assert prepared.model_inputs["mm_token_type_ids"].tolist() == [[0, 1, 1, 0]]
        assert "labels" not in prepared.model_inputs and "loss_weights" not in prepared.model_inputs
        assert "position_ids" not in prepared.model_inputs
        assert prepared.model_inputs["attention_mask"].tolist() == [[1, 1, 1, 0]]
        torch.testing.assert_close(prepared.model_inputs["pixel_values"], pixel_values)
        assert prepared.local_shift_labels.tolist() == ([[2, 3]] if rank == 0 else [[IGNORE_INDEX, IGNORE_INDEX]])
        assert prepared.local_shift_loss_weights.tolist() == ([[0.5, 2.0]] if rank == 0 else [[0.0, 0.0]])
        assert prepared.global_loss_weight_sum.item() == 2.5


def _test_packed_all_to_all_worker(rank: int, world_size: int, master_port: int):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        group = dist.group.WORLD
        torch.manual_seed(100 + rank)

        # Case 1: GQA (different Q vs K/V head counts), scatter=2 -> gather=1
        q_ref = torch.randn(2, 3, 8, 16, requires_grad=True)
        k_ref = torch.randn(2, 3, 2, 16, requires_grad=True)
        v_ref = torch.randn(2, 3, 2, 16, requires_grad=True)

        q_p = q_ref.detach().clone().requires_grad_(True)
        k_p = k_ref.detach().clone().requires_grad_(True)
        v_p = v_ref.detach().clone().requires_grad_(True)

        ref_outs = (
            SeqAllToAll4D.apply(group, q_ref, 2, 1),
            SeqAllToAll4D.apply(group, k_ref, 2, 1),
            SeqAllToAll4D.apply(group, v_ref, 2, 1),
        )
        packed_outs = SeqAllToAllPacked4D.apply(group, 2, 1, q_p, k_p, v_p)

        weights = [torch.randn_like(o) for o in ref_outs]
        for ref_o, pack_o in zip(ref_outs, packed_outs):
            torch.testing.assert_close(pack_o, ref_o, rtol=0, atol=0)

        sum((o * w).sum() for o, w in zip(ref_outs, weights)).backward()
        sum((o * w).sum() for o, w in zip(packed_outs, weights)).backward()
        for ref_in, pack_in in zip((q_ref, k_ref, v_ref), (q_p, k_p, v_p)):
            torch.testing.assert_close(pack_in.grad, ref_in.grad, rtol=0, atol=0)

        # Case 2: Heterogeneous GDN shapes + mixed dtypes + non-grad tensor
        gdn_refs = [
            torch.randn(1, 4, 4, 8, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, 4, 4, 8, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, 4, 8, 12, dtype=torch.bfloat16, requires_grad=True),
            torch.randn(1, 4, 8, 12, dtype=torch.bfloat16, requires_grad=False),
            torch.randn(1, 4, 8, 1, dtype=torch.float32, requires_grad=True),
            torch.randn(1, 4, 8, 1, dtype=torch.float32, requires_grad=True),
        ]
        gdn_packed = [t.detach().clone().requires_grad_(t.requires_grad) for t in gdn_refs]

        gdn_ref_outs = tuple(SeqAllToAll4D.apply(group, t, 2, 1) for t in gdn_refs)
        gdn_pack_outs = SeqAllToAllPacked4D.apply(group, 2, 1, *gdn_packed)
        gdn_weights = [torch.randn_like(o) for o in gdn_ref_outs]

        for ref_o, pack_o in zip(gdn_ref_outs, gdn_pack_outs):
            torch.testing.assert_close(pack_o, ref_o, rtol=0, atol=0)

        sum((o * w).sum() for o, w in zip(gdn_ref_outs, gdn_weights) if o.requires_grad).backward()
        sum((o * w).sum() for o, w in zip(gdn_pack_outs, gdn_weights) if o.requires_grad).backward()
        for ref_in, pack_in in zip(gdn_refs, gdn_packed):
            if ref_in.requires_grad:
                torch.testing.assert_close(pack_in.grad, ref_in.grad, rtol=0, atol=0)
            else:
                assert pack_in.grad is None

        # Case 3: Reverse direction (scatter=1, gather=2)
        rev_a = torch.randn(2, 6, 4, 8, requires_grad=True)
        rev_b = torch.randn(2, 6, 2, 4, requires_grad=True)
        rev_a_p = rev_a.detach().clone().requires_grad_(True)
        rev_b_p = rev_b.detach().clone().requires_grad_(True)

        rev_ref = (SeqAllToAll4D.apply(group, rev_a, 1, 2), SeqAllToAll4D.apply(group, rev_b, 1, 2))
        rev_pack = SeqAllToAllPacked4D.apply(group, 1, 2, rev_a_p, rev_b_p)
        rev_w = [torch.randn_like(o) for o in rev_ref]
        for ref_o, pack_o in zip(rev_ref, rev_pack):
            torch.testing.assert_close(pack_o, ref_o, rtol=0, atol=0)

        sum((o * w).sum() for o, w in zip(rev_ref, rev_w)).backward()
        sum((o * w).sum() for o, w in zip(rev_pack, rev_w)).backward()
        torch.testing.assert_close(rev_a_p.grad, rev_a.grad, rtol=0, atol=0)
        torch.testing.assert_close(rev_b_p.grad, rev_b.grad, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_seq_all_to_all_packed_matches_individual_distributed():
    master_port = find_available_port()
    mp.spawn(_test_packed_all_to_all_worker, args=(2, master_port), nprocs=2)


def test_ulysses_reuses_hook_metadata_without_all_gather(monkeypatch: pytest.MonkeyPatch):
    fake_group = object()
    all_gather_calls = 0

    def fail_if_all_gather(*_, **__):
        nonlocal all_gather_calls
        all_gather_calls += 1
        raise AssertionError("Unexpected dist.all_gather when hook metadata is cached.")

    monkeypatch.setattr(ulysses.dist, "all_gather", fail_if_all_gather)
    monkeypatch.setattr(ulysses.SeqAllToAll4D, "apply", lambda _, tensor, *__: tensor)
    monkeypatch.setattr(ulysses.SeqAllToAllPacked4D, "apply", lambda _g, _s, _ga, *tensors: tensors)
    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_world_size", lambda _: 2)

    device_mesh = {"cp": SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: fake_group)}
    monkeypatch.setattr(
        hook_module, "DistributedInterface", lambda: SimpleNamespace(get_device_mesh=lambda _d: device_mesh)
    )

    model = nn.Module()
    boundary = _RecordingLanguageModel()
    model.base_model = boundary
    hook_module.install_sequence_parallel_hook(model)

    captured = []

    def fake_attention(query, _key, _value, attention_mask, **kwargs):
        captured.append((kwargs["position_ids"], attention_mask))
        return query

    attention = ulysses.UlyssesAttention(sequence_process_group=fake_group, attn_fn=fake_attention)
    q = torch.zeros(1, 3, 4, 8)
    k = torch.zeros(1, 3, 2, 8)
    v = torch.zeros(1, 3, 2, 8)

    try:
        # 1) All-ones 2D mask collapses to None once in hook; repeated calls (layers + recompute) do 0 all_gathers.
        global_pos = torch.tensor([[0, 1, 2, 0, 1, 2]])
        out = boundary(
            input_ids=torch.zeros(1, 6, dtype=torch.long),
            attention_mask=torch.ones(1, 6, dtype=torch.long),
            position_ids=global_pos,
        )
        attention(q, k, v, out["attention_mask"], 6, position_ids=out["position_ids"])
        attention(q, k, v, None, 6, position_ids=out["position_ids"])  # recompute / HF-dropped local mask
        assert all_gather_calls == 0
        assert len(captured) == 2
        for pos, mask in captured:
            assert pos.tolist() == [[0, 1, 2, 0, 1, 2]]
            assert mask is None

        # 2) Padded 2D mask preserved even if local rank's shard had its all-ones mask dropped to None by HF.
        captured.clear()
        padded_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
        out = boundary(
            input_ids=torch.zeros(1, 6, dtype=torch.long),
            attention_mask=padded_mask,
            position_ids=global_pos,
        )
        attention(q, k, v, None, 6, position_ids=out["position_ids"])
        assert all_gather_calls == 0
        assert captured[0][1].tolist() == [[1, 1, 1, 1, 0, 0]]
        assert captured[0][1].dtype == torch.int64
    finally:
        ulysses.clear_sequence_parallel_metadata()


def test_gdn_forward_packs_all_six_projections(monkeypatch: pytest.MonkeyPatch):
    import llamafactory.v1.plugins.model_plugins.parallelization.gdn_attention as gdn_module

    fake_group = object()
    packed_calls = []
    single_calls = []

    def fake_packed(_group, scatter_dim, gather_dim, *tensors):
        packed_calls.append((scatter_dim, gather_dim, len(tensors)))
        return tuple(t.reshape(t.shape[0], t.shape[1] * 2, t.shape[2] // 2, t.shape[3]) for t in tensors)

    def fake_single(_group, tensor, scatter_dim, gather_dim):
        single_calls.append((scatter_dim, gather_dim))
        return tensor.reshape(tensor.shape[0], tensor.shape[1] // 2, tensor.shape[2] * 2, tensor.shape[3])

    monkeypatch.setattr(gdn_module, "get_ulysses_sequence_parallel_world_size", lambda: 2)
    monkeypatch.setattr(gdn_module, "get_ulysses_sequence_parallel_group", lambda: fake_group)
    monkeypatch.setattr(gdn_module.SeqAllToAllPacked4D, "apply", fake_packed)
    monkeypatch.setattr(gdn_module.SeqAllToAll4D, "apply", fake_single)
    monkeypatch.setattr(
        gdn_module,
        "get_parameter_local_cp",
        lambda param, dim, cp_group=None, split_sections=None: (
            torch.cat([p[: p.shape[dim] // 2] for p in torch.split(param, split_sections, dim=dim)], dim=dim)
            if split_sections
            else param[: param.shape[dim] // 2]
        ),
    )

    class _DummyGDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_k_heads = 2
            self.num_v_heads = 4
            self.head_k_dim = 4
            self.head_v_dim = 4
            self.key_dim = self.num_k_heads * self.head_k_dim
            self.value_dim = self.num_v_heads * self.head_v_dim
            self.conv_dim = self.key_dim * 2 + self.value_dim
            self.in_proj_qkv = nn.Linear(8, self.conv_dim, bias=False)
            self.in_proj_z = nn.Linear(8, self.value_dim, bias=False)
            self.in_proj_b = nn.Linear(8, self.num_v_heads, bias=False)
            self.in_proj_a = nn.Linear(8, self.num_v_heads, bias=False)
            self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, kernel_size=1, groups=self.conv_dim, bias=False)
            self.causal_conv1d_fn = None
            self.act = nn.Identity()
            self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
            self.dt_bias = nn.Parameter(torch.zeros(self.num_v_heads))
            self.norm = lambda x, _z: x
            self.out_proj = nn.Linear(self.value_dim, 8, bias=False)

        def chunk_gated_delta_rule(self, q, _k, v, **_kwargs):
            return v, None

    gdn = _DummyGDN()
    out = gdn_module.gdn_forward_with_cp(gdn, torch.randn(1, 3, 8))
    assert out.shape == (1, 3, 8)
    assert packed_calls == [(2, 1, 6)]
    assert single_calls == [(1, 2)]
