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

import pytest
import torch
from torch import nn

from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.model.model_utils.embedding import SharedCPUEmbedding, prepare_shared_cpu_embedding
from llamafactory.train.trainer_utils import configure_shared_cpu_ple_fsdp2, get_batch_logps


@pytest.mark.parametrize("ld_alpha", [None, 0.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_get_batch_logps_matches_dense_forward_and_backward(ld_alpha, dtype):
    torch.manual_seed(42)
    batch_size, seq_len, vocab_size = 4, 37, 128
    base_logits = torch.randn(batch_size, seq_len, vocab_size, dtype=dtype)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    labels[:, :5] = IGNORE_INDEX
    labels[0, -3:] = IGNORE_INDEX

    logits_chunked = base_logits.clone().detach().requires_grad_(True)
    logps_chunked, valid_chunked = get_batch_logps(logits_chunked, labels, ld_alpha=ld_alpha, chunk_size=8)
    logps_chunked.sum().backward()

    logits_ref = base_logits.clone().detach().requires_grad_(True)
    logps_ref, valid_ref = get_batch_logps(logits_ref, labels, ld_alpha=ld_alpha, chunk_size=0)
    logps_ref.sum().backward()

    assert torch.equal(valid_chunked, valid_ref)
    assert torch.allclose(logps_chunked, logps_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(logits_chunked.grad.float(), logits_ref.grad.float(), atol=1e-3, rtol=1e-3)


def test_configure_shared_cpu_ple_fsdp2_registers_ignored_module():
    class _PLEEmbeddingHolder(nn.Module):
        def __init__(self):
            super().__init__()
            self.ngram_embedding = nn.Embedding(8, 4)
            prepare_shared_cpu_embedding(self.ngram_embedding)

    class _PLEWrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.ple_embedding = _PLEEmbeddingHolder()

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.ple = _PLEWrapper()

    class _DummyQwen4(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen4_moe")
            self.layer = _Layer()

    model = _DummyQwen4()
    emb = model.layer.ple.ple_embedding.ngram_embedding
    assert isinstance(emb, SharedCPUEmbedding)

    plugin = SimpleNamespace(cpu_ram_efficient_loading=False, ignored_modules=None)
    trainer = SimpleNamespace(
        model=model,
        accelerator=SimpleNamespace(
            is_fsdp2=True, device=torch.device("cpu"), state=SimpleNamespace(fsdp_plugin=plugin)
        ),
    )
    model_args = SimpleNamespace(ple_embedding_on_cpu=True)

    enabled = configure_shared_cpu_ple_fsdp2(trainer, model_args)
    assert enabled is True
    assert plugin.ignored_modules == [emb]
