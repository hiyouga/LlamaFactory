"""Regression test for asft_loss_func / _kl_divergence on all-masked batches and bf16 ref_logits."""

import pytest
import torch

from llamafactory.train.trainer_utils import asft_loss_func


def test_asft_loss_all_masked_and_bf16_ref_logits():
    """All-masked labels must return finite zero loss (no 0/0 NaN), and bf16 ref_logits must upcast to fp32."""
    logits = torch.randn(2, 4, 8, dtype=torch.float32, requires_grad=True)
    ref_logits_bf16 = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    all_masked = torch.full((2, 4), -100, dtype=torch.long)

    loss = asft_loss_func({"logits": logits}, all_masked, ref_logits_bf16, asft_alpha=0.1)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Normal labels with bf16 ref_logits must match fp32 ref_logits without dtype mismatch
    logits2 = torch.randn(2, 4, 8, dtype=torch.float32)
    labels = torch.tensor([[-100, 1, 2, 3], [-100, 4, 5, 6]], dtype=torch.long)
    loss_bf16 = asft_loss_func({"logits": logits2}, labels, ref_logits_bf16, asft_alpha=0.1)
    loss_fp32 = asft_loss_func({"logits": logits2}, labels, ref_logits_bf16.float(), asft_alpha=0.1)
    assert torch.isfinite(loss_bf16)
    assert loss_bf16.item() == pytest.approx(loss_fp32.item(), rel=1e-5)
