"""HyperConnection combine from inject logits, with the next grouped RMSNorm."""

import pytest
import torch

from sglang.kernels.ops.elementwise.hc_combine_logits import (
    hc_combine_logits,
    hc_combine_logits_supported,
)
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HC_COUNT = 4
_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=2e-3, atol=1e-3),
}


def _inputs(num_tokens: int, hidden_size: int, dtype: torch.dtype):
    torch.manual_seed(num_tokens)
    block = torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda")
    residual = torch.randn(
        num_tokens, HC_COUNT * hidden_size, dtype=dtype, device="cuda"
    )
    logits = torch.randn(num_tokens, HC_COUNT, device="cuda") * 4
    weight = torch.randn(HC_COUNT * hidden_size, dtype=dtype, device="cuda") * 0.1
    return block, residual, logits, weight


def _reference_combine(block, residual, logits):
    a = 2 * torch.sigmoid(logits.double() / HC_COUNT)
    r = residual.double().unflatten(-1, (HC_COUNT, block.shape[-1]))
    return (r + a.unsqueeze(-1) * block.double().unsqueeze(-2)).flatten(-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [1, 4, 33])
def test_combine_matches_reference(dtype, hidden_size, num_tokens):
    block, residual, logits, _ = _inputs(num_tokens, hidden_size, dtype)
    assert hc_combine_logits_supported(block, residual, hidden_size)
    combined, normalized = hc_combine_logits(block, residual, logits)
    assert normalized is None
    ref = _reference_combine(block, residual, logits)
    torch.testing.assert_close(combined.double(), ref, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 4])
def test_norm_is_the_separate_norm_of_the_combined_output(dtype, num_tokens):
    """The fused norm reads the rounded combine output, so it equals a separate
    grouped RMSNorm launch on it bit for bit."""
    hidden_size, eps = 2048, 1e-6
    block, residual, logits, weight = _inputs(num_tokens, hidden_size, dtype)
    combined, normalized = hc_combine_logits(block, residual, logits, weight, eps)
    only_combined, _ = hc_combine_logits(block, residual, logits)
    assert torch.equal(combined, only_combined)
    separate = grouped_gemma_rmsnorm(combined, weight, hidden_size, eps)
    assert torch.equal(normalized, separate)
