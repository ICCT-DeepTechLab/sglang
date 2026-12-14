"""HyperConnection combine from inject logits a fused mix already computed, with the
next grouped Gemma RMSNorm of the result. Coverage: CUDA, BF16 or FP16, any row
count, a per-branch hidden size that is a multiple of 512."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)


@cache_once
def _jit_module(hidden_size: int, norm: bool, dtype: torch.dtype):
    args = make_cpp_args(hidden_size, norm, is_arch_support_pdl(), dtype)
    return load_jit(
        "hc_combine_logits",
        *args,
        cuda_files=["elementwise/hc_combine_logits.cuh"],
        cuda_wrappers=[("run", f"HcCombineLogitsKernel<{args}>::run")],
    )


def hc_combine_logits_supported(
    block_output: torch.Tensor, residual: torch.Tensor, hidden_size: int
) -> bool:
    return (
        block_output.is_cuda
        and block_output.dtype in (torch.bfloat16, torch.float16)
        and residual.dtype == block_output.dtype
        and block_output.dim() == 2
        and residual.dim() == 2
        and hidden_size % 512 == 0
        and residual.is_contiguous()
    )


def hc_combine_logits(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    logits: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """block_output [M, H], residual [M, HC * H], fp32 logits [M, HC] ->
    (residual + 2 * sigmoid(logits / HC) * block_output per branch, its grouped
    Gemma RMSNorm with norm_weight [HC * H], or None without norm_weight)."""
    hidden_size = block_output.shape[-1]
    block_output = block_output.contiguous()
    combined = torch.empty_like(residual)
    if norm_weight is None:
        _jit_module(hidden_size, False, residual.dtype).run(
            block_output, residual, logits, residual, combined, combined, eps
        )
        return combined, None
    normalized = torch.empty_like(residual)
    _jit_module(hidden_size, True, residual.dtype).run(
        block_output, residual, logits, norm_weight, combined, normalized, eps
    )
    return combined, normalized
