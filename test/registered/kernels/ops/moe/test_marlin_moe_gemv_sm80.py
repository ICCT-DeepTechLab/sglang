"""Small-batch split-K MoE on Marlin-packed block-FP8 experts against a dequantized
reference, through fused_marlin_moe's dispatch."""

from __future__ import annotations

import pytest
import torch
from sgl_kernel.scalar_type import scalar_types

from sglang.kernels.ops.moe import marlin_moe_gemv_sm80 as gemv
from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    prepare_moe_fp8_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="needs CUDA SM80+",
)

# Qwen4-35B-A3B expert shapes, 128x128 weight blocks; fewer experts than the model.
_EXPERTS, _HIDDEN, _INTER, _TOP_K, _BLOCK = 16, 2048, 512, 8, 128


@pytest.fixture(scope="module")
def experts():
    torch.manual_seed(0)

    def fp8(n, k):
        weight = (torch.randn(_EXPERTS, n, k, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        # Distinct scale per 128x128 block, so a misplaced scale shows up.
        scale = torch.rand(_EXPERTS, n // _BLOCK, k // _BLOCK, device="cuda") * 2e-2
        return weight, scale + 1e-3

    def dequant(weight, scale):
        scale = scale.repeat_interleave(_BLOCK, 1).repeat_interleave(_BLOCK, 2)
        return (weight.float() * scale).bfloat16().float()

    layer = torch.nn.Module()
    w13, s13 = fp8(2 * _INTER, _HIDDEN)
    w2, s2 = fp8(_HIDDEN, _INTER)
    reference = dequant(w13, s13), dequant(w2, s2)
    for name, value in (
        ("w13_weight", w13),
        ("w2_weight", w2),
        ("w13_weight_scale_inv", s13),
        ("w2_weight_scale_inv", s2),
    ):
        setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
    prepare_moe_fp8_layer_for_marlin(
        layer, weight_block_size=[_BLOCK, _BLOCK], scale_dtype=torch.bfloat16
    )
    layer.w13_gemv_scale = gemv.gemv_scales(layer.w13_weight_scale)
    layer.w2_gemv_scale = gemv.gemv_scales(layer.w2_weight_scale)
    return layer, reference


def _reference(x, ids, weights, w13, w2):
    out = torch.zeros(x.shape[0], _HIDDEN, device="cuda")
    for t in range(x.shape[0]):
        for j in range(_TOP_K):
            e = ids[t, j].item()
            h = (x[t].float() @ w13[e].T).bfloat16().float()
            act = (torch.nn.functional.silu(h[:_INTER]) * h[_INTER:]).bfloat16()
            out[t] += weights[t, j] * (act.float() @ w2[e].T)
    return out


def _moe(layer, x, ids, weights, gemv_scales, scale=None):
    return fused_marlin_moe(
        x,
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
        torch.empty(x.shape[0], _EXPERTS, device="cuda"),
        weights,
        ids,
        global_num_experts=_EXPERTS,
        num_bits=8,
        quant_type_id=scalar_types.float8_e4m3fn.id,
        routed_scaling_factor=scale,
        workspace=marlin_make_workspace(x.device, max_blocks_per_sm=4),
        w1_gemv_scale=layer.w13_gemv_scale if gemv_scales else None,
        w2_gemv_scale=layer.w2_gemv_scale if gemv_scales else None,
    )


@pytest.mark.parametrize("tokens", [1, 3, 64])
@pytest.mark.parametrize("duplicates", [False, True])
@pytest.mark.parametrize("scale", [None, 2.5])
def test_matches_reference(experts, monkeypatch, tokens, duplicates, scale):
    """Same result as the dequantized reference and as the Marlin GEMMs. 64 tokens
    over 16 experts put about 32 rows on each expert: several 8-row passes in one
    CTA. Duplicates repeat a token's first expert in zero-weight slots, as
    batch-aware routing pads them."""
    layer, (w13, w2) = experts
    gen = torch.Generator().manual_seed(tokens)
    x = torch.randn(tokens, _HIDDEN, generator=gen).bfloat16().cuda()
    ids = torch.stack(
        [torch.randperm(_EXPERTS, generator=gen)[:_TOP_K] for _ in range(tokens)]
    ).int()
    weights = torch.rand(tokens, _TOP_K, generator=gen)
    if duplicates:
        ids[:, 5:] = ids[:, :1]
        weights[:, 5:] = 0
    weights = (weights / weights.sum(-1, keepdim=True)).cuda()
    ids = ids.cuda()
    ref = _reference(x, ids, weights, w13, w2) * (scale or 1.0)
    calls = []
    fused_moe = gemv.fused_moe
    monkeypatch.setattr(
        gemv, "fused_moe", lambda *a, **kw: calls.append(1) or fused_moe(*a, **kw)
    )
    with envs.SGLANG_OPT_MARLIN_MOE_GEMV_MAX_TOKENS.override(64):
        out = _moe(layer, x, ids, weights, gemv_scales=True, scale=scale)
    marlin = _moe(layer, x, ids, weights, gemv_scales=False, scale=scale)
    assert calls == [1]
    # Marlin's own error is up to ~0.8% of max |ref| here (BF16 output and activations).
    tol = 1.5e-2 * ref.abs().max().item()
    assert (out.float() - ref).abs().max().item() < tol
    assert (out.float() - marlin.float()).abs().max().item() < tol


def test_repeated_calls_leave_the_workspace_zeroed(experts):
    """The workspace is kept across calls: every call must return it zeroed, or
    the next one adds to stale sums."""
    layer, _ = experts
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(3, _HIDDEN, generator=gen).bfloat16().cuda()
    ids = torch.stack(
        [torch.randperm(_EXPERTS, generator=gen)[:_TOP_K] for _ in range(3)]
    ).int()
    weights = torch.rand(3, _TOP_K, generator=gen).cuda()
    with envs.SGLANG_OPT_MARLIN_MOE_GEMV_MAX_TOKENS.override(64):
        first = _moe(layer, x, ids.cuda(), weights, gemv_scales=True)
        second = _moe(layer, x, ids.cuda(), weights, gemv_scales=True)
    # Atomic adds land in a different order on every run.
    tol = 2e-2 * first.float().abs().max().item()
    assert (first.float() - second.float()).abs().max().item() < tol
    assert gemv._workspaces
    assert not any(w.any().item() for w in gemv._workspaces.values())


def test_gemv_scales_cover_each_block(experts):
    """The compact scales are the Marlin scales of each 64-column chunk; the Marlin
    scale permutation must keep every chunk inside one weight block."""
    layer, _ = experts
    for marlin, compact in (
        (layer.w13_weight_scale, layer.w13_gemv_scale),
        (layer.w2_weight_scale, layer.w2_gemv_scale),
    ):
        chunks = marlin.view(*marlin.shape[:2], -1, 64)
        assert torch.equal(chunks, compact.unsqueeze(-1).expand_as(chunks))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
