"""Small-batch routed MoE on Marlin-repacked block-FP8 experts, without the alignment
pass: split-K gate/up and SiLU-and-mul + down GEMMs that add fp32 partial sums into a
zeroed workspace, then one BF16 conversion that zeroes it again. Coverage: CUDA SM80+,
BF16 activations, gated SiLU experts in E4M3 packed by
prepare_moe_block_fp8_layer_for_marlin with block_n % 64 == 0, int32 top-k ids, fp32
top-k weights, at most 512 routes; sized for decode and speculative verify (a few
tokens)."""

from __future__ import annotations

import functools

import torch

from sglang.kernels.jit.utils import load_jit

# kTileN / kTileK / kMaxRoutes in marlin_moe_gemv_sm80.cuh.
_TILE_N = 64
_TILE_K = 16
MAX_ROUTES = 512


def gemv_scales(marlin_scales: torch.Tensor) -> torch.Tensor:
    """[E, K / group, N] Marlin block scales -> [E, K / group, N / 64]. The Marlin
    scale permutation stays inside 64-column chunks, so with block_n % 64 == 0 every
    chunk holds one value."""
    return marlin_scales[:, :, ::_TILE_N].contiguous()


def _config(k: int, group_k: int) -> tuple[int, int]:
    """(warps, K tiles per warp). Measured on A100 at the Qwen4-35B-A3B shapes
    (K = 2048 and K = 512); other shapes take the nearest config that divides."""
    tiles = 2 if (group_k // _TILE_K) % 2 == 0 else 1
    warps = 8 if k >= 1024 else 4
    while (k // _TILE_K) % (warps * tiles):
        warps //= 2
    return warps, tiles


@functools.cache
def _splitk_module(n: int, k: int, group_k: int, down: bool):
    warps, tiles = _config(k, group_k)
    fn = "run_down" if down else "run_gate_up"
    return load_jit(
        "marlin_moe_gemv_sm80",
        *(str(a) for a in (n, k, group_k, warps, tiles, down)),
        cuda_files=["gemm/marlin_moe/marlin_moe_gemv_sm80.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"marlin_moe_gemv_sm80::{fn}<{n}, {k}, {group_k}, {warps}, {tiles}>",
            )
        ],
    )


@functools.cache
def _convert_module():
    return load_jit(
        "marlin_moe_gemv_sm80_convert",
        cuda_files=["gemm/marlin_moe/marlin_moe_gemv_sm80.cuh"],
        cuda_wrappers=[("run", "marlin_moe_gemv_sm80::run_convert")],
    )


# One zeroed fp32 buffer per (length, device), kept across calls: the convert launch
# leaves it zeroed. A CUDA graph replays whole calls, so capture keeps the invariant.
_workspaces: dict[tuple[int, torch.device], torch.Tensor] = {}


def _workspace(length: int, device: torch.device) -> torch.Tensor:
    workspace = _workspaces.get((length, device))
    if workspace is None:
        workspace = torch.zeros(length, dtype=torch.float32, device=device)
        _workspaces[(length, device)] = workspace
    return workspace


def supports(
    *,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    routes: int,
) -> bool:
    """Whether fused_moe covers these experts and route count."""

    def fits(weight: torch.Tensor, scales: torch.Tensor) -> bool:
        n, k = weight.shape[2] // 4, weight.shape[1] * _TILE_K
        group_k = k // scales.shape[1]
        return n % _TILE_N == 0 and group_k % _TILE_K == 0 and k % group_k == 0

    return routes <= MAX_ROUTES and fits(w13, w13_scales) and fits(w2, w2_scales)


def fused_moe(
    x: torch.Tensor,
    *,
    w13: torch.Tensor,
    w13_scales: torch.Tensor,
    w2: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    """x [T, H] BF16, Marlin w13 [E, H / 16, 2I * 4] and w2 [E, I / 16, H * 4] with
    their gemv_scales, int32 topk_ids and fp32 topk_weights [T, top_k] -> out [T, H]
    BF16 = scale * sum over routes of weight * down(silu(gate) * up). out may alias x."""
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = tokens * top_k
    n13 = w13.shape[2] // 4
    inter = w2.shape[1] * _TILE_K
    workspace = _workspace(routes * n13 + tokens * hidden, x.device)
    gate_up = workspace[: routes * n13].view(routes, n13)
    down = workspace[routes * n13 :].view(tokens, hidden)
    ids = topk_ids.view(-1)
    _splitk_module(n13, hidden, hidden // w13_scales.shape[1], False).run(
        x, w13, w13_scales, ids, gate_up, top_k
    )
    _splitk_module(hidden, inter, inter // w2_scales.shape[1], True).run(
        gate_up, w2, w2_scales, ids, topk_weights.view(-1), down, top_k
    )
    _convert_module().run(workspace, out, scale)
    return out
