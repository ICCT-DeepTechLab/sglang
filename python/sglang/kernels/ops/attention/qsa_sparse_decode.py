"""QSA sparse decode straight from the KV pool, each row's top-k keys split across CTAs.

Contract (same as AITER's ``flydsl_qsa_sparse_decode`` on gfx950): every query row
is its own length-one sequence that attends to the pool slots
``req_to_token[row_req[row], indices[row, i]]`` for ``0 <= indices[row, i] < seq_lens[row]``;
other entries (``-1`` padding, out-of-range positions) are masked wherever they sit
in the row. A row with no valid entry outputs zeros.

Coverage: CUDA, BF16/FP16 Q; K/V in Q's dtype or FP8, cast without scales as the
QSA pool is written unscaled (E4M3 needs SM89+ in Triton, E5M2 runs everywhere);
head_dim a power of two in [16, 256]; GQA groups up to 64. FP4-compressed pools and
batch-invariant mode keep the gather + packed-decode path.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_BLOCK_N = 32
# Measured on A100 PCIe (Qwen4 shapes, 1-72 rows): 2 CTAs/SM, 4 warps, 3 stages beat
# 1 or 4 CTAs/SM, 8 warps and 16/64-key tiles; re-tune on other GPUs.
_TARGET_CTAS_PER_SM = 2
_NUM_WARPS = 4
_NUM_STAGES = 3
# The combine holds all splits of a 64-wide slice in registers ([128, 64] fp32).
_MAX_SPLITS = 128
_COMBINE_BLOCK_D = 64
_KV_DTYPES = (torch.bfloat16, torch.float16, torch.float8_e5m2)


@triton.jit
def _qsa_splitkv_partials(
    q,
    k,
    v,
    req_to_token,
    row_req,
    indices,
    seq_lens,
    out,
    part_max,
    part_sum,
    part_acc,
    scale_log2,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    so_m,
    so_h,
    r2t_stride,
    idx_stride,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    KEYS_PER_SPLIT: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    split = tl.program_id(0)
    row_group = tl.program_id(1)
    group = row_group % NUM_KV_HEADS
    row = (row_group // NUM_KV_HEADS).to(tl.int64)
    seq_len = tl.load(seq_lens + row)
    req = tl.load(row_req + row).to(tl.int64)

    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + row * idx_stride
    r2t_row = req_to_token + req * r2t_stride

    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    split_start = split * KEYS_PER_SPLIT
    for offset in range(0, KEYS_PER_SPLIT, BLOCK_N):
        cols = split_start + offset + offs_n
        positions = tl.load(idx_row + cols, mask=cols < topk, other=-1)
        valid = (positions >= 0) & (positions < seq_len)
        # 64-bit: slot * sk_n overflows int32 on a pool of a few M tokens.
        slots = tl.load(r2t_row + positions, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + slots[None, :] * sk_n + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + slots[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.dot(q_values, keys) * scale_log2
        scores = tl.where(valid[None, :], scores, -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        # A row with nothing valid yet keeps max -inf; exponentiate against 0 instead.
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.math.exp2(max_value - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max

    if NUM_SPLITS == 1:
        safe_sum = tl.where(normalizer > 0, normalizer, 1.0)
        tl.store(
            out + row * so_m + heads[:, None] * so_h + offs_d[None, :],
            accumulator / safe_sum[:, None],
            mask=head_mask[:, None],
        )
    else:
        # Partial (row, head, split) at ((row * H + head) * NUM_SPLITS + split).
        partial = (row * NUM_KV_HEADS * GROUP_SIZE + heads) * NUM_SPLITS + split
        tl.store(part_max + partial, max_value, mask=head_mask)
        tl.store(part_sum + partial, normalizer, mask=head_mask)
        tl.store(
            part_acc + partial[:, None] * HEAD_DIM + offs_d[None, :],
            accumulator,
            mask=head_mask[:, None],
        )


@triton.jit
def _qsa_splitkv_combine(
    part_max,
    part_sum,
    part_acc,
    out,
    so_m,
    so_h,
    NUM_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row_head = tl.program_id(0).to(tl.int64)
    row = row_head // NUM_Q_HEADS
    head = row_head % NUM_Q_HEADS
    base = row_head * NUM_SPLITS
    offs_s = tl.arange(0, SPLITS_POW2)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    in_range = offs_s < NUM_SPLITS
    # One pass: the three loads are independent, so they overlap.
    maxima = tl.load(part_max + base + offs_s, mask=in_range, other=-float("inf"))
    sums = tl.load(part_sum + base + offs_s, mask=in_range, other=0.0)
    acc = tl.load(
        part_acc + (base + offs_s)[:, None] * HEAD_DIM + offs_d[None, :],
        mask=in_range[:, None],
        other=0.0,
    )
    row_max = tl.max(maxima, 0)
    safe_max = tl.where(row_max == -float("inf"), 0.0, row_max)
    weights = tl.math.exp2(maxima - safe_max)
    row_sum = tl.sum(weights * sums, 0)
    total = tl.sum(acc * weights[:, None], 0)
    result = tl.where(row_sum > 0, total / row_sum, 0.0)
    tl.store(out + row * so_m + head * so_h + offs_d, result)


@functools.lru_cache(maxsize=8)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@functools.lru_cache(maxsize=8)
def _kv_dtypes(device_index: int) -> tuple[torch.dtype, ...]:
    if torch.cuda.get_device_capability(device_index) >= (8, 9):
        return _KV_DTYPES + (torch.float8_e4m3fn,)
    return _KV_DTYPES


def _device_index(device) -> int:
    device = torch.device(device)
    return device.index if device.index is not None else torch.cuda.current_device()


def _keys_per_split(topk: int, num_splits: int) -> int:
    tiles = triton.cdiv(topk, _BLOCK_N)
    return triton.cdiv(tiles, min(num_splits, _MAX_SPLITS)) * _BLOCK_N


def recommended_num_splits(
    batch: int, num_kv_heads: int, topk: int, device: torch.device
) -> int:
    """Splits per (row, KV head) for about ``_TARGET_CTAS_PER_SM`` CTAs per SM; a host
    function of shapes only, so a captured graph keeps its split count."""
    groups = max(1, batch * num_kv_heads)
    target = triton.cdiv(_TARGET_CTAS_PER_SM * _num_sms(_device_index(device)), groups)
    splits = max(1, min(triton.cdiv(topk, _BLOCK_N), target))
    return triton.cdiv(topk, _keys_per_split(topk, splits))


def workspace_partials(
    max_rows: int,
    num_q_heads: int,
    num_kv_heads: int,
    topk: int,
    device: torch.device,
) -> int:
    """Partials the largest batch up to ``max_rows`` needs at its recommended splits."""
    return max(
        (
            rows
            * num_q_heads
            * recommended_num_splits(rows, num_kv_heads, topk, device)
            for rows in range(1, max_rows + 1)
        ),
        default=0,
    )


def can_use_qsa_sparse_decode_splitkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> bool:
    if not (q.is_cuda and q.ndim == 3 and k.ndim == 3 and v.ndim == 3):
        return False
    head_dim = q.shape[2]
    num_q_heads, num_kv_heads = q.shape[1], k.shape[1]
    return (
        q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype in _kv_dtypes(_device_index(q.device))
        and v.dtype == k.dtype
        and k.shape[2] == head_dim
        and v.shape[1:] == k.shape[1:]
        and 16 <= head_dim <= 256
        and head_dim == triton.next_power_of_2(head_dim)
        and num_kv_heads > 0
        and num_q_heads % num_kv_heads == 0
        and num_q_heads // num_kv_heads <= 64
        and k.stride(2) == 1
        and v.stride(2) == 1
    )


def qsa_sparse_decode_splitkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    num_splits: Optional[int] = None,
    workspace: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Sparse GQA decode over KV-pool slots, split-KV with an FP32 combine.

    ``q`` [rows, Hq, D]; ``k``/``v`` [slots, Hkv, D] (the pool); ``req_to_token``
    [reqs, max_ctx] int32; ``row_req`` [rows]; ``indices`` [rows, topk] logical
    positions; ``seq_lens`` [rows]. ``workspace`` is (max, sum, acc) FP32 with at
    least ``rows * Hq * num_splits`` partials (``acc`` times D); ``None`` allocates.
    Returns [rows, Hq, D] in ``q``'s dtype.
    """
    assert can_use_qsa_sparse_decode_splitkv(q, k, v)
    assert q.stride(2) == 1 and indices.stride(1) == 1 and req_to_token.stride(1) == 1
    rows, num_q_heads, head_dim = q.shape
    assert indices.shape[0] == rows
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = indices.shape[1]
    out = torch.empty_like(q)
    if rows == 0:
        return out
    if num_splits is None:
        num_splits = recommended_num_splits(rows, num_kv_heads, topk, q.device)
    keys_per_split = _keys_per_split(topk, num_splits)
    num_splits = triton.cdiv(topk, keys_per_split)
    partials = rows * num_q_heads * num_splits
    if num_splits == 1:
        part_max = part_sum = part_acc = out
    else:
        if workspace is None or workspace[0].numel() < partials:
            workspace = (
                torch.empty(partials, dtype=torch.float32, device=q.device),
                torch.empty(partials, dtype=torch.float32, device=q.device),
                torch.empty(partials * head_dim, dtype=torch.float32, device=q.device),
            )
        part_max, part_sum, part_acc = workspace
    _qsa_splitkv_partials[(num_splits, rows * num_kv_heads)](
        q,
        k,
        v,
        req_to_token,
        row_req,
        indices,
        seq_lens,
        out,
        part_max,
        part_sum,
        part_acc,
        scale * _LOG2E,
        topk,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        out.stride(0),
        out.stride(1),
        req_to_token.stride(0),
        indices.stride(0),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=_BLOCK_N,
        HEAD_DIM=head_dim,
        KEYS_PER_SPLIT=keys_per_split,
        NUM_SPLITS=num_splits,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    if num_splits > 1:
        splits_pow2 = triton.next_power_of_2(num_splits)
        block_d = min(head_dim, _COMBINE_BLOCK_D)
        _qsa_splitkv_combine[(rows * num_q_heads, head_dim // block_d)](
            part_max,
            part_sum,
            part_acc,
            out,
            out.stride(0),
            out.stride(1),
            NUM_Q_HEADS=num_q_heads,
            NUM_SPLITS=num_splits,
            SPLITS_POW2=splits_pow2,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )
    return out
