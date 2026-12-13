"""Triton split-KV QSA sparse decode, the SM80/SM86 path of
``QwenSparseAttnBackend._forward_paged_attention``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.qsa_sparse_decode import (
    qsa_sparse_decode_splitkv,
    recommended_num_splits,
    workspace_partials,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mem_cache_utils import routed

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_DIM = 256
# Qwen4-35B-A3B: 512 compressed blocks x ratio 4 + 3.
_TOPK = 2051
_MAX_CTX = 8192
_SCALE = _DIM**-0.5


def _make_inputs(rows, num_kv_heads=2, group=8, num_slots=1 << 16, seed=0):
    """Sorted valid prefixes of varying length; row 0 selects nothing, row 1 has a
    ``-1`` and an out-of-range position inside its prefix, the rest end in padding."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, num_kv_heads * group, _DIM, generator=gen, device="cuda")
    k = torch.randn(num_slots, num_kv_heads, _DIM, generator=gen, device="cuda")
    v = torch.randn(num_slots, num_kv_heads, _DIM, generator=gen, device="cuda")
    req_to_token = torch.randint(
        0, num_slots, (rows + 4, _MAX_CTX), generator=gen, device="cuda"
    ).int()
    row_req = torch.randperm(rows + 4, generator=gen, device="cuda")[:rows].int()
    seq_lens = torch.randint(
        _TOPK // 2, _MAX_CTX, (rows,), generator=gen, device="cuda", dtype=torch.int32
    )
    indices = torch.full((rows, _TOPK), -1, dtype=torch.int32, device="cuda")
    for r in range(rows):
        seq_len = int(seq_lens[r])
        count = (
            0 if r == 0 else min(seq_len, _TOPK if r == 2 else (r * 977) % _TOPK + 1)
        )
        picked = torch.randperm(seq_len, generator=gen, device="cuda")[:count]
        indices[r, :count] = picked.sort().values.int()
        if r == 1:
            indices[r, count // 3] = -1
            indices[r, count // 2] = seq_len
        elif count < _TOPK:
            indices[r, count] = seq_len
    return (
        q.bfloat16(),
        k.bfloat16(),
        v.bfloat16(),
        req_to_token,
        row_req,
        indices,
        seq_lens,
    )


def _reference(q, k, v, req_to_token, row_req, indices, seq_lens):
    group = q.shape[1] // k.shape[1]
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for r in range(q.shape[0]):
        positions = indices[r].long()
        positions = positions[(positions >= 0) & (positions < seq_lens[r])]
        if positions.numel() == 0:
            continue
        slots = req_to_token[row_req[r].long(), positions].long()
        keys = k[slots].float().repeat_interleave(group, dim=1)
        values = v[slots].float().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[r].float(), keys) * _SCALE
        out[r] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
    return out


@pytest.mark.parametrize("rows", [3, 72])
@pytest.mark.parametrize("num_splits", [None, 1, 7, 65])
def test_matches_reference(rows, num_splits):
    """Masking is per entry, wherever it sits in the row; a row with nothing valid
    outputs zeros; the result does not depend on the split count (1 skips the combine,
    65 leaves the last split with 3 keys)."""
    inputs = _make_inputs(rows)
    out = qsa_sparse_decode_splitkv(*inputs, _SCALE, num_splits=num_splits)
    assert out[0].abs().max().item() == 0
    torch.testing.assert_close(out.float(), _reference(*inputs), atol=2e-3, rtol=2e-2)


def test_workspace_covers_every_batch():
    """The backend sizes one workspace for all captured batches; a split policy that
    grows with the batch would make a captured graph write past it."""
    device = torch.device("cuda")
    capacity = workspace_partials(72, 16, 2, _TOPK, device)
    for rows in range(1, 73):
        assert rows * 16 * recommended_num_splits(rows, 2, _TOPK, device) <= capacity


def test_backend_dispatch_matches_gather_fallback(monkeypatch):
    """The backend hands the kernel the per-row requests and lengths the gather +
    packed-decode fallback uses."""
    from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_module

    q, k, v, req_to_token, row_req, indices, seq_lens = _make_inputs(6)
    backend = qsa_module.QwenSparseAttnBackend.__new__(qsa_module.QwenSparseAttnBackend)
    backend.token_to_kv_pool = routed(
        SimpleNamespace(
            get_key_buffer=lambda layer_id: k, get_value_buffer=lambda layer_id: v
        )
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.qsa_profile = None
    backend._cuda_graph_max_tokens = 0
    backend._fa2_scratch = {}
    backend._fused_decode_workspace = None
    metadata = SimpleNamespace(
        is_cuda_graph=False, sequence_lengths=seq_lens, row_req_pool_indices=row_req
    )
    monkeypatch.setattr(backend, "_resolve_metadata", lambda forward_batch: metadata)
    monkeypatch.setattr(qsa_module, "_resolve_trtllm_sparse_decode", lambda: None)
    monkeypatch.setattr(qsa_module, "_resolve_flydsl_sparse_decode", lambda: None)
    monkeypatch.setattr(qsa_module, "_no_fa4_sparse_decode", lambda: True)
    layer = SimpleNamespace(layer_id=0, scaling=_SCALE)
    # Per-row requests win over the batch's; poison the batch's to prove it.
    forward_batch = SimpleNamespace(req_pool_indices=torch.zeros_like(row_req))

    outputs = {}
    for enabled in (False, True):
        monkeypatch.setattr(qsa_module, "_use_splitkv_sparse_decode", lambda: enabled)
        outputs[enabled] = backend._forward_paged_attention(
            q, layer, forward_batch, indices
        )
    assert backend._fused_decode_workspace is not None, "split-KV path did not run"
    # Row 0 selects nothing and row 1 has holes the fallback's count-based packing
    # does not support; compare the rest.
    torch.testing.assert_close(
        outputs[True][2:].float(), outputs[False][2:].float(), atol=1e-2, rtol=1e-2
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
