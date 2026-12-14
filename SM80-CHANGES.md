# SM80 changes in detail

One section per commit on branch `qwen4-sm80`, in branch order: the problem,
the change, how it was measured, how to check it, and what it does not cover.
[SM80.md](SM80.md) is the short overview and install guide.

## Measurement setup

All numbers come from one machine unless a section says otherwise.

| Item | Value |
|---|---|
| GPU | NVIDIA A100 80GB PCIe, SM80, TP=1, nothing else on the GPU |
| Read bandwidth | 1831 GB/s measured, 94.4% of the 1940 GB/s spec ([`bench_bandwidth_ceiling.py`](benchmark/sm80/bench_bandwidth_ceiling.py)) |
| Model | `Qwen/Qwen4-35B-A3B-FP8`: 40 layers (30 linear attention, 10 full attention), 256 experts top-8, hidden 2048, block-FP8 routed experts, BF16 shared expert |
| Serving | NEXTN speculative decoding, 3 steps, 4 draft tokens, batch size 1, CUDA graphs, `--mem-fraction-static 0.88`, `--context-length 262144` |
| Kernel timings | CUDA graph replay; cold L2 where the section says so; minimum or median of repeated runs as stated |
| Server timings | 24 recorded requests from our service, replayed one at a time with each request's own sampling settings. The prompts are not published. |
| Accuracy | [sgl-eval](https://github.com/sgl-project/sgl-eval) 0.1.3, GSM8K, thinking off, temperature 0, top_p 0.95, 2048 max tokens |

**Read the server numbers as time per decode step.** The replay samples
unseeded, so accepted tokens per step, and with it tok/s, moves a few percent
between runs of the same build. Time per step is
`1000 * accept_length / decode_tok_per_s` and is stable to about 1%.

**Outputs are not bitwise reproducible.** The split-K MoE (commits 5 to 7)
and the HyperConnection mix (commit 8) add partial sums with atomics, so the
last bits change from run to run. Tests compare against references with
tolerances for that reason.

## End to end

| Build | tok/s | ms per decode step | tokens per step |
|---|---|---|---|
| commits 1-6 | 214.6 | 12.79 | 2.75 |
| commits 1-8 | 221.9 | 12.17 | 2.70 |
| commits 1-8 + 64k `--speculative-token-map` | 253.8 | 10.88 | 2.76 |

All 24 requests were faster in both steps: commits 7 and 8 save a median
0.60 ms per step (range 0.50 to 0.74), and with the token map 1.90 ms
(1.85 to 2.03). GSM8K on the last build: 97.0% over 200 examples (earlier
builds: 96%, 98%; all 1319 on commits 1-6: 96.4%).

## 1. Block-FP8 MoE through Marlin W8A16

**Problem.** Triton on SM80/SM86 has no `fp8e4nv`, so upstream's block-FP8
MoE path cannot run before SM89 and Qwen4-FP8 does not load.

**Change** (`layers/quantization/fp8.py`). Before SM89, with the default MoE
runner and dispatcher, block-FP8 experts pick the Marlin MoE runner and are
repacked by upstream's `prepare_moe_fp8_layer_for_marlin`. The PLE embedding
stays on the GPU unless commit 3 is present.

**Check.** GSM8K above; CPU unit tests in
`test/registered/unit/layers/quantization/test_fp8_moe_runner_ownership.py`.

**Upstream.** Sent as
[#57721](https://github.com/sgl-project/sglang/pull/57721), a reworked
version with review fixes (FP16 scales, SM80 floor, early shape check).

## 2. QSA: Triton packed decode without FlashAttention-2

**Problem.** The QSA sparse-attention decode uses the FA4 CuTe varlen kernel,
which needs SM90+, or FlashAttention-2 if installed. The SM80 image has
neither, so decode had no working kernel.

**Change** (`srt/layers/attention/qwen_sparse_attn_backend.py`). Before SM90
and without `flash_attn`, use the portable Triton packed decode that ROCm
already uses.

**Upstream.** Covered by
[#56815](https://github.com/sgl-project/sglang/pull/56815) (not ours); we
will not send a competing PR.

## 3. PLE offload: decode FP8 rows from bytes

**Problem.** The per-layer-embedding n-gram table is 19 GiB. Upstream can
keep it in pinned host memory, but the gather decodes FP8 in Triton, which
SM80 cannot.

**Change** (`srt/models/qwen4_exp.py`). The gather reads the e4m3 values as
bytes and rebuilds the fp32 bit pattern from sign, exponent and mantissa,
which is exact, so the table moves off the GPU: about 1.24M KV tokens fit
on one A100.

**Upstream.** Covered by
[#48759](https://github.com/sgl-project/sglang/pull/48759) (not ours).

## 4. QSA split-KV sparse decode

**Problem.** Verify and draft rows took the gather path: valid counts, a
prefix sum, a compact gather into scratch, then one CTA per (row, KV head)
over all 2051 selected keys. A 3-token verify ran on 6 CTAs.

**Change** (`kernels/ops/attention/qsa_sparse_decode.py`). A Triton kernel
reads KV pool slots through `req_to_token`, splits each row's keys over
CTAs (2 per SM) and combines FP32 partials in a second kernel. Same contract
as AITER FlyDSL on gfx950.

**Measured.** Qwen4 shapes (16 q / 2 kv heads, D 256, top-k 2051), cold L2,
whole path per layer:

| Rows | Before | After |
|---|---|---|
| 1 (draft) | 145 us | 11.5 us |
| 3 (verify, batch 1) | 156 us | 16.6 us |
| 6 | 185 us | 25.5 us |
| 24 | 294 us | 77.0 us |
| 72 (verify, batch 24) | 589 us | 197 us |

**Check.** `test/registered/kernels/ops/attention/qsa/test_qsa_splitkv_decode.py`.

**Upstream.** Overlaps #56815.

## 5. Split-K Marlin MoE for small batches

**Problem.** At 1 to 8 tokens the Marlin MoE call is mostly fixed overhead:
workspace fill, alignment pass, two GEMMs, activation, top-k sum.

**Change** (`kernels/jit/csrc/gemm/marlin_moe/marlin_moe_gemv_sm80.cuh`).
Reads the Marlin layout directly: a split-K gate/up GEMM, a split-K
SiLU-and-mul + down GEMM and one BF16 conversion. Each CTA covers one
(route, 64-column tile, K chunk), so the weight stream spreads over all SMs.
Taken for gated SiLU block-FP8 calls with at most
`SGLANG_OPT_MARLIN_MOE_GEMV_MAX_TOKENS` tokens (default 8, 0 disables).

**Measured.** Qwen4 MoE shapes, whole call through `fused_marlin_moe`,
uniform random routing:

| Tokens | Marlin | Split-K |
|---|---|---|
| 1 | 41.4 us | 26.7 us |
| 3 | 71.5 us | 58.7 us |
| 8 | 149.8 us | 135.0 us |
| 12 | 195.7 us | 196.7 us (break-even) |
| 24 | 311.7 us | 414.9 us (Marlin stays) |

Max error against a dequantized fp32 reference is at or below Marlin's.

**Check.** `test/registered/kernels/ops/moe/test_marlin_moe_gemv_sm80.py`.

**Limits.** The default of 8 is tuned on A100. SM86 cards have fewer SMs and
less bandwidth, so their break-even point may differ.

**Upstream.** Not sent yet; planned after #57721.

## 6. Cheaper leader election in the split-K kernel

**Problem.** Nsight Compute showed half of the executed instructions in the
route election, mostly in CTAs that learn at the end that another route owns
their expert.

**Change.** Non-leaders exit after one vote over the earlier routes; leaders
find their first rows through a per-warp shared-memory list.

**Measured.** Same process, interleaved CUDA graphs, outputs bit-identical:
1 token 27.0 -> 26.7 us, 3 tokens 59.3 -> 58.6 us (uniform routing) or
37.5 -> 35.8 us (about 12 experts shared), 8 tokens 138.6 -> 132.9 us.

**Upstream.** Goes with commit 5.

## 7. Split-K MoE keeps its workspace

**Problem.** A profile of a verify step showed a `torch.zeros` of the fp32
split-K workspace before every MoE call: a memset kernel plus launch gaps,
about 10 us per layer on the critical path, between the router and the
gate/up GEMM.

**Change** (`marlin_moe_gemv_sm80.cuh`, `kernels/ops/moe/marlin_moe_gemv_sm80.py`).
The workspace is cached per (length, device). The convert launch, which
already reads the down sums, writes zeros back over the whole buffer, so
the next call finds it clean.

**Measured.** From the profile only; the server gain is reported together
with commit 8 below.

**Check.** `test_repeated_calls_leave_the_workspace_zeroed` in the commit 5
test file: two calls in a row match within tolerance and every cached
workspace is zero afterwards.

**Limits.** One workspace per (length, device) and process. Two streams
calling the same MoE size concurrently would share it; sglang does not do
that today.

**Upstream.** Will be folded into the commit 5 PR.

## 8. HyperConnection combine on SM80

**Problem.** Upstream's fast paths for the HyperConnection residual are for
SM100 with hidden size 2560, or gfx950. Qwen4-35B (hidden 2048) on SM80
falls back to `hc_combine`, one CTA per token that re-reads the inject
weight (about 100 KB per CTA, 7.7 us), plus a separate grouped RMSNorm
(2.1 us), twice per layer.

**Change.**
- `kernels/ops/gemm/hc_mix.py`: the persistent Triton mix optionally
  computes `normed @ inject^T` as extra tiles of its down projection and
  returns those logits.
- `kernels/ops/elementwise/hc_combine_logits.py` (new JIT kernel, one CTA per
  (token, branch)): applies `2 * sigmoid(logits / hc_count)` and writes the
  combined residual and, optionally, the next layer's grouped Gemma RMSNorm.
- `srt/layers/hyperconnection.py`: uses the pair when the upstream fast
  paths do not apply, `hc_count` is a power of two up to 16 and hidden size
  is a multiple of 512.

**Measured.** [`bench_hc_stage.py`](benchmark/sm80/bench_hc_stage.py): 24
stages with cold weights, one CUDA graph, time per stage:

| Rows | Before | After |
|---|---|---|
| 1 | 23.20 us | 18.02 us |
| 4 | 23.13 us | 18.04 us |

The combined output equals the old path exactly; the fused norm equals a
separate norm launch bit for bit; relative L2 against an fp32 reference is
about 1.7e-3. With commit 7: 12.79 -> 12.17 ms per decode step (table above).

**Check.** `test/registered/kernels/ops/elementwise/test_hc_combine_logits.py`
and `test_fused_hc_mix_also_returns_the_inject_logits` in
`test/registered/kernels/ops/gemm/test_hc_mix.py`.

**Limits.** The new path turns on for any CUDA GPU without upstream's SM100
fast path, so Hopper takes it too, but it was measured on A100 only. The
server gain of commits 7 and 8 was measured together, not one at a time.

**Upstream.** Not sent; a possible standalone PR, since it only touches files
that exist upstream.

## Draft token map (no code change)

The draft LM head reads a 248k x 2048 BF16 matrix 4 times per step at 96% of
the measured bandwidth. Upstream's `--speculative-token-map` limits the draft
head to a list of frequent tokens; the full head still verifies, so outputs
keep the same distribution and only the accept length can change.

| Map size | ms per step | tokens per step |
|---|---|---|
| none | 12.79 | 2.82 |
| 16k | 11.12 | 2.77 |
| 32k | 11.25 | 2.71 |
| 64k | 11.47 | 2.83 |

(commits 1-6, one replay each; 32k's lower accept length is within run-to-run
noise.) We serve 64k. Our map holds the token ids seen in sample traffic
plus the lowest unseen ids as filler; build yours from your own traffic and
watch the accept length after deploying.

## Running the checks

On an SM80 GPU, inside the image from [SM80.md](SM80.md):

```bash
pytest test/registered/kernels/ops/moe/test_marlin_moe_gemv_sm80.py \
       test/registered/kernels/ops/attention/qsa/test_qsa_splitkv_decode.py \
       test/registered/kernels/ops/elementwise/test_hc_combine_logits.py \
       test/registered/kernels/ops/gemm/test_hc_mix.py
python benchmark/sm80/bench_hc_stage.py
python benchmark/sm80/bench_bandwidth_ceiling.py   # needs cupy
sgl-eval run gsm8k --base-url http://127.0.0.1:30000/v1 --num-examples 200 \
  --temperature 0 --top-p 0.95 --max-tokens 2048 \
  --chat-template-kwarg enable_thinking=false
```
