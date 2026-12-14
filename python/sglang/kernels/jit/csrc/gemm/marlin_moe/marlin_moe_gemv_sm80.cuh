// SPDX-License-Identifier: Apache-2.0
// Small-batch routed MoE GEMMs for SM80 on Marlin-repacked FP8 experts with block
// scales, reading the Marlin layout directly as marlin_moe_gemv.cuh does (a lane's
// words of a 16 (k) x 64 (n) tile are mma.m16n8k16 A fragments of the transposed
// tile), without clusters or PDL. Split-K: one CTA per (route, 64-column tile, K
// chunk), so every SM streams a similar share of the weights; the CTAs of an
// expert's first route compute every row routed to it and the other routes' CTAs
// exit. Partial sums go to a zeroed fp32 buffer with atomic adds; the convert launch
// zeroes it again.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::marlin_moe_gemv_sm80 {

constexpr int kTileN = 64;
constexpr int kTileK = 16;
// FP8: 16 x 64 bytes per tile, 8 words (two uint4) per lane.
constexpr int kTileVecs = kTileN * kTileK / 16;
// Routed rows per MMA pass: the n extent of mma.m16n8k16.
constexpr int kRows = 8;
constexpr int kMaxRoutes = 512;
// Row stride of the cross-warp reduction buffer; the +4 spreads the C fragment's
// 4 row pairs over distinct banks.
constexpr int kRedStride = kTileN + 4;

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BF16 pair of the bytes at bits 8-15 and 24-31 of q << shift, at 2^-120 of the
// e4m3 values; the scales carry the 2^120 (fp8_fused_exponent_bias_into_scales).
template <int kShift>
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 4 ? q >> (4 - kShift) : q << (kShift - 4)) & 0x07F007F0u;
  return sign | magnitude;
}

// A fragments of the 4 (n16 x k16) blocks of one lane's words; one scale per tile.
__device__ __forceinline__ void fragments(const uint4& lo, const uint4& hi, uint32_t scale2, uint32_t (&a)[4][4]) {
  const uint32_t q[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    a[w][0] = bf16x2_mul(e4m3_pair<8>(q[2 * w]), scale2);
    a[w][1] = bf16x2_mul(e4m3_pair<8>(q[2 * w + 1]), scale2);
    a[w][2] = bf16x2_mul(e4m3_pair<0>(q[2 * w]), scale2);
    a[w][3] = bf16x2_mul(e4m3_pair<0>(q[2 * w + 1]), scale2);
  }
}

// One CTA per (64-column tile, chunk of kWarps * kTilesPerWarp K tiles, route); warp
// w takes K slice w, with all its weight tiles in flight at once in registers.
// gate_up (!kDown): x is BF16 [tokens, kK]; acc [routes, kN] gets x @ W^T per route.
// down: x is the fp32 [routes, 2 * kK] gate|up sums; the B operand is silu(gate) * up,
// rounded to BF16 like act_and_mul, and acc [tokens, kN] gets the route-weighted sums.
template <int kN, int kK, int kGroupK, int kWarps, int kTilesPerWarp, bool kDown>
__global__ void __launch_bounds__(kWarps * 32) splitk_kernel(
    const void* __restrict__ x,
    const uint32_t* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scales,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ acc,
    int num_routes,
    int top_k) {
  constexpr int kNTiles = kN / kTileN;
  constexpr int kKTiles = kK / kTileK;
  constexpr int kGroupTiles = kGroupK / kTileK;
  constexpr int kChunk = kWarps * kTilesPerWarp;
  constexpr int kSplits = kKTiles / kChunk;
  constexpr int64_t kExpertVecs = static_cast<int64_t>(kKTiles) * kNTiles * kTileVecs;
  static_assert(kN % kTileN == 0 && kKTiles % kChunk == 0);
  // One block scale per warp.
  static_assert(kGroupK % kTileK == 0 && kGroupTiles % kTilesPerWarp == 0);

  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int g = lane / 4, t = lane % 4;
  const int n_tile = blockIdx.x / kSplits, split = blockIdx.x % kSplits;
  const int route = blockIdx.y;
  const int expert = __ldg(topk_ids + route);

  __shared__ int rows[kMaxRoutes];
  __shared__ float red[kWarps * kRows * kRedStride];
  __shared__ int first_rows[kWarps][kRows];

  // Every warp elects on its own, with no barrier before the weight loads. Leader
  // check first, one vote over the earlier routes: the CTAs of an expert's first
  // route compute every row routed to it, and the others exit before the row scan.
  unsigned earlier = 0;
  for (int base = 0; base < route; base += 32) {
    const int r = base + lane;
    earlier |= __ballot_sync(0xFFFFFFFFu, r < route && __ldg(topk_ids + r) == expert);
  }
  if (earlier != 0) return;
  // The expert's rows, starting with this route. Warp 0 lists all of them for passes
  // past the first; every warp keeps its first kRows for the first pass.
  int num_rows = 0;
  for (int base = route & ~31; base < num_routes; base += 32) {
    const int r = base + lane;
    const bool match = r >= route && r < num_routes && __ldg(topk_ids + r) == expert;
    const unsigned mask = __ballot_sync(0xFFFFFFFFu, match);
    const int slot = num_rows + __popc(mask & ((1u << lane) - 1));
    if (match && slot < kRows) first_rows[warp][slot] = r;
    if (warp == 0 && match) rows[slot] = r;
    num_rows += __popc(mask);
  }
  __syncwarp();
  // Lane l feeds B row l / 4; slots past the expert's rows repeat its first row.
  const int b_route = g < num_rows ? first_rows[warp][g] : route;

  const int k_first = split * kChunk + warp * kTilesPerWarp;
  const uint4* src = reinterpret_cast<const uint4*>(weight) + expert * kExpertVecs +
                     static_cast<int64_t>(k_first) * kNTiles * kTileVecs + n_tile * kTileVecs;
  // Lane l's words are uint4 2l and 2l + 1 of a tile: through L1, which serves the
  // second half of each sector the first load brought in. Measured faster than
  // staging the tiles in shared memory with coalesced cp.async.
  uint4 wv[kTilesPerWarp][2];
#pragma unroll
  for (int i = 0; i < kTilesPerWarp; ++i) {
    const uint4* tile = src + i * kNTiles * kTileVecs;
    wv[i][0] = __ldg(tile + 2 * lane);
    wv[i][1] = __ldg(tile + 2 * lane + 1);
  }
  const uint32_t s = __ldg(
      reinterpret_cast<const unsigned short*>(
          scales + (static_cast<int64_t>(expert) * (kK / kGroupK) + k_first / kGroupTiles) * kNTiles + n_tile));
  const uint32_t scale2 = s | (s << 16);

  uint32_t bx[kTilesPerWarp][2];
  auto load_b = [&](int row_route) {
#pragma unroll
    for (int i = 0; i < kTilesPerWarp; ++i) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k = (k_first + i) * kTileK + 8 * h + 2 * t;
        if constexpr (kDown) {
          // Written by the gate_up launch: not through the non-coherent path.
          const float* row = static_cast<const float*>(x) + static_cast<int64_t>(row_route) * 2 * kK + k;
          const float2 gate = __ldcg(reinterpret_cast<const float2*>(row));
          const float2 up = __ldcg(reinterpret_cast<const float2*>(row + kK));
          __nv_bfloat162 v = __floats2bfloat162_rn(
              device::activation::silu<true>(gate.x) * up.x, device::activation::silu<true>(gate.y) * up.y);
          bx[i][h] = *reinterpret_cast<uint32_t*>(&v);
        } else {
          const __nv_bfloat16* row =
              static_cast<const __nv_bfloat16*>(x) + static_cast<int64_t>(row_route / top_k) * kK + k;
          bx[i][h] = __ldg(reinterpret_cast<const uint32_t*>(row));
        }
      }
    }
  };
  load_b(b_route);
  // Passes past the first read the row list warp 0 wrote.
  if (num_rows > kRows) __syncthreads();

  for (int m0 = 0; m0 < num_rows; m0 += kRows) {
    if (m0 > 0) load_b(rows[m0 + g < num_rows ? m0 + g : m0]);
    float c[4][4] = {};
#pragma unroll
    for (int i = 0; i < kTilesPerWarp; ++i) {
      uint32_t a[4][4];
      fragments(wv[i][0], wv[i][1], scale2, a);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        mma(c[w], a[w], bx[i][0], bx[i][1]);
    }
    // C fragment (n16 x 8 rows): c0/c1 at n = g, rows 2t/2t+1; c2/c3 at n = g + 8.
    float* my_red = red + warp * kRows * kRedStride;
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        my_red[(2 * t + (i & 1)) * kRedStride + w * 16 + g + (i >= 2 ? 8 : 0)] = c[w][i];
    __syncthreads();
    const int used = min(num_rows - m0, kRows) * kTileN;
    for (int i = threadIdx.x; i < used; i += kWarps * 32) {
      const int row = i / kTileN, col = i % kTileN;
      float v = 0.0f;
#pragma unroll
      for (int wk = 0; wk < kWarps; ++wk)
        v += red[wk * kRows * kRedStride + row * kRedStride + col];
      const int r = rows[m0 + row];
      const int out_col = n_tile * kTileN + col;
      if constexpr (kDown) {
        atomicAdd(acc + static_cast<int64_t>(r / top_k) * kN + out_col, v * topk_weights[r]);
      } else {
        atomicAdd(acc + static_cast<int64_t>(r) * kN + out_col, v);
      }
    }
    __syncthreads();
  }
}

template <int kN, int kK, int kGroupK, int kWarps, int kTilesPerWarp, bool kDown>
void launch_splitk(
    const void* x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView topk_ids,
    const float* topk_weights,
    tvm::ffi::TensorView acc,
    int64_t routes,
    int64_t top_k) {
  using namespace host;
  RuntimeCheck(routes <= kMaxRoutes, "Marlin SM80 GEMV takes at most ", kMaxRoutes, " routes, got ", routes);
  RuntimeCheck(top_k >= 1 && routes % top_k == 0, "routes must be tokens * top_k");
  if (routes == 0) return;
  constexpr int kSplits = kK / kTileK / (kWarps * kTilesPerWarp);
  host::LaunchKernel(dim3(kN / kTileN * kSplits, static_cast<unsigned>(routes)), kWarps * 32, acc.device())(
      splitk_kernel<kN, kK, kGroupK, kWarps, kTilesPerWarp, kDown>,
      x,
      static_cast<const uint32_t*>(weight.data_ptr()),
      static_cast<const __nv_bfloat16*>(scales.data_ptr()),
      static_cast<const int32_t*>(topk_ids.data_ptr()),
      topk_weights,
      static_cast<float*>(acc.data_ptr()),
      static_cast<int>(routes),
      static_cast<int>(top_k));
}

// x [tokens, kK] BF16 -> acc [routes, kN] fp32 (zeroed by the caller).
template <int kN, int kK, int kGroupK, int kWarps, int kTilesPerWarp>
void run_gate_up(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView acc,
    int64_t top_k) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto X = SymbolicSize{"tokens"};
  auto R = SymbolicSize{"routes"};
  auto E = SymbolicSize{"num_experts"};
  TensorMatcher({X, kK}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({E, kK / kTileK, kN * 4}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({E, kK / kGroupK, kN / kTileN}).with_dtype<bf16_t>().with_device(device).verify(scales);
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({R, kN}).with_dtype<fp32_t>().with_device(device).verify(acc);
  RuntimeCheck(X.unwrap() * top_k == R.unwrap(), "routes must be tokens * top_k");
  launch_splitk<kN, kK, kGroupK, kWarps, kTilesPerWarp, false>(
      x.data_ptr(), weight, scales, topk_ids, nullptr, acc, R.unwrap(), top_k);
}

// gate|up sums [routes, 2 * kK] fp32 -> acc [tokens, kN] fp32 (zeroed by the caller).
template <int kN, int kK, int kGroupK, int kWarps, int kTilesPerWarp>
void run_down(
    tvm::ffi::TensorView gate_up,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView acc,
    int64_t top_k) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto T = SymbolicSize{"tokens"};
  auto R = SymbolicSize{"routes"};
  auto E = SymbolicSize{"num_experts"};
  TensorMatcher({R, 2 * kK}).with_dtype<fp32_t>().with_device(device).verify(gate_up);
  TensorMatcher({E, kK / kTileK, kN * 4}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({E, kK / kGroupK, kN / kTileN}).with_dtype<bf16_t>().with_device(device).verify(scales);
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({R}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
  TensorMatcher({T, kN}).with_dtype<fp32_t>().with_device(device).verify(acc);
  RuntimeCheck(T.unwrap() * top_k == R.unwrap(), "routes must be tokens * top_k");
  launch_splitk<kN, kK, kGroupK, kWarps, kTilesPerWarp, true>(
      gate_up.data_ptr(),
      weight,
      scales,
      topk_ids,
      static_cast<const float*>(topk_weights.data_ptr()),
      acc,
      R.unwrap(),
      top_k);
}

// out = BF16(acc * scale) for the down sums at the end of the workspace, 4 elements per
// thread, and the whole workspace back to zero for the next call's atomic adds: the
// caller keeps it, which measured ~10us cheaper per call than a torch.zeros. A separate
// launch measured ~3us cheaper than a last-CTA tail in the down kernel.
__global__ void
convert_kernel(float4* __restrict__ workspace, uint2* __restrict__ out, int n4, int first4, float scale) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  if (i >= first4) {
    const float4 v = workspace[i];
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z * scale, v.w * scale);
    out[i - first4] = make_uint2(*reinterpret_cast<uint32_t*>(&lo), *reinterpret_cast<uint32_t*>(&hi));
  }
  workspace[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// workspace [gate_up sums | tokens * hidden down sums] fp32 -> out [tokens, hidden] BF16.
void run_convert(tvm::ffi::TensorView workspace, tvm::ffi::TensorView out, double scale) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto L = SymbolicSize{"workspace"};
  auto T = SymbolicSize{"tokens"};
  auto N = SymbolicSize{"hidden"};
  TensorMatcher({L}).with_dtype<fp32_t>().with_device(device).verify(workspace);
  TensorMatcher({T, N}).with_dtype<bf16_t>().with_device(device).verify(out);
  const int64_t n = T.unwrap() * N.unwrap();
  const int64_t len = L.unwrap();
  RuntimeCheck(
      n % 4 == 0 && len % 4 == 0 && len >= n, "convert needs multiples of 4 elements and len >= tokens * hidden");
  if (len == 0) return;
  const int n4 = static_cast<int>(len / 4);
  constexpr int kThreads = 256;
  host::LaunchKernel((n4 + kThreads - 1) / kThreads, kThreads, workspace.device())(
      convert_kernel,
      static_cast<float4*>(workspace.data_ptr()),
      static_cast<uint2*>(out.data_ptr()),
      n4,
      static_cast<int>((len - n) / 4),
      static_cast<float>(scale));
}

}  // namespace sglang::marlin_moe_gemv_sm80
