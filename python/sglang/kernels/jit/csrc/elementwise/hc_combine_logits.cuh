// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct HcCombineLogitsParams {
  const void* block_output;  // [M, H]
  const void* residual;      // [M, HC * H]
  const float* logits;       // [M, HC], dot(normed_residual[m], inject_weight[c])
  const void* norm_weight;   // [HC * H], read only with kNorm
  void* combined;            // [M, HC * H]
  void* normalized;          // [M, HC * H], written only with kNorm
  uint32_t hc_count;
  float eps;
};

/**
 * \brief HyperConnection combine from precomputed inject logits, with the next
 * grouped Gemma RMSNorm of the result:
 *
 *   a[m, c] = 2 * sigmoid(logits[m, c] / HC)
 *   combined[m, c*H + i] = residual[m, c*H + i] + a[m, c] * block_output[m, i]
 *   normalized = grouped_gemma_rmsnorm(combined) over groups of H, on the rounded
 *   combined values, as a separate norm launch would read them.
 *
 * One CTA handles one (token, branch) chunk of H elements, 16 per thread.
 *
 * \tparam kHiddenSize Per-branch hidden size H. Must be a multiple of 512.
 * \tparam kNorm       Whether to write `normalized`.
 * \tparam kUsePDL     Whether to emit the PDL wait/trigger pair.
 * \tparam Float       Element type: bf16_t | fp16_t.
 */
template <int64_t kHiddenSize, bool kNorm, bool kUsePDL, typename Float>
__global__ __launch_bounds__(kHiddenSize / 16) void hc_combine_logits_kernel(
    const HcCombineLogitsParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kNumLoads = 2;
  constexpr uint32_t kVecLen = 4;
  constexpr auto kNumThreads = kHiddenSize / 16;
  constexpr auto kNumWarps = kNumThreads / kWarpThreads;

  const uint32_t bid = blockIdx.x;
  const uint32_t m = bid / params.hc_count;
  const uint32_t branch = bid % params.hc_count;
  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  __shared__ float smem[kWarpThreads];

  PDLWaitPrimary<kUsePDL>();

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(bid) * kHiddenSize);
  const auto out_ptr = pointer::offset<Float>(params.combined, static_cast<int64_t>(bid) * kHiddenSize);

  Storage r_vec[kNumLoads];
  Storage y_vec[kNumLoads];
  Storage w_vec[kNumLoads];
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
    r_vec[j] = gmem.load(r_ptr, j);
    y_vec[j] = gmem.load(y_ptr, j);
    if constexpr (kNorm) {
      w_vec[j] = gmem.load(pointer::offset<Float>(params.norm_weight, static_cast<int64_t>(branch) * kHiddenSize), j);
    }
  }
  const float a = 2.0f / (1.0f + math::exp(-params.logits[bid] / static_cast<float>(params.hc_count)));

  Storage out_vec[kNumLoads];
  float sum_of_squares = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNumLoads; ++j) {
#pragma unroll
    for (uint32_t i = 0; i < kVecLen; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[j][i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[j][i]);
      out_vec[j][i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
      const auto [x, y] = cast<fp32x2_t>(out_vec[j][i]);
      sum_of_squares += x * x + y * y;
    }
    gmem.store(out_ptr, out_vec[j], j);
  }

  if constexpr (kNorm) {
    sum_of_squares = warp::reduce_sum(sum_of_squares);
    float norm_factor;
    if constexpr (kNumWarps == 1) {
      norm_factor = math::rsqrt(sum_of_squares / kHiddenSize + params.eps);
    } else {
      const auto warp_id = threadIdx.x / kWarpThreads;
      smem[warp_id] = sum_of_squares;
      __syncthreads();
      if (warp_id == 0) {
        const auto tx = threadIdx.x;
        const auto local_sum = tx < kNumWarps ? smem[tx] : 0.0f;
        sum_of_squares = warp::reduce_sum(local_sum);
        smem[tx] = math::rsqrt(sum_of_squares / kHiddenSize + params.eps);
      }
      __syncthreads();
      norm_factor = smem[warp_id];
    }
    const auto n_ptr = pointer::offset<Float>(params.normalized, static_cast<int64_t>(bid) * kHiddenSize);
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      Storage n_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecLen; ++i) {
        const auto [ix, iy] = cast<fp32x2_t>(out_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[j][i]);
        n_vec[i] = cast<Float2>(fp32x2_t{ix * norm_factor * (1.0f + wx), iy * norm_factor * (1.0f + wy)});
      }
      gmem.store(n_ptr, n_vec, j);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHiddenSize, bool kNorm, bool kUsePDL, typename DType>
struct HcCombineLogitsKernel {
  static_assert(sizeof(DType) == 2, "HcCombineLogits only supports 2-byte dtypes");
  static_assert(kHiddenSize % 512 == 0, "kHiddenSize must be a multiple of 512");
  static constexpr auto kernel = hc_combine_logits_kernel<kHiddenSize, kNorm, kUsePDL, DType>;
  static constexpr auto kBlockSize = static_cast<uint32_t>(kHiddenSize / 16);

  /**
   * \brief Validate tensors and launch one CTA per (token, branch) chunk.
   * \param block_output [M, H]
   * \param residual     [M, HC * H]
   * \param logits       [M, HC] fp32
   * \param norm_weight  [HC * H]; ignored without kNorm
   * \param combined     [M, HC * H]
   * \param normalized   [M, HC * H]; ignored without kNorm
   * \param eps          RMSNorm epsilon
   */
  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto C = SymbolicSize{"hc_count"};
    auto R = SymbolicSize{"hc_hidden_size"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(device).verify(block_output);
    TensorMatcher({M, R}).with_dtype<DType>().with_device(device).verify(residual);
    TensorMatcher({M, C}).with_dtype<fp32_t>().with_device(device).verify(logits);
    TensorMatcher({M, R}).with_dtype<DType>().with_device(device).verify(combined);
    if constexpr (kNorm) {
      TensorMatcher({R}).with_dtype<DType>().with_device(device).verify(norm_weight);
      TensorMatcher({M, R}).with_dtype<DType>().with_device(device).verify(normalized);
    }
    CHECK_HOST(R.unwrap() == C.unwrap() * kHiddenSize) << "hc_combine_logits: residual width must be hc_count * H";

    const auto params = HcCombineLogitsParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .logits = static_cast<const float*>(logits.data_ptr()),
        .norm_weight = norm_weight.data_ptr(),
        .combined = combined.data_ptr(),
        .normalized = normalized.data_ptr(),
        .hc_count = static_cast<uint32_t>(C.unwrap()),
        .eps = eps,
    };
    const auto num_blocks = static_cast<uint32_t>(M.unwrap() * C.unwrap());
    if (num_blocks == 0) return;
    LaunchKernel(num_blocks, kBlockSize, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
