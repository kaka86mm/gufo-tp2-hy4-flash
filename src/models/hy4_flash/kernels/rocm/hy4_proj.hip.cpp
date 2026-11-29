#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

extern "C" int hy4_attn_proj_gemm(const float* x, const void* w_q8, float* out,
                                  std::uint32_t n_tokens, std::uint32_t heads,
                                  std::uint32_t cols, std::uint32_t kdim,
                                  std::uint32_t out_stride,
                                  hipStream_t stream);
extern "C" int hy4_attn_proj_gemm_tiled(const float* x, const void* w_q8,
                                        void* out, std::uint32_t n_tokens,
                                        std::uint32_t heads,
                                        std::uint32_t cols,
                                        std::uint32_t kdim,
                                        std::uint32_t out_stride,
                                        int out_half, hipStream_t stream);

namespace {

// hy4_absorb_q_f16 takes the tiled batched projection for prompt passes (64
// rows and up). It writes the absorbed query as F16 without a pass of its
// own, which is where it pays: its products take the same time as the
// 128x128 kernel's, both bound by the head-interleaved rows they read and
// write. HY4_ATTN_PROJ_GEMM=big turns it off.
bool ProjTiled(std::uint32_t n_tokens) {
  if (n_tokens < 64) return false;
  const char* mode = std::getenv("HY4_ATTN_PROJ_GEMM");
  return mode == nullptr || std::strcmp(mode, "big") != 0;
}

struct Q8Block {
  __half d;
  std::int8_t qs[32];
};

__device__ float Q8Dot(const std::int8_t* qs, float d, const float* x) {
  float sum = 0.0f;
  for (int i = 0; i < 32; ++i) {
    sum += static_cast<float>(qs[i]) * x[i];
  }
  return d * sum;
}

__device__ float Q8RowDot(const void* data, std::uint32_t cols,
                          const float* x) {
  const auto* blocks = static_cast<const Q8Block*>(data);
  const std::uint32_t nblocks = cols / 32;
  float sum = 0.0f;
  for (std::uint32_t b = 0; b < nblocks; ++b) {
    sum += Q8Dot(blocks[b].qs, __half2float(blocks[b].d), x + b * 32);
  }
  return sum;
}

// One warp per output row: lanes split the Q8 blocks of the row and the
// matching activation slices, then a warp reduction finishes the dot. The old
// kernel gave every thread a whole row, which is 32x less parallelism and
// uncoalesced weight reads.
__global__ void apply_wv_warp_kernel(const float* attn, const Q8Block* wv_b,
                                     std::uint32_t rows_total,
                                     std::uint32_t heads,
                                     std::uint32_t kv_width,
                                     std::uint32_t v_head_dim, float* out) {
  const std::uint32_t warps = blockDim.x >> 5;
  const std::uint32_t row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= rows_total) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t d = row % v_head_dim;
  const std::uint32_t rest = row / v_head_dim;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  const float* x = attn + static_cast<std::uint64_t>(t * heads + h) * kv_width;
  const Q8Block* wr =
      wv_b + static_cast<std::uint64_t>(h * v_head_dim + d) * (kv_width / 32);
  const std::uint32_t nblocks = kv_width / 32;
  float sum = 0.0f;
  for (std::uint32_t b = lane; b < nblocks; b += 32)
    sum += Q8Dot(wr[b].qs, __half2float(wr[b].d), x + b * 32);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_down_sync(0xffffffffffffffffULL, sum, off);
  if (lane == 0) out[row] = sum;
}

__global__ void absorb_q_warp_kernel(const float* q_nope, const float* q_pe,
                                     const Q8Block* wk_b,
                                     std::uint32_t rows_total,
                                     std::uint32_t heads, std::uint32_t nope,
                                     std::uint32_t kv_width, std::uint32_t rot,
                                     float* out) {
  const std::uint32_t width = kv_width + rot;
  const std::uint32_t warps = blockDim.x >> 5;
  const std::uint32_t row = blockIdx.x * warps + (threadIdx.x >> 5);
  if (row >= rows_total) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t d = row % width;
  const std::uint32_t rest = row / width;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  if (d >= kv_width) {
    if (lane == 0)
      out[row] = q_pe[static_cast<std::uint64_t>(t * heads + h) * rot +
                      (d - kv_width)];
    return;
  }
  const float* x = q_nope + static_cast<std::uint64_t>(t * heads + h) * nope;
  const Q8Block* wr =
      wk_b + static_cast<std::uint64_t>(h * kv_width + d) * (nope / 32);
  const std::uint32_t nblocks = nope / 32;
  float sum = 0.0f;
  for (std::uint32_t b = lane; b < nblocks; b += 32)
    sum += Q8Dot(wr[b].qs, __half2float(wr[b].d), x + b * 32);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sum += __shfl_down_sync(0xffffffffffffffffULL, sum, off);
  if (lane == 0) out[row] = sum;
}

// Copy the rotary half of the absorbed query in place ([t][h][kv_width..]).
__global__ void absorb_q_rope_tail_kernel(const float* q_pe, float* out,
                                          std::uint32_t total,
                                          std::uint32_t kv_width,
                                          std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint32_t rot = width - kv_width;
  const std::uint32_t d = i % rot;
  const std::uint32_t row = i / rot;
  out[static_cast<std::uint64_t>(row) * width + kv_width + d] =
      q_pe[static_cast<std::uint64_t>(row) * rot + d];
}

__global__ void absorb_q_kernel(const float* q_nope, const float* q_pe,
                                const Q8Block* wk_b, std::uint32_t n_tokens,
                                std::uint32_t heads, std::uint32_t nope,
                                std::uint32_t kv_width, std::uint32_t rot,
                                float* out) {
  const std::uint64_t total = static_cast<std::uint64_t>(n_tokens) * heads *
                              (kv_width + rot);
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t width = kv_width + rot;
  const std::uint32_t d = index % width;
  const std::uint32_t rest = index / width;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  if (d >= kv_width) {
    out[index] = q_pe[(static_cast<std::uint64_t>(t) * heads + h) * rot +
                      (d - kv_width)];
    return;
  }
  const float* x =
      q_nope + (static_cast<std::uint64_t>(t) * heads + h) * nope;
  const Q8Block* row =
      wk_b + (static_cast<std::uint64_t>(h) * kv_width + d) * (nope / 32);
  out[index] = Q8RowDot(row, nope, x);
}

__global__ void apply_wv_kernel(const float* attn, const Q8Block* wv_b,
                                std::uint32_t n_tokens, std::uint32_t heads,
                                std::uint32_t kv_width,
                                std::uint32_t v_head_dim, float* out) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * v_head_dim;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t d = index % v_head_dim;
  const std::uint32_t rest = index / v_head_dim;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  const float* x =
      attn + (static_cast<std::uint64_t>(t) * heads + h) * kv_width;
  const Q8Block* row =
      wv_b + (static_cast<std::uint64_t>(h) * v_head_dim + d) * (kv_width / 32);
  out[index] = Q8RowDot(row, kv_width, x);
}

// Copy the rotary half of the absorbed query in place ([t][h][kv_width..]),
// as F16 for the fused attention kernel.
__global__ void absorb_q_rope_tail_half_kernel(const float* q_pe,
                                               __half* out,
                                               std::uint32_t total,
                                               std::uint32_t kv_width,
                                               std::uint32_t width) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint32_t d = i % (width - kv_width);
  const std::uint32_t row = i / (width - kv_width);
  out[static_cast<std::uint64_t>(row) * width + kv_width + d] =
      __float2half(q_pe[static_cast<std::uint64_t>(row) * (width - kv_width) + d]);
}

}  // namespace

extern "C" int hy4_proj_gemm_tiled(std::uint32_t n_tokens) {
  return ProjTiled(n_tokens) ? 1 : 0;
}

extern "C" int hy4_absorb_q(const float* q_nope, const float* q_pe,
                            const void* wk_b, std::uint32_t n_tokens,
                            std::uint32_t heads, std::uint32_t nope,
                            std::uint32_t kv_width, std::uint32_t rot,
                            float* out) {
  if (q_nope == nullptr || q_pe == nullptr || wk_b == nullptr ||
      out == nullptr || n_tokens == 0 || heads == 0 || nope == 0 ||
      kv_width == 0 || nope % 32 != 0 || kv_width == 0 || rot == 0) {
    return 0;
  }
  const char* wmma_env = std::getenv("HY4_ATTN_WMMA");
  const bool use_gemm =
      n_tokens >= 4 && (wmma_env == nullptr || wmma_env[0] != '0');
  if (use_gemm) {
    if (!hy4_attn_proj_gemm(q_nope, wk_b, out, n_tokens, heads, kv_width, nope,
                            kv_width + rot, nullptr)) {
      return 0;
    }
    const std::uint32_t rows = n_tokens * heads;
    absorb_q_rope_tail_kernel<<<(rows * rot + 255) / 256, 256>>>(
        q_pe, out, rows * rot, kv_width, kv_width + rot);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const std::uint32_t rows_total = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(n_tokens) * heads * (kv_width + rot));
  constexpr std::uint32_t kWarps = 8;
  absorb_q_warp_kernel<<<(rows_total + kWarps - 1) / kWarps, 32 * kWarps>>>(
      q_nope, q_pe, static_cast<const Q8Block*>(wk_b), rows_total, heads, nope,
      kv_width, rot, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_absorb_q_f16(const float* q_nope, const float* q_pe,
                                const void* wk_b, std::uint32_t n_tokens,
                                std::uint32_t heads, std::uint32_t nope,
                                std::uint32_t kv_width, std::uint32_t rot,
                                void* out) {
  if (q_nope == nullptr || q_pe == nullptr || wk_b == nullptr ||
      out == nullptr || !ProjTiled(n_tokens)) {
    return 0;
  }
  if (!hy4_attn_proj_gemm_tiled(q_nope, wk_b, out, n_tokens, heads, kv_width,
                                nope, kv_width + rot, 1, nullptr)) {
    return 0;
  }
  const std::uint32_t rows = n_tokens * heads;
  absorb_q_rope_tail_half_kernel<<<(rows * rot + 255) / 256, 256>>>(
      q_pe, static_cast<__half*>(out), rows * rot, kv_width, kv_width + rot);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_apply_wv(const float* attn, const void* wv_b,
                            std::uint32_t n_tokens, std::uint32_t heads,
                            std::uint32_t kv_width,
                            std::uint32_t v_head_dim, float* out) {
  if (attn == nullptr || wv_b == nullptr || out == nullptr ||
      n_tokens == 0 || heads == 0 || kv_width == 0 || v_head_dim == 0 ||
      kv_width % 32 != 0) {
    return 0;
  }
  const char* wmma_env = std::getenv("HY4_ATTN_WMMA");
  if (n_tokens >= 4 && (wmma_env == nullptr || wmma_env[0] != '0')) {
    return hy4_attn_proj_gemm(attn, wv_b, out, n_tokens, heads, v_head_dim,
                              kv_width, v_head_dim, nullptr)
               ? 1
               : 0;
  }
  const std::uint32_t rows_total = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(n_tokens) * heads * v_head_dim);
  constexpr std::uint32_t kWarps = 8;
  apply_wv_warp_kernel<<<(rows_total + kWarps - 1) / kWarps, 32 * kWarps>>>(
      attn, static_cast<const Q8Block*>(wv_b), rows_total, heads, kv_width,
      v_head_dim, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_apply_wv_f16(const float* attn, const void* wv_b,
                                std::uint32_t n_tokens, std::uint32_t heads,
                                std::uint32_t kv_width,
                                std::uint32_t v_head_dim, void* out_f16) {
  if (attn == nullptr || wv_b == nullptr || out_f16 == nullptr ||
      n_tokens == 0 || heads == 0 || kv_width == 0 || v_head_dim == 0 ||
      kv_width % 32 != 0 || !ProjTiled(n_tokens)) {
    return 0;
  }
  const char* wmma_env = std::getenv("HY4_ATTN_WMMA");
  if (wmma_env != nullptr && wmma_env[0] == '0') {
    return 0;
  }
  return hy4_attn_proj_gemm_tiled(attn, wv_b, out_f16, n_tokens, heads,
                                  v_head_dim, kv_width, v_head_dim, 1, nullptr)
             ? 1
             : 0;
}
