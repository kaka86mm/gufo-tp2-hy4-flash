#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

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

}  // namespace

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
  const std::uint64_t total = static_cast<std::uint64_t>(n_tokens) * heads *
                              (kv_width + rot);
  const std::uint32_t threads = 256;
  absorb_q_kernel<<<(total + threads - 1) / threads, threads>>>(
      q_nope, q_pe, static_cast<const Q8Block*>(wk_b), n_tokens, heads, nope,
      kv_width, rot, out);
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
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * v_head_dim;
  const std::uint32_t threads = 256;
  apply_wv_kernel<<<(total + threads - 1) / threads, threads>>>(
      attn, static_cast<const Q8Block*>(wv_b), n_tokens, heads, kv_width,
      v_head_dim, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
