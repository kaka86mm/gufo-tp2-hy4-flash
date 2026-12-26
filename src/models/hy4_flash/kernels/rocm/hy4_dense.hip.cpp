#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace {

struct Q8Block {
  __half d;
  std::int8_t qs[32];
};

__device__ float LoadWeight(const void* w, std::uint32_t type,
                            std::uint64_t index) {
  if (type == 0) {
    return static_cast<const float*>(w)[index];
  }
  if (type == 1) {
    return __half2float(static_cast<const __half*>(w)[index]);
  }
  if (type == 2) {
    return __bfloat162float(static_cast<const __hip_bfloat16*>(w)[index]);
  }
  const auto* blocks = static_cast<const Q8Block*>(w);
  const std::uint64_t block = index / 32;
  return __half2float(blocks[block].d) *
         static_cast<float>(blocks[block].qs[index % 32]);
}

__global__ void dense_matvec_kernel(const void* w, const float* x, float* out,
                                    std::uint32_t rows, std::uint32_t cols,
                                    std::uint32_t type) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < cols; ++i) {
    sum += LoadWeight(w, type, static_cast<std::uint64_t>(row) * cols + i) *
           x[i];
  }
  out[row] = sum;
}

__global__ void rms_norm_kernel(const float* x, const float* weight, float* out,
                                std::uint32_t rows, std::uint32_t cols,
                                float eps) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<std::uint64_t>(row) * cols;
  float* orow = out + static_cast<std::uint64_t>(row) * cols;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) sum += xr[i] * xr[i];
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    orow[i] = xr[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
  }
}

__global__ void embedding_kernel(const void* table, std::uint32_t type,
                                 std::int32_t token, std::uint32_t vocab,
                                 std::uint32_t hidden, std::uint32_t hc,
                                 float* out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  const std::int32_t tok = token >= 0 && static_cast<std::uint32_t>(token) < vocab
                               ? token
                               : 0;
  const float value =
      LoadWeight(table, type, static_cast<std::uint64_t>(tok) * hidden + i);
  for (std::uint32_t c = 0; c < hc; ++c) {
    out[static_cast<std::uint64_t>(c) * hidden + i] = value;
  }
}

__global__ void sigmoid_mul_kernel(float* x, const float* gate, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void add_rows_kernel(float* dst, const float* src, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

__global__ void swiglu_clamp_kernel(const float* gate, const float* up,
                                    float* out, std::uint32_t n,
                                    float limit) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float g = fminf(gate[i], limit);
  const float u = fmaxf(fminf(up[i], limit), -limit);
  out[i] = (g / (1.0f + expf(-g))) * u;
}

__global__ void q8_matvec_kernel(const Q8Block* w, const float* x, float* out,
                                 std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const std::uint32_t blocks = cols / 32;
  const Q8Block* r = w + static_cast<std::uint64_t>(row) * blocks;
  float sum = 0.0f;
  for (std::uint32_t b = 0; b < blocks; ++b) {
    const float d = __half2float(r[b].d);
    for (std::uint32_t i = 0; i < 32; ++i) {
      sum += d * static_cast<float>(r[b].qs[i]) * x[b * 32 + i];
    }
  }
  out[row] = sum;
}

__global__ void split_q_kernel(const float* q, float* nope, float* pe,
                               std::uint32_t n_tokens, std::uint32_t heads,
                               std::uint32_t key_dim, std::uint32_t nope_dim,
                               std::uint32_t rot) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * key_dim;
  if (index >= total) return;
  const std::uint32_t d = static_cast<std::uint32_t>(index % key_dim);
  const std::uint64_t head_index = index / key_dim;
  if (d < nope_dim) {
    nope[head_index * nope_dim + d] = q[index];
  } else {
    pe[head_index * rot + (d - nope_dim)] = q[index];
  }
}

__global__ void hc_head_gate_kernel(const float* mix, float scale,
                                    const float* base, std::uint32_t hc,
                                    float eps, float* out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hc) return;
  out[i] = 1.0f / (1.0f + expf(-(mix[i] * scale + base[i]))) + eps;
}

__global__ void hc_head_gate_batch_kernel(const float* mix, float scale,
                                          const float* base, std::uint32_t hc,
                                          float eps, float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  if (i >= hc) return;
  const std::size_t at = static_cast<std::size_t>(t) * hc + i;
  out[at] = 1.0f / (1.0f + expf(-(mix[at] * scale + base[i]))) + eps;
}

__global__ void add_bias_kernel(float* x, const float* bias, std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] += bias[i];
}

__global__ void engram_rows_norm_kernel(float* rows, const float* weight,
                                        const float* valid,
                                        std::uint32_t columns,
                                        std::uint32_t head_dim, float eps) {
  const std::uint32_t column = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (column >= columns) return;
  float* row = rows + static_cast<std::uint64_t>(column) * head_dim;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < head_dim; i += blockDim.x) {
    sum += row[i] * row[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  const float scale = valid != nullptr ? valid[column] : 1.0f;
  for (std::uint32_t i = tid; i < head_dim; i += blockDim.x) {
    row[i] = row[i] * norm * weight[column * head_dim + i] * scale;
  }
}

__global__ void moe_weighted_sum_kernel(const float* down,
                                        const float* weights, float* out,
                                        std::uint32_t n_tokens,
                                        std::uint32_t n_used,
                                        std::uint32_t latent) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<std::uint64_t>(n_tokens) * latent) return;
  const std::uint32_t token = static_cast<std::uint32_t>(index / latent);
  const std::uint32_t i = static_cast<std::uint32_t>(index % latent);
  float sum = 0.0f;
  for (std::uint32_t j = 0; j < n_used; ++j) {
    sum += down[(static_cast<std::uint64_t>(token) * n_used + j) * latent + i] *
           weights[static_cast<std::uint64_t>(token) * n_used + j];
  }
  out[index] = sum;
}

template <bool kFusedRsHalf>
__global__ __launch_bounds__(192, 5) void moe_wsum_16x1536_fast_kernel(
    const __half* __restrict__ down_f16, const float* __restrict__ weights,
    const __half* __restrict__ peer_f16, float* __restrict__ out_f32,
    __half* __restrict__ out_f16) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t col = threadIdx.x << 3;
  const float* w_tok = weights + static_cast<std::uint64_t>(token) * 16u;
  float w[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) w[j] = w_tok[j];

  const __half* base =
      down_f16 + static_cast<std::uint64_t>(token) * (16u * 1536u) + col;
  uint4 pk[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    pk[j] = *reinterpret_cast<const uint4*>(base + j * 1536u);
  }
  float sum[8] = {};
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const __half2* h2 = reinterpret_cast<const __half2*>(&pk[j]);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 fv = __half22float2(h2[p]);
      sum[2 * p] += fv.x * w[j];
      sum[2 * p + 1] += fv.y * w[j];
    }
  }
  if constexpr (kFusedRsHalf) {
    const uint4 pp = *reinterpret_cast<const uint4*>(
        peer_f16 + static_cast<std::uint64_t>(token) * 1536u + col);
    const __half2* ph2 = reinterpret_cast<const __half2*>(&pp);
    __half hout[8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 pv = __half22float2(ph2[p]);
      float v0 = sum[2 * p] + pv.x;
      float v1 = sum[2 * p + 1] + pv.y;
      asm volatile("" : "+v"(v0), "+v"(v1));
      hout[2 * p] = __float2half_rn(v0);
      hout[2 * p + 1] = __float2half_rn(v1);
    }
    *reinterpret_cast<uint4*>(out_f16 +
                              static_cast<std::uint64_t>(token) * 1536u + col) =
        *reinterpret_cast<const uint4*>(hout);
  } else {
    float* dst = out_f32 + static_cast<std::uint64_t>(token) * 1536u + col;
    *reinterpret_cast<float4*>(dst) = float4{sum[0], sum[1], sum[2], sum[3]};
    *reinterpret_cast<float4*>(dst + 4) =
        float4{sum[4], sum[5], sum[6], sum[7]};
  }
}

__global__ __launch_bounds__(256) void moe_weighted_sum_f16_vec8_kernel(
    const __half* __restrict__ down_f16, const float* __restrict__ weights,
    float* __restrict__ out, std::uint32_t n_tokens, std::uint32_t n_used,
    std::uint32_t latent) {
  const std::uint32_t vecs_per_tok = latent >> 3;
  const std::uint64_t vec_idx =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vec_idx >= static_cast<std::uint64_t>(n_tokens) * vecs_per_tok) return;
  const std::uint32_t token = static_cast<std::uint32_t>(vec_idx / vecs_per_tok);
  const std::uint32_t col = static_cast<std::uint32_t>(vec_idx % vecs_per_tok) << 3;
  const float* w_tok = weights + static_cast<std::uint64_t>(token) * n_used;
  const __half* base =
      down_f16 + static_cast<std::uint64_t>(token) * n_used * latent + col;
  float sum[8] = {};
  for (std::uint32_t j = 0; j < n_used; ++j) {
    const float w = w_tok[j];
    const uint4 packed =
        *reinterpret_cast<const uint4*>(base + static_cast<std::uint64_t>(j) * latent);
    const __half2* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float2 fv = __half22float2(h2[p]);
      sum[2 * p] += fv.x * w;
      sum[2 * p + 1] += fv.y * w;
    }
  }
  float* dst = out + static_cast<std::uint64_t>(token) * latent + col;
  *reinterpret_cast<float4*>(dst) = float4{sum[0], sum[1], sum[2], sum[3]};
  *reinterpret_cast<float4*>(dst + 4) = float4{sum[4], sum[5], sum[6], sum[7]};
}

}  // namespace

template <typename T>
__device__ __forceinline__ float ToFloatT(T value);
template <>
__device__ __forceinline__ float ToFloatT<float>(float value) { return value; }
template <>
__device__ __forceinline__ float ToFloatT<__half>(__half value) {
  return __half2float(value);
}
template <>
__device__ __forceinline__ float ToFloatT<__hip_bfloat16>(__hip_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__global__ void dense_matvec_coalesced_kernel(const T* __restrict__ w,
                                              const float* __restrict__ x,
                                              float* __restrict__ out,
                                              std::uint32_t rows,
                                              std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x;
  if (row >= rows) return;
  const T* wr = w + static_cast<std::uint64_t>(row) * cols;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x)
    sum += x[i] * ToFloatT<T>(wr[i]);
  __shared__ float shared[256];
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(stride))
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[row] = shared[0];
}

extern "C" int hy4_dense_matvec_coalesced(const void* w, std::uint32_t type,
                                          const float* x, float* out,
                                          std::uint32_t rows,
                                          std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 ||
      cols == 0 || type > 2) {
    return 0;
  }
  const std::uint32_t threads = 256;
  if (type == 0) {
    dense_matvec_coalesced_kernel<float><<<rows, threads>>>(
        static_cast<const float*>(w), x, out, rows, cols);
  } else if (type == 1) {
    dense_matvec_coalesced_kernel<__half><<<rows, threads>>>(
        static_cast<const __half*>(w), x, out, rows, cols);
  } else {
    dense_matvec_coalesced_kernel<__hip_bfloat16><<<rows, threads>>>(
        static_cast<const __hip_bfloat16*>(w), x, out, rows, cols);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Q8 blocks as the DFly drafter stores them: fp16 scale plus 32 int8 values.
struct Q8Block34 {
  __half d;
  std::int8_t qs[32];
};

// One block per assignment: out[a] = W[expert[a]] . x[src[a]]. The DFly MoE
// draft layer has three assignments per row over 128 experts; a launch per
// assignment costs more than the math, so the whole batch runs in one grid.
__global__ void moe_grouped_q8_gemv_kernel(const Q8Block34* w, const float* x,
                                           const std::uint32_t* src,
                                           const std::int32_t* expert,
                                           float* out,
                                           std::uint32_t out_rows,
                                           std::uint32_t cols,
                                           std::size_t expert_stride) {
  const std::uint32_t a = blockIdx.x;
  const Q8Block34* we = w + static_cast<std::size_t>(expert[a]) * expert_stride;
  const float* xe = x + static_cast<std::size_t>(src[a]) * cols;
  const std::uint32_t blocks = cols / 32;
  for (std::uint32_t r = threadIdx.x; r < out_rows; r += blockDim.x) {
    const Q8Block34* wr = we + static_cast<std::size_t>(r) * blocks;
    float acc = 0.0F;
    for (std::uint32_t b = 0; b < blocks; ++b) {
      const float d = __half2float(wr[b].d);
      const float* xb = xe + b * 32;
      #pragma unroll
      for (int i = 0; i < 32; ++i)
        acc += d * static_cast<float>(wr[b].qs[i]) * xb[i];
    }
    out[static_cast<std::size_t>(a) * out_rows + r] = acc;
  }
}

extern "C" int hy4_moe_grouped_q8_gemv(const void* w, const float* x,
                                       const std::uint32_t* src,
                                       const std::int32_t* expert, float* out,
                                       std::uint32_t rows,
                                       std::uint32_t out_rows,
                                       std::uint32_t cols,
                                       std::size_t expert_stride) {
  if (w == nullptr || x == nullptr || src == nullptr || expert == nullptr ||
      out == nullptr || rows == 0 || out_rows == 0 || cols == 0 ||
      cols % 32 != 0)
    return 0;
  moe_grouped_q8_gemv_kernel<<<rows, 128>>>(
      static_cast<const Q8Block34*>(w), x, src, expert, out, out_rows, cols,
      expert_stride);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dense_matvec(const void* w, std::uint32_t type,
                                const float* x, float* out, std::uint32_t rows,
                                std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 || cols == 0 ||
      type > 3) {
    return 0;
  }
  const std::uint32_t threads = 256;
  dense_matvec_kernel<<<(rows + threads - 1) / threads, threads>>>(
      w, x, out, rows, cols, type);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void rms_norm_strided_kernel(const float* x, const float* weight,
                                        float* out, std::uint32_t rows,
                                        std::uint32_t cols,
                                        std::uint32_t stride, float eps) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<std::uint64_t>(row) * stride;
  float* orow = out + static_cast<std::uint64_t>(row) * stride;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) sum += xr[i] * xr[i];
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) partial[tid] += partial[tid + s];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    orow[i] = xr[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
  }
}

extern "C" int hy4_rms_norm_strided(const float* x, const float* weight,
                                    float* out, std::uint32_t rows,
                                    std::uint32_t cols, std::uint32_t stride,
                                    float eps) {
  if (x == nullptr || out == nullptr || rows == 0 || cols == 0 ||
      stride < cols) {
    return 0;
  }
  rms_norm_strided_kernel<<<rows, 256>>>(x, weight, out, rows, cols, stride,
                                         eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void mul_add_kernel(float* x, const float* a, const float* b,
                               std::uint64_t count, std::uint64_t period) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) x[i] += a[i % period] * b[i % period];
}

extern "C" int hy4_mul_add(float* x, const float* a, const float* b,
                           std::uint64_t count, std::uint64_t period) {
  if (x == nullptr || a == nullptr || b == nullptr || count == 0 ||
      period == 0) {
    return 0;
  }
  mul_add_kernel<<<static_cast<unsigned>((count + 255) / 256), 256>>>(
      x, a, b, count, period);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_rms_norm(const float* x, const float* weight, float* out,
                            std::uint32_t rows, std::uint32_t cols, float eps,
                            void* stream) {
  if (x == nullptr || out == nullptr || rows == 0 || cols == 0) return 0;
  rms_norm_kernel<<<rows, 256, 0, static_cast<hipStream_t>(stream)>>>(
      x, weight, out, rows, cols, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Row-wise argmax for the vocab head: avoids a 483 KB device sync per
// speculative cycle.
__global__ void argmax_rows_kernel(const float* __restrict__ logits,
                                   std::uint32_t rows, std::uint32_t cols,
                                   std::int32_t* __restrict__ out) {
  const std::uint32_t row = blockIdx.x;
  if (row >= rows) return;
  const float* v = logits + static_cast<std::uint64_t>(row) * cols;
  __shared__ float s_val[256];
  __shared__ std::uint32_t s_idx[256];
  const std::uint32_t tid = threadIdx.x;
  float best = -INFINITY;
  std::uint32_t bi = 0;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    if (v[i] > best) {
      best = v[i];
      bi = i;
    }
  }
  s_val[tid] = best;
  s_idx[tid] = bi;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s && s_val[tid + s] > s_val[tid]) {
      s_val[tid] = s_val[tid + s];
      s_idx[tid] = s_idx[tid + s];
    }
    __syncthreads();
  }
  if (tid == 0) out[row] = static_cast<std::int32_t>(s_idx[0]);
}

__global__ void argmax_rows_val_kernel(const float* __restrict__ logits,
                                       std::uint32_t rows, std::uint32_t cols,
                                       std::int32_t* __restrict__ out_idx,
                                       float* __restrict__ out_val) {
  const std::uint32_t row = blockIdx.x;
  if (row >= rows) return;
  const float* v = logits + static_cast<std::uint64_t>(row) * cols;
  __shared__ float s_val[256];
  __shared__ std::uint32_t s_idx[256];
  const std::uint32_t tid = threadIdx.x;
  float best = -INFINITY;
  std::uint32_t bi = 0;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    if (v[i] > best) {
      best = v[i];
      bi = i;
    }
  }
  s_val[tid] = best;
  s_idx[tid] = bi;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      const float vr = s_val[tid + s];
      const float vl = s_val[tid];
      const std::uint32_t ir = s_idx[tid + s];
      const std::uint32_t il = s_idx[tid];
      if (vr > vl || (vr == vl && ir < il)) {
        s_val[tid] = vr;
        s_idx[tid] = ir;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_idx[row] = static_cast<std::int32_t>(s_idx[0]);
    out_val[row] = s_val[0];
  }
}

__global__ void argmax_stage_tp2_kernel(const std::int32_t* __restrict__ local_idx,
                                         const float* __restrict__ local_val,
                                         float* __restrict__ tp_buf,
                                         std::uint32_t rows,
                                         std::uint32_t rank) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= 4 * rows) return;
  const std::uint32_t r = i / (2 * rows);
  if (r != rank) {
    tp_buf[i] = 0.0f;
    return;
  }
  const std::uint32_t local = i % (2 * rows);
  if (local < rows) {
    tp_buf[i] = local_val[local];
  } else {
    tp_buf[i] = static_cast<float>(local_idx[local - rows]);
  }
}

__global__ void argmax_pick_tp2_kernel(const float* __restrict__ tp_buf,
                                        std::uint32_t rows,
                                        std::uint32_t local_rows,
                                        std::int32_t* __restrict__ out_idx) {
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  const float v0 = tp_buf[t];
  const std::int32_t i0 = static_cast<std::int32_t>(tp_buf[rows + t] + 0.5f);
  const float v1 = tp_buf[2 * rows + t];
  const std::int32_t i1 = static_cast<std::int32_t>(tp_buf[3 * rows + t] + 0.5f) +
                          static_cast<std::int32_t>(local_rows);
  out_idx[t] = (v1 > v0) ? i1 : i0;
}

__device__ __forceinline__ bool top2_tp2_better(float av, std::int32_t ai,
                                                float bv, std::int32_t bi) {
  if (bi < 0) return ai >= 0;
  if (ai < 0) return false;
  return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void top2_tp2_merge(
    float& v1, std::int32_t& i1, float& v2, std::int32_t& i2, float cv,
    std::int32_t ci) {
  if (ci < 0 || ci == i1) return;
  if (top2_tp2_better(cv, ci, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = cv;
    i1 = ci;
  } else if (ci != i2 && top2_tp2_better(cv, ci, v2, i2)) {
    v2 = cv;
    i2 = ci;
  }
}

__global__ void top2_pick_tp2_kernel(const float* __restrict__ tp_buf,
                                       std::uint32_t rows,
                                       std::uint32_t local_rows,
                                       std::int32_t* __restrict__ out_idx1,
                                       float* __restrict__ out_val1,
                                       std::int32_t* __restrict__ out_idx2,
                                       float* __restrict__ out_val2) {
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows) return;
  auto dec_idx = [](float f, std::int32_t off) -> std::int32_t {
    if (!(f >= 0.0f)) return -1;
    return static_cast<std::int32_t>(f + 0.5f) + off;
  };
  float v1 = -INFINITY;
  float v2 = -INFINITY;
  std::int32_t i1 = -1;
  std::int32_t i2 = -1;
  top2_tp2_merge(v1, i1, v2, i2, tp_buf[0u * rows + t],
                 dec_idx(tp_buf[1u * rows + t], 0));
  top2_tp2_merge(v1, i1, v2, i2, tp_buf[2u * rows + t],
                 dec_idx(tp_buf[3u * rows + t], 0));
  top2_tp2_merge(v1, i1, v2, i2, tp_buf[4u * rows + t],
                 dec_idx(tp_buf[5u * rows + t], static_cast<std::int32_t>(local_rows)));
  top2_tp2_merge(v1, i1, v2, i2, tp_buf[6u * rows + t],
                 dec_idx(tp_buf[7u * rows + t], static_cast<std::int32_t>(local_rows)));
  out_idx1[t] = i1;
  out_val1[t] = v1;
  out_idx2[t] = i2;
  out_val2[t] = v2;
}

extern "C" int hy4_argmax_rows(const float* logits, std::uint32_t rows,
                               std::uint32_t cols, std::int32_t* out) {
  if (logits == nullptr || out == nullptr || rows == 0 || cols == 0) return 0;
  argmax_rows_kernel<<<rows, 256>>>(logits, rows, cols, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_argmax_rows_val(const float* logits, std::uint32_t rows,
                                   std::uint32_t cols, std::int32_t* out_idx,
                                   float* out_val) {
  if (logits == nullptr || out_idx == nullptr || out_val == nullptr ||
      rows == 0 || cols == 0) {
    return 0;
  }
  argmax_rows_val_kernel<<<rows, 256>>>(logits, rows, cols, out_idx, out_val);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_argmax_stage_tp2(const std::int32_t* local_idx,
                                    const float* local_val, float* tp_buf,
                                    std::uint32_t rows, std::uint32_t rank) {
  if (local_idx == nullptr || local_val == nullptr || tp_buf == nullptr ||
      rows == 0 || rank > 1) {
    return 0;
  }
  const std::uint32_t total = 4 * rows;
  argmax_stage_tp2_kernel<<<(total + 63) / 64, 64>>>(local_idx, local_val,
                                                     tp_buf, rows, rank);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_argmax_pick_tp2(const float* tp_buf, std::uint32_t rows,
                                   std::uint32_t local_rows,
                                   std::int32_t* out_idx) {
  if (tp_buf == nullptr || out_idx == nullptr || rows == 0 || local_rows == 0) {
    return 0;
  }
  argmax_pick_tp2_kernel<<<(rows + 63) / 64, 64>>>(tp_buf, rows, local_rows,
                                                   out_idx);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_top2_pick_tp2(const float* tp_buf, std::uint32_t rows,
                                 std::uint32_t local_rows,
                                 std::int32_t* out_idx1, float* out_val1,
                                 std::int32_t* out_idx2, float* out_val2) {
  if (tp_buf == nullptr || out_idx1 == nullptr || out_val1 == nullptr ||
      out_idx2 == nullptr || out_val2 == nullptr || rows == 0 ||
      local_rows == 0) {
    return 0;
  }
  top2_pick_tp2_kernel<<<(rows + 63) / 64, 64>>>(
      tp_buf, rows, local_rows, out_idx1, out_val1, out_idx2, out_val2);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_embedding(const void* table, std::uint32_t type,
                             std::int32_t token, std::uint32_t vocab,
                             std::uint32_t hidden, std::uint32_t hc,
                             float* out) {
  if (table == nullptr || out == nullptr || hidden == 0 || hc == 0 ||
      type > 3) {
    return 0;
  }
  const std::uint32_t threads = 256;
  embedding_kernel<<<(hidden + threads - 1) / threads, threads>>>(
      table, type, token, vocab, hidden, hc, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sigmoid_mul(float* x, const float* gate, std::uint32_t n) {
  if (x == nullptr || gate == nullptr || n == 0) return 0;
  sigmoid_mul_kernel<<<(n + 255) / 256, 256>>>(x, gate, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_add_rows(float* dst, const float* src, std::uint32_t n) {
  if (dst == nullptr || src == nullptr || n == 0) return 0;
  add_rows_kernel<<<(n + 255) / 256, 256>>>(dst, src, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_swiglu_clamp(const float* gate, const float* up, float* out,
                                std::uint32_t n, float limit) {
  if (gate == nullptr || up == nullptr || out == nullptr || n == 0) return 0;
  swiglu_clamp_kernel<<<(n + 255) / 256, 256>>>(gate, up, out, n, limit);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_moe_weighted_sum(const float* down, const float* weights,
                                    float* out, std::uint32_t n_tokens,
                                    std::uint32_t n_used,
                                    std::uint32_t latent) {
  if (down == nullptr || weights == nullptr || out == nullptr ||
      n_tokens == 0 || n_used == 0 || latent == 0) {
    return 0;
  }
  const std::uint64_t n = static_cast<std::uint64_t>(n_tokens) * latent;
  moe_weighted_sum_kernel<<<(n + 255) / 256, 256>>>(down, weights, out,
                                                     n_tokens, n_used, latent);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_moe_weighted_sum_f16(const void* down_f16,
                                        const float* weights, float* out,
                                        std::uint32_t n_tokens,
                                        std::uint32_t n_used,
                                        std::uint32_t latent) {
  if (down_f16 == nullptr || weights == nullptr || out == nullptr ||
      n_tokens == 0 || n_used == 0 || latent == 0 || latent % 8 != 0) {
    return 0;
  }
  if (n_used == 16u && latent == 1536u &&
      (reinterpret_cast<std::uintptr_t>(down_f16) & 15u) == 0u &&
      (reinterpret_cast<std::uintptr_t>(out) & 15u) == 0u) {
    moe_wsum_16x1536_fast_kernel<false><<<n_tokens, 192>>>(
        static_cast<const __half*>(down_f16), weights, nullptr, out, nullptr);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const std::uint64_t n_vecs =
      static_cast<std::uint64_t>(n_tokens) * (latent >> 3);
  moe_weighted_sum_f16_vec8_kernel<<<(n_vecs + 255u) / 256u, 256>>>(
      static_cast<const __half*>(down_f16), weights, out, n_tokens, n_used,
      latent);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_moe_weighted_sum_rs_f16(const void* down_f16,
                                           const float* weights,
                                           const void* peer_f16, void* out_f16,
                                           std::uint32_t n_tokens,
                                           std::uint32_t n_used,
                                           std::uint32_t latent) {
  if (down_f16 == nullptr || weights == nullptr || peer_f16 == nullptr ||
      out_f16 == nullptr || n_tokens == 0u || n_used != 16u ||
      latent != 1536u ||
      (reinterpret_cast<std::uintptr_t>(down_f16) & 15u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(peer_f16) & 15u) != 0u ||
      (reinterpret_cast<std::uintptr_t>(out_f16) & 15u) != 0u) {
    return 0;
  }
  moe_wsum_16x1536_fast_kernel<true><<<n_tokens, 192>>>(
      static_cast<const __half*>(down_f16), weights,
      static_cast<const __half*>(peer_f16), nullptr,
      static_cast<__half*>(out_f16));
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_split_q(const float* q, float* nope, float* pe,
                           std::uint32_t n_tokens, std::uint32_t heads,
                           std::uint32_t key_dim, std::uint32_t nope_dim,
                           std::uint32_t rot) {
  if (q == nullptr || nope == nullptr || pe == nullptr || n_tokens == 0 ||
      heads == 0 || key_dim != nope_dim + rot) {
    return 0;
  }
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * key_dim;
  split_q_kernel<<<(total + 255) / 256, 256>>>(q, nope, pe, n_tokens, heads,
                                                key_dim, nope_dim, rot);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_head_gate(const float* mix, float scale,
                                const float* base, std::uint32_t hc, float eps,
                                float* out) {
  if (mix == nullptr || base == nullptr || out == nullptr || hc == 0) return 0;
  hc_head_gate_kernel<<<1, 32>>>(mix, scale, base, hc, eps, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_head_gate_batch(const float* mix, float scale,
                                      const float* base, std::uint32_t hc,
                                      float eps, std::uint32_t tokens,
                                      float* out) {
  if (mix == nullptr || base == nullptr || out == nullptr || hc == 0 ||
      tokens == 0) {
    return 0;
  }
  hc_head_gate_batch_kernel<<<tokens, 32>>>(mix, scale, base, hc, eps, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_add_bias(float* x, const float* bias, std::uint32_t n) {
  if (x == nullptr || bias == nullptr || n == 0) return 0;
  add_bias_kernel<<<(n + 255) / 256, 256>>>(x, bias, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_engram_rows_norm(float* rows, const float* weight,
                                    const float* valid, std::uint32_t columns,
                                    std::uint32_t head_dim, float eps) {
  if (rows == nullptr || weight == nullptr || columns == 0 || head_dim == 0) {
    return 0;
  }
  engram_rows_norm_kernel<<<columns, 256>>>(rows, weight, valid, columns,
                                            head_dim, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_q8_matvec(const void* w, const float* x, float* out,
                             std::uint32_t rows, std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 ||
      cols == 0 || cols % 32 != 0) {
    return 0;
  }
  q8_matvec_kernel<<<(rows + 255) / 256, 256>>>(
      static_cast<const Q8Block*>(w), x, out, rows, cols);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ void dense_matmul_kernel(const void* w, std::uint32_t type,
                                    const float* x, float* out,
                                    std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const std::uint32_t token = blockIdx.y;
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < cols; ++i) {
    sum += LoadWeight(w, type, static_cast<std::uint64_t>(row) * cols + i) *
           x[static_cast<std::uint64_t>(token) * cols + i];
  }
  out[static_cast<std::uint64_t>(token) * rows + row] = sum;
}

__global__ void embedding_batch_kernel(const void* table, std::uint32_t type,
                                       const std::int32_t* tokens,
                                       std::uint32_t n_tokens,
                                       std::uint32_t vocab,
                                       std::uint32_t hidden,
                                       std::uint32_t hc, float* out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  const std::uint32_t token_index = blockIdx.y;
  const std::int32_t token = tokens[token_index];
  const std::int32_t tok =
      token >= 0 && static_cast<std::uint32_t>(token) < vocab ? token : 0;
  const float value =
      LoadWeight(table, type, static_cast<std::uint64_t>(tok) * hidden + i);
  for (std::uint32_t c = 0; c < hc; ++c) {
    out[(static_cast<std::uint64_t>(token_index) * hc + c) * hidden + i] =
        value;
  }
}

__global__ void hc_mix_batch_kernel(const float* mixes, const float* scale,
                                    const float* base, std::uint32_t hc,
                                    float magnitude, float eps, float* pre,
                                    float* post) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t c = threadIdx.x;
  if (c >= hc) return;
  const std::uint64_t mix_base = static_cast<std::uint64_t>(t) * 2 * hc;
  const float pre_logit = mixes[mix_base + c] * scale[0] + base[c];
  const float post_logit =
      mixes[mix_base + hc + c] * scale[1] + base[hc + c];
  pre[static_cast<std::uint64_t>(t) * hc + c] =
      1.0f / (1.0f + expf(-pre_logit)) + eps;
  post[static_cast<std::uint64_t>(t) * hc + c] =
      magnitude / (1.0f + expf(-post_logit)) + eps;
}

__global__ void hc_reduce_batch_kernel(const float* x, const float* weights,
                                       std::uint32_t hc, std::uint32_t hidden,
                                       float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i4 = blockIdx.y * blockDim.x + threadIdx.x;
  const std::uint32_t i = i4 * 4;
  if (i >= hidden) return;
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (std::uint32_t c = 0; c < hc; ++c) {
    const float4 v = *reinterpret_cast<const float4*>(
        x + (static_cast<std::uint64_t>(t) * hc + c) * hidden + i);
    const float w = weights[static_cast<std::uint64_t>(t) * hc + c];
    sum.x += v.x * w;
    sum.y += v.y * w;
    sum.z += v.z * w;
    sum.w += v.w * w;
  }
  *reinterpret_cast<float4*>(out + static_cast<std::uint64_t>(t) * hidden +
                             i) = sum;
}

__global__ void hc_post_batch_kernel(const float* residual,
                                     const float* block, const float* post,
                                     std::uint32_t hc, std::uint32_t hidden,
                                     float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t c = blockIdx.y;
  const std::uint32_t i4 = blockIdx.z * blockDim.x + threadIdx.x;
  const std::uint32_t i = i4 * 4;
  if (i >= hidden) return;
  const std::uint64_t off =
      (static_cast<std::uint64_t>(t) * hc + c) * hidden + i;
  const float4 r = *reinterpret_cast<const float4*>(residual + off);
  const float4 b = *reinterpret_cast<const float4*>(
      block + static_cast<std::uint64_t>(t) * hidden + i);
  const float p = post[static_cast<std::uint64_t>(t) * hc + c];
  *reinterpret_cast<float4*>(out + off) = make_float4(
      r.x + p * b.x, r.y + p * b.y, r.z + p * b.z, r.w + p * b.w);
}

__global__ void add_bias_batch_kernel(float* x, const float* bias,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.y) * n + i;
  x[index] += bias[i];
}

__global__ void engram_rows_norm_batch_kernel(
    float* rows, const float* weight, const float* valid,
    std::uint32_t columns, std::uint32_t head_dim, float eps) {
  const std::uint32_t row_index = blockIdx.x;
  const std::uint32_t col = row_index % columns;
  const std::uint32_t tid = threadIdx.x;
  float* row = rows + static_cast<std::uint64_t>(row_index) * head_dim;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < head_dim; i += blockDim.x) {
    sum += row[i] * row[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(head_dim) + eps);
  const float scale = valid != nullptr ? valid[row_index] : 1.0f;
  for (std::uint32_t i = tid; i < head_dim; i += blockDim.x) {
    row[i] = row[i] * norm * weight[col * head_dim + i] * scale;
  }
}

}  // namespace

// One warp per output row, T accumulators per lane: each weight element is
// read once and reused for every token in the chunk. The scalar
// dense_matmul_kernel read the whole row T times (and uncoalesced), which was
// 48% of prefill GPU time.
template <typename T, int kTokens>
__launch_bounds__(256, 1) __global__ void dense_matmul_warp_kernel(
    const T* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t tokens,
    std::uint32_t cols) {
  const std::uint32_t warps = blockDim.x / 32;
  const std::uint32_t row = blockIdx.x * warps + threadIdx.x / 32;
  if (row >= rows) return;
  const std::uint32_t lane = threadIdx.x % 32;
  const T* wr = w + static_cast<std::uint64_t>(row) * cols;
  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) acc[t] = 0.0F;
  const std::uint32_t tn = tokens < kTokens ? tokens : kTokens;
  for (std::uint32_t i = lane; i < cols; i += 32) {
    const float wv = static_cast<float>(wr[i]);
    // kTokens is the dispatch-time token count, so acc[] stays in registers;
    // a runtime bound here spills it to local memory.
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (static_cast<std::uint32_t>(t) < tn)
        acc[t] += wv * x[static_cast<std::uint64_t>(t) * cols + i];
    }
  }
#pragma unroll
  for (int t = 0; t < kTokens; ++t) {
    if (static_cast<std::uint32_t>(t) >= tn) break;
    float v = acc[t];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_down_sync(0xffffffffffffffffULL, v, off);
    if (lane == 0) out[static_cast<std::uint64_t>(t) * rows + row] = v;
  }
}

// One block per output row: 256 threads stride over the columns and reduce
// per token in shared memory. Beats the warp-per-row variant for the small
// F32 projections (hc_fn 8x12288 ran on a single block otherwise).
template <typename T, int kTokens>
__launch_bounds__(256, 1) __global__ void dense_matmul_block_kernel(
    const T* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t tokens,
    std::uint32_t cols) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const T* wr = w + static_cast<std::uint64_t>(row) * cols;
  __shared__ float red[kTokens][256];
  // Token tiles of kTokens: the weight row is read once and reused for every
  // token of the chunk, so wide prefill chunks cost the same weight traffic
  // as narrow ones.
  for (std::uint32_t t0 = 0; t0 < tokens; t0 += kTokens) {
    const std::uint32_t tn =
        tokens - t0 < kTokens ? tokens - t0 : kTokens;
    float acc[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) acc[t] = 0.0F;
    for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
      const float wv = static_cast<float>(wr[i]);
#pragma unroll
      for (int t = 0; t < kTokens; ++t) {
        if (static_cast<std::uint32_t>(t) < tn)
          acc[t] += wv * x[static_cast<std::uint64_t>(t0 + t) * cols + i];
      }
    }
#pragma unroll
    for (int t = 0; t < kTokens; ++t) red[t][tid] = acc[t];
    __syncthreads();
    if (tid < tn) {
      float v = 0.0F;
      for (std::uint32_t i = 0; i < blockDim.x; ++i) v += red[tid][i];
      out[static_cast<std::uint64_t>(t0 + tid) * rows + row] = v;
    }
    __syncthreads();
  }
}

template <typename T>
static void LaunchDenseMatmulWarp(const void* w, const float* x, float* out,
                                  std::uint32_t rows, std::uint32_t tokens,
                                  std::uint32_t cols) {
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  const auto* wt = static_cast<const T*>(w);
#define HY4_CASE(N)                                                     \
  case N:                                                               \
    dense_matmul_warp_kernel<T, N><<<blocks, 32 * kWarpsPerBlock>>>(    \
        wt, x, out, rows, tokens, cols);                                \
    break;
  switch (tokens) {
    HY4_CASE(1) HY4_CASE(2) HY4_CASE(3) HY4_CASE(4)
    HY4_CASE(5) HY4_CASE(6) HY4_CASE(7) HY4_CASE(8)
    HY4_CASE(9) HY4_CASE(10) HY4_CASE(11) HY4_CASE(12)
    HY4_CASE(13) HY4_CASE(14) HY4_CASE(15) HY4_CASE(16)
    default:
      if (tokens <= 32) {
        dense_matmul_warp_kernel<T, 32><<<blocks, 32 * kWarpsPerBlock>>>(
            wt, x, out, rows, tokens, cols);
      } else if (tokens <= 64) {
        dense_matmul_warp_kernel<T, 64><<<blocks, 32 * kWarpsPerBlock>>>(
            wt, x, out, rows, tokens, cols);
      } else if (tokens <= 128) {
        dense_matmul_warp_kernel<T, 128><<<blocks, 32 * kWarpsPerBlock>>>(
            wt, x, out, rows, tokens, cols);
      } else {
        dense_matmul_warp_kernel<T, 256><<<blocks, 32 * kWarpsPerBlock>>>(
            wt, x, out, rows, tokens, cols);
      }
      break;
  }
#undef HY4_CASE
}

extern "C" int hy4_dense_matmul_coalesced(const void* w, std::uint32_t type,
                                          const float* x, float* out,
                                          std::uint32_t rows,
                                          std::uint32_t tokens,
                                          std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 ||
      tokens == 0 || cols == 0 || type > 2) {
    return 0;
  }
#define HY4_LAUNCH(T)                                                      \
  do {                                                                    \
    if (rows <= 4096) {                                                   \
      const std::uint32_t tn = 16;                                        \
      switch (tn) {                                                       \
        case 1: dense_matmul_block_kernel<T, 1><<<rows, 256>>>(           \
                    static_cast<const T*>(w), x, out, rows, tokens, cols);\
                break;                                                    \
        case 2: dense_matmul_block_kernel<T, 2><<<rows, 256>>>(           \
                    static_cast<const T*>(w), x, out, rows, tokens, cols);\
                break;                                                    \
        case 4: dense_matmul_block_kernel<T, 4><<<rows, 256>>>(           \
                    static_cast<const T*>(w), x, out, rows, tokens, cols);\
                break;                                                    \
        case 8: dense_matmul_block_kernel<T, 8><<<rows, 256>>>(           \
                    static_cast<const T*>(w), x, out, rows, tokens, cols);\
                break;                                                    \
        default: dense_matmul_block_kernel<T, 16><<<rows, 256>>>(         \
                    static_cast<const T*>(w), x, out, rows, tokens, cols);\
                break;                                                    \
      }                                                                   \
    } else {                                                              \
      LaunchDenseMatmulWarp<T>(w, x, out, rows, tokens, cols);            \
    }                                                                     \
  } while (0)
  if (type == 0) {
    HY4_LAUNCH(float);
  } else if (type == 1) {
    HY4_LAUNCH(__half);
  } else {
    HY4_LAUNCH(__hip_bfloat16);
  }
#undef HY4_LAUNCH
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ __launch_bounds__(256) void dense_matmul_f32_row1_kernel(
    const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t m = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t k4 = cols / 4u;
  const float4* w4 =
      reinterpret_cast<const float4*>(w + static_cast<std::uint64_t>(m) * cols);
  const float4* x4 =
      reinterpret_cast<const float4*>(x + static_cast<std::uint64_t>(t) * cols);
  float sum = 0.0F;
  for (std::uint32_t i = tid; i < k4; i += 256u) {
    const float4 a = w4[i];
    const float4 b = x4[i];
    sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffffffffffULL, sum, off);
  }
  __shared__ float sw[8];
  if ((tid & 31u) == 0u) sw[tid >> 5] = sum;
  __syncthreads();
  if (tid < 32u) {
    float v = (tid < 8u) ? sw[tid] : 0.0F;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffffffffffULL, v, off);
    }
    if (tid == 0u) out[static_cast<std::uint64_t>(t) * rows + m] = v;
  }
}

__global__ __launch_bounds__(256) void dense_matmul_f32_row4_kernel(
    const float* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t cols) {
  const std::uint32_t m0 = blockIdx.x * 4u;
  const std::uint32_t valid = min(4u, rows - m0);
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t k4 = cols / 4u;
  const float4* x4 =
      reinterpret_cast<const float4*>(x + static_cast<std::uint64_t>(t) * cols);
  const float4* w0 = reinterpret_cast<const float4*>(
      w + static_cast<std::uint64_t>(m0) * cols);
  const float4* w1 = reinterpret_cast<const float4*>(
      w + static_cast<std::uint64_t>(valid > 1u ? m0 + 1u : m0) * cols);
  const float4* w2 = reinterpret_cast<const float4*>(
      w + static_cast<std::uint64_t>(valid > 2u ? m0 + 2u : m0) * cols);
  const float4* w3 = reinterpret_cast<const float4*>(
      w + static_cast<std::uint64_t>(valid > 3u ? m0 + 3u : m0) * cols);
  float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
  for (std::uint32_t i = tid; i < k4; i += 256u) {
    const float4 xv = x4[i];
    const float4 a0 = w0[i], a1 = w1[i], a2 = w2[i], a3 = w3[i];
    s0 += a0.x * xv.x + a0.y * xv.y + a0.z * xv.z + a0.w * xv.w;
    s1 += a1.x * xv.x + a1.y * xv.y + a1.z * xv.z + a1.w * xv.w;
    s2 += a2.x * xv.x + a2.y * xv.y + a2.z * xv.z + a2.w * xv.w;
    s3 += a3.x * xv.x + a3.y * xv.y + a3.z * xv.z + a3.w * xv.w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_xor_sync(0xffffffffffffffffULL, s0, off);
    s1 += __shfl_xor_sync(0xffffffffffffffffULL, s1, off);
    s2 += __shfl_xor_sync(0xffffffffffffffffULL, s2, off);
    s3 += __shfl_xor_sync(0xffffffffffffffffULL, s3, off);
  }
  __shared__ float sw[4][8];
  if ((tid & 31u) == 0u) {
    const std::uint32_t widx = tid >> 5;
    sw[0][widx] = s0;
    sw[1][widx] = s1;
    sw[2][widx] = s2;
    sw[3][widx] = s3;
  }
  __syncthreads();
  if (tid < valid) {
    float tot = 0.0F;
#pragma unroll
    for (int k = 0; k < 8; ++k) tot += sw[tid][k];
    out[static_cast<std::uint64_t>(t) * rows + m0 + tid] = tot;
  }
}

}  // namespace

extern "C" int hy4_dense_matmul_f32_small(const float* w, const float* x,
                                         float* out, std::uint32_t rows,
                                         std::uint32_t tokens,
                                         std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 ||
      rows > 64 || tokens == 0 || tokens > 64 || cols == 0 ||
      (cols % 4u) != 0 ||
      (reinterpret_cast<std::uintptr_t>(w) & 15u) != 0 ||
      (reinterpret_cast<std::uintptr_t>(x) & 15u) != 0) {
    return 0;
  }
  if (tokens >= 16u && rows >= 4u) {
    dense_matmul_f32_row4_kernel<<<dim3((rows + 3u) / 4u, tokens), 256>>>(
        w, x, out, rows, cols);
  } else {
    dense_matmul_f32_row1_kernel<<<dim3(rows, tokens), 256>>>(
        w, x, out, rows, cols);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dense_matmul(const void* w, std::uint32_t type,
                                const float* x, float* out,
                                std::uint32_t rows, std::uint32_t tokens,
                                std::uint32_t cols) {
  if (w == nullptr || x == nullptr || out == nullptr || rows == 0 ||
      tokens == 0 || cols == 0 || type > 3) {
    return 0;
  }
  dense_matmul_kernel<<<dim3((rows + 255) / 256, tokens), 256>>>(
      w, type, x, out, rows, cols);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void half_to_float_kernel(const __half* in, float* out,
                                    std::uint64_t n) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(in[i]);
}

extern "C" int hy4_half_to_float(const void* in, float* out,
                                 std::uint64_t n) {
  if (in == nullptr || out == nullptr || n == 0) return 0;
  const std::uint64_t blocks = (n + 255) / 256;
  half_to_float_kernel<<<static_cast<unsigned>(blocks), 256>>>(
      static_cast<const __half*>(in), out, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_embedding_batch(const void* table, std::uint32_t type,
                                   const std::int32_t* tokens,
                                   std::uint32_t n_tokens,
                                   std::uint32_t vocab,
                                   std::uint32_t hidden,
                                   std::uint32_t hc, float* out,
                                   void* stream) {
  if (table == nullptr || tokens == nullptr || out == nullptr ||
      n_tokens == 0 || hidden == 0 || hc == 0 || type > 3) {
    return 0;
  }
  embedding_batch_kernel<<<dim3((hidden + 255) / 256, n_tokens), 256, 0,
                           static_cast<hipStream_t>(stream)>>>(
      table, type, tokens, n_tokens, vocab, hidden, hc, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_mix_batch(const float* mixes, const float* scale,
                                const float* base, std::uint32_t hc,
                                std::uint32_t tokens, float magnitude,
                                float eps, float* pre, float* post) {
  if (mixes == nullptr || scale == nullptr || base == nullptr ||
      pre == nullptr || post == nullptr || hc == 0 || tokens == 0) {
    return 0;
  }
  hc_mix_batch_kernel<<<tokens, 32>>>(mixes, scale, base, hc, magnitude, eps,
                                      pre, post);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_reduce_batch(const float* x, const float* weights,
                                   std::uint32_t hc, std::uint32_t hidden,
                                   std::uint32_t tokens, float* out) {
  if (x == nullptr || weights == nullptr || out == nullptr || hc == 0 ||
      hidden == 0 || tokens == 0) {
    return 0;
  }
  hc_reduce_batch_kernel<<<dim3(tokens, ((hidden + 3) / 4 + 255) / 256), 256>>>(
      x, weights, hc, hidden, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_post_batch(const float* residual, const float* block,
                                 const float* post, std::uint32_t hc,
                                 std::uint32_t hidden, std::uint32_t tokens,
                                 float* out) {
  if (residual == nullptr || block == nullptr || post == nullptr ||
      out == nullptr || hc == 0 || hidden == 0 || tokens == 0) {
    return 0;
  }
  hc_post_batch_kernel<<<dim3(tokens, hc, ((hidden + 3) / 4 + 255) / 256), 256>>>(
      residual, block, post, hc, hidden, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

// The reduce of a block's input and its norm in one pass over the reduced
// row: the sums are hc_reduce_batch_kernel's (the same products, added in
// the same order) and go to shared memory instead of memory; there the row
// is squared and summed exactly as rms_norm_kernel does (the same partial
// sums and reduction tree), then scaled and weighted into `out`. What it
// saves is the reduced row's round trip through memory. One workgroup of
// 256 threads per token; the row, at most 48 KB, is the workgroup's shared
// memory.
constexpr std::uint32_t kHcRowThreads = 256;  ///< Threads of a per-token workgroup.

__global__ __launch_bounds__(kHcRowThreads, 1) void hc_reduce_norm_kernel(
    const float* __restrict__ x, const float* __restrict__ weights,
    const float* __restrict__ weight, float* __restrict__ out,
    std::uint32_t hc, std::uint32_t hidden, float eps) {
  extern __shared__ float reduced[];
  __shared__ float partial[kHcRowThreads];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint64_t row = static_cast<std::uint64_t>(t) * hc;
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    float value = 0.0f;
    for (std::uint32_t c = 0; c < hc; ++c) {
      const float w = weights[row + c];
      value += x[(row + c) * hidden + i] * w;
    }
    reduced[i] = value;
    sum += value * value;
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);
  float* orow = out + static_cast<std::uint64_t>(t) * hidden;
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    orow[i] = reduced[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
  }
}

__global__ __launch_bounds__(kHcRowThreads) void hc_reduce_norm_f16_kernel(
    const float* __restrict__ x, const float* __restrict__ weights,
    const float* __restrict__ weight, float* __restrict__ out,
    __half* __restrict__ out_f16, std::uint32_t hc, std::uint32_t hidden,
    float eps) {
  extern __shared__ float reduced[];
  __shared__ float partial[kHcRowThreads];
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint64_t row = static_cast<std::uint64_t>(t) * hc;
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    float value = 0.0f;
    for (std::uint32_t c = 0; c < hc; ++c) {
      const float w = weights[row + c];
      value += x[(row + c) * hidden + i] * w;
    }
    reduced[i] = value;
    sum += value * value;
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);
  float* orow =
      out != nullptr ? out + static_cast<std::uint64_t>(t) * hidden : nullptr;
  __half* hrow =
      out_f16 != nullptr ? out_f16 + static_cast<std::uint64_t>(t) * hidden
                         : nullptr;
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    float val = reduced[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
    if (orow != nullptr) orow[i] = val;
    if (hrow != nullptr) {
      asm volatile("" : "+v"(val));
      hrow[i] = __float2half_rn(val);
    }
  }
}

__global__ __launch_bounds__(256) void rms_norm_f16_kernel(
    const float* __restrict__ x, const float* __restrict__ weight,
    float* __restrict__ out, __half* __restrict__ out_f16, std::uint32_t cols,
    float eps) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* xr = x + static_cast<std::uint64_t>(row) * cols;
  float* orow =
      out != nullptr ? out + static_cast<std::uint64_t>(row) * cols : nullptr;
  __half* hrow =
      out_f16 != nullptr ? out_f16 + static_cast<std::uint64_t>(row) * cols
                         : nullptr;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) sum += xr[i] * xr[i];
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / static_cast<float>(cols) + eps);
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    float val = xr[i] * scale * (weight != nullptr ? weight[i] : 1.0f);
    if (orow != nullptr) orow[i] = val;
    if (hrow != nullptr) {
      asm volatile("" : "+v"(val));
      hrow[i] = __float2half_rn(val);
    }
  }
}

}  // namespace

extern "C" int hy4_hc_reduce_norm(const float* x, const float* weights,
                                  const float* weight, float* out,
                                  std::uint32_t hc, std::uint32_t hidden,
                                  std::uint32_t tokens, float eps) {
  if (x == nullptr || weights == nullptr || out == nullptr || hc == 0 ||
      hidden == 0 || tokens == 0) {
    return 0;
  }
  const std::size_t shared = static_cast<std::size_t>(hidden) * sizeof(float);
  if (shared > 48u * 1024u) {
    return 0;
  }
  hc_reduce_norm_f16_kernel<<<tokens, kHcRowThreads, shared>>>(
      x, weights, weight, out, nullptr, hc, hidden, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_hc_reduce_norm_f16(const float* x, const float* weights,
                                      const float* weight, float* out,
                                      void* out_f16, std::uint32_t hc,
                                      std::uint32_t hidden,
                                      std::uint32_t tokens, float eps) {
  if (x == nullptr || weights == nullptr ||
      (out == nullptr && out_f16 == nullptr) || hc == 0 || hidden == 0 ||
      tokens == 0) {
    return 0;
  }
  const std::size_t shared = static_cast<std::size_t>(hidden) * sizeof(float);
  if (shared > 48u * 1024u) {
    return 0;
  }
  hc_reduce_norm_f16_kernel<<<tokens, kHcRowThreads, shared>>>(
      x, weights, weight, out, static_cast<__half*>(out_f16), hc, hidden, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_rms_norm_f16(const float* x, const float* weight, float* out,
                                void* out_f16, std::uint32_t rows,
                                std::uint32_t cols, float eps, void* stream) {
  if (x == nullptr || (out == nullptr && out_f16 == nullptr) || rows == 0 ||
      cols == 0) {
    return 0;
  }
  rms_norm_f16_kernel<<<rows, 256, 0, static_cast<hipStream_t>(stream)>>>(
      x, weight, out, static_cast<__half*>(out_f16), cols, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

constexpr std::uint32_t kHcMixMaxRows = 8;  ///< Mix vectors per workgroup.

// Hyper-connection mixes straight from the residual streams. Each token's
// row is normalized exactly as rms_norm_kernel does (the same partial sums
// and reduction tree, no weight), then dotted with `rows` F32 mix vectors:
// what the separate norm and the F16 mix GEMM produced, with the row read
// from memory once and every product in F32. A workgroup takes
// kHcMixTokens rows and shares the mix vectors between them.
template <std::uint32_t kHcMixTokens>
__global__ void hc_norm_mix_kernel(const float* __restrict__ x,
                                   const float* __restrict__ w,
                                   float* __restrict__ out,
                                   std::uint32_t tokens, std::uint32_t rows,
                                   std::uint32_t cols, float eps) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % warpSize;
  const std::uint32_t wave = tid / warpSize;
  const std::uint32_t waves = blockDim.x / warpSize;
  const std::uint32_t first = blockIdx.x * kHcMixTokens;
  const std::uint32_t live = min(kHcMixTokens, tokens - first);
  __shared__ float partial[kHcMixTokens][256];
  __shared__ float cross[kHcMixMaxRows][kHcMixTokens][8];

  const float* row[kHcMixTokens];
#pragma unroll
  for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
    // A padded token reads token 0 and is never stored.
    row[t] = x + static_cast<std::uint64_t>(first + (t < live ? t : 0)) * cols;
  }
  float sum[kHcMixTokens];
#pragma unroll
  for (std::uint32_t t = 0; t < kHcMixTokens; ++t) sum[t] = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
#pragma unroll
    for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
      sum[t] += row[t][i] * row[t][i];
    }
  }
#pragma unroll
  for (std::uint32_t t = 0; t < kHcMixTokens; ++t) partial[t][tid] = sum[t];
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
        partial[t][tid] += partial[t][tid + s];
      }
    }
    __syncthreads();
  }
  float scale[kHcMixTokens];
#pragma unroll
  for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
    scale[t] = rsqrtf(partial[t][0] / static_cast<float>(cols) + eps);
  }

  float acc[kHcMixTokens][kHcMixMaxRows];
#pragma unroll
  for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
#pragma unroll
    for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) acc[t][r] = 0.0f;
  }
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    float wv[kHcMixMaxRows];
#pragma unroll
    for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
      wv[r] = r < rows ? w[static_cast<std::uint64_t>(r) * cols + i] : 0.0f;
    }
#pragma unroll
    for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
      if (t < live) {
        const float v = row[t][i] * scale[t];
#pragma unroll
        for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
          acc[t][r] += v * wv[r];
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
#pragma unroll
    for (std::uint32_t t = 0; t < kHcMixTokens; ++t) {
      float a = acc[t][r];
#pragma unroll
      for (std::uint32_t off = warpSize >> 1; off > 0; off >>= 1) {
        a += __shfl_down(a, off);
      }
      if (lane == 0) cross[r][t][wave] = a;
    }
  }
  __syncthreads();
  if (tid < live * rows) {
    const std::uint32_t t = tid / rows;
    const std::uint32_t r = tid % rows;
    float total = 0.0f;
    for (std::uint32_t index = 0; index < waves; ++index) {
      total += cross[r][t][index];
    }
    out[static_cast<std::uint64_t>(first + t) * rows + r] = total;
  }
}

// A block's post update and the next block's norm-mix in one pass over the
// residual streams. The update is hc_post_batch_kernel's (the same sums);
// each updated value goes to memory and, the same F32, to shared memory,
// where the token's whole state is processed exactly as hc_norm_mix_kernel
// processes a token: normalized with the same partial sums and reduction
// tree, then dotted with the mix vectors. What it saves is norm-mix's
// first read of the streams, a quarter of the hyper-connection traffic of
// a block. One workgroup per token; the token's state (hc * hidden floats,
// at most what a workgroup has left of its 64 KB of shared memory beside
// the kernel's own) is the workgroup's dynamic shared memory. Nothing to
// ask the runtime for: a workgroup's dynamic shared memory may be the 64 KB
// less the kernel's static part without hipFuncSetAttribute, and a request
// above that limit fails and leaves the error pending for the next
// hipGetLastError, which is the launch's.
constexpr std::uint32_t kHcMaxDynamicShared = 64u * 1024u;

__global__ __launch_bounds__(kHcRowThreads, 1) void hc_post_norm_mix_kernel(
    const float* __restrict__ residual, const float* __restrict__ block,
    const float* __restrict__ post, const float* __restrict__ w,
    float* __restrict__ out, float* __restrict__ mixes, std::uint32_t hc,
    std::uint32_t hidden, std::uint32_t rows, float eps) {
  extern __shared__ float state[];  // hc * hidden: the updated streams of the token
  __shared__ float partial[kHcRowThreads];
  // A slot per wave: a wave is 32 lanes here, so there are at most
  // kHcRowThreads / 32 of them.
  __shared__ float cross[kHcMixMaxRows][kHcRowThreads / 32];
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid % warpSize;
  const std::uint32_t wave = tid / warpSize;
  const std::uint32_t waves = blockDim.x / warpSize;
  const std::uint32_t cols = hc * hidden;
  const std::uint32_t hidden4 = hidden / 4;
  const std::uint64_t streams = static_cast<std::uint64_t>(token) * hc;

  // The update: four floats of one stream per thread and step.
  for (std::uint32_t f = tid; f < cols / 4; f += blockDim.x) {
    const std::uint32_t c = f / hidden4;
    const std::uint32_t i = (f % hidden4) * 4;
    const std::uint64_t at = (streams + c) * hidden + i;
    const float4 r = *reinterpret_cast<const float4*>(residual + at);
    const float4 b = *reinterpret_cast<const float4*>(
        block + static_cast<std::uint64_t>(token) * hidden + i);
    const float p = post[streams + c];
    const float4 n = make_float4(r.x + p * b.x, r.y + p * b.y, r.z + p * b.z,
                                 r.w + p * b.w);
    *reinterpret_cast<float4*>(out + at) = n;
    float* s = state + c * hidden + i;
    s[0] = n.x;
    s[1] = n.y;
    s[2] = n.z;
    s[3] = n.w;
  }
  __syncthreads();

  float sum = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    sum += state[i] * state[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
      partial[tid] += partial[tid + s];
    }
    __syncthreads();
  }
  const float scale =
      rsqrtf(partial[0] / static_cast<float>(cols) + eps);

  float acc[kHcMixMaxRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) acc[r] = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    float wv[kHcMixMaxRows];
#pragma unroll
    for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
      wv[r] = r < rows ? w[static_cast<std::uint64_t>(r) * cols + i] : 0.0f;
    }
    const float v = state[i] * scale;
#pragma unroll
    for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
      acc[r] += v * wv[r];
    }
  }
#pragma unroll
  for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
    float a = acc[r];
#pragma unroll
    for (std::uint32_t off = warpSize >> 1; off > 0; off >>= 1) {
      a += __shfl_down(a, off);
    }
    if (lane == 0) cross[r][wave] = a;
  }
  __syncthreads();
  if (tid < rows) {
    float total = 0.0f;
    for (std::uint32_t index = 0; index < waves; ++index) {
      total += cross[tid][index];
    }
    mixes[static_cast<std::uint64_t>(token) * rows + tid] = total;
  }
}

}  // namespace

extern "C" int hy4_hc_post_norm_mix(const float* residual, const float* block,
                                    const float* post, const float* w,
                                    float* out, float* mixes,
                                    std::uint32_t hc, std::uint32_t hidden,
                                    std::uint32_t tokens, std::uint32_t rows,
                                    float eps) {
  if (residual == nullptr || block == nullptr || post == nullptr ||
      w == nullptr || out == nullptr || mixes == nullptr || hc == 0 ||
      hidden == 0 || hidden % 4 != 0 || tokens == 0 || rows == 0 ||
      rows > kHcMixMaxRows) {
    return 0;
  }
  const std::size_t shared =
      static_cast<std::size_t>(hc) * hidden * sizeof(float);
  if (shared > kHcMaxDynamicShared) {
    return 0;
  }
  hc_post_norm_mix_kernel<<<tokens, kHcRowThreads, shared>>>(
      residual, block, post, w, out, mixes, hc, hidden, rows, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// A short pass leaves the device mostly idle when one workgroup handles a
// token: eight rows of a 12288-wide mix are one 393 KiB weight read that a
// single workgroup streams at a small fraction of the bandwidth. Split the
// reduction over the width instead and sum the splits in a fixed order, so a
// twelve-token verify pass fills the device and the result stays
// deterministic (atomics would not be).
constexpr std::uint32_t kHcSplitMaxTokens = 16;
constexpr std::uint32_t kHcSplitMaxSplits = 32;

__global__ void hc_norm_sums_kernel(const float* __restrict__ x,
                                    float* __restrict__ sums,
                                    std::uint32_t tokens, std::uint32_t cols) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  __shared__ float partial[kHcRowThreads];
  const float* row = x + static_cast<std::uint64_t>(token) * cols;
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    const float v = row[i];
    sum += v * v;
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) partial[tid] += partial[tid + s];
    __syncthreads();
  }
  if (tid == 0) sums[token] = partial[0];
}

__global__ void hc_mix_split_kernel(const float* __restrict__ x,
                                    const float* __restrict__ w,
                                    const float* __restrict__ sums,
                                    float* __restrict__ parts,
                                    std::uint32_t tokens, std::uint32_t rows,
                                    std::uint32_t cols, float eps) {
  const std::uint32_t token = blockIdx.y;
  const std::uint32_t split = blockIdx.x;
  const std::uint32_t splits = gridDim.x;
  const std::uint32_t tid = threadIdx.x;
  const float scale = rsqrtf(sums[token] / static_cast<float>(cols) + eps);
  const std::uint32_t per = (cols + splits - 1) / splits;
  const std::uint32_t begin = split * per;
  const std::uint32_t end = min(cols, begin + per);
  const float* row = x + static_cast<std::uint64_t>(token) * cols;
  float acc[kHcMixMaxRows];
#pragma unroll
  for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) acc[r] = 0.0f;
  for (std::uint32_t i = begin + tid; i < end; i += blockDim.x) {
    const float v = row[i] * scale;
#pragma unroll
    for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
      if (r < rows) {
        acc[r] += v * w[static_cast<std::uint64_t>(r) * cols + i];
      }
    }
  }
  __shared__ float red[kHcMixMaxRows][kHcRowThreads];
#pragma unroll
  for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) red[r][tid] = acc[r];
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) {
#pragma unroll
      for (std::uint32_t r = 0; r < kHcMixMaxRows; ++r) {
        red[r][tid] += red[r][tid + s];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float* dst =
        parts + (static_cast<std::uint64_t>(split) * tokens + token) * rows;
    for (std::uint32_t r = 0; r < rows; ++r) dst[r] = red[r][0];
  }
}

__global__ void hc_mix_reduce_kernel(const float* __restrict__ parts,
                                     float* __restrict__ out,
                                     std::uint32_t rows, std::uint32_t splits) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (tid >= rows) return;
  float total = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    total +=
        parts[(static_cast<std::uint64_t>(s) * gridDim.x + token) * rows + tid];
  }
  out[static_cast<std::uint64_t>(token) * rows + tid] = total;
}

/// Sums plus per-split partials, allocated once for the process: at most
/// 16 tokens x 32 splits x 8 rows floats, 16 KiB.
float* HcSplitScratch() {
  static float* scratch = nullptr;
  static std::once_flag once;
  std::call_once(once, [] {
    const std::size_t sums = kHcSplitMaxTokens;
    const std::size_t parts =
        std::size_t{kHcSplitMaxSplits} * kHcSplitMaxTokens * kHcMixMaxRows;
    void* memory = nullptr;
    if (hipMalloc(&memory, (sums + parts) * sizeof(float)) != hipSuccess) {
      return;
    }
    scratch = static_cast<float*>(memory);
  });
  return scratch;
}

extern "C" int hy4_hc_norm_mix(const float* x, const float* w, float* out,
                               std::uint32_t tokens, std::uint32_t cols,
                               std::uint32_t rows, float eps) {
  if (x == nullptr || w == nullptr || out == nullptr || tokens == 0 ||
      cols == 0 || rows == 0 || rows > kHcMixMaxRows) {
    return 0;
  }
  // A short pass splits the reduction across the device; a long pass has
  // enough workgroups from its tokens alone.
  if (tokens <= kHcSplitMaxTokens && cols % 4 == 0) {
    float* scratch = HcSplitScratch();
    if (scratch != nullptr) {
      std::uint32_t splits = cols / 512u;
      splits = std::max(4u, std::min(kHcSplitMaxSplits, splits));
      float* sums = scratch;
      float* parts = scratch + kHcSplitMaxTokens;
      hc_norm_sums_kernel<<<tokens, kHcRowThreads>>>(x, sums, tokens, cols);
      hc_mix_split_kernel<<<dim3(splits, tokens), kHcRowThreads>>>(
          x, w, sums, parts, tokens, rows, cols, eps);
      hc_mix_reduce_kernel<<<tokens, 32>>>(parts, out, rows, splits);
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
  }
  // A short pass gets a workgroup per token: one workgroup for all of eight
  // rows would leave the device idle. A long pass shares the mix vectors
  // between eight rows each.
  if (tokens < 1024) {
    hc_norm_mix_kernel<1><<<tokens, 256>>>(x, w, out, tokens, rows, cols, eps);
  } else {
    hc_norm_mix_kernel<8><<<(tokens + 7) / 8, 256>>>(x, w, out, tokens, rows,
                                                     cols, eps);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_add_bias_batch(float* x, const float* bias,
                                  std::uint32_t tokens, std::uint32_t n) {
  if (x == nullptr || bias == nullptr || tokens == 0 || n == 0) {
    return 0;
  }
  add_bias_batch_kernel<<<dim3((n + 255) / 256, tokens), 256>>>(x, bias, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_engram_rows_norm_batch(
    float* rows, const float* weight, const float* valid,
    std::uint32_t tokens, std::uint32_t columns, std::uint32_t head_dim,
    float eps) {
  if (rows == nullptr || weight == nullptr || tokens == 0 || columns == 0 ||
      head_dim == 0) {
    return 0;
  }
  engram_rows_norm_batch_kernel<<<tokens * columns, 256>>>(
      rows, weight, valid, columns, head_dim, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {
// A staged partial carries, right after its payload, one wrapping sum of the
// 32-bit words of every 8 KiB of it. One thread block stages one such block,
// so its sum needs no atomics and a small partial still takes many blocks.
// The receiver's gate recomputes the sums from what arrived before the add
// reads the window.
constexpr std::uint32_t kSumBlockBytes = 8192;
constexpr std::uint32_t kSumWords = kSumBlockBytes / 4;
constexpr std::uint32_t kStageThreads = 256;
constexpr std::uint32_t kStageWarps = kStageThreads / 32;

__device__ __forceinline__ std::uint32_t BlockSum(std::uint32_t value,
                                                  std::uint32_t* warp_sums) {
  for (int offset = 32 / 2; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  if ((threadIdx.x & 31) == 0) warp_sums[threadIdx.x >> 5] = value;
  __syncthreads();
  std::uint32_t total = 0;
  for (std::uint32_t warp = 0; warp < kStageWarps; ++warp) total += warp_sums[warp];
  return total;
}

// A block's stored sum is exclusive-or'ed with this, a function of the
// exchange and the block, so that a window still holding an earlier
// exchange's payload and sums cannot vouch for itself.
__device__ __forceinline__ std::uint32_t SumMask(std::uint64_t value,
                                                 std::uint32_t block) {
  std::uint64_t x = value * 0x9E3779B97F4A7C15ull + block;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ull;
  return static_cast<std::uint32_t>(x ^ (x >> 32));
}

__global__ void hy4_stage_partial_kernel(const float* __restrict__ partial,
                                         float* __restrict__ send,
                                         std::size_t count,
                                         std::uint32_t* sums,
                                         std::uint32_t* arrivals,
                                         std::uint64_t* ready,
                                         std::uint64_t value) {
  const std::size_t vectors = count / 4;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * (kSumBlockBytes / 16);
  const std::size_t end = std::min(vectors, first + kSumBlockBytes / 16);
  std::uint32_t sum = 0;
  for (std::size_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    const float4 quartet = reinterpret_cast<const float4*>(partial)[i];
    reinterpret_cast<float4*>(send)[i] = quartet;
    std::uint32_t words[4];
    __builtin_memcpy(words, &quartet, sizeof(words));
    sum += words[0] + words[1] + words[2] + words[3];
  }
  // The tail is stored one value at a time and is not summed.
  if (blockIdx.x + 1 == gridDim.x) {
    for (std::size_t i = vectors * 4 + threadIdx.x; i < count;
         i += blockDim.x)
      send[i] = partial[i];
  }
  __shared__ std::uint32_t warp_sums[kStageWarps];
  const std::uint32_t total = BlockSum(sum, warp_sums);
  if (threadIdx.x == 0) {
    sums[blockIdx.x] = total ^ SumMask(value, blockIdx.x);
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (gridDim.x == 1u) {
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (__hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_SYSTEM) +
                   1u ==
               gridDim.x) {
      __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

__global__ void hy4_wait_value_kernel(const std::uint64_t* flag,
                                      std::uint64_t value,
                                      std::uint64_t ticks,
                                      std::uint32_t* timed_out) {
  const std::uint64_t start = wall_clock64();
  while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_SYSTEM) < value) {
    if (wall_clock64() - start > ticks) {
      __hip_atomic_store(timed_out, 1u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      return;
    }
    __builtin_amdgcn_s_sleep(1);
  }
}
}  // namespace

extern "C" int hy4_stage_partial(const float* partial, float* send,
                                 std::size_t count, std::uint32_t* sums,
                                 std::uint32_t* arrivals,
                                 std::uint64_t* ready, std::uint64_t value) {
  const std::size_t bytes = count * sizeof(float);
  const auto blocks = static_cast<unsigned>(
      (bytes + kSumBlockBytes - 1) / kSumBlockBytes);
  hy4_stage_partial_kernel<<<blocks, kStageThreads>>>(
      partial, send, count, sums, arrivals, ready, value);
  return 1;
}

// Half-precision all-reduce staging: the peer's partial is exchanged as F16
// and added into the local F32 buffer.  Halves the RDMA bytes for the
// hidden-space reductions (attention output, MoE latent, Engram).
__global__ void hy4_stage_partial_f16_kernel(const float* __restrict__ partial,
                                             __half* __restrict__ send,
                                             std::size_t count,
                                             std::uint32_t* sums,
                                             std::uint32_t* arrivals,
                                             std::uint64_t* ready,
                                             std::uint64_t value) {
  const std::size_t vectors = count / 8;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * (kSumBlockBytes / 16);
  const std::size_t end = std::min(vectors, first + kSumBlockBytes / 16);
  std::uint32_t sum = 0;
  for (std::size_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    const float4 a = reinterpret_cast<const float4*>(partial)[2 * i];
    const float4 b = reinterpret_cast<const float4*>(partial)[2 * i + 1];
    const __half2 h[4] = {__floats2half2_rn(a.x, a.y),
                          __floats2half2_rn(a.z, a.w),
                          __floats2half2_rn(b.x, b.y),
                          __floats2half2_rn(b.z, b.w)};
    __builtin_memcpy(&send[i * 8], h, sizeof(h));
    std::uint32_t words[4];
    __builtin_memcpy(words, h, sizeof(words));
    sum += words[0] + words[1] + words[2] + words[3];
  }
  // The tail is stored two bytes at a time and is not summed.
  if (blockIdx.x + 1 == gridDim.x) {
    for (std::size_t i = vectors * 8 + threadIdx.x; i < count;
         i += blockDim.x)
      send[i] = __float2half(partial[i]);
  }
  __shared__ std::uint32_t warp_sums[kStageWarps];
  const std::uint32_t total = BlockSum(sum, warp_sums);
  if (threadIdx.x == 0) {
    sums[blockIdx.x] = total ^ SumMask(value, blockIdx.x);
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    if (gridDim.x == 1u) {
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (__hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_SYSTEM) +
                   1u ==
               gridDim.x) {
      __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

__global__ void hy4_add_rows_f16_peer_kernel(float* __restrict__ dst,
                                             const __half* __restrict__ peer,
                                             std::size_t count) {
  const std::size_t vec4 = count / 4;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  for (std::size_t i = tid; i < vec4; i += stride) {
    const uint2 raw = reinterpret_cast<const uint2*>(peer)[i];
    __half2 h0, h1;
    __builtin_memcpy(&h0, &raw.x, sizeof(h0));
    __builtin_memcpy(&h1, &raw.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float4 d = reinterpret_cast<const float4*>(dst)[i];
    const float4 sum{d.x + f0.x, d.y + f0.y, d.z + f1.x, d.w + f1.y};
    reinterpret_cast<float4*>(dst)[i] = sum;
  }
  for (std::size_t i = vec4 * 4 + tid; i < count; i += stride) {
    dst[i] += __half2float(peer[i]);
  }
}

__global__ void hy4_add_rows_f16_peer_scalar_kernel(
    float* __restrict__ dst, const __half* __restrict__ peer,
    std::size_t count) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    dst[i] += __half2float(peer[i]);
  }
}

extern "C" int hy4_stage_partial_f16(const float* partial, void* send,
                                     std::uint32_t count,
                                     std::uint32_t* sums,
                                     std::uint32_t* arrivals,
                                     std::uint64_t* ready,
                                     std::uint64_t value) {
  if (partial == nullptr || send == nullptr || sums == nullptr || count == 0) {
    return 0;
  }
  const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(__half);
  const auto blocks = static_cast<unsigned>(
      (bytes + kSumBlockBytes - 1) / kSumBlockBytes);
  hy4_stage_partial_f16_kernel<<<blocks, kStageThreads>>>(
      partial, static_cast<__half*>(send), count, sums, arrivals, ready,
      value);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// The receiver's gate over the peer partial as it arrived, `payload_bytes`
// after `peer`, with its sums right after the payload, masked with `value`
// as the sender masked them. Every thread block sums its 8 KiB of payload
// again and, until the sum is the sender's, drops what the caches hold of
// the window and reads once more: the arrival flag says the peer's write
// completed, not that this GPU's read agrees with it.
// `counters` is eight words of device memory: 0 blocks that needed a retry,
// 1 the most retries one block took, 2 blocks that never matched, 3 the
// lowest note among those, 4..6 the block, expected and found sum of the
// last of them.
__global__ void hy4_gate_kernel(const std::uint32_t* __restrict__ peer,
                                std::uint32_t words,
                                const std::uint32_t* __restrict__ sums,
                                std::uint64_t value,
                                std::uint32_t max_tries,
                                std::uint32_t note,
                                std::uint32_t* __restrict__ counters) {
  const std::uint32_t begin = blockIdx.x * kSumWords;
  const std::uint32_t end = min(begin + kSumWords, words);
  __shared__ std::uint32_t warp_sums[kStageWarps];
  __shared__ int settled;
  std::uint32_t tries = 0;
  for (;;) {
    std::uint32_t sum = 0;
    for (std::uint32_t i = begin + threadIdx.x * 4; i < end;
         i += kStageThreads * 4) {
      if (i + 4 <= end) {
        std::uint32_t quartet[4];
        __builtin_memcpy(quartet, peer + i, sizeof(quartet));
        sum += quartet[0] + quartet[1] + quartet[2] + quartet[3];
      } else {
        for (std::uint32_t k = i; k < end; ++k) sum += peer[k];
      }
    }
    const std::uint32_t total = BlockSum(sum, warp_sums);
    if (threadIdx.x == 0) {
      const std::uint32_t expected =
          (__hip_atomic_load(sums + blockIdx.x, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_SYSTEM) ^
           SumMask(value, blockIdx.x));
      const bool match = total == expected;
      if (match || tries + 1 >= max_tries) {
        settled = 1;
        if (tries != 0) {
          atomicAdd(counters, 1U);
          atomicMax(counters + 1, tries);
        }
        if (!match) {
          atomicAdd(counters + 2, 1U);
          atomicMin(counters + 3, note);
          counters[4] = blockIdx.x;
          counters[5] = expected;
          counters[6] = total;
        }
      } else {
        settled = 0;
      }
    }
    __syncthreads();
    if (settled == 1) return;
    __threadfence_system();
    __syncthreads();
    ++tries;
  }
}

extern "C" int hy4_gate(const void* peer, std::uint32_t payload_bytes,
                        std::uint64_t value, std::uint32_t max_tries,
                        std::uint32_t note, std::uint32_t* counters) {
  // Only whole 16-byte vectors are summed; a shorter partial is not gated.
  const std::uint32_t summed = payload_bytes & ~15u;
  if (peer == nullptr || summed == 0 || counters == nullptr) return 1;
  const auto blocks = static_cast<unsigned>((summed + kSumBlockBytes - 1) / kSumBlockBytes);
  const auto* words = static_cast<const std::uint32_t*>(peer);
  hy4_gate_kernel<<<blocks, kStageThreads>>>(
      words, summed / 4,
      reinterpret_cast<const std::uint32_t*>(
          static_cast<const std::uint8_t*>(peer) + payload_bytes),
      value, max_tries, note, counters);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// The words of one 8 KiB block of a partial, converted as the stage kernel
// converted it, summed across the thread block.
__device__ __forceinline__ std::uint32_t BlockWords(
    const float* __restrict__ local, std::uint32_t begin, std::uint32_t end,
    int half, std::uint32_t* warp_sums) {
  std::uint32_t sum = 0;
  if (half != 0) {
    for (std::uint32_t j = begin / 2 + threadIdx.x; j < end / 2;
         j += kStageThreads) {
      const __half2 pair =
          __floats2half2_rn(local[2 * j], local[2 * j + 1]);
      std::uint32_t word;
      __builtin_memcpy(&word, &pair, sizeof(word));
      sum += word;
    }
  } else {
    for (std::uint32_t i = begin + threadIdx.x; i < end;
         i += kStageThreads) {
      std::uint32_t word;
      __builtin_memcpy(&word, local + i, sizeof(word));
      sum += word;
    }
  }
  return BlockSum(sum, warp_sums);
}

// Reads the local partial twice more and compares every block with what the
// stage kernel stored. A block whose first read differs from that sum had
// other values under the stage kernel than it has now; one whose two reads
// differ is not even reading the same thing twice. `counters` is six words:
// 0 the blocks whose first read differed, 1 the lowest note among them, 2
// the first such block, then the same three for blocks whose two reads
// differed.
__global__ void hy4_recheck_kernel(
    const float* __restrict__ local, std::uint32_t count, int half,
    const std::uint32_t* __restrict__ sums, std::uint64_t value,
    std::uint32_t note, std::uint32_t* __restrict__ counters) {
  const std::uint32_t per = kSumBlockBytes / (half ? 2 : 4);
  // Only what the stage kernel summed: whole 16-byte vectors.
  const std::uint32_t limit = half ? (count & ~7u) : (count & ~3u);
  const std::uint32_t begin = blockIdx.x * per;
  const std::uint32_t end = min(begin + per, limit);
  __shared__ std::uint32_t warp_sums[kStageWarps];
  const std::uint32_t first = BlockWords(local, begin, end, half, warp_sums);
  __syncthreads();  // the second pass overwrites the first one's warp sums
  const std::uint32_t second = BlockWords(local, begin, end, half, warp_sums);
  if (threadIdx.x == 0) {
    // Words 6 and 7 count the blocks checked and those that matched, so a
    // report shows the comparison itself agrees with the stage kernel.
    atomicAdd(counters + 6, 1U);
    if (first == (sums[blockIdx.x] ^ SumMask(value, blockIdx.x))) {
      atomicAdd(counters + 7, 1U);
    } else {
      atomicAdd(counters, 1U);
      atomicMin(counters + 1, note);
      atomicMin(counters + 2, blockIdx.x);
    }
    if (second != first) {
      atomicAdd(counters + 3, 1U);
      atomicMin(counters + 4, note);
      atomicMin(counters + 5, blockIdx.x);
    }
  }
}

extern "C" int hy4_recheck(const float* local, std::uint32_t count, int half,
                           const void* sums, std::uint64_t value,
                           std::uint32_t note, std::uint32_t* counters) {
  if (local == nullptr || sums == nullptr || counters == nullptr) return 1;
  const std::size_t bytes = static_cast<std::size_t>(count) * (half ? 2 : 4);
  const std::uint32_t summed = static_cast<std::uint32_t>(bytes & ~15u);
  if (summed == 0) return 1;
  const auto blocks = static_cast<unsigned>((summed + kSumBlockBytes - 1) /
                                            kSumBlockBytes);
  hy4_recheck_kernel<<<blocks, kStageThreads>>>(
      local, count, half, static_cast<const std::uint32_t*>(sums), value,
      note, counters);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_add_rows_f16_peer(float* dst, const void* peer,
                                     std::uint32_t count) {
  if (dst == nullptr || peer == nullptr || count == 0) return 0;
  const bool vec_ok =
      ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(peer) & 7u) == 0u) && count >= 4u;
  if (vec_ok) {
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::size_t>(1024, (count / 4u + 255u) / 256u));
    hy4_add_rows_f16_peer_kernel<<<blocks, 256>>>(
        dst, static_cast<const __half*>(peer), count);
  } else {
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::size_t>(1024, (count + 255u) / 256u));
    hy4_add_rows_f16_peer_scalar_kernel<<<blocks, 256>>>(
        dst, static_cast<const __half*>(peer), count);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_wait_value(const std::uint64_t* flag, std::uint64_t value,
                              std::uint64_t ticks,
                              std::uint32_t* timed_out) {
  hy4_wait_value_kernel<<<1, 1>>>(flag, value, ticks, timed_out);
  return 1;
}

// Holds the stream for `micros` of the device wall clock, in nanoseconds:
// a diagnostic pause between an exchange's wait and its add.
__global__ void hy4_spin_us_kernel(std::uint64_t micros) {
  const std::uint64_t start = wall_clock64();
  while (wall_clock64() - start < micros * 1000u) {
    __builtin_amdgcn_s_sleep(1);
  }
}

extern "C" int hy4_spin_us(std::uint64_t micros) {
  hy4_spin_us_kernel<<<1, 1>>>(micros);
  return 1;
}

// An empty kernel: a launch between two others and nothing else.
__global__ void hy4_noop_kernel() {}

extern "C" int hy4_noop() {
  hy4_noop_kernel<<<1, 1>>>();
  return 1;
}

namespace {
// Plain stream copies that a later kernel's look at a buffer does not
// disturb: diagnostics keep what an exchange added this way.
__global__ void copy_bytes_kernel(const std::uint8_t* __restrict__ src,
                                  std::uint8_t* __restrict__ dst,
                                  std::size_t bytes) {
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x * 16;
  for (std::size_t at = (static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x) * 16;
       at < bytes; at += stride) {
    uint4 value;
    __builtin_memcpy(&value, src + at, sizeof(value));
    __builtin_memcpy(dst + at, &value, sizeof(value));
  }
}

__global__ void copy_floats_kernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   std::size_t count) {
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x * 4;
  for (std::size_t at = (static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x) * 4;
       at < count; at += stride) {
    const std::size_t left = count - at;
    float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int take = left < 4 ? static_cast<int>(left) : 4;
    __builtin_memcpy(&value, src + at, static_cast<std::size_t>(take) * 4);
    __builtin_memcpy(dst + at, &value, static_cast<std::size_t>(take) * 4);
  }
}
}  // namespace

extern "C" int hy4_copy_bytes(const void* src, void* dst, std::size_t bytes) {
  if (src == nullptr || dst == nullptr || bytes == 0) return 1;
  copy_bytes_kernel<<<2048, 256>>>(static_cast<const std::uint8_t*>(src),
                                   static_cast<std::uint8_t*>(dst), bytes);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_copy_floats(const float* src, float* dst,
                               std::size_t count) {
  if (src == nullptr || dst == nullptr || count == 0) return 1;
  copy_floats_kernel<<<2048, 256>>>(src, dst, count);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Copies `count` floats only when the stream has already set `flag`, and
// then notes `note` in `noted`: the copy is decided on the stream, so the
// host learns of it at the end of the chunk instead of waiting here. Once a
// layer is noted, a later one keeps nothing.
__global__ void hy4_copy_if_kernel(const float* __restrict__ src,
                                   float* __restrict__ dst,
                                   std::size_t count,
                                   const unsigned int* __restrict__ flag,
                                   unsigned int* __restrict__ noted,
                                   unsigned int note) {
  if (*flag == 0 || (*noted != 0 && *noted < note)) return;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x * 4;
  for (std::size_t at = (static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x) * 4;
       at < count; at += stride) {
    const std::size_t left = count - at;
    const int take = left < 4 ? static_cast<int>(left) : 4;
    float4 value;
    __builtin_memcpy(&value, src + at, static_cast<std::size_t>(take) * 4);
    __builtin_memcpy(dst + at, &value, static_cast<std::size_t>(take) * 4);
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) atomicExch(noted, note);
}

extern "C" int hy4_copy_if(const float* src, float* dst, std::size_t count,
                           const unsigned int* flag, unsigned int* noted,
                           unsigned int note) {
  if (src == nullptr || dst == nullptr || count == 0) return 1;
  hy4_copy_if_kernel<<<2048, 256>>>(src, dst, count, flag, noted, note);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {
// F32 -> Q8_0 block layout.  Used for projections whose precision does not
// matter (the MoE router only ranks experts) so they can take the W8A8 path
// instead of the three-pass f32 emulation.
__global__ void f32_to_q8_0_kernel(const float* __restrict__ x,
                                   Q8Block* __restrict__ out,
                                   std::uint64_t nblocks) {
  const std::uint64_t b =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const float* src = x + b * 32;
  float amax = 0.0F;
#pragma unroll
  for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src[i]));
  const float d = amax / 127.0F;
  const float inv = d > 0.0F ? 1.0F / d : 0.0F;
  Q8Block blk;
  blk.d = __float2half(d);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = static_cast<int>(lrintf(src[i] * inv));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    blk.qs[i] = static_cast<std::int8_t>(q);
  }
  out[b] = blk;
}
__global__ void bf16_to_q8_0_kernel(const std::uint16_t* __restrict__ x,
                                   Q8Block* __restrict__ out,
                                   std::uint64_t nblocks) {
  const std::uint64_t b =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const std::uint16_t* src = x + b * 32;
  float amax = 0.0F;
  float v[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = __bfloat162float(*reinterpret_cast<const __hip_bfloat16*>(&src[i]));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float d = amax / 127.0F;
  const float inv = d > 0.0F ? 1.0F / d : 0.0F;
  Q8Block blk;
  blk.d = __float2half(d);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = static_cast<int>(lrintf(v[i] * inv));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    blk.qs[i] = static_cast<std::int8_t>(q);
  }
  out[b] = blk;
}
__global__ void f16_to_q8_0_kernel(const __half* __restrict__ x,
                                   Q8Block* __restrict__ out,
                                   std::uint64_t nblocks) {
  const std::uint64_t b =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= nblocks) return;
  const __half* src = x + b * 32;
  float amax = 0.0F;
  float v[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    v[i] = __half2float(src[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float d = amax / 127.0F;
  const float inv = d > 0.0F ? 1.0F / d : 0.0F;
  Q8Block blk;
  blk.d = __float2half(d);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = static_cast<int>(lrintf(v[i] * inv));
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    blk.qs[i] = static_cast<std::int8_t>(q);
  }
  out[b] = blk;
}
}  // namespace

extern "C" int hy4_bf16_to_q8_0(const void* x, void* out,
                                 std::uint64_t elements, hipStream_t stream) {
  if (x == nullptr || out == nullptr || elements == 0 || elements % 32 != 0) {
    return 0;
  }
  const std::uint64_t nblocks = elements / 32;
  bf16_to_q8_0_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0,
                        stream>>>(static_cast<const std::uint16_t*>(x),
                                  static_cast<Q8Block*>(out), nblocks);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_f16_to_q8_0(const void* x, void* out,
                                std::uint64_t elements, hipStream_t stream) {
  if (x == nullptr || out == nullptr || elements == 0 || elements % 32 != 0) {
    return 0;
  }
  const std::uint64_t nblocks = elements / 32;
  f16_to_q8_0_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0,
                       stream>>>(static_cast<const __half*>(x),
                                 static_cast<Q8Block*>(out), nblocks);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_f32_to_q8_0(const float* x, void* out,
                               std::uint64_t elements, hipStream_t stream) {
  if (x == nullptr || out == nullptr || elements == 0 || elements % 32 != 0) {
    return 0;
  }
  const std::uint64_t nblocks = elements / 32;
  f32_to_q8_0_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0,
                       stream>>>(x, static_cast<Q8Block*>(out), nblocks);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ void inject_image_embeddings_kernel(
    float* hc_state, const float* emb, std::uint32_t tok_offset,
    std::uint32_t emb_row0, std::uint32_t count, std::uint32_t hc,
    std::uint32_t hidden) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (t >= count || i >= hidden) return;
  const float val =
      emb[static_cast<std::uint64_t>(emb_row0 + t) * hidden + i];
  const std::uint64_t base =
      static_cast<std::uint64_t>(tok_offset + t) * hc * hidden + i;
  for (std::uint32_t c = 0; c < hc; ++c) {
    hc_state[base + static_cast<std::uint64_t>(c) * hidden] = val;
  }
}

}  // namespace

extern "C" int hy4_inject_image_embeddings(float* hc_state, const float* emb,
                                           std::uint32_t tok_offset,
                                           std::uint32_t emb_row0,
                                           std::uint32_t count,
                                           std::uint32_t hc,
                                           std::uint32_t hidden) {
  if (hc_state == nullptr || emb == nullptr || count == 0 || hc == 0 ||
      hidden == 0) {
    return 0;
  }
  inject_image_embeddings_kernel<<<dim3((hidden + 255) / 256, count), 256>>>(
      hc_state, emb, tok_offset, emb_row0, count, hc, hidden);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ __launch_bounds__(256) void dfly_slot_prep_batch_kernel(
    const float* __restrict__ dfly_xn, const void* __restrict__ token_embd,
    std::uint32_t embd_type, std::uint32_t vocab,
    const float* __restrict__ hnorm, const float* __restrict__ enorm,
    const std::int32_t* __restrict__ dev_prev_token, Hy4DflySlotMeta meta,
    std::uint32_t block_size, std::uint32_t slot_k, std::uint32_t hidden,
    float eps, float* __restrict__ hs_out, float* __restrict__ cat_out) {
  const std::uint32_t branch = blockIdx.x;
  const std::uint32_t j = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  __shared__ float s_sum[256];

  if (branch == 0u) {
    const std::uint32_t s =
        dev_prev_token != nullptr ? 0u : meta.active[j];
    const float* src =
        dfly_xn + (static_cast<std::uint64_t>(s) * block_size + slot_k) * hidden;
    float* hs_dst =
        hs_out != nullptr ? hs_out + static_cast<std::uint64_t>(j) * hidden
                          : nullptr;
    float* cat_dst = cat_out + static_cast<std::uint64_t>(j) * 2u * hidden;
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = src[i];
      if (hs_dst != nullptr) hs_dst[i] = v;
      sum += v * v;
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (std::uint32_t st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) s_sum[tid] += s_sum[tid + st];
      __syncthreads();
    }
    const float scale = rsqrtf(s_sum[0] / static_cast<float>(hidden) + eps);
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      cat_dst[i] = src[i] * scale * hnorm[i];
    }
  } else {
    const std::int32_t raw_tok =
        dev_prev_token != nullptr ? dev_prev_token[j] : meta.prev_tokens[j];
    const std::uint32_t tok =
        (raw_tok >= 0 && static_cast<std::uint32_t>(raw_tok) < vocab)
            ? static_cast<std::uint32_t>(raw_tok)
            : 0u;
    const std::uint64_t emb_base = static_cast<std::uint64_t>(tok) * hidden;
    float* cat_dst =
        cat_out + static_cast<std::uint64_t>(j) * 2u * hidden + hidden;
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = LoadWeight(token_embd, embd_type, emb_base + i);
      cat_dst[i] = v;
      sum += v * v;
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (std::uint32_t st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) s_sum[tid] += s_sum[tid + st];
      __syncthreads();
    }
    const float scale = rsqrtf(s_sum[0] / static_cast<float>(hidden) + eps);
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      cat_dst[i] = cat_dst[i] * scale * enorm[i];
    }
  }
}

__global__ __launch_bounds__(256) void dfly_slot_prep_batch_dev_kernel(
    const float* __restrict__ dfly_xn, const void* __restrict__ token_embd,
    std::uint32_t embd_type, std::uint32_t vocab,
    const float* __restrict__ hnorm, const float* __restrict__ enorm,
    const Hy4DflySlotMeta* __restrict__ dev_meta, std::uint32_t block_size,
    std::uint32_t slot_k, std::uint32_t hidden, float eps,
    float* __restrict__ hs_out, float* __restrict__ cat_out) {
  const std::uint32_t branch = blockIdx.x;
  const std::uint32_t j = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  __shared__ float s_sum[256];

  if (branch == 0u) {
    const std::uint32_t s = dev_meta->active[j];
    const float* src =
        dfly_xn + (static_cast<std::uint64_t>(s) * block_size + slot_k) * hidden;
    float* hs_dst =
        hs_out != nullptr ? hs_out + static_cast<std::uint64_t>(j) * hidden
                          : nullptr;
    float* cat_dst = cat_out + static_cast<std::uint64_t>(j) * 2u * hidden;
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = src[i];
      if (hs_dst != nullptr) hs_dst[i] = v;
      sum += v * v;
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (std::uint32_t st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) s_sum[tid] += s_sum[tid + st];
      __syncthreads();
    }
    const float scale = rsqrtf(s_sum[0] / static_cast<float>(hidden) + eps);
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      cat_dst[i] = src[i] * scale * hnorm[i];
    }
  } else {
    const std::int32_t raw_tok = dev_meta->prev_tokens[j];
    const std::uint32_t tok =
        (raw_tok >= 0 && static_cast<std::uint32_t>(raw_tok) < vocab)
            ? static_cast<std::uint32_t>(raw_tok)
            : 0u;
    const std::uint64_t emb_base = static_cast<std::uint64_t>(tok) * hidden;
    float* cat_dst =
        cat_out + static_cast<std::uint64_t>(j) * 2u * hidden + hidden;
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = LoadWeight(token_embd, embd_type, emb_base + i);
      cat_dst[i] = v;
      sum += v * v;
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (std::uint32_t st = 128u; st > 0u; st >>= 1u) {
      if (tid < st) s_sum[tid] += s_sum[tid + st];
      __syncthreads();
    }
    const float scale = rsqrtf(s_sum[0] / static_cast<float>(hidden) + eps);
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      cat_dst[i] = cat_dst[i] * scale * enorm[i];
    }
  }
}

}  // namespace

extern "C" int hy4_dfly_slot_prep_batch(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const std::int32_t* dev_prev_token, const Hy4DflySlotMeta* meta,
    std::uint32_t na, std::uint32_t block_size, std::uint32_t slot_k,
    std::uint32_t hidden, float eps, float* hs_out, float* cat_out,
    void* stream) {
  if (dfly_xn == nullptr || token_embd == nullptr || hnorm == nullptr ||
      enorm == nullptr || cat_out == nullptr || na == 0u || na > 16u ||
      block_size == 0u || slot_k >= block_size || hidden == 0u ||
      embd_type > 3u || (dev_prev_token == nullptr && meta == nullptr)) {
    return 0;
  }
  const Hy4DflySlotMeta m = meta != nullptr ? *meta : Hy4DflySlotMeta{};
  dfly_slot_prep_batch_kernel<<<dim3(2u, na), 256, 0,
                                static_cast<hipStream_t>(stream)>>>(
      dfly_xn, token_embd, embd_type, vocab, hnorm, enorm, dev_prev_token, m,
      block_size, slot_k, hidden, eps, hs_out, cat_out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_slot_prep_batch_dev(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const Hy4DflySlotMeta* dev_meta, std::uint32_t na,
    std::uint32_t block_size, std::uint32_t slot_k, std::uint32_t hidden,
    float eps, float* hs_out, float* cat_out, void* stream) {
  if (dfly_xn == nullptr || token_embd == nullptr || hnorm == nullptr ||
      enorm == nullptr || dev_meta == nullptr || cat_out == nullptr ||
      na == 0u || na > 16u || block_size == 0u || slot_k >= block_size ||
      hidden == 0u || embd_type > 3u) {
    return 0;
  }
  dfly_slot_prep_batch_dev_kernel<<<dim3(2u, na), 256, 0,
                                    static_cast<hipStream_t>(stream)>>>(
      dfly_xn, token_embd, embd_type, vocab, hnorm, enorm, dev_meta,
      block_size, slot_k, hidden, eps, hs_out, cat_out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

template <int kPeerMode, bool kHasNext>
__global__ __launch_bounds__(1024, 1) void hc_step_fused_1024_kernel(
    const float* __restrict__ residual, const float* __restrict__ block_in,
    const void* __restrict__ peer, const float* __restrict__ post_norm_w,
    const float* __restrict__ cur_post, const float* __restrict__ next_fn_w,
    const float* __restrict__ next_scale, const float* __restrict__ next_base,
    const float* __restrict__ next_norm_w, float* __restrict__ out_state,
    float* __restrict__ next_pre_out, float* __restrict__ next_post_out,
    float* __restrict__ out_norm_f32, __half* __restrict__ out_norm_f16,
    std::uint32_t hc, std::uint32_t hidden, float rms_eps, float hc_magnitude,
    float hc_eps) {
  extern __shared__ float state[];  // hc * hidden floats (48 KiB for 4 x 3072)
  __shared__ float partial[256];
  __shared__ float cross[8][8];
  __shared__ float s_pre[8];
  __shared__ float s_scale;

  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint64_t tok_h = static_cast<std::uint64_t>(token) * hidden;
  const std::uint64_t streams = static_cast<std::uint64_t>(token) * hc;
  const std::uint32_t cols = hc * hidden;
  const std::uint32_t hidden4 = hidden >> 2;

  // 1) Load block_in (+ optional fused peer add) into state[0..hidden-1].
  for (std::uint32_t i = tid; i < hidden; i += 1024u) {
    const std::uint64_t idx = tok_h + i;
    float v = block_in[idx];
    if constexpr (kPeerMode == 1) {
      v += __half2float(static_cast<const __half*>(peer)[idx]);
    } else if constexpr (kPeerMode == 2) {
      v += static_cast<const float*>(peer)[idx];
    } else if constexpr (kPeerMode == 3) {
      asm volatile("" : "+v"(v));
      v = static_cast<const float*>(peer)[idx] +
          __half2float(__float2half_rn(v));
    } else if constexpr (kPeerMode == 4) {
      float p = static_cast<const float*>(peer)[idx];
      asm volatile("" : "+v"(p));
      v += __half2float(__float2half_rn(p));
    }
    state[i] = v;
  }
  __syncthreads();

  // 2) Exact 256-lane RMSNorm reduction of block_in (matches rms_norm_kernel).
  if (tid < 256u) {
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = state[i];
      sum += v * v;
    }
    partial[tid] = sum;
  }
  __syncthreads();
  for (std::uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) partial[tid] += partial[tid + s];
    __syncthreads();
  }
  if (tid == 0u) {
    s_scale = rsqrtf(partial[0] / static_cast<float>(hidden) + rms_eps);
  }
  __syncthreads();

  const float b_scale = s_scale;
  for (std::uint32_t i = tid; i < hidden; i += 1024u) {
    state[i] =
        state[i] * b_scale * (post_norm_w != nullptr ? post_norm_w[i] : 1.0f);
  }
  __syncthreads();

  // 3) hc_post update: residual + cur_post * block_norm -> out_state & LDS.
  float4 b_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (tid < hidden4) {
    b_reg = reinterpret_cast<const float4*>(state)[tid];
  }
  __syncthreads();
  if (tid < hidden4) {
    const std::uint32_t i = tid * 4u;
    for (std::uint32_t c = 0u; c < hc; ++c) {
      const std::uint64_t at = (streams + c) * hidden + i;
      const float4 r = *reinterpret_cast<const float4*>(residual + at);
      const float p = cur_post[streams + c];
      const float4 n = make_float4(r.x + p * b_reg.x, r.y + p * b_reg.y,
                                   r.z + p * b_reg.z, r.w + p * b_reg.w);
      *reinterpret_cast<float4*>(out_state + at) = n;
      *reinterpret_cast<float4*>(state + c * hidden + i) = n;
    }
  }
  if constexpr (!kHasNext) {
    return;
  }
  __syncthreads();

  // 4) Exact 256-lane state norm + 4x256-thread parallel mix dot products.
  if (tid < 256u) {
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < cols; i += 256u) {
      const float v = state[i];
      sum += v * v;
    }
    partial[tid] = sum;
  }
  __syncthreads();
  for (std::uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) partial[tid] += partial[tid + s];
    __syncthreads();
  }
  if (tid == 0u) {
    s_scale = rsqrtf(partial[0] / static_cast<float>(cols) + rms_eps);
  }
  __syncthreads();

  const std::uint32_t rows = 2u * hc;
  const std::uint32_t r_grp = tid >> 8;     // 0..3
  const std::uint32_t sub = tid & 255u;     // 0..255
  const std::uint32_t sub_wave = sub >> 5;  // 0..7
  const std::uint32_t lane = sub & 31u;
  const std::uint32_t r0 = 2u * r_grp;
  const std::uint32_t r1 = r0 + 1u;
  const float st_scale = s_scale;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if (r0 < rows) {
    const float* w0 = next_fn_w + static_cast<std::uint64_t>(r0) * cols;
    const float* w1 =
        r1 < rows ? (next_fn_w + static_cast<std::uint64_t>(r1) * cols)
                  : nullptr;
    for (std::uint32_t i = sub; i < cols; i += 256u) {
      const float v = state[i] * st_scale;
      acc0 += v * w0[i];
      if (w1 != nullptr) acc1 += v * w1[i];
    }
  }
#pragma unroll
  for (std::uint32_t off = 16u; off > 0u; off >>= 1u) {
    acc0 += __shfl_down(acc0, off);
    acc1 += __shfl_down(acc1, off);
  }
  if (lane == 0u) {
    if (r0 < rows) cross[r0][sub_wave] = acc0;
    if (r1 < rows) cross[r1][sub_wave] = acc1;
  }
  __syncthreads();

  if (tid < hc) {
    float m_pre = 0.0f;
    float m_post = 0.0f;
#pragma unroll
    for (std::uint32_t w = 0u; w < 8u; ++w) {
      m_pre += cross[tid][w];
      m_post += cross[hc + tid][w];
    }
    asm volatile("" : "+v"(m_pre), "+v"(m_post));
    const float pre_logit = m_pre * next_scale[0] + next_base[tid];
    const float post_logit = m_post * next_scale[1] + next_base[hc + tid];
    float pre_v = 1.0f / (1.0f + expf(-pre_logit)) + hc_eps;
    float post_v = hc_magnitude / (1.0f + expf(-post_logit)) + hc_eps;
    asm volatile("" : "+v"(pre_v), "+v"(post_v));
    s_pre[tid] = pre_v;
    if (next_pre_out != nullptr) next_pre_out[streams + tid] = pre_v;
    next_post_out[streams + tid] = post_v;
  }
  __syncthreads();

  // 5) hc_reduce + RMSNorm -> out_norm_f16 (and optional out_norm_f32) from LDS!
  float red_v[4] = {};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t i = tid + static_cast<std::uint32_t>(k) * 1024u;
    if (i < hidden) {
      float value = 0.0f;
      for (std::uint32_t c = 0u; c < hc; ++c) {
        value += state[c * hidden + i] * s_pre[c];
      }
      red_v[k] = value;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const std::uint32_t i = tid + static_cast<std::uint32_t>(k) * 1024u;
    if (i < hidden) state[i] = red_v[k];
  }
  __syncthreads();

  if (tid < 256u) {
    float sum = 0.0f;
    for (std::uint32_t i = tid; i < hidden; i += 256u) {
      const float v = state[i];
      sum += v * v;
    }
    partial[tid] = sum;
  }
  __syncthreads();
  for (std::uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) partial[tid] += partial[tid + s];
    __syncthreads();
  }
  if (tid == 0u) {
    s_scale = rsqrtf(partial[0] / static_cast<float>(hidden) + rms_eps);
  }
  __syncthreads();

  const float rn_scale = s_scale;
  float* orow = out_norm_f32 != nullptr ? (out_norm_f32 + tok_h) : nullptr;
  __half* hrow = out_norm_f16 != nullptr ? (out_norm_f16 + tok_h) : nullptr;
  for (std::uint32_t i = tid; i < hidden; i += 1024u) {
    float val =
        state[i] * rn_scale * (next_norm_w != nullptr ? next_norm_w[i] : 1.0f);
    if (orow != nullptr) orow[i] = val;
    if (hrow != nullptr) {
      asm volatile("" : "+v"(val));
      hrow[i] = __float2half_rn(val);
    }
  }
}

__global__ void stage_bytes_padded_kernel(const std::uint8_t* __restrict__ src,
                                          std::size_t valid_bytes,
                                          std::uint8_t* __restrict__ send,
                                          std::size_t total_bytes,
                                          std::uint32_t* sums,
                                          std::uint32_t* arrivals,
                                          std::uint64_t* ready,
                                          std::uint64_t value) {
  const std::size_t vectors = total_bytes / 16u;
  const std::size_t valid_vecs = valid_bytes / 16u;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * (kSumBlockBytes / 16u);
  const std::size_t end = std::min(vectors, first + (kSumBlockBytes / 16u));
  std::uint32_t sum = 0u;
  for (std::size_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    uint4 q = make_uint4(0u, 0u, 0u, 0u);
    if (i < valid_vecs) {
      q = reinterpret_cast<const uint4*>(src)[i];
    } else if (i * 16u < valid_bytes) {
      __builtin_memcpy(&q, src + i * 16u, valid_bytes - i * 16u);
    }
    reinterpret_cast<uint4*>(send)[i] = q;
    sum += q.x + q.y + q.z + q.w;
  }
  if (blockIdx.x + 1u == gridDim.x) {
    for (std::size_t b = vectors * 16u + threadIdx.x; b < total_bytes;
         b += blockDim.x) {
      send[b] = (b < valid_bytes) ? src[b] : 0u;
    }
  }
  __shared__ std::uint32_t warp_sums[kStageWarps];
  const std::uint32_t total = BlockSum(sum, warp_sums);
  if (threadIdx.x == 0u) {
    sums[blockIdx.x] = total ^ SumMask(value, blockIdx.x);
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0u) {
    if (gridDim.x == 1u) {
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (__hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_SYSTEM) +
                   1u ==
               gridDim.x) {
      __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

__global__ void stage_f16_padded_kernel(const float* __restrict__ partial,
                                        std::size_t valid_count,
                                        __half* __restrict__ send,
                                        std::size_t total_count,
                                        std::uint32_t* sums,
                                        std::uint32_t* arrivals,
                                        std::uint64_t* ready,
                                        std::uint64_t value) {
  const std::size_t vectors = total_count / 8u;
  const std::size_t valid_vecs = valid_count / 8u;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * (kSumBlockBytes / 16u);
  const std::size_t end = std::min(vectors, first + (kSumBlockBytes / 16u));
  std::uint32_t sum = 0u;
  for (std::size_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    uint4 words = make_uint4(0u, 0u, 0u, 0u);
    if (i < valid_vecs) {
      const float4 a = reinterpret_cast<const float4*>(partial)[2u * i];
      const float4 b = reinterpret_cast<const float4*>(partial)[2u * i + 1u];
      const __half2 h[4] = {__floats2half2_rn(a.x, a.y),
                            __floats2half2_rn(a.z, a.w),
                            __floats2half2_rn(b.x, b.y),
                            __floats2half2_rn(b.z, b.w)};
      __builtin_memcpy(&words, h, sizeof(words));
    } else if (i * 8u < valid_count) {
      __half h[8] = {};
      for (std::size_t e = 0u; e < 8u && i * 8u + e < valid_count; ++e) {
        h[e] = __float2half_rn(partial[i * 8u + e]);
      }
      __builtin_memcpy(&words, h, sizeof(words));
    }
    reinterpret_cast<uint4*>(send)[i] = words;
    sum += words.x + words.y + words.z + words.w;
  }
  if (blockIdx.x + 1u == gridDim.x) {
    for (std::size_t i = vectors * 8u + threadIdx.x; i < total_count;
         i += blockDim.x) {
      send[i] =
          (i < valid_count) ? __float2half_rn(partial[i]) : __float2half(0.0f);
    }
  }
  __shared__ std::uint32_t warp_sums[kStageWarps];
  const std::uint32_t total = BlockSum(sum, warp_sums);
  if (threadIdx.x == 0u) {
    sums[blockIdx.x] = total ^ SumMask(value, blockIdx.x);
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0u) {
    if (gridDim.x == 1u) {
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (__hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                                      __HIP_MEMORY_SCOPE_SYSTEM) +
                   1u ==
               gridDim.x) {
      __hip_atomic_store(arrivals, 0u, __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
      __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    }
  }
}

template <int kPeerMode>
__global__ __launch_bounds__(256) void sp2_finish_rs_kernel(
    float* __restrict__ local_own, const void* __restrict__ peer,
    __half* __restrict__ out_f16, std::uint32_t count) {
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += stride) {
    float v = local_own[i];
    if constexpr (kPeerMode == 1) {
      v += __half2float(static_cast<const __half*>(peer)[i]);
    } else if constexpr (kPeerMode == 2) {
      v += static_cast<const float*>(peer)[i];
    } else if constexpr (kPeerMode == 3) {
      asm volatile("" : "+v"(v));
      v = static_cast<const float*>(peer)[i] +
          __half2float(__float2half_rn(v));
    } else if constexpr (kPeerMode == 4) {
      float p = static_cast<const float*>(peer)[i];
      asm volatile("" : "+v"(p));
      v += __half2float(__float2half_rn(p));
    }
    if (out_f16 != nullptr) {
      asm volatile("" : "+v"(v));
      out_f16[i] = __float2half_rn(v);
    } else {
      local_own[i] = v;
    }
  }
}

__global__ __launch_bounds__(256) void sp2_pack_attn_kernel(
    const __half* __restrict__ own_qr_f16,
    const __half* __restrict__ own_kv_f16,
    const float* __restrict__ own_iv, const float* __restrict__ own_ig,
    const float* __restrict__ own_idx_w, std::uint8_t* __restrict__ pack_out,
    std::uint32_t own_rows, std::uint32_t max_rows, std::uint32_t q_lora_rank,
    std::uint32_t kv_width, std::uint32_t idx_width, std::uint32_t idx_heads,
    int has_idx) {
  const std::size_t qr_elems = static_cast<std::size_t>(own_rows) * q_lora_rank;
  const std::size_t kv_elems = static_cast<std::size_t>(own_rows) * kv_width;
  const std::size_t off_kv =
      static_cast<std::size_t>(max_rows) * q_lora_rank * sizeof(__half);
  const std::size_t off_iv =
      off_kv + static_cast<std::size_t>(max_rows) * kv_width * sizeof(__half);
  const std::size_t off_ig =
      off_iv + static_cast<std::size_t>(max_rows) * idx_width * sizeof(float);
  const std::size_t off_iw =
      off_ig + static_cast<std::size_t>(max_rows) * idx_width * sizeof(float);

  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;

  auto* dst_qr = reinterpret_cast<__half*>(pack_out);
  for (std::size_t i = tid * 8u; i < qr_elems; i += stride * 8u) {
    *reinterpret_cast<uint4*>(dst_qr + i) =
        *reinterpret_cast<const uint4*>(own_qr_f16 + i);
  }
  auto* dst_kv = reinterpret_cast<__half*>(pack_out + off_kv);
  for (std::size_t i = tid * 8u; i < kv_elems; i += stride * 8u) {
    *reinterpret_cast<uint4*>(dst_kv + i) =
        *reinterpret_cast<const uint4*>(own_kv_f16 + i);
  }
  if (has_idx != 0) {
    const std::size_t iv_elems = static_cast<std::size_t>(own_rows) * idx_width;
    const std::size_t iw_elems = static_cast<std::size_t>(own_rows) * idx_heads;
    auto* dst_iv = reinterpret_cast<float*>(pack_out + off_iv);
    auto* dst_ig = reinterpret_cast<float*>(pack_out + off_ig);
    auto* dst_iw = reinterpret_cast<float*>(pack_out + off_iw);
    for (std::size_t i = tid * 4u; i < iv_elems; i += stride * 4u) {
      *reinterpret_cast<float4*>(dst_iv + i) =
          *reinterpret_cast<const float4*>(own_iv + i);
      *reinterpret_cast<float4*>(dst_ig + i) =
          *reinterpret_cast<const float4*>(own_ig + i);
    }
    for (std::size_t i = tid * 4u; i < iw_elems; i += stride * 4u) {
      *reinterpret_cast<float4*>(dst_iw + i) =
          *reinterpret_cast<const float4*>(own_idx_w + i);
    }
  }
}

__global__ __launch_bounds__(256) void sp2_unpack_attn_kernel(
    const std::uint8_t* __restrict__ own_pack,
    const std::uint8_t* __restrict__ peer_pack,
    __half* __restrict__ full_qr_f16, __half* __restrict__ kv_cache_f16,
    float* __restrict__ full_iv, float* __restrict__ full_ig,
    float* __restrict__ full_idx_w, std::uint32_t own_row0,
    std::uint32_t own_rows, std::uint32_t peer_row0, std::uint32_t peer_rows,
    std::uint32_t max_rows, std::uint32_t start_pos, std::uint32_t kv_ring_rows,
    std::uint32_t q_lora_rank, std::uint32_t kv_width, std::uint32_t idx_width,
    std::uint32_t idx_heads, int has_idx) {
  const std::size_t off_kv =
      static_cast<std::size_t>(max_rows) * q_lora_rank * sizeof(__half);
  const std::size_t off_iv =
      off_kv + static_cast<std::size_t>(max_rows) * kv_width * sizeof(__half);
  const std::size_t off_ig =
      off_iv + static_cast<std::size_t>(max_rows) * idx_width * sizeof(float);
  const std::size_t off_iw =
      off_ig + static_cast<std::size_t>(max_rows) * idx_width * sizeof(float);

  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;

  // 1) Peer qr_norm_f16 -> full_qr_f16[peer_row0 .. peer_row0 + peer_rows)
  const auto* peer_qr = reinterpret_cast<const __half*>(peer_pack);
  __half* dst_peer_qr =
      full_qr_f16 + static_cast<std::size_t>(peer_row0) * q_lora_rank;
  const std::size_t peer_qr_elems =
      static_cast<std::size_t>(peer_rows) * q_lora_rank;
  for (std::size_t i = tid * 8u; i < peer_qr_elems; i += stride * 8u) {
    *reinterpret_cast<uint4*>(dst_peer_qr + i) =
        *reinterpret_cast<const uint4*>(peer_qr + i);
  }

  // 2) Scatter BOTH own_kv and peer_kv into kv_cache_f16 ring/flat!
  const std::uint32_t total_rows = own_rows + peer_rows;
  const std::uint32_t kv_vecs = kv_width / 8u;
  const std::size_t total_kv_vecs =
      static_cast<std::size_t>(total_rows) * kv_vecs;
  const auto* own_kv = reinterpret_cast<const __half*>(own_pack + off_kv);
  const auto* peer_kv = reinterpret_cast<const __half*>(peer_pack + off_kv);
  for (std::size_t v = tid; v < total_kv_vecs; v += stride) {
    const std::uint32_t t = static_cast<std::uint32_t>(v / kv_vecs);
    const std::uint32_t c8 = static_cast<std::uint32_t>(v % kv_vecs) * 8u;
    const bool is_own = (t >= own_row0 && t < own_row0 + own_rows);
    const __half* src_kv =
        is_own ? (own_kv + static_cast<std::size_t>(t - own_row0) * kv_width + c8)
               : (peer_kv + static_cast<std::size_t>(t - peer_row0) * kv_width + c8);
    const std::uint32_t phys =
        kv_ring_rows != 0u ? ((start_pos + t) % kv_ring_rows) : (start_pos + t);
    *reinterpret_cast<uint4*>(
        kv_cache_f16 + static_cast<std::size_t>(phys) * kv_width + c8) =
        *reinterpret_cast<const uint4*>(src_kv);
  }

  // 3) Unpack peer iv, ig, idx_w (own iv, ig, idx_w are written directly at
  //    own_row0 by the caller, or unpacked from own_pack here so caller can use
  //    base 0 cleanly!). Let's unpack BOTH own_pack and peer_pack into full!
  if (has_idx != 0) {
    const auto* o_iv = reinterpret_cast<const float*>(own_pack + off_iv);
    const auto* o_ig = reinterpret_cast<const float*>(own_pack + off_ig);
    const auto* o_iw = reinterpret_cast<const float*>(own_pack + off_iw);
    const auto* p_iv = reinterpret_cast<const float*>(peer_pack + off_iv);
    const auto* p_ig = reinterpret_cast<const float*>(peer_pack + off_ig);
    const auto* p_iw = reinterpret_cast<const float*>(peer_pack + off_iw);
    const std::size_t o_iv_e = static_cast<std::size_t>(own_rows) * idx_width;
    const std::size_t p_iv_e = static_cast<std::size_t>(peer_rows) * idx_width;
    float* f_o_iv = full_iv + static_cast<std::size_t>(own_row0) * idx_width;
    float* f_o_ig = full_ig + static_cast<std::size_t>(own_row0) * idx_width;
    float* f_p_iv = full_iv + static_cast<std::size_t>(peer_row0) * idx_width;
    float* f_p_ig = full_ig + static_cast<std::size_t>(peer_row0) * idx_width;
    for (std::size_t i = tid * 4u; i < o_iv_e; i += stride * 4u) {
      *reinterpret_cast<float4*>(f_o_iv + i) =
          *reinterpret_cast<const float4*>(o_iv + i);
      *reinterpret_cast<float4*>(f_o_ig + i) =
          *reinterpret_cast<const float4*>(o_ig + i);
    }
    for (std::size_t i = tid * 4u; i < p_iv_e; i += stride * 4u) {
      *reinterpret_cast<float4*>(f_p_iv + i) =
          *reinterpret_cast<const float4*>(p_iv + i);
      *reinterpret_cast<float4*>(f_p_ig + i) =
          *reinterpret_cast<const float4*>(p_ig + i);
    }
    const std::size_t o_iw_e = static_cast<std::size_t>(own_rows) * idx_heads;
    const std::size_t p_iw_e = static_cast<std::size_t>(peer_rows) * idx_heads;
    float* f_o_iw = full_idx_w + static_cast<std::size_t>(own_row0) * idx_heads;
    float* f_p_iw =
        full_idx_w + static_cast<std::size_t>(peer_row0) * idx_heads;
    for (std::size_t i = tid * 4u; i < o_iw_e; i += stride * 4u) {
      *reinterpret_cast<float4*>(f_o_iw + i) =
          *reinterpret_cast<const float4*>(o_iw + i);
    }
    for (std::size_t i = tid * 4u; i < p_iw_e; i += stride * 4u) {
      *reinterpret_cast<float4*>(f_p_iw + i) =
          *reinterpret_cast<const float4*>(p_iw + i);
    }
  }
}

__global__ __launch_bounds__(256) void sp2_pack_moe_kernel(
    const __half* __restrict__ own_x_f16,
    const std::int32_t* __restrict__ own_sel,
    const float* __restrict__ own_w, std::uint8_t* __restrict__ pack_out,
    std::uint32_t own_rows, std::uint32_t max_rows, std::uint32_t latent,
    std::uint32_t used) {
  const std::size_t x_elems = static_cast<std::size_t>(own_rows) * latent;
  const std::size_t s_elems = static_cast<std::size_t>(own_rows) * used;
  const std::size_t off_sel =
      static_cast<std::size_t>(max_rows) * latent * sizeof(__half);
  const std::size_t off_w =
      off_sel + static_cast<std::size_t>(max_rows) * used * sizeof(std::uint16_t);

  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;

  auto* dst_x = reinterpret_cast<__half*>(pack_out);
  for (std::size_t i = tid * 8u; i < x_elems; i += stride * 8u) {
    *reinterpret_cast<uint4*>(dst_x + i) =
        *reinterpret_cast<const uint4*>(own_x_f16 + i);
  }
  auto* dst_sel = reinterpret_cast<std::uint16_t*>(pack_out + off_sel);
  auto* dst_w = reinterpret_cast<float*>(pack_out + off_w);
  for (std::size_t i = tid; i < s_elems; i += stride) {
    dst_sel[i] = static_cast<std::uint16_t>(own_sel[i]);
    dst_w[i] = own_w[i];
  }
}

__global__ __launch_bounds__(256) void sp2_unpack_moe_kernel(
    const std::uint8_t* __restrict__ peer_pack,
    __half* __restrict__ full_x_f16, std::int32_t* __restrict__ full_sel,
    float* __restrict__ full_w, std::uint32_t peer_row0,
    std::uint32_t peer_rows, std::uint32_t max_rows, std::uint32_t latent,
    std::uint32_t used) {
  const std::size_t x_elems = static_cast<std::size_t>(peer_rows) * latent;
  const std::size_t s_elems = static_cast<std::size_t>(peer_rows) * used;
  const std::size_t off_sel =
      static_cast<std::size_t>(max_rows) * latent * sizeof(__half);
  const std::size_t off_w =
      off_sel + static_cast<std::size_t>(max_rows) * used * sizeof(std::uint16_t);

  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;

  const auto* src_x = reinterpret_cast<const __half*>(peer_pack);
  __half* dst_x = full_x_f16 + static_cast<std::size_t>(peer_row0) * latent;
  for (std::size_t i = tid * 8u; i < x_elems; i += stride * 8u) {
    *reinterpret_cast<uint4*>(dst_x + i) =
        *reinterpret_cast<const uint4*>(src_x + i);
  }
  const auto* src_sel =
      reinterpret_cast<const std::uint16_t*>(peer_pack + off_sel);
  const auto* src_w = reinterpret_cast<const float*>(peer_pack + off_w);
  std::int32_t* dst_sel = full_sel + static_cast<std::size_t>(peer_row0) * used;
  float* dst_w = full_w + static_cast<std::size_t>(peer_row0) * used;
  for (std::size_t i = tid; i < s_elems; i += stride) {
    dst_sel[i] = static_cast<std::int32_t>(src_sel[i]);
    dst_w[i] = src_w[i];
  }
}

__global__ __launch_bounds__(256) void sp2_pack_sel_u16_kernel(
    const std::int32_t* __restrict__ src, std::uint16_t* __restrict__ dst,
    std::uint32_t valid_count, std::uint32_t total_count) {
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < total_count; i += stride) {
    if (i < valid_count) {
      const std::int32_t v = src[i];
      dst[i] = v < 0 ? 0xffffu : static_cast<std::uint16_t>(v);
    } else {
      dst[i] = 0xffffu;
    }
  }
}

__global__ __launch_bounds__(256) void sp2_unpack_sel_u16_kernel(
    const std::uint16_t* __restrict__ src, std::int32_t* __restrict__ dst,
    std::uint32_t valid_count) {
  const std::size_t tid =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < valid_count; i += stride) {
    const std::uint16_t v = src[i];
    dst[i] = v == 0xffffu ? -1 : static_cast<std::int32_t>(v);
  }
}

}  // namespace

extern "C" int hy4_hc_step_fused_f16(
    const float* residual, const float* block_in, const void* peer,
    int peer_mode, const float* post_norm_w, const float* cur_post,
    const float* next_fn_w, const float* next_scale, const float* next_base,
    const float* next_norm_w, float* out_state, float* next_pre_out,
    float* next_post_out, float* out_norm_f32, void* out_norm_f16,
    std::uint32_t hc, std::uint32_t hidden, std::uint32_t tokens,
    float rms_eps, float hc_magnitude, float hc_eps) {
  if (residual == nullptr || block_in == nullptr || cur_post == nullptr ||
      out_state == nullptr || hc == 0u || hc > 4u || hidden == 0u ||
      hidden > 4096u || (hidden % 4u) != 0u || tokens == 0u) {
    return 0;
  }
  const bool has_next = (next_fn_w != nullptr);
  if (has_next && (next_scale == nullptr || next_base == nullptr ||
                   next_post_out == nullptr ||
                   (out_norm_f32 == nullptr && out_norm_f16 == nullptr))) {
    return 0;
  }
  if (peer_mode != 0 && peer == nullptr) return 0;
  const std::size_t shared =
      static_cast<std::size_t>(hc) * hidden * sizeof(float);
  if (shared + 1536u > 64u * 1024u) return 0;

  auto launch = [&](auto pm_tag, auto nx_tag) {
    constexpr int kPM = decltype(pm_tag)::value;
    constexpr bool kNX = decltype(nx_tag)::value;
    hc_step_fused_1024_kernel<kPM, kNX><<<tokens, 1024, shared>>>(
        residual, block_in, peer, post_norm_w, cur_post, next_fn_w, next_scale,
        next_base, next_norm_w, out_state, next_pre_out, next_post_out,
        out_norm_f32, static_cast<__half*>(out_norm_f16), hc, hidden, rms_eps,
        hc_magnitude, hc_eps);
  };

#define HY4_DISPATCH_PM(PM)                                              \
  case PM:                                                               \
    if (has_next) {                                                      \
      launch(std::integral_constant<int, PM>{}, std::true_type{});       \
    } else {                                                             \
      launch(std::integral_constant<int, PM>{}, std::false_type{});      \
    }                                                                    \
    break;
  switch (peer_mode) {
    HY4_DISPATCH_PM(0)
    HY4_DISPATCH_PM(1)
    HY4_DISPATCH_PM(2)
    HY4_DISPATCH_PM(3)
    HY4_DISPATCH_PM(4)
    default:
      return 0;
  }
#undef HY4_DISPATCH_PM
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_stage_bytes_padded(const void* payload,
                                      std::size_t valid_bytes, void* send,
                                      std::size_t total_bytes,
                                      std::uint32_t* sums,
                                      std::uint32_t* arrivals,
                                      std::uint64_t* ready,
                                      std::uint64_t value) {
  if ((valid_bytes > 0u && payload == nullptr) || send == nullptr ||
      sums == nullptr || total_bytes == 0u || valid_bytes > total_bytes) {
    return 0;
  }
  const auto blocks =
      static_cast<unsigned>((total_bytes + kSumBlockBytes - 1u) / kSumBlockBytes);
  stage_bytes_padded_kernel<<<blocks, kStageThreads>>>(
      static_cast<const std::uint8_t*>(payload), valid_bytes,
      static_cast<std::uint8_t*>(send), total_bytes, sums, arrivals, ready,
      value);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_stage_f16_padded(const float* partial,
                                    std::uint32_t valid_count, void* send,
                                    std::uint32_t total_count,
                                    std::uint32_t* sums,
                                    std::uint32_t* arrivals,
                                    std::uint64_t* ready,
                                    std::uint64_t value) {
  if ((valid_count > 0u && partial == nullptr) || send == nullptr ||
      sums == nullptr || total_count == 0u || valid_count > total_count) {
    return 0;
  }
  const std::size_t total_bytes =
      static_cast<std::size_t>(total_count) * sizeof(__half);
  const auto blocks =
      static_cast<unsigned>((total_bytes + kSumBlockBytes - 1u) / kSumBlockBytes);
  stage_f16_padded_kernel<<<blocks, kStageThreads>>>(
      partial, valid_count, static_cast<__half*>(send), total_count, sums,
      arrivals, ready, value);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_finish_rs(float* local_own, const void* peer,
                                 std::uint32_t count, int peer_mode,
                                 void* out_f16) {
  if (local_own == nullptr || peer == nullptr || count == 0u) return 0;
  const unsigned blocks = static_cast<unsigned>(
      std::min<std::size_t>(2048u, (count + 255u) / 256u));
  __half* out_h = static_cast<__half*>(out_f16);
  switch (peer_mode) {
    case 1:
      sp2_finish_rs_kernel<1><<<blocks, 256>>>(local_own, peer, out_h, count);
      break;
    case 2:
      sp2_finish_rs_kernel<2><<<blocks, 256>>>(local_own, peer, out_h, count);
      break;
    case 3:
      sp2_finish_rs_kernel<3><<<blocks, 256>>>(local_own, peer, out_h, count);
      break;
    case 4:
      sp2_finish_rs_kernel<4><<<blocks, 256>>>(local_own, peer, out_h, count);
      break;
    default:
      return 0;
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_pack_attn(
    const void* own_qr_f16, const void* own_kv_f16, const float* own_iv,
    const float* own_ig, const float* own_idx_w, void* pack_out,
    std::uint32_t own_rows, std::uint32_t max_rows, std::uint32_t q_lora_rank,
    std::uint32_t kv_width, std::uint32_t idx_width, std::uint32_t idx_heads,
    int has_idx) {
  if (own_qr_f16 == nullptr || own_kv_f16 == nullptr || pack_out == nullptr ||
      own_rows == 0u || own_rows > max_rows || (q_lora_rank % 8u) != 0u ||
      (kv_width % 8u) != 0u) {
    return 0;
  }
  if (has_idx != 0 &&
      (own_iv == nullptr || own_ig == nullptr || own_idx_w == nullptr ||
       (idx_width % 4u) != 0u || (idx_heads % 4u) != 0u)) {
    return 0;
  }
  sp2_pack_attn_kernel<<<1024, 256>>>(
      static_cast<const __half*>(own_qr_f16),
      static_cast<const __half*>(own_kv_f16), own_iv, own_ig, own_idx_w,
      static_cast<std::uint8_t*>(pack_out), own_rows, max_rows, q_lora_rank,
      kv_width, idx_width, idx_heads, has_idx);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_unpack_attn(
    const void* own_pack, const void* peer_pack, void* full_qr_f16,
    void* kv_cache_f16, float* full_iv, float* full_ig, float* full_idx_w,
    std::uint32_t own_row0, std::uint32_t own_rows, std::uint32_t peer_row0,
    std::uint32_t peer_rows, std::uint32_t max_rows, std::uint32_t start_pos,
    std::uint32_t kv_ring_rows, std::uint32_t q_lora_rank,
    std::uint32_t kv_width, std::uint32_t idx_width, std::uint32_t idx_heads,
    int has_idx) {
  if (own_pack == nullptr || peer_pack == nullptr || full_qr_f16 == nullptr ||
      kv_cache_f16 == nullptr || own_rows == 0u || peer_rows == 0u ||
      own_rows > max_rows || peer_rows > max_rows ||
      (q_lora_rank % 8u) != 0u || (kv_width % 8u) != 0u) {
    return 0;
  }
  if (has_idx != 0 &&
      (full_iv == nullptr || full_ig == nullptr || full_idx_w == nullptr)) {
    return 0;
  }
  sp2_unpack_attn_kernel<<<1024, 256>>>(
      static_cast<const std::uint8_t*>(own_pack),
      static_cast<const std::uint8_t*>(peer_pack),
      static_cast<__half*>(full_qr_f16), static_cast<__half*>(kv_cache_f16),
      full_iv, full_ig, full_idx_w, own_row0, own_rows, peer_row0, peer_rows,
      max_rows, start_pos, kv_ring_rows, q_lora_rank, kv_width, idx_width,
      idx_heads, has_idx);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_pack_moe(const void* own_x_f16,
                                const std::int32_t* own_sel,
                                const float* own_w, void* pack_out,
                                std::uint32_t own_rows, std::uint32_t max_rows,
                                std::uint32_t latent, std::uint32_t used) {
  if (own_x_f16 == nullptr || own_sel == nullptr || own_w == nullptr ||
      pack_out == nullptr || own_rows == 0u || own_rows > max_rows ||
      (latent % 8u) != 0u || used == 0u) {
    return 0;
  }
  sp2_pack_moe_kernel<<<1024, 256>>>(
      static_cast<const __half*>(own_x_f16), own_sel, own_w,
      static_cast<std::uint8_t*>(pack_out), own_rows, max_rows, latent, used);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_unpack_moe(const void* peer_pack, void* full_x_f16,
                                  std::int32_t* full_sel, float* full_w,
                                  std::uint32_t peer_row0,
                                  std::uint32_t peer_rows,
                                  std::uint32_t max_rows, std::uint32_t latent,
                                  std::uint32_t used) {
  if (peer_pack == nullptr || full_x_f16 == nullptr || full_sel == nullptr ||
      full_w == nullptr || peer_rows == 0u || peer_rows > max_rows ||
      (latent % 8u) != 0u || used == 0u) {
    return 0;
  }
  sp2_unpack_moe_kernel<<<1024, 256>>>(
      static_cast<const std::uint8_t*>(peer_pack),
      static_cast<__half*>(full_x_f16), full_sel, full_w, peer_row0, peer_rows,
      max_rows, latent, used);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_pack_sel_u16(const std::int32_t* src, void* dst_u16,
                                    std::uint32_t valid_count,
                                    std::uint32_t total_count) {
  if ((valid_count > 0u && src == nullptr) || dst_u16 == nullptr ||
      total_count == 0u || valid_count > total_count) {
    return 0;
  }
  const unsigned blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024u, (total_count + 255u) / 256u));
  sp2_pack_sel_u16_kernel<<<blocks, 256>>>(
      src, static_cast<std::uint16_t*>(dst_u16), valid_count, total_count);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_sp2_unpack_sel_u16(const void* peer_u16,
                                      std::int32_t* dst_peer,
                                      std::uint32_t valid_count) {
  if (valid_count == 0u) return 1;
  if (peer_u16 == nullptr || dst_peer == nullptr) return 0;
  const unsigned blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024u, (valid_count + 255u) / 256u));
  sp2_unpack_sel_u16_kernel<<<blocks, 256>>>(
      static_cast<const std::uint16_t*>(peer_u16), dst_peer, valid_count);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
