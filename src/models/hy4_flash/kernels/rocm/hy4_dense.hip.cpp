#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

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

extern "C" int hy4_rms_norm(const float* x, const float* weight, float* out,
                            std::uint32_t rows, std::uint32_t cols, float eps) {
  if (x == nullptr || out == nullptr || rows == 0 || cols == 0) return 0;
  rms_norm_kernel<<<rows, 256>>>(x, weight, out, rows, cols, eps);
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

// Quantize one dense matrix (F32 or BF16) to Q8_0 blocks on the GPU. Used to
// halve the output-head traffic: 120832x3072 BF16 is 742 MB read per token.
template <typename T>
__global__ void quantize_q8_0_kernel(const T* __restrict__ src,
                                     Q8Block* __restrict__ dst,
                                     std::uint64_t blocks) {
  const std::uint64_t b = static_cast<std::uint64_t>(blockIdx.x) *
                              (blockDim.x / 32) +
                          threadIdx.x / 32;
  if (b >= blocks) return;
  const std::uint32_t lane = threadIdx.x % 32;
  const T* row = src + b * 32;
  float v = static_cast<float>(row[lane]);
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffffffffffULL, amax, off));
  const float d = amax / 127.0f;
  const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(v / d));
  dst[b].qs[lane] = static_cast<std::int8_t>(q);
  if (lane == 0) dst[b].d = __float2half_rn(d);
}

extern "C" int hy4_quantize_q8_0(const void* src, std::uint32_t type,
                                 void* dst, std::uint64_t count) {
  if (src == nullptr || dst == nullptr || count == 0 || count % 32 != 0 ||
      type > 2) {
    return 0;
  }
  const std::uint64_t blocks = count / 32;
  const std::uint32_t threads = 256;
  const std::uint32_t warps = threads / 32;
  const std::uint32_t grid =
      static_cast<std::uint32_t>((blocks + warps - 1) / warps);
  if (type == 0) {
    quantize_q8_0_kernel<float><<<grid, threads>>>(
        static_cast<const float*>(src), static_cast<Q8Block*>(dst), blocks);
  } else if (type == 1) {
    quantize_q8_0_kernel<__half><<<grid, threads>>>(
        static_cast<const __half*>(src), static_cast<Q8Block*>(dst), blocks);
  } else {
    quantize_q8_0_kernel<__hip_bfloat16><<<grid, threads>>>(
        static_cast<const __hip_bfloat16*>(src), static_cast<Q8Block*>(dst),
        blocks);
  }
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
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  float sum = 0.0f;
  for (std::uint32_t c = 0; c < hc; ++c) {
    sum += x[(static_cast<std::uint64_t>(t) * hc + c) * hidden + i] *
           weights[static_cast<std::uint64_t>(t) * hc + c];
  }
  out[static_cast<std::uint64_t>(t) * hidden + i] = sum;
}

__global__ void hc_post_batch_kernel(const float* residual,
                                     const float* block, const float* post,
                                     std::uint32_t hc, std::uint32_t hidden,
                                     float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t c = blockIdx.y;
  const std::uint32_t i = blockIdx.z * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  out[(static_cast<std::uint64_t>(t) * hc + c) * hidden + i] =
      residual[(static_cast<std::uint64_t>(t) * hc + c) * hidden + i] +
      post[static_cast<std::uint64_t>(t) * hc + c] *
          block[static_cast<std::uint64_t>(t) * hidden + i];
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
  float acc[kTokens];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) acc[t] = 0.0F;
  const std::uint32_t tn = tokens < kTokens ? tokens : kTokens;
  for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
    const float wv = static_cast<float>(wr[i]);
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
      if (static_cast<std::uint32_t>(t) < tn)
        acc[t] += wv * x[static_cast<std::uint64_t>(t) * cols + i];
    }
  }
  __shared__ float red[kTokens][256];
#pragma unroll
  for (int t = 0; t < kTokens; ++t) red[t][tid] = acc[t];
  __syncthreads();
  if (tid < tn) {
    float v = 0.0F;
    for (std::uint32_t i = 0; i < blockDim.x; ++i) v += red[tid][i];
    out[static_cast<std::uint64_t>(tid) * rows + row] = v;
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
  // Round the token count up to the smallest supported tile: the kernel
  // computes only the first `tokens` columns, so a wider tile is just slack.
#define HY4_RUN(N)                                                       \
  dense_matmul_warp_kernel<T, N><<<blocks, 32 * kWarpsPerBlock>>>(       \
      wt, x, out, rows, tokens, cols)
  if (tokens <= 2) {
    HY4_RUN(2);
  } else if (tokens <= 4) {
    HY4_RUN(4);
  } else if (tokens <= 8) {
    HY4_RUN(8);
  } else if (tokens <= 16) {
    HY4_RUN(16);
  } else if (tokens <= 32) {
    HY4_RUN(32);
  } else if (tokens <= 48) {
    HY4_RUN(48);
  } else if (tokens <= 64) {
    HY4_RUN(64);
  } else if (tokens <= 128) {
    HY4_RUN(128);
  } else {
    HY4_RUN(256);
  }
#undef HY4_RUN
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
    if (rows <= 4096 && tokens <= 16) {                                 \
      const std::uint32_t tn = tokens < 16 ? tokens : 16;                 \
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

extern "C" int hy4_embedding_batch(const void* table, std::uint32_t type,
                                   const std::int32_t* tokens,
                                   std::uint32_t n_tokens,
                                   std::uint32_t vocab,
                                   std::uint32_t hidden,
                                   std::uint32_t hc, float* out) {
  if (table == nullptr || tokens == nullptr || out == nullptr ||
      n_tokens == 0 || hidden == 0 || hc == 0 || type > 3) {
    return 0;
  }
  embedding_batch_kernel<<<dim3((hidden + 255) / 256, n_tokens), 256>>>(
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
  hc_reduce_batch_kernel<<<dim3(tokens, (hidden + 255) / 256), 256>>>(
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
  hc_post_batch_kernel<<<dim3(tokens, hc, (hidden + 255) / 256), 256>>>(
      residual, block, post, hc, hidden, out);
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
__global__ void hy4_stage_partial_kernel(const float* __restrict__ partial,
                                         float* __restrict__ send,
                                         std::size_t count,
                                         std::uint32_t* arrivals,
                                         std::uint64_t* ready,
                                         std::uint64_t value) {
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  const std::size_t first =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t vectors = count / 4;
  for (std::size_t i = first; i < vectors; i += stride)
    reinterpret_cast<float4*>(send)[i] =
        reinterpret_cast<const float4*>(partial)[i];
  for (std::size_t i = vectors * 4 + first; i < count; i += stride)
    send[i] = partial[i];
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_SYSTEM) +
              1 ==
          gridDim.x) {
    __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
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
                                 std::size_t count, std::uint32_t* arrivals,
                                 std::uint64_t* ready, std::uint64_t value) {
  const std::size_t threads = std::max<std::size_t>(1, count / 4);
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>(1024, (threads + 255) / 256));
  hy4_stage_partial_kernel<<<blocks, 256>>>(partial, send, count, arrivals,
                                            ready, value);
  return 1;
}

extern "C" int hy4_wait_value(const std::uint64_t* flag, std::uint64_t value,
                              std::uint64_t ticks,
                              std::uint32_t* timed_out) {
  hy4_wait_value_kernel<<<1, 1>>>(flag, value, ticks, timed_out);
  return 1;
}
