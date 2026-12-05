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
                            std::uint32_t rows, std::uint32_t cols, float eps) {
  if (x == nullptr || out == nullptr || rows == 0 || cols == 0) return 0;
  rms_norm_kernel<<<rows, 256>>>(x, weight, out, rows, cols, eps);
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
  hc_reduce_norm_kernel<<<tokens, kHcRowThreads, shared>>>(x, weights, weight,
                                                           out, hc, hidden,
                                                           eps);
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
  if (threadIdx.x == 0 &&
      __hip_atomic_fetch_add(arrivals, 1u, __ATOMIC_ACQ_REL,
                             __HIP_MEMORY_SCOPE_SYSTEM) +
              1 ==
          gridDim.x) {
    __hip_atomic_store(ready, value, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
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

}  // namespace

extern "C" int hy4_dfly_slot_prep_batch(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const std::int32_t* dev_prev_token, const Hy4DflySlotMeta* meta,
    std::uint32_t na, std::uint32_t block_size, std::uint32_t slot_k,
    std::uint32_t hidden, float eps, float* hs_out, float* cat_out) {
  if (dfly_xn == nullptr || token_embd == nullptr || hnorm == nullptr ||
      enorm == nullptr || cat_out == nullptr || na == 0u || na > 8u ||
      block_size == 0u || slot_k >= block_size || hidden == 0u ||
      embd_type > 3u || (dev_prev_token == nullptr && meta == nullptr)) {
    return 0;
  }
  const Hy4DflySlotMeta m = meta != nullptr ? *meta : Hy4DflySlotMeta{};
  dfly_slot_prep_batch_kernel<<<dim3(2u, na), 256>>>(
      dfly_xn, token_embd, embd_type, vocab, hnorm, enorm, dev_prev_token, m,
      block_size, slot_k, hidden, eps, hs_out, cat_out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
