#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_mrope.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

__global__ void kv_store_kernel(const float* kv, const float* norm_weight,
                                float* cache, std::uint32_t kv_width,
                                std::uint32_t v_width, std::uint32_t rot,
                                std::uint32_t pos0, std::uint32_t cache_row0,
                                std::uint32_t ring_capacity, float theta_base,
                                float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  const std::uint32_t row = ring_capacity != 0
                                ? (cache_row0 + token) % ring_capacity
                                : cache_row0 + token;
  float* dst = cache + static_cast<std::uint64_t>(row) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    dst[i] = src[i] * norm * norm_weight[i];
  }
  const std::uint32_t pairs = rot / 2;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2;
    const float theta = static_cast<float>(pos0 + token) *
                        powf(theta_base, -2.0f * static_cast<float>(tid) /
                                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1];
    dst[v_width + i] = x0 * c - x1 * s;
    dst[v_width + i + 1] = x0 * s + x1 * c;
  }
}

__global__ void kv_store_f16_kernel(const float* kv,
                                   const float* norm_weight, __half* cache,
                                   std::uint32_t kv_width,
                                   std::uint32_t v_width, std::uint32_t rot,
                                   std::uint32_t pos0,
                                   std::uint32_t cache_row0,
                                   std::uint32_t ring_capacity,
                                   float theta_base, float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  const std::uint32_t row = ring_capacity != 0
                                ? (cache_row0 + token) % ring_capacity
                                : cache_row0 + token;
  __half* dst = cache + static_cast<std::uint64_t>(row) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    dst[i] = __float2half(src[i] * norm * norm_weight[i]);
  }
  const std::uint32_t pairs = rot / 2;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2;
    const float theta = static_cast<float>(pos0 + token) *
                        powf(theta_base, -2.0f * static_cast<float>(tid) /
                                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1];
    dst[v_width + i] = __float2half(x0 * c - x1 * s);
    dst[v_width + i + 1] = __float2half(x0 * s + x1 * c);
  }
}

__global__ __launch_bounds__(256) void kv_store_f16_multi_kernel(
    const float* __restrict__ kv, const float* __restrict__ norm_weight,
    void* const* __restrict__ cache_by_state,
    const std::uint32_t* __restrict__ tok_state,
    const std::int32_t* __restrict__ cache_row_t,
    const std::uint32_t* __restrict__ rope_pos_t, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t ring_capacity,
    float theta_base, float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  const std::uint32_t raw_row = static_cast<std::uint32_t>(cache_row_t[token]);
  const std::uint32_t row =
      ring_capacity != 0 ? (raw_row % ring_capacity) : raw_row;
  __half* dst = static_cast<__half*>(cache_by_state[tok_state[token]]) +
                static_cast<std::uint64_t>(row) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    dst[i] = __float2half(src[i] * norm * norm_weight[i]);
  }
  const std::uint32_t pairs = rot / 2;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2;
    const float theta = static_cast<float>(rope_pos_t[token]) *
                        powf(theta_base, -2.0f * static_cast<float>(tid) /
                                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1];
    dst[v_width + i] = __float2half(x0 * c - x1 * s);
    dst[v_width + i + 1] = __float2half(x0 * s + x1 * c);
  }
}

__global__ void engram_gate_kernel(float* x, const float* kv,
                                   const float* gate_weight,
                                   const float* hc_scale,
                                   const float* pre_gamma,
                                   std::uint32_t hc, std::uint32_t hidden,
                                   float eps, std::uint64_t x_tok_stride,
                                   std::uint64_t kv_tok_stride) {
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  float* xc = x + static_cast<std::uint64_t>(t) * x_tok_stride +
              static_cast<std::uint64_t>(c) * hidden;
  const float* kc = kv + static_cast<std::uint64_t>(t) * kv_tok_stride +
                    static_cast<std::uint64_t>(c) * hidden;
  const float* value = kv + static_cast<std::uint64_t>(t) * kv_tok_stride +
                       static_cast<std::uint64_t>(hc) * hidden;
  __shared__ float partial[256];
  float xs = 0.0f;
  float ks = 0.0f;
  float vs = 0.0f;
  float dot = 0.0f;
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    xs += xc[i] * xc[i];
    ks += kc[i] * kc[i];
    vs += value[i] * value[i];
  }
  partial[tid] = xs;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float nx = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);
  __syncthreads();
  partial[tid] = ks;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float nk = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);
  __syncthreads();
  partial[tid] = vs;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float nv = rsqrtf(partial[0] / static_cast<float>(hidden) + eps);
  // Every thread has read the norm before partial is written over with the
  // dot products: a wave scheduled late after the barrier read the first
  // thread's dot product instead, and rsqrtf of a negative one is NaN.
  __syncthreads();
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    dot += (xc[i] * nx) * (kc[i] * nk) * gate_weight[c * hidden + i];
  }
  partial[tid] = dot;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float dot_scaled = partial[0] / sqrtf(static_cast<float>(hidden));
  const float magnitude = sqrtf(fmaxf(fabsf(dot_scaled), 1e-6f));
  const float sign = dot_scaled < 0.0f ? -1.0f : 1.0f;
  const float gate = 1.0f / (1.0f + expf(-(magnitude * sign)));
  for (std::uint32_t i = tid; i < hidden; i += blockDim.x) {
    const float signal = value[i] * nv * pre_gamma[i];
    xc[i] += signal * (gate + hc_scale[c * hidden + i]);
  }
}

}  // namespace

extern "C" int hy4_kv_store(const float* kv, const float* norm_weight,
                            float* cache, std::uint32_t n_tokens,
                            std::uint32_t kv_width, std::uint32_t v_width,
                            std::uint32_t rot, std::uint32_t pos0,
                            float theta_base, float eps) {
  return hy4_kv_store_ring(kv, norm_weight, cache, n_tokens, kv_width, v_width,
                           rot, pos0, 0, 0, theta_base, eps);
}

extern "C" int hy4_kv_store_ring(const float* kv, const float* norm_weight,
                                 float* cache, std::uint32_t n_tokens,
                                 std::uint32_t kv_width, std::uint32_t v_width,
                                 std::uint32_t rot, std::uint32_t pos0,
                                 std::uint32_t cache_row0,
                                 std::uint32_t ring_capacity,
                                 float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      n_tokens == 0 || v_width == 0 || rot == 0 || rot % 2 != 0 ||
      v_width + rot != kv_width) {
    return 0;
  }
  kv_store_kernel<<<n_tokens, 256>>>(kv, norm_weight, cache, kv_width, v_width,
                                     rot, pos0, cache_row0, ring_capacity,
                                     theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_ring_f16(
    const float* kv, const float* norm_weight, void* cache,
    std::uint32_t n_tokens, std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t rot, std::uint32_t pos0, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      n_tokens == 0 || v_width == 0 || rot == 0 || rot % 2 != 0 ||
      v_width + rot != kv_width) {
    return 0;
  }
  kv_store_f16_kernel<<<n_tokens, 256>>>(
      kv, norm_weight, static_cast<__half*>(cache), kv_width, v_width, rot,
      pos0, cache_row0, ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_ring_f16_multi(
    const float* kv, const float* norm_weight, void* const* cache_by_state,
    const std::uint32_t* tok_state, const std::int32_t* cache_row_t,
    const std::uint32_t* rope_pos_t, std::uint32_t n_tokens,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t ring_capacity, float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache_by_state == nullptr ||
      tok_state == nullptr || cache_row_t == nullptr || rope_pos_t == nullptr ||
      n_tokens == 0 || v_width == 0 || rot == 0 || rot % 2 != 0 ||
      v_width + rot != kv_width) {
    return 0;
  }
  kv_store_f16_multi_kernel<<<n_tokens, 256>>>(
      kv, norm_weight, cache_by_state, tok_state, cache_row_t, rope_pos_t,
      kv_width, v_width, rot, ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void rope_pairs_kernel(float* x, std::uint32_t heads,
                                  std::uint32_t rot, std::uint32_t pos0,
                                  float theta_base) {
  const std::uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total =
      static_cast<std::uint32_t>(gridDim.y) * heads * (rot / 2);
  (void)total;
  const std::uint32_t token = blockIdx.y;
  const std::uint32_t pairs = rot / 2;
  if (pair >= heads * pairs) {
    return;
  }
  const std::uint32_t h = pair / pairs;
  const std::uint32_t p = pair % pairs;
  float* row = x + (static_cast<std::uint64_t>(token) * heads + h) * rot;
  const float theta = static_cast<float>(pos0 + token) *
                      powf(theta_base, -2.0f * static_cast<float>(p) /
                                           static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = row[2 * p];
  const float x1 = row[2 * p + 1];
  row[2 * p] = x0 * c - x1 * s;
  row[2 * p + 1] = x0 * s + x1 * c;
}

extern "C" int hy4_rope_pairs(float* x, std::uint32_t n_tokens,
                              std::uint32_t heads, std::uint32_t rot,
                              std::uint32_t pos0, float theta_base) {
  if (x == nullptr || n_tokens == 0 || heads == 0 || rot == 0 ||
      rot % 2 != 0) {
    return 0;
  }
  const std::uint32_t threads = 128;
  const std::uint32_t pairs = heads * (rot / 2);
  rope_pairs_kernel<<<dim3((pairs + threads - 1) / threads, n_tokens),
                      threads>>>(x, heads, rot, pos0, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_engram_gate(float* x, const float* kv,
                               const float* gate_weight,
                               const float* hc_scale, const float* pre_gamma,
                               std::uint32_t hc, std::uint32_t hidden,
                               float eps) {
  if (x == nullptr || kv == nullptr || gate_weight == nullptr ||
      hc_scale == nullptr || pre_gamma == nullptr || hc == 0 || hidden == 0) {
    return 0;
  }
  engram_gate_kernel<<<dim3(hc, 1, 1), 256>>>(
      x, kv, gate_weight, hc_scale, pre_gamma, hc, hidden, eps, 0, 0);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_engram_gate_batch(float* x, const float* kv,
                                     const float* gate_weight,
                                     const float* hc_scale,
                                     const float* pre_gamma, std::uint32_t hc,
                                     std::uint32_t hidden, std::uint32_t count,
                                     float eps) {
  if (x == nullptr || kv == nullptr || gate_weight == nullptr ||
      hc_scale == nullptr || pre_gamma == nullptr || hc == 0 || hidden == 0 ||
      count == 0) {
    return 0;
  }
  engram_gate_kernel<<<dim3(hc, count, 1), 256>>>(
      x, kv, gate_weight, hc_scale, pre_gamma, hc, hidden, eps,
      static_cast<std::uint64_t>(hc) * hidden,
      static_cast<std::uint64_t>(hc + 1) * hidden);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

using gufo::models::hy4_flash::rocm::Hy4RopePos;

template <typename CacheT>
__device__ __forceinline__ CacheT CastKvValue(float v) {
  return static_cast<CacheT>(v);
}

template <>
__device__ __forceinline__ __half CastKvValue<__half>(float v) {
  return __float2half(v);
}

template <typename CacheT>
__global__ void kv_store_mrope_kernel_t(
    const float* kv, const float* norm_weight, CacheT* cache,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t pos0, std::uint32_t cache_row0, std::uint32_t ring_capacity,
    Hy4DeviceRope rope, float theta_base, float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  const std::uint32_t row = ring_capacity != 0
                                ? (cache_row0 + token) % ring_capacity
                                : cache_row0 + token;
  CacheT* dst = cache + static_cast<std::uint64_t>(row) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += blockDim.x) {
    dst[i] = CastKvValue<CacheT>(src[i] * norm * norm_weight[i]);
  }
  const std::uint32_t pairs = rot / 2;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2;
    const float theta =
        static_cast<float>(Hy4RopePos(rope, pos0 + token, tid)) *
        powf(theta_base, -2.0f * static_cast<float>(tid) /
                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1];
    dst[v_width + i] = CastKvValue<CacheT>(x0 * c - x1 * s);
    dst[v_width + i + 1] = CastKvValue<CacheT>(x0 * s + x1 * c);
  }
}

__global__ void rope_pairs_mrope_kernel(float* x, std::uint32_t heads,
                                        std::uint32_t rot, std::uint32_t pos0,
                                        Hy4DeviceRope rope, float theta_base) {
  const std::uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t token = blockIdx.y;
  const std::uint32_t pairs = rot / 2;
  if (pair >= heads * pairs) {
    return;
  }
  const std::uint32_t h = pair / pairs;
  const std::uint32_t p = pair % pairs;
  float* row = x + (static_cast<std::uint64_t>(token) * heads + h) * rot;
  const float theta =
      static_cast<float>(Hy4RopePos(rope, pos0 + token, p)) *
      powf(theta_base, -2.0f * static_cast<float>(p) / static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = row[2 * p];
  const float x1 = row[2 * p + 1];
  row[2 * p] = x0 * c - x1 * s;
  row[2 * p + 1] = x0 * s + x1 * c;
}

}  // namespace

extern "C" int hy4_kv_store_ring_mrope(
    const float* kv, const float* norm_weight, float* cache,
    std::uint32_t n_tokens, std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t rot, std::uint32_t pos0, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, Hy4DeviceRope rope, float theta_base,
    float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      n_tokens == 0 || v_width == 0 || rot == 0 || rot % 2 != 0 ||
      v_width + rot != kv_width) {
    return 0;
  }
  kv_store_mrope_kernel_t<float><<<n_tokens, 256>>>(
      kv, norm_weight, cache, kv_width, v_width, rot, pos0, cache_row0,
      ring_capacity, rope, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_ring_f16_mrope(
    const float* kv, const float* norm_weight, void* cache,
    std::uint32_t n_tokens, std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t rot, std::uint32_t pos0, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, Hy4DeviceRope rope, float theta_base,
    float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      n_tokens == 0 || v_width == 0 || rot == 0 || rot % 2 != 0 ||
      v_width + rot != kv_width) {
    return 0;
  }
  kv_store_mrope_kernel_t<__half><<<n_tokens, 256>>>(
      kv, norm_weight, static_cast<__half*>(cache), kv_width, v_width, rot,
      pos0, cache_row0, ring_capacity, rope, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_rope_pairs_mrope(float* x, std::uint32_t n_tokens,
                                    std::uint32_t heads, std::uint32_t rot,
                                    std::uint32_t pos0, Hy4DeviceRope rope,
                                    float theta_base) {
  if (x == nullptr || n_tokens == 0 || heads == 0 || rot == 0 ||
      rot % 2 != 0) {
    return 0;
  }
  const std::uint32_t threads = 128;
  const std::uint32_t pairs = heads * (rot / 2);
  rope_pairs_mrope_kernel<<<dim3((pairs + threads - 1) / threads, n_tokens),
                            threads>>>(x, heads, rot, pos0, rope, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ __launch_bounds__(256) void dfly_kv_store_f16_kernel(
    const float* __restrict__ kv, const float* __restrict__ norm_weight,
    const std::uint32_t* __restrict__ rope_pos, __half* __restrict__ out_f16,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    float theta_base, float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  __half* dst = out_f16 + static_cast<std::uint64_t>(token) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += 256u) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += 256u) {
    dst[i] = __float2half(src[i] * norm * norm_weight[i]);
  }
  const std::uint32_t pairs = rot / 2u;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2u;
    const float theta = static_cast<float>(rope_pos[token]) *
                        powf(theta_base, -2.0f * static_cast<float>(tid) /
                                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1];
    dst[v_width + i] = __float2half(x0 * c - x1 * s);
    dst[v_width + i + 1] = __float2half(x0 * s + x1 * c);
  }
}

}  // namespace

extern "C" int hy4_dfly_kv_store_f16(const float* kv, const float* norm_weight,
                                     const std::uint32_t* rope_pos,
                                     void* out_f16, std::uint32_t n_tokens,
                                     std::uint32_t kv_width,
                                     std::uint32_t v_width, std::uint32_t rot,
                                     float theta_base, float eps,
                                     void* stream) {
  if (kv == nullptr || norm_weight == nullptr || rope_pos == nullptr ||
      out_f16 == nullptr || n_tokens == 0 || v_width == 0 || rot == 0 ||
      rot % 2 != 0 || v_width + rot != kv_width) {
    return 0;
  }
  dfly_kv_store_f16_kernel<<<n_tokens, 256, 0,
                             static_cast<hipStream_t>(stream)>>>(
      kv, norm_weight, rope_pos, static_cast<__half*>(out_f16), kv_width,
      v_width, rot, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__global__ __launch_bounds__(256) void kv_store_f16_pos_kernel(
    const float* __restrict__ kv, const float* __restrict__ norm_weight,
    const std::uint32_t* __restrict__ rope_pos, __half* __restrict__ cache,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t cache_row0, std::uint32_t ring_capacity, float theta_base,
    float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * kv_width;
  const std::uint32_t row = ring_capacity != 0
                                ? (cache_row0 + token) % ring_capacity
                                : cache_row0 + token;
  __half* dst = cache + static_cast<std::uint64_t>(row) * kv_width;
  __shared__ float partial[256];
  float sum = 0.0f;
  for (std::uint32_t i = tid; i < v_width; i += 256u) {
    sum += src[i] * src[i];
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  for (std::uint32_t i = tid; i < v_width; i += 256u) {
    dst[i] = __float2half(src[i] * norm * norm_weight[i]);
  }
  const std::uint32_t pairs = rot / 2u;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2u;
    const float theta = static_cast<float>(rope_pos[token]) *
                        powf(theta_base, -2.0f * static_cast<float>(tid) /
                                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1u];
    dst[v_width + i] = __float2half(x0 * c - x1 * s);
    dst[v_width + i + 1u] = __float2half(x0 * s + x1 * c);
  }
}

__global__ void rope_pairs_pos_kernel(float* __restrict__ x,
                                      const std::uint32_t* __restrict__ rope_pos,
                                      std::uint32_t heads, std::uint32_t rot,
                                      float theta_base) {
  const std::uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t token = blockIdx.y;
  const std::uint32_t pairs = rot / 2u;
  if (pair >= heads * pairs) return;
  const std::uint32_t h = pair / pairs;
  const std::uint32_t p = pair % pairs;
  float* row = x + (static_cast<std::uint64_t>(token) * heads + h) * rot;
  const float theta = static_cast<float>(rope_pos[token]) *
                      powf(theta_base, -2.0f * static_cast<float>(p) /
                                           static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = row[2u * p];
  const float x1 = row[2u * p + 1u];
  row[2u * p] = x0 * c - x1 * s;
  row[2u * p + 1u] = x0 * s + x1 * c;
}

__global__ __launch_bounds__(256) void compact_tree_kv_f16_kernel(
    Hy4TreeKvCompactMeta meta, std::uint32_t start_pos, std::uint32_t count,
    std::uint32_t kv_width) {
  const std::uint32_t il = blockIdx.x;
  __half* base = static_cast<__half*>(meta.caches[il]);
  if (base == nullptr) return;
  const std::uint32_t ring = meta.ring_cap[il];
  for (std::uint32_t d = 0u; d < count; ++d) {
    const std::uint32_t u = meta.accepted_nodes[d];
    if (u != d) {
      const std::uint32_t src_row =
          ring != 0u ? (start_pos + u) % ring : (start_pos + u);
      const std::uint32_t dst_row =
          ring != 0u ? (start_pos + d) % ring : (start_pos + d);
      const __half* src = base + static_cast<std::uint64_t>(src_row) * kv_width;
      __half* dst = base + static_cast<std::uint64_t>(dst_row) * kv_width;
      for (std::uint32_t i = threadIdx.x; i < kv_width; i += 256u) {
        dst[i] = src[i];
      }
    }
    __syncthreads();
  }
}

struct Hy4TreeRemapHost {
  std::int32_t node_to_depth[16];
};

__global__ void remap_tree_cells_kernel(std::int32_t* __restrict__ cells,
                                        std::uint32_t total_cells,
                                        std::uint32_t start_pos,
                                        std::uint32_t tree_nodes,
                                        Hy4TreeRemapHost map) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_cells) return;
  const std::int32_t c = cells[idx];
  const std::int32_t s0 = static_cast<std::int32_t>(start_pos);
  const std::int32_t s1 = static_cast<std::int32_t>(start_pos + tree_nodes);
  if (c >= s0 && c < s1) {
    const std::uint32_t u = static_cast<std::uint32_t>(c - s0);
    const std::int32_t d = map.node_to_depth[u];
    cells[idx] = d >= 0 ? (s0 + d) : -1;
  }
}

}  // namespace

extern "C" int hy4_kv_store_ring_f16_pos(
    const float* kv, const float* norm_weight, const std::uint32_t* rope_pos,
    void* cache, std::uint32_t n_tokens, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || rope_pos == nullptr ||
      cache == nullptr || n_tokens == 0 || v_width == 0 || rot == 0 ||
      rot % 2 != 0 || v_width + rot != kv_width) {
    return 0;
  }
  kv_store_f16_pos_kernel<<<n_tokens, 256>>>(
      kv, norm_weight, rope_pos, static_cast<__half*>(cache), kv_width, v_width,
      rot, cache_row0, ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_rope_pairs_pos(float* x, const std::uint32_t* rope_pos,
                                  std::uint32_t n_tokens, std::uint32_t heads,
                                  std::uint32_t rot, float theta_base) {
  if (x == nullptr || rope_pos == nullptr || n_tokens == 0 || heads == 0 ||
      rot == 0 || rot % 2 != 0) {
    return 0;
  }
  const std::uint32_t threads = 128;
  const std::uint32_t pairs = heads * (rot / 2);
  rope_pairs_pos_kernel<<<dim3((pairs + threads - 1) / threads, n_tokens),
                          threads>>>(x, rope_pos, heads, rot, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_compact_tree_kv_f16(const Hy4TreeKvCompactMeta* meta,
                                       std::uint32_t n_layers,
                                       std::uint32_t start_pos,
                                       std::uint32_t count,
                                       std::uint32_t kv_width) {
  if (meta == nullptr || n_layers == 0 || n_layers > 64u || count == 0 ||
      count > 16u || kv_width == 0) {
    return 0;
  }
  const Hy4TreeKvCompactMeta m = *meta;
  compact_tree_kv_f16_kernel<<<n_layers, 256>>>(m, start_pos, count, kv_width);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_remap_tree_cells(std::int32_t* cells,
                                    std::uint32_t total_cells,
                                    std::uint32_t start_pos,
                                    std::uint32_t tree_nodes,
                                    const std::int32_t* node_to_depth) {
  if (cells == nullptr || node_to_depth == nullptr || total_cells == 0 ||
      tree_nodes == 0 || tree_nodes > 16u) {
    return 0;
  }
  Hy4TreeRemapHost map{};
  for (std::uint32_t i = 0; i < 16u; ++i) {
    map.node_to_depth[i] = i < tree_nodes ? node_to_depth[i] : -1;
  }
  remap_tree_cells_kernel<<<(total_cells + 255u) / 256u, 256u>>>(
      cells, total_cells, start_pos, tree_nodes, map);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {

__device__ __forceinline__ float BlockReduceSum256(float val,
                                                   float (&s_warp)[8]) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor(val, off);
  }
  if (lane == 0u) s_warp[warp] = val;
  __syncthreads();
  float total = 0.0f;
  if (tid < 8u) {
    total = s_warp[tid];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      total += __shfl_xor(total, off);
    }
    if (tid == 0u) s_warp[0] = total;
  }
  __syncthreads();
  return s_warp[0];
}

template <int kPeerMode>
__global__ __launch_bounds__(256) void dfly_residual_norm_f16_kernel(
    float* __restrict__ x, const float* __restrict__ y,
    const void* __restrict__ peer, const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w, float* __restrict__ out_norm_f32,
    __half* __restrict__ out_norm_f16, std::uint32_t cols, float eps) {
  constexpr std::uint32_t kMaxVec4 = 4u;  // cols <= 4096 -> cols/4 <= 1024
  __shared__ float s_warp[8];
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t vecs = cols >> 2;
  const std::size_t row_off4 = static_cast<std::size_t>(row) * vecs;

  float4* x4 = reinterpret_cast<float4*>(x) + row_off4;
  const float4* y4 = reinterpret_cast<const float4*>(y) + row_off4;
  const float4* pw4 = reinterpret_cast<const float4*>(post_norm_w);
  const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w);

  float4 uv[kMaxVec4];
  float sq_u = 0.0f;
#pragma unroll
  for (std::uint32_t k = 0u; k < kMaxVec4; ++k) {
    const std::uint32_t idx = k * 256u + tid;
    if (idx < vecs) {
      float4 v = y4[idx];
      if constexpr (kPeerMode == 1) {
        const uint2 pr =
            (reinterpret_cast<const uint2*>(peer) + row_off4)[idx];
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&pr.x));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&pr.y));
        v.x += p0.x;
        v.y += p0.y;
        v.z += p1.x;
        v.w += p1.y;
      } else if constexpr (kPeerMode == 2) {
        const float4 p = (reinterpret_cast<const float4*>(peer) + row_off4)[idx];
        v.x += p.x;
        v.y += p.y;
        v.z += p.z;
        v.w += p.w;
      }
      uv[k] = v;
      if (pw4 != nullptr) {
        sq_u += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
    }
  }

  if (pw4 != nullptr) {
    const float inv_u =
        rsqrtf(BlockReduceSum256(sq_u, s_warp) / static_cast<float>(cols) + eps);
#pragma unroll
    for (std::uint32_t k = 0u; k < kMaxVec4; ++k) {
      const std::uint32_t idx = k * 256u + tid;
      if (idx < vecs) {
        const float4 w = pw4[idx];
        uv[k].x = uv[k].x * inv_u * w.x;
        uv[k].y = uv[k].y * inv_u * w.y;
        uv[k].z = uv[k].z * inv_u * w.z;
        uv[k].w = uv[k].w * inv_u * w.w;
      }
    }
  }

  float4 xv[kMaxVec4];
  float sq_x = 0.0f;
#pragma unroll
  for (std::uint32_t k = 0u; k < kMaxVec4; ++k) {
    const std::uint32_t idx = k * 256u + tid;
    if (idx < vecs) {
      float4 cur = x4[idx];
      cur.x += uv[k].x;
      cur.y += uv[k].y;
      cur.z += uv[k].z;
      cur.w += uv[k].w;
      x4[idx] = cur;
      xv[k] = cur;
      if (nw4 != nullptr) {
        sq_x += cur.x * cur.x + cur.y * cur.y + cur.z * cur.z + cur.w * cur.w;
      }
    }
  }

  if (nw4 != nullptr) {
    const float inv_x =
        rsqrtf(BlockReduceSum256(sq_x, s_warp) / static_cast<float>(cols) + eps);
    float4* out4 = out_norm_f32 != nullptr
                       ? (reinterpret_cast<float4*>(out_norm_f32) + row_off4)
                       : nullptr;
    uint2* out_h2 = out_norm_f16 != nullptr
                        ? (reinterpret_cast<uint2*>(out_norm_f16) + row_off4)
                        : nullptr;
#pragma unroll
    for (std::uint32_t k = 0u; k < kMaxVec4; ++k) {
      const std::uint32_t idx = k * 256u + tid;
      if (idx < vecs) {
        const float4 w = nw4[idx];
        const float4 n{xv[k].x * inv_x * w.x, xv[k].y * inv_x * w.y,
                       xv[k].z * inv_x * w.z, xv[k].w * inv_x * w.w};
        if (out4 != nullptr) out4[idx] = n;
        if (out_h2 != nullptr) {
          const __half2 h0 = __floats2half2_rn(n.x, n.y);
          const __half2 h1 = __floats2half2_rn(n.z, n.w);
          uint2 packed;
          __builtin_memcpy(&packed.x, &h0, sizeof(h0));
          __builtin_memcpy(&packed.y, &h1, sizeof(h1));
          out_h2[idx] = packed;
        }
      }
    }
  }
}

}  // namespace

extern "C" int hy4_dfly_residual_norm_f16(
    float* x, const float* y, const void* peer, int peer_mode,
    const float* post_norm_w, const float* next_norm_w, float* out_norm_f32,
    void* out_norm_f16, std::uint32_t rows, std::uint32_t cols, float eps,
    void* stream) {
  if (x == nullptr || y == nullptr || rows == 0u || cols == 0u ||
      cols > 4096u || (cols & 3u) != 0u ||
      (peer != nullptr && peer_mode != 1 && peer_mode != 2) ||
      (next_norm_w != nullptr && out_norm_f32 == nullptr &&
       out_norm_f16 == nullptr)) {
    return 0;
  }
  const int pm = (peer != nullptr) ? peer_mode : 0;
  auto* out_h = static_cast<__half*>(out_norm_f16);
  if (pm == 1) {
    dfly_residual_norm_f16_kernel<1><<<rows, 256, 0,
                                      static_cast<hipStream_t>(stream)>>>(
        x, y, peer, post_norm_w, next_norm_w, out_norm_f32, out_h, cols, eps);
  } else if (pm == 2) {
    dfly_residual_norm_f16_kernel<2><<<rows, 256, 0,
                                      static_cast<hipStream_t>(stream)>>>(
        x, y, peer, post_norm_w, next_norm_w, out_norm_f32, out_h, cols, eps);
  } else {
    dfly_residual_norm_f16_kernel<0><<<rows, 256, 0,
                                      static_cast<hipStream_t>(stream)>>>(
        x, y, nullptr, post_norm_w, next_norm_w, out_norm_f32, out_h, cols,
        eps);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

#pragma clang fp contract(off)

namespace {

struct Hy4Q8_0Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Hy4Q8_0Block) == 34, "block_q8_0 must be 34 bytes");

struct Hy4Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Hy4Q4KBlock) == 144, "block_q4_K must be 144 bytes");

__device__ __forceinline__ int Hy4NearestInt(float value) {
  return static_cast<int>(__builtin_rintf(value));
}

__device__ __forceinline__ int Hy4Q4Code(float iscale, float x, float min_v) {
  const int r = Hy4NearestInt(iscale * (x - min_v));
  return r < 0 ? 0 : (r > 15 ? 15 : r);
}

__device__ float Hy4Qkx2Scale(const float (&x)[32], const float (&w)[32],
                              float* the_min) {
  float min_v = x[0];
  float max_v = x[0];
  float sum_w = w[0];
  float sum_x = sum_w * x[0];
  for (int i = 1; i < 32; ++i) {
    if (x[i] < min_v) min_v = x[i];
    if (x[i] > max_v) max_v = x[i];
    sum_w += w[i];
    sum_x += w[i] * x[i];
  }
  if (min_v > 0.0f) min_v = 0.0f;
  if (max_v == min_v) {
    *the_min = -min_v;
    return 0.0f;
  }
  float iscale = 15.0f / (max_v - min_v);
  float scale = 1.0f / iscale;
  float best_error = 0.0f;
  for (int i = 0; i < 32; ++i) {
    const int l = Hy4Q4Code(iscale, x[i], min_v);
    const float diff = scale * static_cast<float>(l) + min_v - x[i];
    best_error += w[i] * (diff * diff);
  }
  for (int step = 0; step <= 20; ++step) {
    iscale = (-1.0f + 0.1f * static_cast<float>(step) + 15.0f) / (max_v - min_v);
    float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float l = static_cast<float>(Hy4Q4Code(iscale, x[i], min_v));
      sum_l += w[i] * l;
      sum_l2 += w[i] * l * l;
      sum_xl += w[i] * l * x[i];
    }
    const float det = sum_w * sum_l2 - sum_l * sum_l;
    if (det <= 0.0f) continue;
    float this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
    float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
    if (this_min > 0.0f) {
      this_min = 0.0f;
      this_scale = sum_xl / sum_l2;
    }
    float error = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const float l = static_cast<float>(Hy4Q4Code(iscale, x[i], min_v));
      const float diff = this_scale * l + this_min - x[i];
      error += w[i] * (diff * diff);
    }
    if (error < best_error) {
      best_error = error;
      scale = this_scale;
      min_v = this_min;
    }
  }
  *the_min = -min_v;
  return scale;
}

__global__ __launch_bounds__(256) void Hy4QuantizeQ8_0ToQ4KKernel(
    const Hy4Q8_0Block* __restrict__ q8, Hy4Q4KBlock* __restrict__ q4k,
    std::size_t superblocks) {
  constexpr unsigned kPerBlock = 256u / 8u;
  __shared__ float scales_s[kPerBlock][8];
  __shared__ float mins_s[kPerBlock][8];
  __shared__ std::uint8_t codes_s[kPerBlock][256];
  const unsigned local = threadIdx.x / 8u;
  const unsigned j = threadIdx.x % 8u;
  const std::size_t superblock =
      static_cast<std::size_t>(blockIdx.x) * kPerBlock + local;
  const bool active = superblock < superblocks;
  float x[32];
  if (active) {
    const Hy4Q8_0Block& b = q8[superblock * 8u + j];
    const float d = __half2float(b.d);
    float sum_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
      x[i] = static_cast<float>(b.qs[i]) * d;
      sum_x2 += x[i] * x[i];
    }
    const float av_x = __builtin_sqrtf(sum_x2 / 32.0f);
    float w[32];
    for (int i = 0; i < 32; ++i) w[i] = av_x + __builtin_fabsf(x[i]);
    float the_min = 0.0f;
    scales_s[local][j] = Hy4Qkx2Scale(x, w, &the_min);
    mins_s[local][j] = the_min;
  }
  __syncthreads();
  if (active) {
    float max_scale = 0.0f;
    float max_min = 0.0f;
    for (int k = 0; k < 8; ++k) {
      if (scales_s[local][k] > max_scale) max_scale = scales_s[local][k];
      if (mins_s[local][k] > max_min) max_min = mins_s[local][k];
    }
    const float inv_scale = max_scale > 0.0f ? 63.0f / max_scale : 0.0f;
    const float inv_min = max_min > 0.0f ? 63.0f / max_min : 0.0f;
    std::uint8_t packed[12] = {};
    for (int k = 0; k < 8; ++k) {
      const int raw_s = Hy4NearestInt(inv_scale * scales_s[local][k]);
      const int raw_m = Hy4NearestInt(inv_min * mins_s[local][k]);
      const std::uint8_t ls =
          static_cast<std::uint8_t>(raw_s < 0 ? 0 : (raw_s > 63 ? 63 : raw_s));
      const std::uint8_t lm =
          static_cast<std::uint8_t>(raw_m < 0 ? 0 : (raw_m > 63 ? 63 : raw_m));
      if (k < 4) {
        packed[k] = ls;
        packed[k + 4] = lm;
      } else {
        packed[k + 4] = (ls & 0xFu) | ((lm & 0xFu) << 4u);
        packed[k - 4] |= (ls >> 4u) << 6u;
        packed[k] |= (lm >> 4u) << 6u;
      }
    }
    const __half d16 = __float2half_rn(max_scale / 63.0f);
    const __half dmin16 = __float2half_rn(max_min / 63.0f);
    Hy4Q4KBlock& out = q4k[superblock];
    if (j == 0u) {
      out.d = d16;
      out.dmin = dmin16;
      for (int k = 0; k < 12; ++k) out.scales[k] = packed[k];
    }
    const std::uint8_t sc =
        j < 4u ? (packed[j] & 63u)
               : ((packed[j + 4u] & 0xFu) | ((packed[j - 4u] >> 6u) << 4u));
    const std::uint8_t m =
        j < 4u ? (packed[j + 4u] & 63u)
               : ((packed[j + 4u] >> 4u) | ((packed[j] >> 6u) << 4u));
    const float d = __half2float(d16) * static_cast<float>(sc);
    const float dm = __half2float(dmin16) * static_cast<float>(m);
    for (int i = 0; i < 32; ++i) {
      const int raw_l = d != 0.0f ? Hy4NearestInt((x[i] + dm) / d) : 0;
      const int l = raw_l < 0 ? 0 : (raw_l > 15 ? 15 : raw_l);
      codes_s[local][32u * j + i] = static_cast<std::uint8_t>(l);
    }
  }
  __syncthreads();
  if (active) {
    Hy4Q4KBlock& out = q4k[superblock];
    for (int i = 0; i < 16; ++i) {
      const int byte = 16 * static_cast<int>(j) + i;
      const int pair = byte / 32;
      const int l = byte % 32;
      out.qs[byte] = static_cast<std::uint8_t>(
          codes_s[local][64 * pair + l] |
          (codes_s[local][64 * pair + 32 + l] << 4u));
    }
  }
}

__global__ void dfly_fuse_prep_batch_kernel(
    const float* __restrict__ dfly_x,
    const float* const* __restrict__ spec_h_dev,
    const float* __restrict__ spec_h_single,
    const float* __restrict__ enorm_w, const float* __restrict__ hnorm_w,
    float* __restrict__ cat_out, std::uint32_t block_len, std::uint32_t cols,
    float eps) {
  const std::uint32_t s = blockIdx.x >> 1u;
  const bool is_h = (blockIdx.x & 1u) != 0u;
  const std::uint32_t tid = threadIdx.x;
  const float* xr =
      is_h ? (spec_h_dev != nullptr ? spec_h_dev[s] : spec_h_single)
           : (dfly_x + static_cast<std::uint64_t>(s) * block_len * cols);
  const float* w = is_h ? hnorm_w : enorm_w;
  float* out = cat_out + static_cast<std::uint64_t>(s) * 2u * cols +
               (is_h ? cols : 0u);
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
    out[i] = xr[i] * scale * (w != nullptr ? w[i] : 1.0f);
  }
}

__global__ __launch_bounds__(256) void dfly_fuse_gate_batch_kernel(
    float* __restrict__ dfly_x, const float* __restrict__ dfly_f,
    const float* __restrict__ gate_w, std::uint32_t ns,
    std::uint32_t block_len, std::uint32_t cols) {
  const std::uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  const std::uint32_t total = ns * cols;
  if (idx >= total) return;
  const std::uint32_t s = idx / cols;
  const std::uint32_t c = idx - s * cols;
  dfly_x[static_cast<std::uint64_t>(s) * block_len * cols + c] +=
      dfly_f[idx] * gate_w[c];
}

__global__ __launch_bounds__(256) void dfly_fuse012_gate_batch_kernel(
    float* __restrict__ dfly_x, const float* __restrict__ dfly_f,
    const float* __restrict__ gate0_w, const float* __restrict__ gate1_w,
    const float* __restrict__ gate2_w, std::uint32_t ns,
    std::uint32_t block_len, std::uint32_t cols) {
  const std::uint32_t idx = blockIdx.x * 256u + threadIdx.x;
  const std::uint32_t total = ns * cols;
  if (idx >= total) return;
  const std::uint32_t s = idx / cols;
  const std::uint32_t c = idx - s * cols;
  const float f = dfly_f[idx];
  const std::uint64_t base =
      static_cast<std::uint64_t>(s) * block_len * cols + c;
  dfly_x[base] += f * gate0_w[c];
  if (gate1_w != nullptr && block_len >= 2u) {
    dfly_x[base + cols] += f * gate1_w[c];
  }
  if (gate2_w != nullptr && block_len >= 3u) {
    dfly_x[base + 2u * cols] += f * gate2_w[c];
  }
}

__global__ __launch_bounds__(256) void dfly21_scale_and_conf_kernel(
    float* __restrict__ lc_low, float slot_scale,
    const float* __restrict__ hs, const float* __restrict__ conf_w,
    float* __restrict__ conf_out, int conf_mode, std::uint32_t hidden,
    std::uint32_t rank) {
  __shared__ float partial[256];
  const std::uint32_t j = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  float lc_v = 0.0f;
  if (tid < rank) {
    lc_v = lc_low[static_cast<std::uint64_t>(j) * rank + tid] * slot_scale;
    lc_low[static_cast<std::uint64_t>(j) * rank + tid] = lc_v;
  }
  if (conf_mode == 0) return;
  if (conf_mode == 2) {
    if (tid == 0u) conf_out[j] = 0.0f;
    return;
  }
  float sum = 0.0f;
  const float* h_row = hs + static_cast<std::uint64_t>(j) * hidden;
  for (std::uint32_t i = tid; i < hidden; i += 256u) {
    sum = __builtin_fmaf(conf_w[i], h_row[i], sum);
  }
  if (tid < rank) {
    sum = __builtin_fmaf(conf_w[hidden + tid], lc_v, sum);
  }
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  if (tid == 0u) conf_out[j] = partial[0];
}

}  // namespace

extern "C" int hy4_q8_0_to_q4_k(const void* q8, void* q4k, std::size_t rows,
                                std::uint32_t cols, void* stream_ptr) {
  if (q8 == nullptr || q4k == nullptr || rows == 0u || cols == 0u ||
      (cols % 256u) != 0u) {
    return 0;
  }
  const std::size_t superblocks = rows * static_cast<std::size_t>(cols / 256u);
  constexpr std::size_t kPerBlock = 256u / 8u;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  Hy4QuantizeQ8_0ToQ4KKernel<<<
      dim3(static_cast<unsigned>((superblocks + kPerBlock - 1u) / kPerBlock)),
      dim3(256u), 0, stream>>>(static_cast<const Hy4Q8_0Block*>(q8),
                               static_cast<Hy4Q4KBlock*>(q4k), superblocks);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_fuse_prep_batch(
    const float* dfly_x, const float* const* spec_h_dev,
    const float* spec_h_single, const float* enorm_w, const float* hnorm_w,
    float* cat_out, std::uint32_t ns, std::uint32_t block_len,
    std::uint32_t cols, float eps, void* stream_ptr) {
  if (dfly_x == nullptr || cat_out == nullptr || ns == 0u || cols == 0u ||
      block_len == 0u || (spec_h_dev == nullptr && spec_h_single == nullptr) ||
      (ns > 1u && spec_h_dev == nullptr)) {
    return 0;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  dfly_fuse_prep_batch_kernel<<<dim3(2u * ns), dim3(256u), 0, stream>>>(
      dfly_x, spec_h_dev, spec_h_single, enorm_w, hnorm_w, cat_out, block_len,
      cols, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_fuse_gate_batch(
    float* dfly_x, const float* dfly_f, const float* gate_w,
    std::uint32_t ns, std::uint32_t block_len, std::uint32_t cols,
    void* stream_ptr) {
  if (dfly_x == nullptr || dfly_f == nullptr || gate_w == nullptr || ns == 0u ||
      block_len == 0u || cols == 0u) {
    return 0;
  }
  const std::uint32_t total = ns * cols;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  dfly_fuse_gate_batch_kernel<<<dim3((total + 255u) / 256u), dim3(256u), 0,
                                stream>>>(dfly_x, dfly_f, gate_w, ns, block_len,
                                          cols);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_fuse012_gate_batch(
    float* dfly_x, const float* dfly_f, const float* gate0_w,
    const float* gate1_w, const float* gate2_w, std::uint32_t ns,
    std::uint32_t block_len, std::uint32_t cols, void* stream_ptr) {
  if (dfly_x == nullptr || dfly_f == nullptr || gate0_w == nullptr || ns == 0u ||
      block_len == 0u || cols == 0u) {
    return 0;
  }
  const std::uint32_t total = ns * cols;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  dfly_fuse012_gate_batch_kernel<<<dim3((total + 255u) / 256u), dim3(256u), 0,
                                   stream>>>(dfly_x, dfly_f, gate0_w, gate1_w,
                                             gate2_w, ns, block_len, cols);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly21_scale_and_conf(
    float* lc_low, float slot_scale, const float* hs, const float* conf_w,
    float* conf_out, int conf_mode, std::uint32_t na, std::uint32_t hidden,
    std::uint32_t rank, void* stream_ptr) {
  if (lc_low == nullptr || na == 0u || na > 16u || rank == 0u || rank > 256u ||
      conf_mode < 0 || conf_mode > 2) {
    return 1;
  }
  if (conf_mode == 1 &&
      (hs == nullptr || conf_w == nullptr || conf_out == nullptr ||
       hidden == 0u)) {
    return 1;
  }
  if (conf_mode == 2 && conf_out == nullptr) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  dfly21_scale_and_conf_kernel<<<dim3(na), dim3(256u), 0, stream>>>(
      lc_low, slot_scale, hs, conf_w, conf_out, conf_mode, hidden, rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Step 29 Track 3: fused multi-session tree KV compaction.
//
// The batch meta is 3760 bytes, so it can never ride in a kernel argument block.
// One lazy 8-slot pinned + device mirror ring carries it instead and the launch
// receives a single device pointer. The steady-state cost is the pinned
// memcpy of one meta plus the async H2D copy on the default stream, against
// `C` serial kernel launches saved per layer.
// ---------------------------------------------------------------------------
namespace {

template <typename Meta>
struct BatchMetaSlots {
  static constexpr std::uint32_t kSlots = 8;
  Meta* pinned[kSlots] = {};
  Meta* dev[kSlots] = {};
  std::uint32_t next = 0;
  bool ready = false;
  bool attempted = false;
};

template <typename Meta>
bool EnsureBatchMetaSlots(BatchMetaSlots<Meta>* ring) {
  if (ring->ready) return true;
  // A failed allocation is reported once; callers fall back to the serial ops.
  if (ring->attempted) return false;
  ring->attempted = true;
  for (std::uint32_t i = 0; i < BatchMetaSlots<Meta>::kSlots; ++i) {
    if (hipHostMalloc(reinterpret_cast<void**>(&ring->pinned[i]), sizeof(Meta),
                      hipHostMallocDefault) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&ring->dev[i]), sizeof(Meta)) !=
            hipSuccess) {
      return false;
    }
  }
  ring->ready = true;
  return true;
}

template <typename Meta>
const Meta* StageBatchMeta(BatchMetaSlots<Meta>* ring, const Meta* meta) {
  if (!EnsureBatchMetaSlots(ring)) return nullptr;
  const std::uint32_t slot = ring->next;
  ring->next = (slot + 1u) % BatchMetaSlots<Meta>::kSlots;
  std::memcpy(ring->pinned[slot], meta, sizeof(Meta));
  if (hipMemcpyAsync(ring->dev[slot], ring->pinned[slot], sizeof(Meta),
                     hipMemcpyHostToDevice, nullptr) != hipSuccess) {
    return nullptr;
  }
  return ring->dev[slot];
}

static_assert(sizeof(Hy4TreeKvCompactBatchMeta) > 1024u,
              "Hy4TreeKvCompactBatchMeta must reach the kernel by pointer only");

BatchMetaSlots<Hy4TreeKvCompactBatchMeta> g_tree_kv_compact_batch;

// One block per (layer, session) mirrors the exact copy order and barrier
// placement of compact_tree_kv_f16_kernel: accept nodes are walked in
// ascending slot order with a block barrier after every step, so the fused
// kernel reproduces the serial temp-staging semantics (same row read, same row
// written, same step order) and is bit-identical for overlapping src/dst rows.
__global__ __launch_bounds__(256) void compact_tree_kv_batch_f16_kernel(
    const Hy4TreeKvCompactBatchMeta* __restrict__ meta,
    std::uint32_t kv_width) {
  const std::uint32_t il = blockIdx.x;
  const std::uint32_t s = blockIdx.y;
  const std::uint32_t count = meta->count[s];
  if (count == 0u) return;
  __half* base = static_cast<__half*>(meta->caches[s][il]);
  if (base == nullptr) return;
  const std::uint32_t ring = meta->ring_cap[il];
  const std::uint32_t start_pos = meta->start_pos[s];
  for (std::uint32_t d = 0u; d < count; ++d) {
    const std::uint32_t u = meta->accepted_nodes[s][d];
    if (u != d) {
      const std::uint32_t src_row =
          ring != 0u ? (start_pos + u) % ring : (start_pos + u);
      const std::uint32_t dst_row =
          ring != 0u ? (start_pos + d) % ring : (start_pos + d);
      const __half* src =
          base + static_cast<std::uint64_t>(src_row) * kv_width;
      __half* dst = base + static_cast<std::uint64_t>(dst_row) * kv_width;
      for (std::uint32_t i = threadIdx.x; i < kv_width; i += 256u) {
        dst[i] = src[i];
      }
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" int hy4_compact_tree_kv_batch_f16(
    const Hy4TreeKvCompactBatchMeta* meta, std::uint32_t n_sessions,
    std::uint32_t n_layers, std::uint32_t kv_width) {
  if (meta == nullptr || n_layers == 0u ||
      n_layers > Hy4TreeKvCompactBatchMeta::kMaxLayers || kv_width == 0u ||
      n_sessions == 0u ||
      n_sessions > Hy4TreeKvCompactBatchMeta::kMaxSessions) {
    return 0;
  }
  for (std::uint32_t s = 0; s < n_sessions; ++s) {
    if (meta->count[s] > 16u) return 0;
  }
  const Hy4TreeKvCompactBatchMeta* staged =
      StageBatchMeta(&g_tree_kv_compact_batch, meta);
  if (staged == nullptr) return 0;
  compact_tree_kv_batch_f16_kernel<<<dim3(n_layers, n_sessions), 256>>>(
      staged, kv_width);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Step 34: vocabulary-row gather/scatter and TP2 half-vocabulary stitching.
// Each block copies one row (or one stitched pair of half-rows), using 16-byte
// float4 accesses when the row width and base pointers allow it and a scalar
// fallback otherwise. No shared memory or register spills.
// ---------------------------------------------------------------------------
namespace {

inline bool RowAligned16(const void* p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__global__ __launch_bounds__(256) void gather_rows_f32_kernel(
    const float* __restrict__ src, const std::uint32_t* __restrict__ sel_rows,
    float* __restrict__ dst, std::uint32_t cols, bool vec4) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* s =
      src + static_cast<std::uint64_t>(sel_rows[row]) * cols;
  float* d = dst + static_cast<std::uint64_t>(row) * cols;
  if (vec4) {
    const std::uint32_t n4 = cols >> 2u;
    const float4* s4 = reinterpret_cast<const float4*>(s);
    float4* d4 = reinterpret_cast<float4*>(d);
    for (std::uint32_t i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
  } else {
    for (std::uint32_t i = tid; i < cols; i += blockDim.x) d[i] = s[i];
  }
}

__global__ __launch_bounds__(256) void scatter_rows_f32_kernel(
    const float* __restrict__ src,
    const std::uint32_t* __restrict__ out_sel_rows,
    float* __restrict__ dst, std::uint32_t cols, bool vec4) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* s = src + static_cast<std::uint64_t>(row) * cols;
  float* d =
      dst + static_cast<std::uint64_t>(out_sel_rows[row]) * cols;
  if (vec4) {
    const std::uint32_t n4 = cols >> 2u;
    const float4* s4 = reinterpret_cast<const float4*>(s);
    float4* d4 = reinterpret_cast<float4*>(d);
    for (std::uint32_t i = tid; i < n4; i += blockDim.x) d4[i] = s4[i];
  } else {
    for (std::uint32_t i = tid; i < cols; i += blockDim.x) d[i] = s[i];
  }
}

__global__ __launch_bounds__(256) void stitch_tp2_vocab_f32_kernel(
    const float* __restrict__ local_half,
    const float* __restrict__ peer_half,
    const std::uint32_t* __restrict__ out_sel_rows,
    float* __restrict__ dst_full, std::uint32_t half_vocab,
    std::uint32_t local_rank, bool vec4) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint64_t src_off =
      static_cast<std::uint64_t>(row) * half_vocab;
  const std::uint64_t out_row =
      out_sel_rows != nullptr ? out_sel_rows[row] : row;
  const std::uint64_t row_stride =
      static_cast<std::uint64_t>(half_vocab) * 2u;
  float* out = dst_full + out_row * row_stride;
  const float* local = local_half + src_off;
  const float* peer = peer_half + src_off;
  float* local_dst = out + (local_rank == 0u ? 0u : half_vocab);
  float* peer_dst = out + (local_rank == 0u ? half_vocab : 0u);
  if (vec4) {
    const std::uint32_t n4 = half_vocab >> 2u;
    const float4* local4 = reinterpret_cast<const float4*>(local);
    const float4* peer4 = reinterpret_cast<const float4*>(peer);
    float4* local_dst4 = reinterpret_cast<float4*>(local_dst);
    float4* peer_dst4 = reinterpret_cast<float4*>(peer_dst);
    for (std::uint32_t i = tid; i < n4; i += blockDim.x) {
      local_dst4[i] = local4[i];
      peer_dst4[i] = peer4[i];
    }
  } else {
    for (std::uint32_t i = tid; i < half_vocab; i += blockDim.x) {
      local_dst[i] = local[i];
      peer_dst[i] = peer[i];
    }
  }
}

}  // namespace

extern "C" int hy4_gather_rows_f32(const float* src,
                                   const std::uint32_t* sel_rows,
                                   float* dst, std::uint32_t n_sel,
                                   std::uint32_t cols, hipStream_t stream) {
  if (n_sel == 0u || cols == 0u) return 1;
  if (src == nullptr || sel_rows == nullptr || dst == nullptr) return 0;
  const bool vec4 = (cols % 4u) == 0u && RowAligned16(src) &&
                    RowAligned16(dst);
  gather_rows_f32_kernel<<<n_sel, 256, 0, stream>>>(src, sel_rows, dst, cols,
                                                    vec4);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_scatter_rows_f32(const float* src,
                                    const std::uint32_t* out_sel_rows,
                                    float* dst, std::uint32_t n_sel,
                                    std::uint32_t cols, hipStream_t stream) {
  if (n_sel == 0u || cols == 0u) return 1;
  if (src == nullptr || out_sel_rows == nullptr || dst == nullptr) return 0;
  const bool vec4 = (cols % 4u) == 0u && RowAligned16(src) &&
                    RowAligned16(dst);
  scatter_rows_f32_kernel<<<n_sel, 256, 0, stream>>>(src, out_sel_rows, dst,
                                                     cols, vec4);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_stitch_tp2_vocab_f32(const float* local_half,
                                        const float* peer_half,
                                        const std::uint32_t* out_sel_rows,
                                        float* dst_full,
                                        std::uint32_t rows,
                                        std::uint32_t half_vocab,
                                        std::uint32_t local_rank,
                                        hipStream_t stream) {
  if (rows == 0u || half_vocab == 0u) return 1;
  if (local_rank > 1u || local_half == nullptr || peer_half == nullptr ||
      dst_full == nullptr) {
    return 0;
  }
  const bool vec4 = (half_vocab % 4u) == 0u && RowAligned16(local_half) &&
                    RowAligned16(peer_half) && RowAligned16(dst_full);
  stitch_tp2_vocab_f32_kernel<<<rows, 256, 0, stream>>>(
      local_half, peer_half, out_sel_rows, dst_full, half_vocab, local_rank,
      vec4);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
