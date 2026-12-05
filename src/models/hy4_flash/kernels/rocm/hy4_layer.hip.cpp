#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_mrope.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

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
                                     float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || rope_pos == nullptr ||
      out_f16 == nullptr || n_tokens == 0 || v_width == 0 || rot == 0 ||
      rot % 2 != 0 || v_width + rot != kv_width) {
    return 0;
  }
  dfly_kv_store_f16_kernel<<<n_tokens, 256>>>(
      kv, norm_weight, rope_pos, static_cast<__half*>(out_f16), kv_width,
      v_width, rot, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
