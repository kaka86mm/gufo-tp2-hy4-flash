#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

__global__ void hc_mix_kernel(const float* mixes, const float* scale,
                              const float* base, std::uint32_t hc,
                              float magnitude, float eps, float* pre,
                              float* post) {
  const std::uint32_t c = threadIdx.x;
  if (c >= hc) {
    return;
  }
  const float pre_logit = mixes[c] * scale[0] + base[c];
  const float post_logit = mixes[hc + c] * scale[1] + base[hc + c];
  pre[c] = 1.0f / (1.0f + expf(-pre_logit)) + eps;
  post[c] = magnitude / (1.0f + expf(-post_logit)) + eps;
}

__global__ void hc_reduce_kernel(const float* x, const float* weights,
                                 std::uint32_t hc, std::uint32_t hidden,
                                 float* out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) {
    return;
  }
  float sum = 0.0f;
  for (std::uint32_t c = 0; c < hc; ++c) {
    sum += x[c * hidden + i] * weights[c];
  }
  out[i] = sum;
}

__global__ void hc_post_kernel(const float* residual, const float* block,
                               const float* post, std::uint32_t hc,
                               std::uint32_t hidden, float* out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= hidden) {
    return;
  }
  for (std::uint32_t c = 0; c < hc; ++c) {
    out[c * hidden + i] = residual[c * hidden + i] + post[c] * block[i];
  }
}

template <typename CacheT>
__device__ __forceinline__ float CacheToFloat(CacheT value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float CacheToFloat<__half>(__half value) {
  return __half2float(value);
}

// 8-wide f16/f32 dot product: one 16-byte KV load and two 16-byte query
// loads per eight elements instead of sixteen scalar half loads.
template <typename CacheT>
__device__ __forceinline__ float DotRow8(const CacheT* __restrict__ k,
                                         const float* __restrict__ q,
                                         std::uint32_t n) {
  float dot = 0.0F;
  std::uint32_t d = 0;
  if constexpr (sizeof(CacheT) == 2) {
    for (; d + 8 <= n; d += 8) {
      uint4 kb = *reinterpret_cast<const uint4*>(k + d);
      const __half2* k2 = reinterpret_cast<const __half2*>(&kb);
      const float2 q0 = *reinterpret_cast<const float2*>(q + d);
      const float2 q1 = *reinterpret_cast<const float2*>(q + d + 2);
      const float2 q2 = *reinterpret_cast<const float2*>(q + d + 4);
      const float2 q3 = *reinterpret_cast<const float2*>(q + d + 6);
      const float2 f0 = __half22float2(k2[0]);
      const float2 f1 = __half22float2(k2[1]);
      const float2 f2 = __half22float2(k2[2]);
      const float2 f3 = __half22float2(k2[3]);
      dot += q0.x * f0.x + q0.y * f0.y + q1.x * f1.x + q1.y * f1.y +
             q2.x * f2.x + q2.y * f2.y + q3.x * f3.x + q3.y * f3.y;
    }
  }
  for (; d < n; ++d) {
    dot += q[d] * static_cast<float>(k[d]);
  }
  return dot;
}

template <typename CacheT>
__global__ void mla_scores_kernel_t(const float* q, const CacheT* k_cache,
                                  std::uint32_t n_tokens, std::uint32_t n_raw,
                                  std::uint32_t q_pos0,
                                  std::uint32_t cache_start,
                                  std::uint32_t heads,
                                  std::uint32_t kv_width, std::uint32_t window,
                                  std::uint32_t ring_capacity, float scale,
                                  float* scores) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * n_raw;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) {
    return;
  }
  const std::uint32_t j = index % n_raw;
  const std::uint32_t rest = index / n_raw;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  const std::uint32_t pos = q_pos0 + t;
  float score = -INFINITY;
  if (j <= pos && (window == 0 || j + window > pos)) {
    const float* qrow = q + (static_cast<std::uint64_t>(t) * heads + h) * kv_width;
    const std::uint32_t row =
        ring_capacity != 0 ? (cache_start + j) % ring_capacity
                           : cache_start + j;
    const CacheT* krow =
        k_cache + static_cast<std::uint64_t>(row) * kv_width;
    score = DotRow8(krow, qrow, kv_width) * scale;
  }
  scores[index] = score;
}

// Normalise the attention scores in place so the value pass does not
// recompute expf per output column (that was O(threads * n_raw) expf calls).
__global__ void softmax_rows_kernel(float* __restrict__ scores,
                                    const float* __restrict__ sinks,
                                    std::uint32_t heads, std::uint32_t n) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  float* row = scores + (static_cast<std::uint64_t>(t) * heads + h) * n;
  __shared__ float red[256];
  const std::uint32_t tid = threadIdx.x;
  float m = sinks[h];
  for (std::uint32_t j = tid; j < n; j += blockDim.x) m = fmaxf(m, row[j]);
  red[tid] = m;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
    __syncthreads();
  }
  m = red[0];
  __syncthreads();
  float d = expf(sinks[h] - m);
  for (std::uint32_t j = tid; j < n; j += blockDim.x)
    d += expf(row[j] - m);
  red[tid] = d;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  d = red[0];
  const float inv = 1.0f / d;
  for (std::uint32_t j = tid; j < n; j += blockDim.x)
    row[j] = expf(row[j] - m) * inv;
}

template <typename CacheT>
__global__ void mla_out_kernel_t(const float* scores, const float* sinks,
                               const CacheT* k_cache, std::uint32_t n_tokens,
                               std::uint32_t n_raw, std::uint32_t cache_start,
                               std::uint32_t heads, std::uint32_t kv_width,
                               std::uint32_t v_width,
                               std::uint32_t ring_capacity, float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t v = threadIdx.x;
  if (v >= v_width) {
    return;
  }
  const float* row = scores + (static_cast<std::uint64_t>(t) * heads + h) * n_raw;
  float acc = 0.0f;
  for (std::uint32_t j = 0; j < n_raw; ++j) {
    const std::uint32_t phys =
        ring_capacity != 0 ? (cache_start + j) % ring_capacity
                           : cache_start + j;
    acc += row[j] *
           CacheToFloat(k_cache[static_cast<std::uint64_t>(phys) * kv_width + v]);
  }
  out[(static_cast<std::uint64_t>(t) * heads + h) * v_width + v] = acc;
}

// MQA value pass: every query head shares the same KV row, so load V once per
// (token, v-column) and accumulate all heads in registers. The previous
// per-head loop re-read the cache 64 times (44% of prefill GPU time).
template <typename CacheT, int kHeads>
__launch_bounds__(128, 1) __global__ void mqa_value_kernel(
    const float* __restrict__ weights,  // [heads][n]
    const CacheT* __restrict__ v_cache, const std::int32_t* __restrict__ cells,
    std::uint32_t n, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t ring_capacity,
    std::uint32_t cache_start, float* __restrict__ out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t v0 = blockIdx.y * blockDim.x + threadIdx.x;
  if (v0 >= v_width || heads != kHeads) return;
  const std::uint32_t v = v0;
  float acc[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) acc[h] = 0.0F;
  const float* wrow = weights + static_cast<std::uint64_t>(t) * heads * n;
  for (std::uint32_t j = 0; j < n; ++j) {
    std::uint32_t row;
    if (cells != nullptr) {
      const std::int32_t c = cells[j];
      if (c < 0) continue;
      row = static_cast<std::uint32_t>(c);
    } else {
      row = ring_capacity != 0 ? (cache_start + j) % ring_capacity
                               : cache_start + j;
    }
    const float vv = CacheToFloat(v_cache[static_cast<std::uint64_t>(row) *
                                              kv_width + v]);
    if (vv == 0.0F) continue;
#pragma unroll
    for (int h = 0; h < kHeads; ++h) acc[h] += wrow[h * n + j] * vv;
  }
  float* dst = out + static_cast<std::uint64_t>(t) * heads * v_width + v;
#pragma unroll
  for (int h = 0; h < kHeads; ++h) dst[h * v_width] = acc[h];
}

template <typename CacheT>
static void LaunchMqaValue(const float* weights, const CacheT* v_cache,
                           const std::int32_t* cells, std::uint32_t n_tokens,
                           std::uint32_t n, std::uint32_t heads,
                           std::uint32_t kv_width, std::uint32_t v_width,
                           std::uint32_t ring_capacity,
                           std::uint32_t cache_start, float* out) {
  constexpr std::uint32_t kThreads = 128;
  const dim3 grid(n_tokens, (v_width + kThreads - 1) / kThreads, 1);
  if (heads == 64) {
    mqa_value_kernel<CacheT, 64><<<grid, kThreads>>>(
        weights, v_cache, cells, n, heads, kv_width, v_width, ring_capacity,
        cache_start, out);
  } else if (heads == 32) {
    mqa_value_kernel<CacheT, 32><<<grid, kThreads>>>(
        weights, v_cache, cells, n, heads, kv_width, v_width, ring_capacity,
        cache_start, out);
  } else {
    mqa_value_kernel<CacheT, 16><<<grid, kThreads>>>(
        weights, v_cache, cells, n, heads, kv_width, v_width, ring_capacity,
        cache_start, out);
  }
}

extern "C" int hy4_mqa_value_f16(const float* weights, const void* v_cache,
                                const std::int32_t* cells,
                                std::uint32_t n_tokens, std::uint32_t n,
                                std::uint32_t heads, std::uint32_t kv_width,
                                std::uint32_t v_width,
                                std::uint32_t ring_capacity,
                                std::uint32_t cache_start, float* out) {
  if (weights == nullptr || v_cache == nullptr || out == nullptr ||
      n_tokens == 0 || n == 0 || heads == 0 || v_width == 0) {
    return 0;
  }
  LaunchMqaValue<__half>(weights, static_cast<const __half*>(v_cache), cells,
                         n_tokens, n, heads, kv_width, v_width, ring_capacity,
                         cache_start, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_softmax_rows(float* scores, const float* sinks,
                                std::uint32_t n_tokens, std::uint32_t heads,
                                std::uint32_t n) {
  if (scores == nullptr || sinks == nullptr || n_tokens == 0 || heads == 0 ||
      n == 0) {
    return 0;
  }
  const dim3 grid(n_tokens, heads, 1);
  softmax_rows_kernel<<<grid, 256>>>(scores, sinks, heads, n);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

int Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    return 0;
  }
  return 1;
}

}  // namespace

extern "C" int hy4_hc_mix(const float* mixes, const float* scale,
                          const float* base, std::uint32_t hc,
                          float magnitude, float eps, float* pre, float* post) {
  if (mixes == nullptr || scale == nullptr || base == nullptr ||
      pre == nullptr || post == nullptr || hc == 0) {
    return 0;
  }
  hc_mix_kernel<<<1, 32>>>(mixes, scale, base, hc, magnitude, eps, pre, post);
  return Check(hipGetLastError(), "hc_mix");
}

extern "C" int hy4_hc_reduce(const float* x, const float* weights,
                             std::uint32_t hc, std::uint32_t hidden,
                             float* out) {
  if (x == nullptr || weights == nullptr || out == nullptr || hc == 0 ||
      hidden == 0) {
    return 0;
  }
  const std::uint32_t threads = 256;
  hc_reduce_kernel<<<(hidden + threads - 1) / threads, threads>>>(
      x, weights, hc, hidden, out);
  return Check(hipGetLastError(), "hc_reduce");
}

extern "C" int hy4_hc_post(const float* residual, const float* block,
                           const float* post, std::uint32_t hc,
                           std::uint32_t hidden, float* out) {
  if (residual == nullptr || block == nullptr || post == nullptr ||
      out == nullptr || hc == 0 || hidden == 0) {
    return 0;
  }
  const std::uint32_t threads = 256;
  hc_post_kernel<<<(hidden + threads - 1) / threads, threads>>>(
      residual, block, post, hc, hidden, out);
  return Check(hipGetLastError(), "hc_post");
}

extern "C" int hy4_hc_head(const float* x, const float* weights,
                           std::uint32_t hc, std::uint32_t hidden,
                           float* out) {
  return hy4_hc_reduce(x, weights, hc, hidden, out);
}

template <typename CacheT>
static int Hy4MlaAttentionWithScores(const float* q, const CacheT* k_cache,
                                     const float* sinks,
                                     std::uint32_t n_tokens,
                                     std::uint32_t n_raw,
                                     std::uint32_t q_pos0,
                                     std::uint32_t cache_start,
                                     std::uint32_t heads,
                                     std::uint32_t kv_width,
                                     std::uint32_t v_width,
                                     std::uint32_t window,
                                     std::uint32_t ring_capacity, float scale,
                                     float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || out == nullptr || scores == nullptr ||
      (sinks == nullptr && heads != 0) || n_tokens == 0 || n_raw == 0 ||
      heads == 0 || kv_width < v_width || v_width == 0) {
    return 0;
  }
  const std::uint64_t score_count =
      static_cast<std::uint64_t>(n_tokens) * heads * n_raw;
  const std::uint32_t score_threads = 256;
  const std::uint64_t score_blocks =
      (score_count + score_threads - 1) / score_threads;
  mla_scores_kernel_t<CacheT>
      <<<static_cast<unsigned>(score_blocks), score_threads>>>(
          q, k_cache, n_tokens, n_raw, q_pos0, cache_start, heads, kv_width,
          window, ring_capacity, scale, scores);
  const dim3 grid(n_tokens, heads, 1);
  softmax_rows_kernel<<<grid, 256>>>(scores, sinks, heads, n_raw);
  mla_out_kernel_t<CacheT><<<grid, v_width>>>(
      scores, sinks, k_cache, n_tokens, n_raw, cache_start, heads, kv_width,
      v_width, ring_capacity, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_mla_attention_ring_buf(
    const float* q, const float* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window,
    std::uint32_t ring_capacity, float scale, float* out, float* scores) {
  return Hy4MlaAttentionWithScores<float>(q, k_cache, sinks, n_tokens, n_raw,
                                          q_pos0, cache_start, heads,
                                          kv_width, v_width, window,
                                          ring_capacity, scale, out, scores);
}

extern "C" int hy4_mla_attention_ring_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window,
    std::uint32_t ring_capacity, float scale, float* out, float* scores) {
  return Hy4MlaAttentionWithScores<__half>(
      q, static_cast<const __half*>(k_cache), sinks, n_tokens, n_raw, q_pos0,
      cache_start, heads, kv_width, v_width, window, ring_capacity, scale, out,
      scores);
}

static int Hy4MlaAttention(const float* q, const float* k_cache,
                           const float* sinks, std::uint32_t n_tokens,
                           std::uint32_t n_raw, std::uint32_t q_pos0,
                           std::uint32_t cache_start, std::uint32_t heads,
                           std::uint32_t kv_width, std::uint32_t v_width,
                           std::uint32_t window, std::uint32_t ring_capacity,
                           float scale, float* out) {
  const std::uint64_t score_count =
      static_cast<std::uint64_t>(n_tokens) * heads * n_raw;
  float* scores = nullptr;
  if (hipMalloc(&scores, score_count * sizeof(float)) != hipSuccess ||
      scores == nullptr) {
    return 0;
  }
  const int ok = Hy4MlaAttentionWithScores<float>(
      q, k_cache, sinks, n_tokens, n_raw, q_pos0, cache_start, heads, kv_width,
      v_width, window, ring_capacity, scale, out, scores);
  (void)hipStreamSynchronize(nullptr);
  (void)hipFree(scores);
  return ok;
}

extern "C" int hy4_mla_attention(const float* q, const float* k_cache,
                                 const float* sinks, std::uint32_t n_tokens,
                                 std::uint32_t n_raw, std::uint32_t start_pos,
                                 std::uint32_t heads, std::uint32_t kv_width,
                                 std::uint32_t v_width, std::uint32_t window,
                                 float scale, float* out) {
  return Hy4MlaAttention(q, k_cache, sinks, n_tokens, n_raw, start_pos, 0,
                         heads, kv_width, v_width, window, 0, scale, out);
}

extern "C" int hy4_mla_attention_ring(
    const float* q, const float* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window,
    std::uint32_t ring_capacity, float scale, float* out) {
  return Hy4MlaAttention(q, k_cache, sinks, n_tokens, n_raw, q_pos0,
                         cache_start, heads, kv_width, v_width, window,
                         ring_capacity, scale, out);
}
