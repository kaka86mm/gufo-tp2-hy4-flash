#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <type_traits>

extern "C" int hy4_attn_prefill_gemm(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t ring_capacity, std::uint32_t window,
    const std::int32_t* cells, float scale, float* scores,
    const float* scalar_q_unused, float* out, hipStream_t stream);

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

// Normalise attention scores in place (one block per (token, head)).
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
  // The sink term must be counted once, not once per idle lane: with
  // n < blockDim.x the reduction would otherwise add ~256 sinks and inflate
  // the denominator (this broke every short-context attention).
  float d = (tid == 0) ? expf(sinks[h] - m) : 0.0F;
  for (std::uint32_t j = tid; j < n; j += blockDim.x) d += expf(row[j] - m);
  red[tid] = d;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float inv = 1.0f / red[0];
  for (std::uint32_t j = tid; j < n; j += blockDim.x)
    row[j] = expf(row[j] - m) * inv;
}

// MQA value pass: all query heads share the same KV row, so a block loads V
// once per (token, column tile) and keeps kHeads accumulators in registers.
// The cells are taken kMqaCells at a time: every cell number and value of
// the group is in flight before the first is used, and the group's cell
// weights are staged transposed in LDS. One cell at a time each thread
// waited on memory twice per cell, and the few blocks this kernel launches
// were most of a long-context decode step's attention. The accumulation is
// in cell order as before, so the outputs are the same bits.
template <typename CacheT, int kHeads>
__launch_bounds__(128, 1) __global__ void mqa_value_kernel(
    const float* __restrict__ weights, const CacheT* __restrict__ v_cache,
    const std::int32_t* __restrict__ cells, std::uint32_t n,
    std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t ring_capacity, std::uint32_t cache_start,
    float* __restrict__ out) {
  constexpr std::uint32_t kMqaCells = 32;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t v0 = blockIdx.y * blockDim.x + threadIdx.x;
  const bool active = v0 < v_width;
  const std::uint32_t v = active ? v0 : 0;
  float acc[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) acc[h] = 0.0F;
  const float* wrow = weights + static_cast<std::uint64_t>(t) * kHeads * n;
  __shared__ float wsh[kMqaCells][kHeads];
  for (std::uint32_t j0 = 0; j0 < n; j0 += kMqaCells) {
    const std::uint32_t jn =
        (n - j0) < kMqaCells ? (n - j0) : kMqaCells;
    // Past the end of the list, and at a hole, row 0 is read and dropped.
    float vv[kMqaCells];
#pragma unroll
    for (std::uint32_t jj = 0; jj < kMqaCells; ++jj) {
      const std::uint32_t j = j0 + (jj < jn ? jj : jn - 1);
      std::uint32_t row;
      if (cells != nullptr) {
        const std::int32_t c = cells[j];
        row = c >= 0 ? static_cast<std::uint32_t>(c) : 0u;
      } else {
        row = ring_capacity != 0 ? (cache_start + j) % ring_capacity
                                 : cache_start + j;
      }
      vv[jj] = CacheToFloat(
          v_cache[static_cast<std::uint64_t>(row) * kv_width + v]);
    }
    for (std::uint32_t idx = threadIdx.x; idx < jn * kHeads;
         idx += blockDim.x) {
      const std::uint32_t jj = idx / kHeads;
      const std::uint32_t h = idx % kHeads;
      wsh[jj][h] = wrow[h * n + j0 + jj];
    }
    __syncthreads();
    if (active) {
#pragma unroll
      for (std::uint32_t jj = 0; jj < kMqaCells; ++jj) {
        if (jj >= jn) break;
        if (cells != nullptr && cells[j0 + jj] < 0) continue;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) acc[h] += wsh[jj][h] * vv[jj];
      }
    }
    __syncthreads();
  }
  if (!active) return;
  float* dst = out + static_cast<std::uint64_t>(t) * kHeads * v_width + v;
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
        weights, v_cache, cells, n, kv_width, v_width, ring_capacity,
        cache_start, out);
  } else if (heads == 32) {
    mqa_value_kernel<CacheT, 32><<<grid, kThreads>>>(
        weights, v_cache, cells, n, kv_width, v_width, ring_capacity,
        cache_start, out);
  } else {
    mqa_value_kernel<CacheT, 16><<<grid, kThreads>>>(
        weights, v_cache, cells, n, kv_width, v_width, ring_capacity,
        cache_start, out);
  }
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
  float m = sinks[h];
  for (std::uint32_t j = 0; j < n_raw; ++j) {
    m = fmaxf(m, row[j]);
  }
  float denom = expf(sinks[h] - m);
  for (std::uint32_t j = 0; j < n_raw; ++j) {
    denom += expf(row[j] - m);
  }
  float acc = 0.0f;
  for (std::uint32_t j = 0; j < n_raw; ++j) {
    const float w = expf(row[j] - m);
    const std::uint32_t phys =
        ring_capacity != 0 ? (cache_start + j) % ring_capacity
                           : cache_start + j;
    acc += w *
           CacheToFloat(k_cache[static_cast<std::uint64_t>(phys) * kv_width + v]);
  }
  out[(static_cast<std::uint64_t>(t) * heads + h) * v_width + v] = acc / denom;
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
  if constexpr (std::is_same_v<CacheT, __half>) {
    const char* wmma = std::getenv("HY4_ATTN_WMMA");
    if (n_tokens >= 4 && (wmma == nullptr || wmma[0] != '0')) {
      return hy4_attn_prefill_gemm(q, k_cache, sinks, n_tokens, n_raw, q_pos0,
                                   cache_start, heads, kv_width, v_width,
                                   ring_capacity, window, nullptr, scale,
                                   scores, nullptr, out, nullptr)
                 ? 1
                 : 0;
    }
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
  if (std::getenv("HY4_LEGACY_ATTN") == nullptr) {
    softmax_rows_kernel<<<grid, 256>>>(scores, sinks, heads, n_raw);
    LaunchMqaValue<CacheT>(scores, k_cache, nullptr, n_tokens, n_raw, heads,
                           kv_width, v_width, ring_capacity, cache_start, out);
  } else {
    mla_out_kernel_t<CacheT><<<grid, v_width>>>(
        scores, sinks, k_cache, n_tokens, n_raw, cache_start, heads, kv_width,
        v_width, ring_capacity, out);
  }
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

namespace {
template <typename T>
__global__ void check_finite_kernel(const T* __restrict__ x,
                                    std::uint32_t n,
                                    unsigned int* __restrict__ flag) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && !isfinite(static_cast<float>(x[i]))) atomicExch(flag, 1U);
}
}  // namespace

extern "C" int hy4_check_finite(const float* x, std::uint32_t n,
                                unsigned int* flag) {
  if (x == nullptr || flag == nullptr || n == 0) return 0;
  check_finite_kernel<float><<<(n + 255) / 256, 256>>>(x, n, flag);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_check_finite_half(const void* x, std::uint32_t n,
                                     unsigned int* flag) {
  if (x == nullptr || flag == nullptr || n == 0) return 0;
  check_finite_kernel<__half><<<(n + 255) / 256, 256>>>(
      static_cast<const __half*>(x), n, flag);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

namespace {
// Probes one all-reduce buffer. `slots` holds a flag and, for the first
// non-finite value seen, the caller's `note` and the element index, both
// smallest first. `maxabs` keeps the largest |value| as its float bits.
template <typename T>
__global__ void check_finite_note_kernel(const T* __restrict__ x,
                                         std::uint32_t n,
                                         unsigned int* __restrict__ slots,
                                         std::uint32_t note,
                                         int* __restrict__ maxabs) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool live = i < n;
  const float value = live ? static_cast<float>(x[i]) : 0.0f;
  if (live && !isfinite(value)) {
    atomicExch(slots, 1U);
    // With a note, the middle word keeps the smallest note; without one,
    // started at zero, it counts the non-finite values.
    if (note != 0) {
      atomicMin(slots + 1, note);
    } else {
      atomicAdd(slots + 1, 1U);
    }
    atomicMin(slots + 2, i);
  }
  // Only a finite value takes part: NaN sorts above infinity in bit order.
  int bits = live && isfinite(value) ? __float_as_int(fabsf(value)) : 0;
  for (int offset = 16; offset > 0; offset >>= 1) {
    const int other = __shfl_down(bits, offset);
    bits = bits > other ? bits : other;
  }
  if ((threadIdx.x & 31) == 0 && bits > 0) atomicMax(maxabs, bits);
}
}  // namespace

// `slots` is three unsigned ints, flag / first note / first index, starting
// at 0 / 0xffffffff / 0xffffffff; `maxabs` starts at 0.
extern "C" int hy4_check_finite_note(const void* x, std::uint32_t n, int half,
                                     unsigned int* slots, std::uint32_t note,
                                     int* maxabs) {
  if (x == nullptr || slots == nullptr || maxabs == nullptr || n == 0) return 0;
  const unsigned int blocks = (n + 255) / 256;
  if (half) {
    check_finite_note_kernel<__half>
        <<<blocks, 256>>>(static_cast<const __half*>(x), n, slots, note,
                         maxabs);
  } else {
    check_finite_note_kernel<float>
        <<<blocks, 256>>>(static_cast<const float*>(x), n, slots, note,
                         maxabs);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
