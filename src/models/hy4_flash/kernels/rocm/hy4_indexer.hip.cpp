#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>

extern "C" int hy4_attn_prefill_gemm(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t ring_capacity, std::uint32_t window,
    const std::int32_t* cells, float scale, float* scores,
    const float* scalar_q_unused, float* out, hipStream_t stream);

namespace {

__global__ void rope_tail_kernel(float* x, std::uint32_t rows,
                                 std::uint32_t width, std::uint32_t rot,
                                 std::uint32_t pos0, float theta_base) {
  const std::uint32_t pairs = rot / 2;
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows * pairs) return;
  const std::uint32_t row = index / pairs;
  const std::uint32_t p = index % pairs;
  float* base = x + static_cast<std::uint64_t>(row) * width + (width - rot);
  const float theta = static_cast<float>(pos0 + row) *
                      powf(theta_base, -2.0F * static_cast<float>(p) /
                                            static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = base[2 * p];
  const float x1 = base[2 * p + 1];
  base[2 * p] = x0 * c - x1 * s;
  base[2 * p + 1] = x0 * s + x1 * c;
}

__global__ void indexer_pool_kernel(const float* iv, const float* ig,
                                    const float* ape, const float* norm_weight,
                                    float* pool_out, std::uint32_t group_start,
                                    std::uint32_t kpool, std::uint32_t width,
                                    std::uint32_t rot, float theta_base,
                                    float eps) {
  const std::uint32_t d = threadIdx.x;
  __shared__ float partial[256];
  if (d < width) {
    float logits[8];
    float max_logit = -INFINITY;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      logits[s] = ig[s * width + d] + ape[d * kpool + s];
      max_logit = fmaxf(max_logit, logits[s]);
    }
    float denom = 0.0F;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      logits[s] = expf(logits[s] - max_logit);
      denom += logits[s];
    }
    float value = 0.0F;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      value += (logits[s] / denom) * iv[s * width + d];
    }
    pool_out[d] = value;
  }
  __syncthreads();
  if (d < width) partial[d] = pool_out[d] * pool_out[d];
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
    if (d < stride && d + stride < width) partial[d] += partial[d + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(partial[0] / static_cast<float>(width) + eps);
  if (d < width) pool_out[d] = pool_out[d] * inv * norm_weight[d];
  __syncthreads();
  const std::uint32_t pairs = rot / 2;
  if (d < pairs) {
    float* base = pool_out + (width - rot);
    const float theta = static_cast<float>(group_start) *
                        powf(theta_base, -2.0F * static_cast<float>(d) /
                                              static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = base[2 * d];
    const float x1 = base[2 * d + 1];
    base[2 * d] = x0 * c - x1 * s;
    base[2 * d + 1] = x0 * s + x1 * c;
  }
}

__global__ void indexer_scores_kernel(const float* iq, const float* weights,
                                      const float* pool_cache,
                                      std::uint32_t n_pool,
                                      std::uint32_t heads,
                                      std::uint32_t width,
                                      float weight_scale, float* scores) {
  // One warp per (pool, head): a 128-element dot split over 32 lanes instead
  // of one thread walking all 16 heads serially. Partials land in shared and
  // thread 0 sums them in head order, so the result stays bit-deterministic.
  const std::uint32_t pool = blockIdx.x;
  if (pool >= n_pool) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  extern __shared__ float wsum[];  // heads floats
  const float* key = pool_cache + static_cast<std::uint64_t>(pool) * width;
  const float4* key4 = reinterpret_cast<const float4*>(key);
  const std::uint32_t n4 = width / 4;
  if (warp < heads) {
    const float4* q4 = reinterpret_cast<const float4*>(
        iq + static_cast<std::uint64_t>(warp) * width);
    float dot = 0.0F;
    for (std::uint32_t i = lane; i < n4; i += 32) {
      const float4 qv = q4[i];
      const float4 kv = key4[i];
      dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    }
    for (std::uint32_t d = n4 * 4 + lane; d < width; d += 32)
      dot += iq[static_cast<std::uint64_t>(warp) * width + d] * key[d];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffffffffffULL, dot, off);
    if (lane == 0) wsum[warp] = fmaxf(dot, 0.0F);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (std::uint32_t h = 0; h < heads; ++h) sum += wsum[h] * weights[h];
    scores[pool] = sum * weight_scale;
  }
}

__device__ __forceinline__ float WarpMaxF(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffULL, v, off));
  return v;
}
__device__ __forceinline__ float WarpSumF(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffffffffffffULL, v, off);
  return v;
}

// Exact top-k by threshold bisection. The old kernel rescanned every pool for
// each of the k ranks (O(n*k)); this converges a threshold with <=40 counting
// passes (O(40 n)) and then compacts. Long-context prefill is dominated by that
// scan, so the win grows with n_pool (indexer pools = context/4).
__global__ void indexer_topk_kernel(const float* scores, std::uint8_t* used,
                                    std::int32_t* selected,
                                    std::uint32_t n_pool, std::uint32_t k) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t nwarps = blockDim.x >> 5;
  __shared__ float wbuf[32];
  __shared__ float s_max;
  __shared__ float s_min;
  __shared__ float s_flag;
  __shared__ std::uint32_t s_count;
  if (k >= n_pool) {
    for (std::uint32_t i = tid; i < k; i += blockDim.x) {
      selected[i] = static_cast<std::int32_t>(i);
    }
    return;
  }
  float mx = -INFINITY;
  float mn = INFINITY;
  for (std::uint32_t i = tid; i < n_pool; i += blockDim.x) {
    mx = fmaxf(mx, scores[i]);
    mn = fminf(mn, scores[i]);
  }
  mx = WarpMaxF(mx);
  mn = -WarpMaxF(-mn);
  if (lane == 0) wbuf[warp] = mx;
  __syncthreads();
  if (tid == 0) {
    float m = wbuf[0];
    for (std::uint32_t w = 1; w < nwarps; ++w) m = fmaxf(m, wbuf[w]);
    s_max = m;
  }
  __syncthreads();
  if (lane == 0) wbuf[warp] = -mn;
  __syncthreads();
  if (tid == 0) {
    float m = wbuf[0];
    for (std::uint32_t w = 1; w < nwarps; ++w) m = fmaxf(m, wbuf[w]);
    s_min = -m;
  }
  __syncthreads();
  float lo = s_min;
  float hi = s_max;
  for (int it = 0; it < 40; ++it) {
    const float mid = 0.5f * (lo + hi);
    if (!(mid > lo) || !(mid < hi)) break;
    float cnt = 0.0F;
    for (std::uint32_t i = tid; i < n_pool; i += blockDim.x)
      cnt += (scores[i] >= mid) ? 1.0F : 0.0F;
    cnt = WarpSumF(cnt);
    if (lane == 0) wbuf[warp] = cnt;
    __syncthreads();
    if (tid == 0) {
      float total = 0.0F;
      for (std::uint32_t w = 0; w < nwarps; ++w) total += wbuf[w];
      s_flag = total >= static_cast<float>(k) ? 1.0F : 0.0F;
    }
    __syncthreads();
    if (s_flag != 0.0F) lo = mid; else hi = mid;
    __syncthreads();
  }
  // `lo` is at or just below the k-th largest value; ties may put more than k
  // elements strictly above it, so clamp before filling the remainder.
  float gt = 0.0F;
  for (std::uint32_t i = tid; i < n_pool; i += blockDim.x)
    gt += (scores[i] > lo) ? 1.0F : 0.0F;
  gt = WarpSumF(gt);
  if (lane == 0) wbuf[warp] = gt;
  __syncthreads();
  if (tid == 0) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < nwarps; ++w) total += wbuf[w];
    const std::uint32_t cnt = static_cast<std::uint32_t>(total);
    s_count = cnt > k ? k : cnt;
  }
  __syncthreads();
  // Deterministic compaction: thread 0 walks the pools in index order so the
  // selected list (and therefore every float sum that consumes it) is
  // reproducible run to run. n_pool is <= 128K, so this is a few hundred
  // microseconds at the very longest context.
  if (tid == 0) {
    std::uint32_t slot = 0;
    for (std::uint32_t i = 0; i < n_pool && slot < k; ++i) {
      if (scores[i] > lo) selected[slot++] = static_cast<std::int32_t>(i);
    }
    for (std::uint32_t i = 0; i < n_pool && slot < k; ++i) {
      if (scores[i] == lo) selected[slot++] = static_cast<std::int32_t>(i);
    }
    for (std::uint32_t i = 0; i < n_pool && slot < k; ++i) {
      selected[slot++] = static_cast<std::int32_t>(i);
    }
  }
  (void)used;
}

template <typename CacheT>
__device__ __forceinline__ float CacheToFloat(CacheT value) {
  return static_cast<float>(value);
}

template <>
__device__ __forceinline__ float CacheToFloat<__half>(__half value) {
  return __half2float(value);
}

template <typename CacheT>
__device__ __forceinline__ float CellsDot8(const CacheT* __restrict__ k,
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
__global__ void cells_scores_kernel_t(const float* q, const CacheT* k_cache,
                                    const std::int32_t* cells,
                                    std::uint32_t n_tokens,
                                    std::uint32_t n_cells,
                                    std::uint32_t heads,
                                    std::uint32_t kv_width, float scale,
                                    float* scores) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * n_cells;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t c = index % n_cells;
  const std::uint32_t rest = index / n_cells;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  const std::int32_t row = cells[c];
  float score = -INFINITY;
  if (row >= 0) {
    const float* qrow =
        q + (static_cast<std::uint64_t>(t) * heads + h) * kv_width;
    const CacheT* krow =
        k_cache + static_cast<std::uint64_t>(row) * kv_width;
    score = CellsDot8(krow, qrow, kv_width) * scale;
  }
  scores[index] = score;
}

template <typename CacheT>
__global__ void cells_out_kernel_t(const float* scores, const float* sinks,
                                 const CacheT* k_cache,
                                 const std::int32_t* cells,
                                 std::uint32_t n_cells, std::uint32_t heads,
                                 std::uint32_t kv_width,
                                 std::uint32_t v_width, float* out) {
  // One warp per head; each lane owns eight contiguous value columns so the
  // KV cache is read with 16-byte vector loads instead of one half per
  // thread. Softmax statistics are reduced across the warp.
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const float* row = scores + (static_cast<std::uint64_t>(t) * heads + h) * n_cells;
  float m = sinks[h];
  for (std::uint32_t j = lane; j < n_cells; j += 32) m = fmaxf(m, row[j]);
  for (int off = 16; off > 0; off >>= 1)
    m = fmaxf(m, __shfl_down_sync(0xffffffffffffffffULL, m, off));
  m = __shfl_sync(0xffffffffffffffffULL, m, 0);
  float denom = expf(sinks[h] - m);
  float part = 0.0F;
  for (std::uint32_t j = lane; j < n_cells; j += 32) part += expf(row[j] - m);
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(0xffffffffffffffffULL, part, off);
  denom += __shfl_sync(0xffffffffffffffffULL, part, 0);

  // The value width is kv_lora_rank (512), i.e. two 8-wide vector passes per
  // lane; every column must be written or the caller keeps stale values.
  constexpr int kVec = sizeof(CacheT) == 2 ? 8 : 4;
  for (std::uint32_t v0 = lane * kVec; v0 < v_width; v0 += 32 * kVec) {
    float acc[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) acc[i] = 0.0F;
    for (std::uint32_t j = 0; j < n_cells; ++j) {
      const std::int32_t c = cells[j];
      if (c < 0) continue;
      const float w = row[j];
      const CacheT* src =
          k_cache + static_cast<std::uint64_t>(c) * kv_width + v0;
      const std::uint32_t span = v_width - v0 < kVec ? v_width - v0 : kVec;
#pragma unroll
      for (std::uint32_t i = 0; i < kVec; ++i) {
        if (i < span) acc[i] += w * CacheToFloat(src[i]);
      }
    }
    float* dst =
        out + (static_cast<std::uint64_t>(t) * heads + h) * v_width + v0;
    const std::uint32_t span = v_width - v0 < kVec ? v_width - v0 : kVec;
    for (std::uint32_t i = 0; i < span; ++i) dst[i] = acc[i] / denom;
  }
}


// Chunk-wide sparse cell attention. Consecutive prefill tokens have different
// top-k cell lists, so the single-list cells kernels cannot be batched. Each
// token keeps its own (cells, count) pair with a uniform stride; one launch
// scores every (token, head, cell) and one warp per (token, head) performs
// softmax+PV. This removes the per-token kernel launches that dominated long
// context prefill.
template <typename CacheT>
__global__ void cells_scores_batch_kernel(
    const float* q, const CacheT* k_cache, const std::int32_t* cells,
    const std::uint32_t* counts, std::uint32_t n_tokens, std::uint32_t stride,
    std::uint32_t heads, std::uint32_t kv_width, float scale, float* scores) {
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * stride;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t j = index % stride;
  const std::uint32_t rest = index / stride;
  const std::uint32_t h = rest % heads;
  const std::uint32_t t = rest / heads;
  float score = -INFINITY;
  if (j < counts[t]) {
    const std::int32_t row = cells[static_cast<std::uint64_t>(t) * stride + j];
    if (row >= 0) {
      const float* qrow =
          q + (static_cast<std::uint64_t>(t) * heads + h) * kv_width;
      const CacheT* krow =
          k_cache + static_cast<std::uint64_t>(row) * kv_width;
      score = CellsDot8(krow, qrow, kv_width) * scale;
    }
  }
  scores[index] = score;
}

template <typename CacheT>
__global__ void cells_out_batch_kernel(
    float* scores, const float* sinks, const CacheT* k_cache,
    const std::int32_t* cells, const std::uint32_t* counts,
    std::uint32_t stride, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float* out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t n = counts[t];
  float* row =
      scores + (static_cast<std::uint64_t>(t) * heads + h) * stride;
  float m = sinks[h];
  for (std::uint32_t j = lane; j < n; j += 32) m = fmaxf(m, row[j]);
  for (int off = 16; off > 0; off >>= 1)
    m = fmaxf(m, __shfl_down_sync(0xffffffffffffffffULL, m, off));
  m = __shfl_sync(0xffffffffffffffffULL, m, 0);
  float denom = expf(sinks[h] - m);
  float part = 0.0F;
  for (std::uint32_t j = lane; j < n; j += 32) part += expf(row[j] - m);
  for (int off = 16; off > 0; off >>= 1)
    part += __shfl_down_sync(0xffffffffffffffffULL, part, off);
  denom += __shfl_sync(0xffffffffffffffffULL, part, 0);
  // Materialize the probabilities once. The value sweep visits each score
  // twice (two vector passes per lane for the 512-wide V), so recomputing
  // expf there doubled the softmax work.
  for (std::uint32_t j = lane; j < n; j += 32) {
    row[j] = expf(row[j] - m) / denom;
  }
  __syncwarp();

  constexpr int kVec = sizeof(CacheT) == 2 ? 8 : 4;
  for (std::uint32_t v0 = lane * kVec; v0 < v_width; v0 += 32 * kVec) {
    float acc[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) acc[i] = 0.0F;
    for (std::uint32_t j = 0; j < n; ++j) {
      const std::int32_t c =
          cells[static_cast<std::uint64_t>(t) * stride + j];
      if (c < 0) continue;
      // The probability pass above already normalized this row. Reusing it
      // here avoids a second expf per score and, more importantly, keeps the
      // value sweep on the softmax probabilities rather than exp(prob).
      const float w = row[j];
      const CacheT* src =
          k_cache + static_cast<std::uint64_t>(c) * kv_width + v0;
      const std::uint32_t span = v_width - v0 < kVec ? v_width - v0 : kVec;
#pragma unroll
      for (std::uint32_t i = 0; i < kVec; ++i) {
        if (i < span) acc[i] += w * CacheToFloat(src[i]);
      }
    }
    float* dst =
        out + (static_cast<std::uint64_t>(t) * heads + h) * v_width + v0;
    const std::uint32_t span = v_width - v0 < kVec ? v_width - v0 : kVec;
    for (std::uint32_t i = 0; i < span; ++i) dst[i] = acc[i];
  }
}


__global__ void rope_tail_tokens_kernel(float* x, std::uint32_t tokens,
                                        std::uint32_t heads,
                                        std::uint32_t width,
                                        std::uint32_t rot,
                                        std::uint32_t pos0,
                                        float theta_base) {
  const std::uint32_t pairs = rot / 2;
  const std::uint64_t total = static_cast<std::uint64_t>(tokens) * heads * pairs;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t p = index % pairs;
  const std::uint32_t row = (index / pairs) % heads;
  const std::uint32_t token = index / (static_cast<std::uint64_t>(pairs) * heads);
  float* base = x + (static_cast<std::uint64_t>(token) * heads + row) * width +
                (width - rot);
  // Every head of a token rotates at the same position; adding the head
  // index here shifts 31 heads off their token and wrecks both the sparse
  // indexer's prefill scores and the DFly2 drafter's query.
  const float theta = static_cast<float>(pos0 + token) *
                      powf(theta_base, -2.0F * static_cast<float>(p) /
                                            static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = base[2 * p];
  const float x1 = base[2 * p + 1];
  base[2 * p] = x0 * c - x1 * s;
  base[2 * p + 1] = x0 * s + x1 * c;
}

__global__ void indexer_scores_batch_kernel(
    const float* iq, const float* weights, const float* pool_cache,
    const std::uint32_t* n_pool_t, std::uint32_t stride, std::uint32_t heads,
    std::uint32_t width, float weight_scale, float* scores) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pool = blockIdx.x;
  if (pool >= stride) return;
  if (pool >= n_pool_t[t]) {
    if (threadIdx.x == 0) scores[static_cast<std::uint64_t>(t) * stride + pool] =
        -INFINITY;
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  extern __shared__ float wsum[];  // heads floats
  const float* key = pool_cache + static_cast<std::uint64_t>(pool) * width;
  const float4* key4 = reinterpret_cast<const float4*>(key);
  const std::uint32_t n4 = width / 4;
  const float* iq_t = iq + static_cast<std::uint64_t>(t) * heads * width;
  const float* w_t = weights + static_cast<std::uint64_t>(t) * heads;
  if (warp < heads) {
    const float4* q4 = reinterpret_cast<const float4*>(
        iq_t + static_cast<std::uint64_t>(warp) * width);
    float dot = 0.0F;
    for (std::uint32_t i = lane; i < n4; i += 32) {
      const float4 qv = q4[i];
      const float4 kv = key4[i];
      dot += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
    }
    for (std::uint32_t d = n4 * 4 + lane; d < width; d += 32)
      dot += iq_t[static_cast<std::uint64_t>(warp) * width + d] * key[d];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      dot += __shfl_down_sync(0xffffffffffffffffULL, dot, off);
    if (lane == 0) wsum[warp] = fmaxf(dot, 0.0F);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0F;
    for (std::uint32_t h = 0; h < heads; ++h) sum += wsum[h] * w_t[h];
    scores[static_cast<std::uint64_t>(t) * stride + pool] = sum * weight_scale;
  }
}

__device__ __forceinline__ std::uint32_t OrderedFloatKey(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Radix select the k-th largest key. The old threshold bisection rescanned
// the whole pool row up to 40 times; four 8-bit passes over a 256-bin shared
// histogram do the same selection with far less memory traffic. Ties are
// compacted in ascending pool order, matching the previous behavior.
__global__ void indexer_topk_batch_kernel(
    const float* scores, std::int32_t* selected, const std::uint32_t* n_pool_t,
    std::uint32_t stride, std::uint32_t max_pools) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t n_pool = n_pool_t[t];
  const std::uint32_t k = std::min(n_pool, max_pools);
  if (k == 0) return;
  const float* row = scores + static_cast<std::uint64_t>(t) * stride;
  std::int32_t* out = selected + static_cast<std::uint64_t>(t) * max_pools;
  const std::uint32_t tid = threadIdx.x;
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ std::uint32_t s_rank;
  __shared__ std::uint32_t s_chosen;
  if (k >= n_pool) {
    for (std::uint32_t i = tid; i < k; i += blockDim.x)
      out[i] = static_cast<std::int32_t>(i);
    return;
  }
  if (tid == 0) {
    s_prefix = 0;
    s_rank = k;
  }
  __syncthreads();
  for (int pass = 0; pass < 4; ++pass) {
    for (std::uint32_t b = tid; b < 256; b += blockDim.x) hist[b] = 0;
    __syncthreads();
    const int shift = 24 - 8 * pass;
    for (std::uint32_t i = tid; i < n_pool; i += blockDim.x) {
      const std::uint32_t key = OrderedFloatKey(row[i]);
      const bool candidate =
          pass == 0 || ((key >> (shift + 8)) == s_prefix);
      if (candidate) {
        atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      std::uint32_t cumulative = 0;
      std::uint32_t chosen = 0;
      for (int b = 255; b >= 0; --b) {
        const std::uint32_t count = hist[b];
        if (cumulative + count >= s_rank) {
          chosen = static_cast<std::uint32_t>(b);
          s_rank -= cumulative;
          break;
        }
        cumulative += count;
      }
      s_chosen = chosen;
      s_prefix = (s_prefix << 8) | chosen;
    }
    __syncthreads();
  }
  if (tid == 0) {
    const std::uint32_t threshold = s_prefix;
    std::uint32_t slot = 0;
    for (std::uint32_t i = 0; i < n_pool && slot < k; ++i) {
      if (OrderedFloatKey(row[i]) > threshold) {
        out[slot++] = static_cast<std::int32_t>(i);
      }
    }
    for (std::uint32_t i = 0; i < n_pool && slot < k; ++i) {
      if (OrderedFloatKey(row[i]) == threshold) {
        out[slot++] = static_cast<std::int32_t>(i);
      }
    }
  }
}

__global__ void indexer_cells_batch_kernel(
    const std::int32_t* selected, const std::uint32_t* n_pool_t,
    std::uint32_t n_tokens, std::uint32_t max_pools, std::uint32_t stride,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t top_k,
    std::int32_t* cells) {
  const std::uint64_t total = static_cast<std::uint64_t>(n_tokens) * stride;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t t = index / stride;
  const std::uint32_t j = index % stride;
  const std::uint32_t pos = start_pos + t;
  const std::uint32_t group_start = pos - (pos % kpool);
  const std::uint32_t n_top = std::min(n_pool_t[t], max_pools);
  const std::uint32_t selected_cells = n_top * kpool;
  const std::uint32_t group_cells = pos - group_start + 1;
  const std::uint32_t n_cells =
      std::min(selected_cells + group_cells, top_k);
  std::int32_t* out = cells + static_cast<std::uint64_t>(t) * stride;
  if (j < n_cells && j < selected_cells) {
    const std::int32_t pool = selected[static_cast<std::uint64_t>(t) * max_pools +
                                      j / kpool];
    out[j] = pool * static_cast<std::int32_t>(kpool) +
             static_cast<std::int32_t>(j % kpool);
  } else if (j < n_cells) {
    out[j] = static_cast<std::int32_t>(group_start + (j - selected_cells));
  } else {
    out[j] = -1;
  }
}

}  // namespace

extern "C" int hy4_rope_tail_tokens(float* x, std::uint32_t tokens,
                                    std::uint32_t heads, std::uint32_t width,
                                    std::uint32_t rot, std::uint32_t pos0,
                                    float theta_base) {
  if (x == nullptr || tokens == 0 || heads == 0 || width == 0 || rot == 0 ||
      rot % 2 != 0 || rot > width) {
    return 0;
  }
  const std::uint64_t total = static_cast<std::uint64_t>(tokens) * heads * (rot / 2);
  const std::uint32_t threads = 256;
  rope_tail_tokens_kernel<<<static_cast<unsigned>((total + threads - 1) / threads),
                            threads>>>(x, tokens, heads, width, rot, pos0,
                                       theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_select_batch(
    const float* iq, const float* weights, const float* pool_cache,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells) {
  if (iq == nullptr || weights == nullptr || pool_cache == nullptr ||
      n_pool_t == nullptr || scores == nullptr || selected == nullptr ||
      cells == nullptr || n_tokens == 0 || pool_stride == 0 || heads == 0 ||
      width == 0 || max_pools == 0 || top_k == 0 || kpool == 0 ||
      cell_stride == 0) {
    return 0;
  }
  const std::uint32_t threads = heads <= 16 ? 512u : 1024u;
  indexer_scores_batch_kernel<<<dim3(pool_stride, n_tokens), threads,
                                heads * sizeof(float)>>>(
      iq, weights, pool_cache, n_pool_t, pool_stride, heads, width,
      weight_scale, scores);
  indexer_topk_batch_kernel<<<n_tokens, 1024>>>(scores, selected, n_pool_t,
                                                pool_stride, max_pools);
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * cell_stride;
  indexer_cells_batch_kernel<<<static_cast<unsigned>((total + 255) / 256), 256>>>(
      selected, n_pool_t, n_tokens, max_pools, cell_stride, kpool, start_pos,
      top_k, cells);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_mla_attention_cells_batch_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t stride,
    const std::int32_t* cells, const std::uint32_t* counts,
    std::uint32_t heads, std::uint32_t kv_width, std::uint32_t v_width,
    float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      cells == nullptr || counts == nullptr || out == nullptr ||
      scores == nullptr || n_tokens == 0 || stride == 0 || heads == 0 ||
      kv_width < v_width || v_width == 0) {
    return 0;
  }
  const auto* cache = static_cast<const __half*>(k_cache);
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * stride;
  const std::uint32_t threads = 256;
  cells_scores_batch_kernel<__half>
      <<<static_cast<unsigned>((total + threads - 1) / threads), threads>>>(
          q, cache, cells, counts, n_tokens, stride, heads, kv_width, scale,
          scores);
  cells_out_batch_kernel<__half><<<dim3(n_tokens, heads), 32>>>(
      scores, sinks, cache, cells, counts, stride, heads, kv_width, v_width,
      out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_rope_tail(float* x, std::uint32_t rows,
                             std::uint32_t width, std::uint32_t rot,
                             std::uint32_t pos0, float theta_base) {
  if (x == nullptr || rows == 0 || width == 0 || rot == 0 || rot % 2 != 0 ||
      rot > width) {
    return 0;
  }
  const std::uint32_t threads = 128;
  const std::uint32_t total = rows * (rot / 2);
  rope_tail_kernel<<<(total + threads - 1) / threads, threads>>>(
      x, rows, width, rot, pos0, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_pool(const float* iv, const float* ig,
                                const float* ape, const float* norm_weight,
                                float* pool_out, std::uint32_t group_start,
                                std::uint32_t kpool, std::uint32_t width,
                                std::uint32_t rot, float theta_base,
                                float eps) {
  if (iv == nullptr || ig == nullptr || ape == nullptr ||
      norm_weight == nullptr || pool_out == nullptr || kpool == 0 ||
      kpool > 8 || width == 0 || width > 256 || rot == 0 || rot % 2 != 0 ||
      rot > width) {
    return 0;
  }
  indexer_pool_kernel<<<1, 256>>>(iv, ig, ape, norm_weight, pool_out,
                                  group_start, kpool, width, rot, theta_base,
                                  eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_scores(const float* iq, const float* weights,
                                  const float* pool_cache,
                                  std::uint32_t n_pool, std::uint32_t heads,
                                  std::uint32_t width, float weight_scale,
                                  float* scores) {
  if (iq == nullptr || weights == nullptr || pool_cache == nullptr ||
      scores == nullptr || n_pool == 0 || heads == 0 || width == 0) {
    return 0;
  }
  indexer_scores_kernel<<<n_pool, (heads <= 16 ? 512u : 1024u), heads * sizeof(float)>>>(
      iq, weights, pool_cache, n_pool, heads, width, weight_scale, scores);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_topk(const float* scores, std::uint8_t* used,
                                std::int32_t* selected, std::uint32_t n_pool,
                                std::uint32_t k) {
  if (scores == nullptr || used == nullptr || selected == nullptr ||
      n_pool == 0 || k == 0 || k > n_pool) {
    return 0;
  }
  indexer_topk_kernel<<<1, 1024>>>(scores, used, selected, n_pool, k);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void indexer_cells_kernel(const std::int32_t* selected,
                                    std::uint32_t n_top,
                                    std::uint32_t kpool,
                                    std::uint32_t group_start,
                                    std::uint32_t pos,
                                    std::int32_t* cells,
                                    std::uint32_t max_cells,
                                    std::uint32_t stride) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (stride != 0 ? stride : max_cells)) return;
  if (stride != 0 && idx >= max_cells) {
    cells[idx] = -1;
    return;
  }
  const std::uint32_t selected_cells = n_top * kpool;
  const std::uint32_t group_cells = pos - group_start + 1;
  if (idx < selected_cells) {
    cells[idx] = selected[idx / kpool] * static_cast<std::int32_t>(kpool) +
                 static_cast<std::int32_t>(idx % kpool);
  } else if (idx < selected_cells + group_cells) {
    cells[idx] = static_cast<std::int32_t>(group_start +
                                           (idx - selected_cells));
  } else {
    cells[idx] = -1;
  }
}

// Store a whole chunk's indexer k-pool values in one launch: the per-token
// D2D memcpys cost ~10 ms per indexer layer at a 512-token chunk.
__global__ void indexer_store_chunk_kernel(const float* __restrict__ iv,
                                           const float* __restrict__ ig,
                                           float* __restrict__ dst_iv,
                                           float* __restrict__ dst_ig,
                                           std::uint32_t total,
                                           std::uint32_t width,
                                           std::uint32_t pos0) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint32_t t = i / width;
  const std::uint32_t d = i % width;
  dst_iv[static_cast<std::uint64_t>(pos0 + t) * width + d] = iv[i];
  dst_ig[static_cast<std::uint64_t>(pos0 + t) * width + d] = ig[i];
}

// Dense byte mask of the cells a token actually attends to, so an indexer
// layer past the top-k window can run one batched attention pass instead of
// one launch chain per token.
// A cell can be listed twice (a selected pool that also contains the current
// tail group); the reference path counts such a key twice, so the mask stores
// a multiplicity rather than a flag.
__global__ void indexer_mask_set_kernel(const std::int32_t* __restrict__ cells,
                                        std::uint32_t n_tokens,
                                        std::uint32_t n_cells,
                                        std::uint32_t n_raw,
                                        std::uint32_t* __restrict__ mask) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_tokens * n_cells) return;
  const std::uint32_t t = i / n_cells;
  const std::int32_t c = cells[i];
  if (c >= 0 && static_cast<std::uint32_t>(c) < n_raw) {
    atomicAdd(&mask[static_cast<std::uint64_t>(t) * n_raw +
                    static_cast<std::uint32_t>(c)],
              1u);
  }
}

extern "C" int hy4_indexer_build_mask(const std::int32_t* cells,
                                      std::uint32_t n_tokens,
                                      std::uint32_t n_cells,
                                      std::uint32_t n_raw,
                                      std::uint32_t* mask) {
  if (cells == nullptr || mask == nullptr || n_tokens == 0 || n_cells == 0 ||
      n_raw == 0) {
    return 0;
  }
  (void)hipMemsetAsync(mask, 0,
                       static_cast<std::size_t>(n_tokens) * n_raw * sizeof(std::uint32_t),
                       nullptr);
  const std::uint32_t total = n_tokens * n_cells;
  indexer_mask_set_kernel<<<(total + 255) / 256, 256, 0, nullptr>>>(
      cells, n_tokens, n_cells, n_raw, mask);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_store_chunk(const float* iv, const float* ig,
                                       float* dst_iv, float* dst_ig,
                                       std::uint32_t count, std::uint32_t width,
                                       std::uint32_t pos0) {
  if (iv == nullptr || ig == nullptr || dst_iv == nullptr || dst_ig == nullptr ||
      count == 0 || width == 0) {
    return 0;
  }
  const std::uint32_t total = count * width;
  indexer_store_chunk_kernel<<<(total + 255) / 256, 256>>>(iv, ig, dst_iv,
                                                           dst_ig, total, width,
                                                           pos0);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_cells(const std::int32_t* selected,
                                 std::uint32_t n_top, std::uint32_t kpool,
                                 std::uint32_t group_start, std::uint32_t pos,
                                 std::int32_t* cells,
                                 std::uint32_t max_cells) {
  if (selected == nullptr || cells == nullptr || max_cells == 0) return 0;
  const std::uint32_t threads = 256;
  indexer_cells_kernel<<<(max_cells + threads - 1) / threads, threads>>>(
      selected, n_top, kpool, group_start, pos, cells, max_cells, 0);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Same cell list written into a fixed-stride slot: entries past the token's
// own n_cells are -1 so a chunk-wide mask build can read a uniform stride.
// DFly2 block-diffusion cells: every draft slot sees the target's selected
// indexer cells followed by all eight rows of the drafter block. The key
// buffer packs those rows in that order, so the block rows' entries are
// simply their packed row index.
__global__ void dfly_cells_kernel(const std::int32_t* __restrict__ selected,
                                  std::uint32_t n_sel, std::uint32_t block,
                                  std::int32_t* __restrict__ cells,
                                  std::uint32_t stride) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= block * stride) return;
  // The selected target rows were gathered into a packed key buffer before
  // this call, so every cell is simply its packed row index. (Using the
  // target position here only worked while the whole prefix was packed in
  // position order; at long context it made the drafter read the wrong rows.)
  (void)selected;
  (void)n_sel;
  cells[idx] = static_cast<std::int32_t>(idx % stride);
}

extern "C" int hy4_dfly_cells(const std::int32_t* selected,
                              std::uint32_t n_sel, std::uint32_t block,
                              std::int32_t* cells, std::uint32_t stride) {
  if (cells == nullptr || block == 0 || stride < n_sel + block) return 0;
  const std::uint32_t total = block * stride;
  const std::uint32_t threads = 256;
  dfly_cells_kernel<<<(total + threads - 1) / threads, threads>>>(
      selected, n_sel, block, cells, stride);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

__global__ void dfly_gather_half_kernel(const __half* __restrict__ src,
                                        std::uint32_t ring,
                                        const std::int32_t* __restrict__ cells,
                                        std::uint32_t width,
                                        __half* __restrict__ dst) {
  const std::uint32_t row = blockIdx.y;
  const std::int32_t pos = cells[row];
  for (std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < width;
       c += gridDim.x * blockDim.x) {
    dst[static_cast<std::uint64_t>(row) * width + c] =
        pos >= 0
            ? src[static_cast<std::uint64_t>(
                      static_cast<std::uint32_t>(pos) % ring) *
                      width +
                  c]
            : __float2half(0.0F);
  }
}

extern "C" int hy4_dfly_gather_half(const void* src,
                                    const std::int32_t* cells,
                                    std::uint32_t n_cells, std::uint32_t width,
                                    std::uint32_t ring, void* dst) {
  if (src == nullptr || cells == nullptr || dst == nullptr || n_cells == 0 ||
      width == 0 || ring == 0) {
    return 0;
  }
  const std::uint32_t threads = 256;
  dfly_gather_half_kernel<<<dim3((width + threads - 1) / threads, n_cells),
                            threads>>>(
      static_cast<const __half*>(src), ring, cells, width,
      static_cast<__half*>(dst));
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_cells_strided(const std::int32_t* selected,
                                         std::uint32_t n_top,
                                         std::uint32_t kpool,
                                         std::uint32_t group_start,
                                         std::uint32_t pos,
                                         std::int32_t* cells,
                                         std::uint32_t n_cells,
                                         std::uint32_t stride) {
  if (selected == nullptr || cells == nullptr || n_cells == 0 || stride < n_cells) {
    return 0;
  }
  const std::uint32_t threads = 256;
  indexer_cells_kernel<<<(stride + threads - 1) / threads, threads>>>(
      selected, n_top, kpool, group_start, pos, cells, n_cells, stride);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_mla_attention_cells_buf(
    const float* q, const float* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells,
    const std::int32_t* cells, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      cells == nullptr || out == nullptr || scores == nullptr ||
      n_tokens == 0 || n_cells == 0 || heads == 0 || kv_width < v_width ||
      v_width == 0) {
    return 0;
  }
  const std::uint64_t score_count =
      static_cast<std::uint64_t>(n_tokens) * heads * n_cells;
  const std::uint32_t threads = 256;
  cells_scores_kernel_t<float>
      <<<static_cast<unsigned>((score_count + threads - 1) / threads),
         threads>>>(q, k_cache, cells, n_tokens, n_cells, heads, kv_width,
                    scale, scores);
  const dim3 grid(n_tokens, heads, 1);
  cells_out_kernel_t<float><<<grid, 32>>>(
      scores, sinks, k_cache, cells, n_cells, heads, kv_width, v_width, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_mla_attention_cells_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells,
    const std::int32_t* cells, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      cells == nullptr || out == nullptr || scores == nullptr ||
      n_tokens == 0 || n_cells == 0 || heads == 0 || kv_width < v_width ||
      v_width == 0) {
    return 0;
  }
  const auto* cache = static_cast<const __half*>(k_cache);
  const char* wmma = std::getenv("HY4_ATTN_WMMA");
  if (n_tokens >= 4 && (wmma == nullptr || wmma[0] != '0')) {
    return hy4_attn_prefill_gemm(q, k_cache, sinks, n_tokens, n_cells, 0, 0,
                                 heads, kv_width, v_width, 0, 0, cells,
                                 scale, scores, nullptr, out, nullptr)
               ? 1
               : 0;
  }
  const std::uint64_t score_count =
      static_cast<std::uint64_t>(n_tokens) * heads * n_cells;
  const std::uint32_t threads = 256;
  cells_scores_kernel_t<__half>
      <<<static_cast<unsigned>((score_count + threads - 1) / threads),
         threads>>>(q, cache, cells, n_tokens, n_cells, heads, kv_width,
                    scale, scores);
  const dim3 grid(n_tokens, heads, 1);
  if (std::getenv("HY4_TRACE_ATTN") != nullptr) {
    std::fprintf(stderr, "[cells] legacy=%d ntok=%u ncell=%u heads=%u\n",
                 std::getenv("HY4_LEGACY_ATTN") != nullptr, n_tokens, n_cells,
                 heads);
  }
  if (std::getenv("HY4_LEGACY_ATTN") == nullptr) {
    if (!hy4_softmax_rows(scores, sinks, n_tokens, heads, n_cells) ||
        !hy4_mqa_value_f16(scores, cache, cells, n_tokens, n_cells, heads,
                           kv_width, v_width, 0, 0, out)) {
      return 0;
    }
  } else {
    cells_out_kernel_t<__half><<<grid, 32>>>(
        scores, sinks, cache, cells, n_cells, heads, kv_width, v_width, out);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
