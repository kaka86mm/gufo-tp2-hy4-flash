#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_mrope.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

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

// One block of 256 threads pools the `kpool` rows at `iv` and `ig` into
// `pool_out`: the kpool gate's weighted sum, a norm and the tail rotation.
__device__ void IndexerPool(const float* iv, const float* ig,
                            const float* ape, const float* norm_weight,
                            float* pool_out, std::uint32_t group_start,
                            std::uint32_t kpool, std::uint32_t width,
                            std::uint32_t rot, float theta_base, float eps) {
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

__global__ void indexer_pool_kernel(const float* iv, const float* ig,
                                    const float* ape, const float* norm_weight,
                                    float* pool_out, std::uint32_t group_start,
                                    std::uint32_t kpool, std::uint32_t width,
                                    std::uint32_t rot, float theta_base,
                                    float eps) {
  IndexerPool(iv, ig, ape, norm_weight, pool_out, group_start, kpool, width,
              rot, theta_base, eps);
}

// Every pool a token chunk completes, one block each. The pooled groups
// start `kpool` rows apart, and `pool_out` receives the pools in order.
// With a ring of `ring_rows` rows the group starts at its position modulo
// the ring; `ring_rows` is a multiple of `kpool`, so a group never wraps.
__global__ void indexer_pool_batch_kernel(
    const float* iv, const float* ig, const float* ape,
    const float* norm_weight, float* pool_out,
    std::uint32_t first_group_start, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, float theta_base, float eps,
    std::uint32_t ring_rows) {
  const std::uint32_t group_start = first_group_start + blockIdx.x * kpool;
  const std::size_t rows = static_cast<std::size_t>(
                               ring_rows ? group_start % ring_rows
                                         : group_start) * width;
  IndexerPool(iv + rows, ig + rows, ape, norm_weight,
              pool_out + static_cast<std::size_t>(blockIdx.x) * width,
              group_start, kpool, width, rot, theta_base, eps);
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

// Decode-time indexer scores: one query against n_pool pools. The kernel
// above gives every pool a block of its own, a few hundred thousand launches
// per token on a long context, each for one 512-byte key. Here a wave walks
// every kRowBlocks x kRowWarps-th pool and reads each key whole, a float4 per
// lane, with the next key already in flight. A lane keeps its fragment of
// every head's query in registers. Each head's dot product and its
// reduction, and the sum over the heads, are the kernel above's, in the same
// order, so the scores are the same bits.
constexpr std::uint32_t kRowWarps = 8;
constexpr std::uint32_t kRowBlocks = 40;
constexpr std::uint32_t kRowMaxHeads = 16;

// Four floats as a first-class vector. float4 is a class: a copy of it,
// a select between two of it included, goes through memory, and values
// staged through it landed in scratch on every step.
using floatv4 = float __attribute__((ext_vector_type(4)));

__global__ __launch_bounds__(kRowWarps * 32) void indexer_scores_rows_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool_cache, std::uint32_t n_pool,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    float* __restrict__ scores) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t n4 = width / 4;
  const floatv4 zero = {0.0F, 0.0F, 0.0F, 0.0F};
  const auto* q4 = reinterpret_cast<const floatv4*>(iq);
  const auto* keys = reinterpret_cast<const floatv4*>(pool_cache);
  floatv4 q[kRowMaxHeads];
#pragma unroll
  for (std::uint32_t h = 0; h < kRowMaxHeads; ++h) {
    q[h] = h < heads && lane < n4 ? q4[h * n4 + lane] : zero;
  }
  const std::uint32_t stride = gridDim.x * kRowWarps;
  std::uint32_t pool = blockIdx.x * kRowWarps + (threadIdx.x >> 5);
  floatv4 key = pool < n_pool && lane < n4
                    ? keys[static_cast<std::uint64_t>(pool) * n4 + lane]
                    : zero;
  while (pool < n_pool) {
    const std::uint32_t next = pool + stride;
    const floatv4 next_key =
        next < n_pool && lane < n4
            ? keys[static_cast<std::uint64_t>(next) * n4 + lane]
            : zero;
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t h = 0; h < kRowMaxHeads; ++h) {
      float dot = 0.0F;
      if (h < heads) {
        dot += q[h].x * key.x + q[h].y * key.y + q[h].z * key.z +
               q[h].w * key.w;
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        dot += __shfl_down_sync(0xffffffffffffffffULL, dot, off);
      if (h < heads) sum += fmaxf(dot, 0.0F) * weights[h];
    }
    if (lane == 0) scores[pool] = sum * weight_scale;
    pool = next;
    key = next_key;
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

// One key row against one query row: CellsDot8's sums in the same order,
// with four key vectors in flight at a time. A decode step launches one
// thread per (cell, head) and few enough of them that each thread walks its
// row as a chain of dependent loads; the row is 576 wide.
template <typename CacheT>
__device__ __forceinline__ float CellsRowDot(const CacheT* __restrict__ k,
                                             const float* __restrict__ q,
                                             std::uint32_t n) {
  float dot = 0.0F;
  std::uint32_t d = 0;
  if constexpr (sizeof(CacheT) == 2) {
    for (; d + 32 <= n; d += 32) {
      uint4 kb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        kb[i] = *reinterpret_cast<const uint4*>(k + d + 8 * i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __half2* k2 = reinterpret_cast<const __half2*>(&kb[i]);
        const float* qi = q + d + 8 * i;
        const float2 q0 = *reinterpret_cast<const float2*>(qi);
        const float2 q1 = *reinterpret_cast<const float2*>(qi + 2);
        const float2 q2 = *reinterpret_cast<const float2*>(qi + 4);
        const float2 q3 = *reinterpret_cast<const float2*>(qi + 6);
        const float2 f0 = __half22float2(k2[0]);
        const float2 f1 = __half22float2(k2[1]);
        const float2 f2 = __half22float2(k2[2]);
        const float2 f3 = __half22float2(k2[3]);
        dot += q0.x * f0.x + q0.y * f0.y + q1.x * f1.x + q1.y * f1.y +
               q2.x * f2.x + q2.y * f2.y + q3.x * f3.x + q3.y * f3.y;
      }
    }
  }
  for (; d + 8 <= n; d += 8) {
    dot += CellsDot8(k + d, q + d, 8);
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
  // The heads of a cell are consecutive threads, so the sixteen of them
  // read each chunk of the cell's key row together. With the cells
  // consecutive, a wave's load touched thirty-two rows at once and those
  // reads were most of a long-context decode step's attention.
  const std::uint32_t h = index % heads;
  const std::uint64_t rest = index / heads;
  const std::uint32_t c = rest % n_cells;
  const std::uint32_t t = rest / n_cells;
  const std::int32_t row = cells[c];
  float score = -INFINITY;
  if (row >= 0) {
    const float* qrow =
        q + (static_cast<std::uint64_t>(t) * heads + h) * kv_width;
    const CacheT* krow =
        k_cache + static_cast<std::uint64_t>(row) * kv_width;
    score = CellsRowDot(krow, qrow, kv_width) * scale;
  }
  scores[(static_cast<std::uint64_t>(t) * heads + h) * n_cells + c] = score;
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

// Prefill indexer scores as a blocked product. One block scores kIdxTokens
// tokens against kIdxPools pools: a wave owns kIdxTokenSpan of the tokens and
// a lane kIdxPoolSpan of the pools, so a key fragment read from shared memory
// meets eight queries before the next is read, and a query fragment
// kIdxPoolSpan keys. The block walks the key depth in kIdxDepth-wide steps;
// step s + 1 is fetched before step s is multiplied and kept in the other set
// of shared tiles after it, so its load latency hides under the multiply and
// one barrier per step suffices. Within a step, chunk c + 1's operands are
// read from shared memory while chunk c is multiplied. Every head dots its
// own query with the pool's one key (pool_cache[p][width]), so the key tiles
// repeat for each head and stay in the L1 cache.
// On this GPU the time is the vector work plus the shared memory reads: the
// two SIMDs of a CU share one LDS port, a 128-bit read of a wave holds it
// for four cycles, and it does not overlap the arithmetic. That sets the
// lane's tile. Wider than kIdxPoolSpan pools needs the 256 registers of a
// wave for the 8 x 8 products and their sums alone; at 4 pools a step took a
// quarter longer; and reading the queries from memory instead of shared
// memory, in half the reads, was slower still.
// A lane holds kIdxTokenSpan x kIdxPoolSpan products and their sums in
// registers, all plain floats or first-class vectors: anything staged
// through float4 or spilled is a system memory round trip in the loop.
// The kernel above gives every (token, pool) pair a block of its own, which
// made a long prompt dispatch-bound: a block lived a few hundred nanoseconds
// and read its key again for every one of the chunk's tokens.
// Pools past a token's n_pool_t are never read back (the selection scans
// i < n_pool only), so they are not scored.
constexpr std::uint32_t kIdxWarps = 8;
constexpr std::uint32_t kIdxThreads = kIdxWarps * 32;
constexpr std::uint32_t kIdxTokenSpan = 8;
constexpr std::uint32_t kIdxTokens = kIdxWarps * kIdxTokenSpan;
constexpr std::uint32_t kIdxPoolSpan = 8;
constexpr std::uint32_t kIdxPools = 32 * kIdxPoolSpan;
constexpr std::uint32_t kIdxDepth = 16;
constexpr std::uint32_t kIdxRow4 = kIdxDepth / 4;
// The float4 of a step's key tile that one thread fetches and keeps.
constexpr std::uint32_t kIdxFetch4 = kIdxRow4 * kIdxPools / kIdxThreads;
// A key row carries one spare float4. Lane l reads row l + 32 j: with whole
// 64-byte rows, lanes two apart would share a 16-byte slot, a two-way bank
// conflict on every key read.
constexpr std::uint32_t kIdxStride4 = kIdxRow4 + 1;

// One thread's share of a step's tiles, as it loads them.
struct IdxFetch {
  floatv4 a;
  floatv4 b[kIdxFetch4];
};

// One depth chunk's operands of a wave: the lane's keys and its queries.
struct IdxOperands {
  floatv4 key[kIdxPoolSpan];
  floatv4 a[kIdxTokenSpan];
};

// One block per CU: the two tile sets are most of the CU's shared memory and
// the multiply wants registers.
__global__ __launch_bounds__(kIdxThreads, 1) void indexer_scores_tiled_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool_cache,
    const std::uint32_t* __restrict__ n_pool_t, std::uint32_t stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t n_tokens, float* __restrict__ scores) {
  __shared__ __attribute__((aligned(16)))
      floatv4 a_tile[2][kIdxTokens][kIdxRow4];
  __shared__ __attribute__((aligned(16)))
      floatv4 b_tile[2][kIdxPools][kIdxStride4];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t token0 = blockIdx.x * kIdxTokens;
  const std::uint32_t pool0 = blockIdx.y * kIdxPools;
  const std::uint32_t token_span = std::min(kIdxTokens, n_tokens - token0);
  const std::uint32_t last_pool = n_pool_t[token0 + token_span - 1];
  if (pool0 >= last_pool) return;
  const std::uint32_t pool_count = std::min(kIdxPools, last_pool - pool0);

  // A thread stages one query chunk of token tid / 4 and the 64-byte key run
  // of pool tid % kIdxPools: a wave reads 512 bytes of queries and 2 KiB of
  // keys at a time, without a gap.
  const std::uint32_t a_token = tid / kIdxRow4;
  const std::uint32_t a_c0 = tid % kIdxRow4;
  const bool a_live = a_token < token_span;
  const std::uint32_t b_pool = tid % kIdxPools;
  const std::uint32_t b_c0 = (tid / kIdxPools) * kIdxFetch4;
  const bool b_live = b_pool < pool_count;
  const std::uint32_t per_head = width / kIdxDepth;
  const std::uint32_t steps = heads * per_head;
  const floatv4 zero = {0.0F, 0.0F, 0.0F, 0.0F};
  // A thread past the last token or pool reads the tile's first row instead.
  // Its load stays unconditional, so the loads of a step are issued together
  // instead of each waiting behind its own guard, and its share of the tile
  // is zeroed.
  const floatv4* a_base =
      reinterpret_cast<const floatv4*>(iq) +
      (static_cast<std::uint64_t>(token0 + (a_live ? a_token : 0u)) * heads *
       width) / 4 + a_c0;
  const floatv4* b_base =
      reinterpret_cast<const floatv4*>(pool_cache) +
      (static_cast<std::uint64_t>(pool0 + (b_live ? b_pool : 0u)) * width) / 4 +
      b_c0;
  // The weight of a head is the same for every lane of the wave and read once
  // per head, so it comes straight from memory.
  const std::uint32_t warp_token0 = token0 + warp * kIdxTokenSpan;
  const float* w_base =
      weights +
      static_cast<std::uint64_t>(warp_token0 < n_tokens ? warp_token0 : token0) *
          heads;
  const auto fetch = [&](std::uint32_t step) {
    IdxFetch f;
    f.a = a_base[step * kIdxRow4];
#pragma unroll
    for (std::uint32_t c = 0; c < kIdxFetch4; ++c) {
      f.b[c] = b_base[(step % per_head) * kIdxRow4 + c];
    }
    return f;
  };
  // The fetch arrives as an argument. Held in a variable of the loop that
  // the lambdas captured, it stayed a stack object: the compiler waited for
  // each load as it issued and stored it to scratch, every step.
  const auto keep = [&](std::uint32_t buffer, const IdxFetch& f) {
    a_tile[buffer][a_token][a_c0] = a_live ? f.a : zero;
#pragma unroll
    for (std::uint32_t c = 0; c < kIdxFetch4; ++c) {
      b_tile[buffer][b_pool][b_c0 + c] = b_live ? f.b[c] : zero;
    }
  };
  float acc[kIdxTokenSpan][kIdxPoolSpan];
  float sum[kIdxTokenSpan][kIdxPoolSpan];
#pragma unroll
  for (std::uint32_t ti = 0; ti < kIdxTokenSpan; ++ti) {
#pragma unroll
    for (std::uint32_t p = 0; p < kIdxPoolSpan; ++p) {
      acc[ti][p] = 0.0F;
      sum[ti][p] = 0.0F;
    }
  }
  const auto load_ops = [&](std::uint32_t buffer, std::uint32_t c,
                            IdxOperands& ops) {
#pragma unroll
    for (std::uint32_t j = 0; j < kIdxPoolSpan; ++j) {
      ops.key[j] = b_tile[buffer][lane + 32 * j][c];
    }
#pragma unroll
    for (std::uint32_t ti = 0; ti < kIdxTokenSpan; ++ti) {
      ops.a[ti] = a_tile[buffer][warp * kIdxTokenSpan + ti][c];
    }
  };
  const auto multiply = [&](const IdxOperands& ops) {
#pragma unroll
    for (std::uint32_t ti = 0; ti < kIdxTokenSpan; ++ti) {
#pragma unroll
      for (std::uint32_t j = 0; j < kIdxPoolSpan; ++j) {
        // Product by product. As one expression the compiler kept every
        // pair's intermediate products alive at once and spilled.
        float v = acc[ti][j];
        v += ops.a[ti].x * ops.key[j].x;
        v += ops.a[ti].y * ops.key[j].y;
        v += ops.a[ti].z * ops.key[j].z;
        v += ops.a[ti].w * ops.key[j].w;
        acc[ti][j] = v;
      }
    }
  };
  std::uint32_t buffer = 0;
  IdxFetch pending = fetch(0);
  keep(buffer, pending);
  if (steps > 1) pending = fetch(1);
  for (std::uint32_t step = 0; step < steps; ++step) {
    // A workgroup barrier that orders shared memory only, not __syncthreads():
    // that one is a global fence too and invalidates L1, which would drop the
    // key tile from the cache on every step, to be read again from L2 for the
    // next head. The wait is explicit and not optional: the compiler emits no
    // wait for the tile stores before a bare barrier, and other waves then
    // multiplied stale tiles, a few neighbouring lanes at a time.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    // Chunk c + 1's operands are read from shared memory while chunk c is
    // multiplied. Read at the top of each chunk they left every wave of the
    // SIMD waiting on the same shared memory latency four times a step, all
    // of them in step just past the barrier.
    IdxOperands ops[2];
    load_ops(buffer, 0, ops[0]);
#pragma unroll
    for (std::uint32_t c = 0; c < kIdxRow4; ++c) {
      if (c + 1 < kIdxRow4) load_ops(buffer, c + 1, ops[(c + 1) & 1u]);
      multiply(ops[c & 1u]);
    }
    if (step % per_head == per_head - 1) {
      const std::uint32_t head = step / per_head;
      // A token past the end of the chunk takes the weight of the tile's
      // first token; its sums are never stored.
#pragma unroll
      for (std::uint32_t ti = 0; ti < kIdxTokenSpan; ++ti) {
        const float w =
            w_base[(ti < token_span - warp * kIdxTokenSpan ? ti : 0u) * heads +
                   head];
#pragma unroll
        for (std::uint32_t p = 0; p < kIdxPoolSpan; ++p) {
          sum[ti][p] += w * fmaxf(acc[ti][p], 0.0F);
          acc[ti][p] = 0.0F;
        }
      }
    }
    if (step + 1 < steps) {
      // Step s + 1 was fetched during step s; step s + 2 is fetched now and
      // has all of step s + 1 to land. Fetched one step ahead the loads were
      // waited for at the top of every step, all waves together just past
      // the barrier.
      keep(buffer ^ 1u, pending);
      buffer ^= 1u;
      if (step + 2 < steps) pending = fetch(step + 2);
    }
  }

  for (std::uint32_t ti = 0; ti < kIdxTokenSpan; ++ti) {
    const std::uint32_t token = token0 + warp * kIdxTokenSpan + ti;
    if (token >= n_tokens) break;
    const std::uint32_t n_pool = n_pool_t[token];
    float* row =
        scores + static_cast<std::uint64_t>(token) * stride + pool0 + lane;
#pragma unroll
    for (std::uint32_t j = 0; j < kIdxPoolSpan; ++j) {
      if (pool0 + lane + 32 * j < n_pool) {
        row[32 * j] = sum[ti][j] * weight_scale;
      }
    }
  }
}

// Indexer scores of a few rows, a decode step's verify batch of one to eight
// among them, against every pool. The blocked kernel's price is per tile of
// kIdxTokens tokens, so a tile that holds three rows costs what a full one
// does: on a 32K context that was some five milliseconds of every decode
// cycle, four times that at 128K. With this few rows a wave to a run of
// pools is cheaper. A wave reads each key row whole, a float4 per lane, into
// shared memory, and each lane then dots one head's query, all of it in
// registers, with the row: sixteen heads to a pool, two pools to a step.
// (A thread to a pool, reading its row alone, is the per-pair kernel's
// traffic again: thirty-two rows to a load.) Each head's reduction is its
// lane's own, so the scores are the blocked kernel's only to rounding.
constexpr std::uint32_t kIdxRowHeads = 16;
constexpr std::uint32_t kIdxRowWidth4 = 32;
constexpr std::uint32_t kIdxRowWarps = 4;
constexpr std::uint32_t kIdxRowMaxTokens = 16;

template <bool kMulti>
__global__ __launch_bounds__(kIdxRowWarps * 32) void indexer_scores_rows_batch_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool_cache,
    const Hy4IdxMultiMeta* __restrict__ meta,
    const std::uint32_t* __restrict__ n_pool_t, std::uint32_t stride,
    std::uint32_t heads, float weight_scale, float* __restrict__ scores,
    std::uint64_t pool_token_stride = 0) {
  __shared__ __attribute__((aligned(16)))
      floatv4 row_tile[kIdxRowWarps][2][kIdxRowWidth4];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t n_pool = n_pool_t[t];
  if (n_pool == 0) return;
  const std::uint32_t wave = blockIdx.x * kIdxRowWarps + warp;
  const std::uint32_t waves = gridDim.x * kIdxRowWarps;
  // Lanes 0-15 score one pool, lanes 16-31 the next; a lane's head is its
  // place in its half of the wave.
  const std::uint32_t half = lane >> 4;
  const std::uint32_t head = lane & 15u;
  const floatv4 zero = {0.0F, 0.0F, 0.0F, 0.0F};
  const auto* q4 = reinterpret_cast<const floatv4*>(iq) +
                   static_cast<std::uint64_t>(t) * heads * kIdxRowWidth4 +
                   head * kIdxRowWidth4;
  floatv4 q[kIdxRowWidth4];
#pragma unroll
  for (std::uint32_t d = 0; d < kIdxRowWidth4; ++d) {
    q[d] = head < heads ? q4[d] : zero;
  }
  const float w = head < heads
                      ? weights[static_cast<std::uint64_t>(t) * heads + head]
                      : 0.0F;
  const auto* key4 =
      kMulti ? reinterpret_cast<const floatv4*>(meta->run_pools[meta->tok_run[t]])
             : reinterpret_cast<const floatv4*>(pool_cache) +
                   static_cast<std::uint64_t>(t) * pool_token_stride;
  for (std::uint32_t pool0 = wave * 2; pool0 < n_pool; pool0 += waves * 2) {
    const std::uint32_t pool = pool0 + half;
    // A half wave reads its row in two 256-byte loads, the first sixteen
    // chunks and the last, each lane into the slot it read: in key order,
    // and a lane apart, so no bank conflict.
#pragma unroll
    for (std::uint32_t k = 0; k < 2; ++k) {
      row_tile[warp][half][(lane & 15u) + k * 16] =
          pool < n_pool
              ? key4[static_cast<std::uint64_t>(pool) * kIdxRowWidth4 +
                     (lane & 15u) + k * 16]
              : zero;
    }
    // The wave's own tile: the wait for its stores is the wave's, not a
    // block barrier, since the waves of the block take different numbers
    // of steps.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float dot = 0.0F;
#pragma unroll
    for (std::uint32_t d = 0; d < kIdxRowWidth4; ++d) {
      const floatv4 k4 = row_tile[warp][half][d];
      dot += q[d].x * k4.x + q[d].y * k4.y + q[d].z * k4.z + q[d].w * k4.w;
    }
    // The tile is read before it is written over for the next pair.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float score = fmaxf(dot, 0.0F) * w * weight_scale;
    for (int off = 8; off > 0; off >>= 1) {
      score += __shfl_xor_sync(0xffffffffffffffffULL, score, off, 16);
    }
    if ((lane & 15u) == 0 && pool < n_pool) {
      scores[static_cast<std::uint64_t>(t) * stride + pool] = score;
    }
  }
}

__device__ __forceinline__ std::uint32_t OrderedFloatKey(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Radix select the k-th largest key, then store, in ascending pool order,
// every pool above the threshold and enough pools tied with it to fill k,
// matching the previous behavior. The old threshold bisection rescanned the
// whole pool row up to 40 times; four 8-bit passes over a 256-bin shared
// histogram do the same selection with far less memory traffic.
// The compaction after the selection was one thread's job, twice over the
// row. A long prompt has a hundred thousand pools per token, and that one
// thread of a block cost more than scoring the row. The block now scans the
// row in spans: a thread counts its matches, the counts are prefixed across
// lanes and waves, and the matches go to their places in order.
// One block of kTopThreads threads per token: the prefill path launches a
// block per token of the chunk, the decode path one for its single token.
constexpr std::uint32_t kTopThreads = 512;
constexpr std::uint32_t kTopWarps = kTopThreads / 32;
constexpr std::uint32_t kTopPerThread = 8;
constexpr std::uint32_t kTopSpan = kTopThreads * kTopPerThread;

__device__ __forceinline__ void IndexerTopK(const float* __restrict__ row,
                                            std::int32_t* out,
                                            std::uint32_t n_pool,
                                            std::uint32_t k) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  __shared__ std::uint32_t hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ std::uint32_t s_rank;
  __shared__ std::uint32_t s_chosen;
  __shared__ std::uint32_t wave_totals[kTopWarps];
  __shared__ std::uint32_t s_span_total;
  if (k >= n_pool) {
    for (std::uint32_t i = tid; i < k; i += kTopThreads)
      out[i] = static_cast<std::int32_t>(i);
    return;
  }
  if (tid == 0) {
    s_prefix = 0;
    s_rank = k;
  }
  __syncthreads();
  for (int pass = 0; pass < 4; ++pass) {
    for (std::uint32_t b = tid; b < 256; b += kTopThreads) hist[b] = 0;
    __syncthreads();
    const int shift = 24 - 8 * pass;
    for (std::uint32_t i = tid; i < n_pool; i += kTopThreads) {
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

  const std::uint32_t threshold = s_prefix;
  // Stores the entries with a key above the threshold, or tied with it, from
  // slot `start` on and up to k, and returns how many there are.
  const auto compact = [&](bool tied, std::uint32_t start) {
    std::uint32_t written = 0;
    for (std::uint32_t base = 0; base < n_pool; base += kTopSpan) {
      const std::uint32_t first = base + tid * kTopPerThread;
      bool match[kTopPerThread];
      std::uint32_t count = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kTopPerThread; ++i) {
        const std::uint32_t index = first + i;
        const std::uint32_t key =
            index < n_pool ? OrderedFloatKey(row[index]) : 0u;
        match[i] =
            index < n_pool && (tied ? key == threshold : key > threshold);
        count += match[i] ? 1u : 0u;
      }
      // Matches before this lane: in its wave, then in the earlier waves.
      std::uint32_t prefix = count;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other =
            __shfl_up_sync(0xffffffffffffffffULL, prefix, offset, 32);
        if (lane >= static_cast<std::uint32_t>(offset)) prefix += other;
      }
      const std::uint32_t wave_total =
          __shfl_sync(0xffffffffffffffffULL, prefix, 31, 32);
      if (lane == 0) wave_totals[warp] = wave_total;
      __syncthreads();
      if (warp == 0) {
        const std::uint32_t own = lane < kTopWarps ? wave_totals[lane] : 0u;
        std::uint32_t total = own;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const std::uint32_t other =
              __shfl_up_sync(0xffffffffffffffffULL, total, offset, 32);
          if (lane >= static_cast<std::uint32_t>(offset)) total += other;
        }
        if (lane < kTopWarps) wave_totals[lane] = total - own;
        if (lane == kTopWarps - 1) s_span_total = total;
      }
      __syncthreads();
      std::uint32_t slot =
          start + written + wave_totals[warp] + (prefix - count);
      written += s_span_total;
#pragma unroll
      for (std::uint32_t i = 0; i < kTopPerThread; ++i) {
        if (match[i]) {
          if (slot < k) out[slot] = static_cast<std::int32_t>(first + i);
          ++slot;
        }
      }
      // The next span writes wave_totals and s_span_total over again.
      __syncthreads();
    }
    return written;
  };
  const std::uint32_t above = compact(false, 0);
  compact(true, above);
}

__global__ void indexer_topk_batch_kernel(
    const float* scores, std::int32_t* selected, const std::uint32_t* n_pool_t,
    std::uint32_t stride, std::uint32_t max_pools,
    int* clear_norms = nullptr, unsigned int* clear_overflow = nullptr,
    std::uint32_t clear_n = 0u,
    const std::int32_t* cand_map = nullptr, std::uint32_t cand_stride = 0u) {
  if (blockIdx.x == 0u && threadIdx.x < clear_n) {
    clear_norms[threadIdx.x] = 0;
    clear_overflow[threadIdx.x] = 0u;
  }
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t n_pool = n_pool_t[t];
  const std::uint32_t k = std::min(n_pool, max_pools);
  if (k == 0) return;
  IndexerTopK(scores + static_cast<std::uint64_t>(t) * stride,
              selected + static_cast<std::uint64_t>(t) * max_pools, n_pool, k);
  if (cand_map != nullptr) {
    __syncthreads();
    std::int32_t* sel_t =
        selected + static_cast<std::uint64_t>(t) * max_pools;
    const std::int32_t* map_t =
        cand_map + static_cast<std::uint64_t>(t) * cand_stride;
    for (std::uint32_t j = threadIdx.x; j < k; j += blockDim.x) {
      sel_t[j] = map_t[sel_t[j]];
    }
  }
}

// The selection of the decode path's one query.
__global__ void indexer_topk_one_kernel(const float* scores,
                                        std::int32_t* selected,
                                        std::uint32_t n_pool,
                                        std::uint32_t k) {
  IndexerTopK(scores, selected, n_pool, k);
}

template <bool kMulti>
__global__ void indexer_cells_batch_kernel(
    const std::int32_t* selected, const std::uint32_t* n_pool_t,
    const Hy4IdxMultiMeta* meta, std::uint32_t n_tokens,
    std::uint32_t max_pools, std::uint32_t stride, std::uint32_t kpool,
    std::uint32_t start_pos, std::uint32_t top_k, std::int32_t* cells) {
  const std::uint64_t total = static_cast<std::uint64_t>(n_tokens) * stride;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t t = index / stride;
  const std::uint32_t j = index % stride;
  const std::uint32_t pos = kMulti ? meta->tok_pos[t] : (start_pos + t);
  const std::uint32_t group_start = pos - (pos % kpool);
  const std::uint32_t n_pool = kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
  const std::uint32_t n_top = std::min(n_pool, max_pools);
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

// ---------------------------------------------------------------------------
// A prompt pass's selection without scoring every pair exactly. The exact
// score of a token against a pool is 2048 F32 multiply-adds, and a long
// prompt has a hundred thousand pools per token: at 500K tokens the exact
// scoring was four seconds of every 4096-token chunk. Only the pools that
// can reach the top-k need their exact score, and which those are follows
// from a bound that is certain:
//
//   pre-score    the same sum with the queries and the pool rows rounded to
//                F16 and the products accumulated by the F16 WMMA
//                instruction in F32;
//   |pre - exact| <= kPruneError * weight_scale * sum_h |w_h| |q_h| |k_p|,
//                |q_h| and |k_p| the Euclidean lengths. Rounding to F16
//                costs at most 2^-10 of each operand (2^-11 rounded to
//                nearest) and the F32 accumulation of 128 exact products
//                128 * 2^-24 of their absolute sum, both far below the
//                constant, which also covers the norms' own rounding;
//   cut          = the lower edge of the 8-bit bin holding the k-th largest
//                pre-score, less bound_t * max_p |k_p|. At least k pools
//                have a pre-score at or above the edge, so their exact
//                scores are at or above the cut; a pool whose pre-score
//                plus its bound is below the cut has an exact score below
//                it, below the k-th largest: never selected.
//
// The candidates, the pools not excluded that way, get the exact score from
// the chain of operations the blocked kernel computes, F32 multiply-add by
// multiply-add in inline assembly so that the compiler cannot reorder it,
// and the radix selection runs over the candidates in pool order. The pools
// selected are the blocked kernel's, down to the ties at the threshold;
// the pre-scores are used for nothing else. A token with more candidates
// than there is room for makes the chunk take the full exact path.
//
// The threshold and the candidate test are in double precision: an F32
// threshold rounded up, or a sum rounded down, could exclude a pool that is
// exactly at the cut.
constexpr std::uint32_t kPruneHeads = 16;
constexpr std::uint32_t kPruneWidth = 128;
constexpr std::uint32_t kPruneTokens = 64;   ///< Tokens per pre-score workgroup.
constexpr std::uint32_t kPrunePools = 128;   ///< Pools per pre-score workgroup.
constexpr std::uint32_t kPruneRowWaves = 4;  ///< 16 tokens per wave.
constexpr std::uint32_t kPruneColWaves = 4;  ///< 32 pools per wave.
constexpr std::uint32_t kPruneRowTiles =
    kPruneTokens / (kPruneRowWaves * 16);  ///< 16-token tiles per wave.
constexpr std::uint32_t kPruneColTiles =
    kPrunePools / (kPruneColWaves * 16);   ///< 16-pool tiles per wave.
constexpr std::uint32_t kPrunePad = 8;  ///< Halves between rows of a tile: 16-byte aligned and padded.
constexpr std::uint32_t kPruneThreads = 256;
constexpr std::uint32_t kPruneScoreThreads = 512;
constexpr std::uint32_t kPruneDepth = 16;      ///< Contraction of one WMMA.
constexpr std::uint32_t kPruneStepDepth = 64;  ///< Query depth staged per barrier (4 WMMA steps).
// The pre-score's error against the exact score, as a share of
// sum_h |w_h| |q_h| |k_p|: the two F16 roundings of every product, 2^-11
// each (folding the weight's size into the query rounds once more, which
// adds a 2^-11 share of the product's own error, none of the sum's), and
// the F32 sums a few 1e-5. Measured on the model's own layers the
// largest error is 4% of it.
constexpr float kPruneError = 1.1e-3F;
constexpr std::uint32_t kPruneCandidates = 4096;  ///< Candidates a token has room for.
// An F16 pre-score is its F32 value within this share (2^-11 for the
// store, the sum's own F32 roundings) and this much absolutely (the F16
// underflow, the roundings of small values).
constexpr double kHalfShare = 4.9e-4;
constexpr double kHalfAbsolute = 1.2e-7;
constexpr std::uint32_t kPruneMinTokens = 256;  ///< Below this the blocked kernel's price is small already.
constexpr std::uint32_t kPruneMinPools = 4096;  ///< Ditto, pools: 16K tokens of context.
constexpr std::uint32_t kPruneCandidateThreads = 256;
constexpr std::uint32_t kPrunePerThread = 8;

using PruneFrag = __attribute__((__vector_size__(16 * sizeof(_Float16))))
    _Float16;
using PruneAcc = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using PruneBits =
    __attribute__((__vector_size__(8 * sizeof(unsigned int)))) unsigned int;

// The same eight words as floats and as their bits.
__device__ __forceinline__ PruneBits PruneBitsOf(PruneAcc v) {
  PruneBits u;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}
__device__ __forceinline__ PruneAcc PruneAccOf(PruneBits u) {
  PruneAcc v;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

__device__ __forceinline__ PruneAcc PruneWmma(PruneFrag a, PruneFrag b,
                                              PruneAcc c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// Sixteen contiguous halves = 32 bytes; every base here is 16-byte aligned.
__device__ __forceinline__ PruneFrag PruneLoadFrag(const _Float16* p) {
  union {
    PruneFrag f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// The F32 operations of the blocked kernel's score, each as its instruction:
// the chain of multiply-adds over the depth, the maximum with zero, the
// chain over the heads and the final scale, in that order, whatever the
// compiler would make of the same expressions written in C.
__device__ __forceinline__ float ExactFma(float a, float b, float c) {
  float d;
  asm("v_fma_f32 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
  return d;
}

__device__ __forceinline__ float ExactRelu(float a) {
  float d;
  asm("v_max_f32 %0, %1, 0" : "=v"(d) : "v"(a));
  return d;
}

__device__ __forceinline__ float ExactMul(float a, float b) {
  float d;
  asm("v_mul_f32 %0, %1, %2" : "=v"(d) : "v"(a), "v"(b));
  return d;
}

// An F16 value's ordered key: with the sign bit set the key is the
// complement, without it the value with the sign bit set, so that the keys
// order like the values.
__device__ __forceinline__ std::uint16_t OrderedHalfKey(unsigned short h) {
  return static_cast<std::uint16_t>((h & 0x8000u) ? static_cast<unsigned short>(~h)
                                                  : static_cast<unsigned short>(h | 0x8000u));
}

// A double threshold as the float at or over it: a float is at or over
// the double exactly when it is at or over this float.
__device__ __forceinline__ float RoundedUp(double x) {
  float f = static_cast<float>(x);
  if (static_cast<double>(f) < x) {
    // Toward plus infinity: a positive's bits plus one, a negative's bits
    // less one (its magnitude shrinks), and minus zero plus zero itself.
    const std::uint32_t bits = static_cast<std::uint32_t>(__float_as_int(f));
    const std::uint32_t step = (bits >> 31u) ? 0xffffffffu : 1u;
    f = __int_as_float(
        static_cast<int>(bits == 0x80000000u ? 0u : bits + step));
  }
  return f;
}

// The F16 bits an ordered key came from.
__device__ __forceinline__ unsigned short HalfBitsOfKey(std::uint16_t key) {
  return static_cast<unsigned short>(
      (key & 0x8000u) ? static_cast<std::uint16_t>(key & 0x7fffu)
                      : static_cast<std::uint16_t>(~key));
}

// Every pool row in F16, and each row's length (a hair above the true one,
// the length bounds). The greatest length goes to one word as an int: of
// non-negative floats, the ints order like the values.
__global__ void prune_pools_kernel(const float* __restrict__ pool,
                                   std::uint32_t pool_count,
                                   __half* __restrict__ k16,
                                   float* __restrict__ norms,
                                   int* __restrict__ norms_max,
                                   unsigned int* __restrict__ out_of_range) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t p = blockIdx.x * 8 + warp;
  if (p >= pool_count) return;
  const float4 v =
      *reinterpret_cast<const float4*>(pool + static_cast<std::uint64_t>(p) *
                                                      kPruneWidth +
                                              lane * 4);
  const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                        __floats2half2_rn(v.z, v.w)};
  // Past F16's range a product would not round, it would overflow: the
  // chunk takes the full exact path.
  if (!(fabsf(v.x) <= 65504.0F && fabsf(v.y) <= 65504.0F &&
        fabsf(v.z) <= 65504.0F && fabsf(v.w) <= 65504.0F)) {
    atomicOr(out_of_range, 1u);
  }
  *reinterpret_cast<uint2*>(k16 + static_cast<std::uint64_t>(p) *
                                 kPruneWidth +
                             lane * 4) = *reinterpret_cast<const uint2*>(h);
  float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_down(s, off);
  }
  if (lane == 0) {
    // 2^-20 above: the sum and the square root round, and a length is a
    // bound's factor.
    const float n = sqrtf(s) * (1.0F + 9.5367432e-7F);
    norms[p] = n;
    atomicMax(norms_max, __float_as_int(n));
  }
}

// Every query in F16 with its head's weight's size folded into it, the sign
// of that weight as a bit per (token, head), per token the bound's factor
// (the error constant times the scale times sum_h |w_h| |q_h|) and the
// share of the longest pool that covers F16 underflow (a value below 2^-14
// rounds with an error of 2^-25 at most, on either side of the products).
template <bool kMulti>
__global__ void prune_queries_kernel(const float* __restrict__ iq,
                                     const float* __restrict__ weights,
                                     const Hy4IdxMultiMeta* __restrict__ meta,
                                     __half* __restrict__ q16,
                                     float* __restrict__ bound,
                                     float* __restrict__ bound_abs,
                                     unsigned short* __restrict__ signs,
                                     float weight_scale,
                                     unsigned int* __restrict__ out_of_range) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t head = tid >> 4;  // a head's 128 values: 16 lanes x 8
  const std::uint32_t j = tid & 15u;
  const std::uint32_t at = head * kPruneWidth + j * 8;
  const float* row = iq + static_cast<std::uint64_t>(t) * kPruneHeads *
                                 kPruneWidth +
                         at;
  const float4 a = *reinterpret_cast<const float4*>(row);
  const float4 b = *reinterpret_cast<const float4*>(row + 4);
  const float w = weights[static_cast<std::uint64_t>(t) * kPruneHeads + head];
  const float size = fabsf(w);
  // Past F16's range a product would not round, it would overflow: the
  // chunk takes the full exact path.
  if (!(fabsf(size * a.x) <= 65504.0F && fabsf(size * a.y) <= 65504.0F &&
        fabsf(size * a.z) <= 65504.0F && fabsf(size * a.w) <= 65504.0F &&
        fabsf(size * b.x) <= 65504.0F && fabsf(size * b.y) <= 65504.0F &&
        fabsf(size * b.z) <= 65504.0F && fabsf(size * b.w) <= 65504.0F)) {
    atomicOr(kMulti ? &out_of_range[meta->tok_run[t]] : out_of_range, 1u);
  }
  const __half2 h[4] = {
      __floats2half2_rn(size * a.x, size * a.y),
      __floats2half2_rn(size * a.z, size * a.w),
      __floats2half2_rn(size * b.x, size * b.y),
      __floats2half2_rn(size * b.z, size * b.w)};
  *reinterpret_cast<uint4*>(q16 + static_cast<std::uint64_t>(t) *
                                   kPruneHeads * kPruneWidth +
                               at) = *reinterpret_cast<const uint4*>(h);
  float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x +
            b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    s += __shfl_xor_sync(0xffffffffffffffffULL, s, off);
  }
  __shared__ float head_length[kPruneHeads];
  __shared__ unsigned short head_sign[kPruneHeads];
  if (j == 0) {
    head_length[head] = sqrtf(s) * (1.0F + 9.5367432e-7F);
    head_sign[head] = w < 0.0F ? static_cast<unsigned short>(1u << head) : 0;
  }
  __syncthreads();
  if (tid == 0) {
    double factor = 0.0;
    double underflow = 0.0;
    unsigned short sign = 0;
    for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
      const double weight =
          static_cast<double>(weights[static_cast<std::uint64_t>(t) *
                                          kPruneHeads +
                                      h]);
      factor += std::fabs(weight) * static_cast<double>(head_length[h]);
      // 128 terms a side, each at most 2^-25 short: the pool's own length
      // joins at the cut, the query's is here.
      underflow += std::fabs(weight) * 2.0 * 11.4 * 2.9802322e-8 *
                   (1.0 + static_cast<double>(head_length[h]));
      sign |= head_sign[h];
    }
    bound[t] = static_cast<float>(factor * kPruneError * weight_scale *
                                  (1.0 + 1e-6));
    bound_abs[t] = static_cast<float>(underflow * weight_scale * (1.0 + 1e-6));
    signs[t] = sign;
  }
}

// The pre-scores. One workgroup of sixteen waves takes 64 tokens x 128 pools:
// the 128 pool keys (34 KiB) are staged once in shared memory and reused
// across all 16 heads (eliminating 16x k16 reloads), while the sixteen waves
// split into a 4 x 4 grid (each wave owns 16 tokens x 32 pools = 2 WMMA
// accumulators, cutting VGPRs to fit all 16 waves on a CU). Queries stream in
// 64-element chunks (4 WMMA K16 steps per barrier -> 32 barriers total).
__global__ __launch_bounds__(kPruneScoreThreads, 1) void prune_prescores_kernel(
    const __half* __restrict__ q16, const unsigned short* __restrict__ signs,
    const __half* __restrict__ k16, const std::uint32_t* __restrict__ n_pool_t,
    std::uint32_t stride, float weight_scale, std::uint32_t n_tokens,
    const float* __restrict__ bound, const float* __restrict__ norms,
    __half* __restrict__ pre) {
  constexpr std::uint32_t kAStride = kPruneStepDepth + kPrunePad;
  constexpr std::uint32_t kBStride = kPruneWidth + kPrunePad;
  constexpr std::uint32_t kHeadSteps = kPruneWidth / kPruneStepDepth;  // 2
  constexpr std::uint32_t kSubSteps = kPruneStepDepth / kPruneDepth;   // 4
  constexpr std::uint32_t kSteps = kPruneHeads * kHeadSteps;           // 32
  constexpr std::uint32_t kQueryChunks = kPruneTokens * (kPruneStepDepth / 8);
  constexpr std::uint32_t kPerThread =
      (kQueryChunks + kPruneScoreThreads - 1) / kPruneScoreThreads;
  constexpr std::uint32_t kPoolChunks = kPrunePools * (kPruneWidth / 8);
  constexpr std::uint32_t kPoolPerThread =
      (kPoolChunks + kPruneScoreThreads - 1) / kPruneScoreThreads;
  static_assert(kPruneRowWaves * kPruneColWaves * 32 == kPruneScoreThreads,
                "sixteen waves cover the workgroup tile");
  static_assert(kPruneTokens * kAStride * 2 * 2 +
                        kPrunePools * kBStride * 2 <=
                    60 * 1024,
                "tiles must fit within 60 KiB shared memory");
  __shared__ __attribute__((aligned(16)))
      __half a_tile[2][kPruneTokens][kAStride];
  __shared__ __attribute__((aligned(16)))
      __half b_tile[kPrunePools][kBStride];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t token0 = blockIdx.x * kPruneTokens;
  const std::uint32_t pool0 = blockIdx.y * kPrunePools;
  const std::uint32_t token_span = std::min(kPruneTokens, n_tokens - token0);
  const std::uint32_t last_pool = n_pool_t[token0 + token_span - 1];
  if (pool0 >= last_pool) return;
  const std::uint32_t pool_count = std::min(kPrunePools, last_pool - pool0);
  const std::uint32_t row_wave = warp / kPruneColWaves;
  const std::uint32_t col_wave = warp % kPruneColWaves;
  const std::uint32_t row0 = row_wave * (kPruneRowTiles * 16);
  const std::uint32_t col0 = col_wave * (kPruneColTiles * 16);

  // Stage all 128 pool keys once across all 16 heads.
  {
    uint4 b_buf[kPoolPerThread];
#pragma unroll
    for (std::uint32_t j = 0; j < kPoolPerThread; ++j) {
      const std::uint32_t at = tid + j * kPruneScoreThreads;
      const std::uint32_t p = at >> 4;
      const std::uint32_t pool = pool0 + (p < pool_count ? p : 0u);
      b_buf[j] = *reinterpret_cast<const uint4*>(
          k16 + static_cast<std::uint64_t>(pool) * kPruneWidth +
          (at & 15u) * 8);
    }
#pragma unroll
    for (std::uint32_t j = 0; j < kPoolPerThread; ++j) {
      const std::uint32_t at = tid + j * kPruneScoreThreads;
      *reinterpret_cast<uint4*>(&b_tile[at >> 4][(at & 15u) * 8]) = b_buf[j];
    }
  }

  // The sign of the lane's 32 tokens' weight, a bit per head. A WMMA's
  // element e is row 2e + half of its 16 x 16 tile.
  PruneBits sign_bits[kPruneRowTiles];
#pragma unroll
  for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
#pragma unroll
    for (std::uint32_t e = 0; e < 8; ++e) {
      const std::uint32_t r = row0 + i * 16 + 2 * e + half;
      sign_bits[i][e] = signs[token0 + (r < token_span ? r : 0u)];
    }
  }

  const auto fetch = [&](std::uint32_t step, uint4 (&f)[kPerThread]) {
    const std::uint32_t head = step / kHeadSteps;
    const std::uint32_t ks0 = (step % kHeadSteps) * kPruneStepDepth;
#pragma unroll
    for (std::uint32_t j = 0; j < kPerThread; ++j) {
      const std::uint32_t at = tid + j * kPruneScoreThreads;
      const std::uint32_t r = at >> 3;
      const std::uint32_t token = token0 + (r < token_span ? r : 0u);
      f[j] = *reinterpret_cast<const uint4*>(
          q16 +
          (static_cast<std::uint64_t>(token) * kPruneHeads + head) *
              kPruneWidth +
          ks0 + (at & 7u) * 8);
    }
  };
  const auto keep = [&](std::uint32_t buffer, const uint4 (&f)[kPerThread]) {
#pragma unroll
    for (std::uint32_t j = 0; j < kPerThread; ++j) {
      const std::uint32_t at = tid + j * kPruneScoreThreads;
      *reinterpret_cast<uint4*>(&a_tile[buffer][at >> 3][(at & 7u) * 8]) = f[j];
    }
  };

  PruneAcc sum[kPruneRowTiles][kPruneColTiles];
  PruneAcc acc[kPruneRowTiles][kPruneColTiles];
#pragma unroll
  for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
#pragma unroll
    for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
      sum[i][j] = PruneAcc{};
      acc[i][j] = PruneAcc{};
    }
  }
  uint4 pending[kPerThread];
  fetch(0, pending);
  keep(0, pending);
  fetch(1, pending);
  std::uint32_t buffer = 0;
#pragma unroll 1
  for (std::uint32_t step = 0; step < kSteps; ++step) {
    // Wait for shared-memory tile writes without invalidating L1.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    const std::uint32_t ks0 = (step % kHeadSteps) * kPruneStepDepth;
    if (step % kHeadSteps == 0) {
#pragma unroll
      for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
#pragma unroll
        for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
          acc[i][j] = PruneAcc{};
        }
      }
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kSubSteps; ++c) {
      PruneFrag a[kPruneRowTiles];
      PruneFrag b[kPruneColTiles];
#pragma unroll
      for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
        a[i] = PruneLoadFrag(reinterpret_cast<const _Float16*>(
            &a_tile[buffer][row0 + i * 16 + sub][c * kPruneDepth]));
      }
#pragma unroll
      for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
        b[j] = PruneLoadFrag(reinterpret_cast<const _Float16*>(
            &b_tile[col0 + j * 16 + sub][ks0 + c * kPruneDepth]));
      }
#pragma unroll
      for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
#pragma unroll
        for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
          acc[i][j] = PruneWmma(a[i], b[j], acc[i][j]);
        }
      }
    }
    if (step + 1 < kSteps) {
      keep(buffer ^ 1u, pending);
      buffer ^= 1u;
      if (step + 2 < kSteps) fetch(step + 2, pending);
    }
    if (step % kHeadSteps == kHeadSteps - 1) {
      const std::uint32_t head = step / kHeadSteps;
#pragma unroll
      for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
        const PruneBits flip = ((sign_bits[i] >> head) & 1u) << 31;
#pragma unroll
        for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
#pragma unroll
          for (std::uint32_t e = 0; e < 8; ++e) {
            const std::uint32_t greatest =
                __float_as_uint(fmaxf(acc[i][j][e], 0.0F)) ^ flip[e];
            sum[i][j][e] += __uint_as_float(greatest);
          }
        }
      }
    }
  }
#pragma unroll
  for (std::uint32_t i = 0; i < kPruneRowTiles; ++i) {
#pragma unroll
    for (std::uint32_t j = 0; j < kPruneColTiles; ++j) {
      const std::uint32_t pool = pool0 + col0 + j * 16 + sub;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint32_t r = row0 + i * 16 + 2 * e + half;
        if (r < token_span && pool < n_pool_t[token0 + r]) {
          pre[static_cast<std::uint64_t>(token0 + r) * stride + pool] =
              __float2half_rn(fmaf(bound[token0 + r], norms[pool],
                                   sum[i][j][e] * weight_scale));
        }
      }
    }
  }
}

// The candidates of one token, in pool order, and their count; the count
// past the room sets the flag. One workgroup per token. The pre-scores are
// F16 and carry the bound of their error on their pool, so a pass reads two
// bytes a pool, and there are two. The first is a histogram of the ordered
// key's top twelve bits (a sixteenth of an octave): it names the coarse bin
// of the k-th largest. The second takes down, in pool order, every pool at
// or over that bin's least value less the margins -- a superset of the
// candidates, because the k-th largest's own bin lies no lower -- and
// histograms the bin's low four bits. The cut follows from that fine bin,
// and the superset is filtered in place. A pre-score with its margin is
// not below the same pre-score without it, so the k-th largest with the
// margins is not below the k-th largest without them: its bin's least
// value less the largest margin bounds the k-th pre-score from below, and
// a cut that low leaves in every pool whose exact score could reach the
// k-th. The F16 store moves a pre-score by a 2^-11 share at most (and a
// little absolutely), on either side: the thresholds are the function of
// the bin's least value that leaves every pool in whose pre-score could
// still reach the k-th after the store's rounding (kept_from, below).
template <bool kMulti>
__global__ void prune_candidates_kernel(
    const __half* __restrict__ pre, const std::uint32_t* __restrict__ n_pool_t,
    const Hy4IdxMultiMeta* __restrict__ meta, std::uint32_t stride,
    const float* __restrict__ bound, const float* __restrict__ bound_abs,
    const int* __restrict__ norms_max, std::uint32_t max_pools,
    std::int32_t* __restrict__ cand, float* __restrict__ taken,
    std::uint32_t cand_stride, std::uint32_t* __restrict__ cand_count,
    unsigned int* __restrict__ overflow) {
  constexpr std::uint32_t kThreads = kPruneCandidateThreads;
  constexpr std::uint32_t kWarps = kThreads / 32;
  constexpr std::uint32_t kPer = kPrunePerThread;
  constexpr std::uint32_t kSpan = kThreads * kPer;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t r = kMulti ? meta->tok_run[t] : 0u;
  const std::uint32_t n_pool = kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
  const std::uint32_t k = std::min(n_pool, max_pools);
  const __half* row = pre + static_cast<std::uint64_t>(t) * stride;
  std::int32_t* list = cand + static_cast<std::uint64_t>(t) * cand_stride;
  // What the second pass takes down keeps its pre-score here until the
  // filter; the exact scores are written over it after.
  float* value = taken + static_cast<std::uint64_t>(t) * cand_stride;
  if (k >= n_pool) {
    // Every pool is selected, so every pool is a candidate: no cut needed.
    for (std::uint32_t i = tid; i < n_pool; i += kThreads) {
      list[i] = static_cast<std::int32_t>(i);
    }
    if (tid == 0) cand_count[t] = n_pool;
    return;
  }
  __shared__ unsigned int coarse[4096];
  __shared__ unsigned int hist[16];
  __shared__ std::uint32_t s_prefix;
  __shared__ std::uint32_t s_rank;
  __shared__ std::uint32_t s_taken;
  __shared__ float s_cut;
  if (tid == 0) {
    s_prefix = 0;
    s_rank = k;
  }
  for (std::uint32_t b = tid; b < 4096; b += kThreads) coarse[b] = 0;
  __syncthreads();
  const std::uint32_t n8 =
      (reinterpret_cast<std::uintptr_t>(row) & 15u) == 0 ? (n_pool / 8) : 0u;
  const uint4* row4 = reinterpret_cast<const uint4*>(row);
  for (std::uint32_t j = tid; j < n8; j += kThreads) {
    const uint4 v = row4[j];
    const unsigned short* h = reinterpret_cast<const unsigned short*>(&v);
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      atomicAdd(&coarse[OrderedHalfKey(h[u]) >> 4], 1u);
    }
  }
  for (std::uint32_t i = n8 * 8 + tid; i < n_pool; i += kThreads) {
    atomicAdd(&coarse[OrderedHalfKey(__half_as_ushort(row[i])) >> 4], 1u);
  }
  __syncthreads();
  // The bin of the k-th largest, by warp 0: every lane sums a chunk of 128
  // bins (the top chunk lane 0's), the chunks' totals are summed in order
  // over the lanes, and the lane whose chunk holds the k-th largest scans
  // its 128.
  if (warp == 0) {
    const int chunk = 4096 - 128 * (static_cast<int>(lane) + 1);
    std::uint32_t sum = 0;
    for (int b = chunk; b < chunk + 128; ++b) sum += coarse[b];
    std::uint32_t above = sum;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const std::uint32_t other =
          __shfl_up_sync(0xffffffffffffffffULL, above, offset, 32);
      if (lane >= static_cast<std::uint32_t>(offset)) above += other;
    }
    above -= sum;
    const unsigned flags =
        static_cast<unsigned>(__ballot(above + sum >= s_rank));
    const int who = __ffs(flags) - 1;
    if (who >= 0) {
      const std::uint32_t rank =
          s_rank - __shfl_sync(0xffffffffffffffffULL, above, who, 32);
      if (lane == static_cast<std::uint32_t>(who)) {
        std::uint32_t cumulative = 0;
        for (int b = chunk + 127; b >= chunk; --b) {
          const std::uint32_t count = coarse[b];
          if (cumulative + count >= rank) {
            s_prefix = static_cast<std::uint32_t>(b);
            s_rank = rank - cumulative;
            break;
          }
          cumulative += count;
        }
      }
    } else if (lane == 0) {
      // Fewer pools than k above every bin: cannot be, and the full path
      // sorts it out.
      if constexpr (kMulti) {
        atomicOr(&overflow[r], 1u);
      } else {
        *overflow = 1u;
      }
    }
  }
  __syncthreads();
  const std::uint16_t coarse_bin =
      static_cast<std::uint16_t>(s_prefix);
  const std::uint16_t coarse_key = static_cast<std::uint16_t>(coarse_bin << 4);
  // The largest margin M, and the threshold a pool's stored value has to
  // be at or over to stay in: for V the least stored value of the k-th
  // largest's bin, (V (1 - eps) - M - 2 delta) / (1 + eps), as the header
  // of this kernel says. What the second pass takes down is everything
  // from the coarse bin's least value's threshold up, a superset of the
  // candidates, since the k-th largest's own bin lies no lower.
  const double longest =
      static_cast<double>(__int_as_float(norms_max[kMulti ? r : 0u]));
  const double margin =
      (static_cast<double>(bound[t]) + static_cast<double>(bound_abs[t])) *
      longest;
  const auto kept_from = [&](double least) {
    return (least * (1.0 - kHalfShare) - margin - 2.0 * kHalfAbsolute) /
           (1.0 + kHalfShare);
  };
  const float from = RoundedUp(kept_from(static_cast<double>(
      __half2float(__ushort_as_half(HalfBitsOfKey(coarse_key))))));
  for (std::uint32_t b = tid; b < 16; b += kThreads) hist[b] = 0;
  __syncthreads();
  std::uint32_t written = 0;
  __shared__ unsigned int wave_totals[kWarps];
  __shared__ unsigned int span_total;
  const bool row_aligned =
      (reinterpret_cast<std::uintptr_t>(row) & 15u) == 0u;
  for (std::uint32_t base = 0; base < n_pool; base += kSpan) {
    const std::uint32_t first = base + tid * kPer;
    bool match[kPer];
    float score[kPer];
    std::uint32_t count = 0;
    if (row_aligned && first + kPer <= n_pool) {
      const uint4 v = *reinterpret_cast<const uint4*>(row + first);
      unsigned short bits[kPer];
      __builtin_memcpy(bits, &v, sizeof(bits));
#pragma unroll
      for (std::uint32_t i = 0; i < kPer; ++i) {
        score[i] = __half2float(__ushort_as_half(bits[i]));
        match[i] = score[i] >= from;
        const std::uint16_t key = OrderedHalfKey(bits[i]);
        if ((key >> 4) == coarse_bin) atomicAdd(&hist[key & 0xfu], 1u);
        count += match[i] ? 1u : 0u;
      }
    } else {
#pragma unroll
      for (std::uint32_t i = 0; i < kPer; ++i) {
        const std::uint32_t index = first + i;
        if (index < n_pool) {
          const unsigned short bits = __half_as_ushort(row[index]);
          score[i] = __half2float(__ushort_as_half(bits));
          match[i] = score[i] >= from;
          // The coarse bin's low four bits, for the cut: every pool of that
          // bin is taken down.
          const std::uint16_t key = OrderedHalfKey(bits);
          if ((key >> 4) == coarse_bin) atomicAdd(&hist[key & 0xfu], 1u);
        } else {
          score[i] = -__int_as_float(0x7f800000);
          match[i] = false;
        }
        count += match[i] ? 1u : 0u;
      }
    }
    std::uint32_t prefix = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const std::uint32_t other =
          __shfl_up_sync(0xffffffffffffffffULL, prefix, offset, 32);
      if (lane >= static_cast<std::uint32_t>(offset)) prefix += other;
    }
    const std::uint32_t wave_total =
        __shfl_sync(0xffffffffffffffffULL, prefix, 31, 32);
    if (lane == 0) wave_totals[warp] = wave_total;
    __syncthreads();
    if (warp == 0) {
      const std::uint32_t own = lane < kWarps ? wave_totals[lane] : 0u;
      std::uint32_t total = own;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other =
            __shfl_up_sync(0xffffffffffffffffULL, total, offset, 32);
        if (lane >= static_cast<std::uint32_t>(offset)) total += other;
      }
      if (lane < kWarps) wave_totals[lane] = total - own;
      if (lane == kWarps - 1) span_total = total;
    }
    __syncthreads();
    std::uint32_t slot =
        written + wave_totals[warp] + (prefix - count);
    written += span_total;
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i) {
      if (match[i] && slot < cand_stride) {
        list[slot] = static_cast<std::int32_t>(first + i);
        value[slot] = score[i];
      }
      if (match[i]) ++slot;
    }
    __syncthreads();
  }
  if (tid == 0) {
    std::uint32_t cumulative = 0;
    std::uint32_t chosen = 0;
    for (int b = 15; b >= 0; --b) {
      const std::uint32_t count = hist[b];
      if (cumulative + count >= s_rank) {
        chosen = static_cast<std::uint32_t>(b);
        break;
      }
      cumulative += count;
    }
    // The least value of the fine bin, in double precision exactly. An
    // infinite one is a stored value past F16's range: the rounding bound
    // does not hold above it, and the chunk takes the full exact path.
    const std::uint16_t key =
        static_cast<std::uint16_t>(coarse_key | chosen);
    const double least = static_cast<double>(
        __half2float(__ushort_as_half(HalfBitsOfKey(key))));
    if (!(least < 65504.0 && least > -65504.0)) {
      if constexpr (kMulti) {
        atomicOr(&overflow[r], 1u);
      } else {
        *overflow = 1u;
      }
    }
    s_cut = RoundedUp(kept_from(least));
    s_taken = std::min(written, cand_stride);
  }
  __syncthreads();
  const float below = s_cut;
  const std::uint32_t taken_count = s_taken;
  // The superset filtered in place, a span at a time and in order: every
  // entry of a span is read before any of it is written over, and an
  // entry's new slot is never past its old one, so the spans behind are
  // not touched.
  std::uint32_t kept = 0;
  for (std::uint32_t base = 0; base < taken_count; base += kSpan) {
    const std::uint32_t first = base + tid * kPer;
    bool match[kPer];
    std::int32_t pool[kPer];
    std::uint32_t count = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i) {
      const std::uint32_t at = first + i;
      match[i] = false;
      if (at < taken_count) {
        pool[i] = list[at];
        match[i] = value[at] >= below;
      }
      count += match[i] ? 1u : 0u;
    }
    __syncthreads();
    std::uint32_t prefix = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const std::uint32_t other =
          __shfl_up_sync(0xffffffffffffffffULL, prefix, offset, 32);
      if (lane >= static_cast<std::uint32_t>(offset)) prefix += other;
    }
    const std::uint32_t wave_total =
        __shfl_sync(0xffffffffffffffffULL, prefix, 31, 32);
    if (lane == 0) wave_totals[warp] = wave_total;
    __syncthreads();
    if (warp == 0) {
      const std::uint32_t own = lane < kWarps ? wave_totals[lane] : 0u;
      std::uint32_t total = own;
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other =
            __shfl_up_sync(0xffffffffffffffffULL, total, offset, 32);
        if (lane >= static_cast<std::uint32_t>(offset)) total += other;
      }
      if (lane < kWarps) wave_totals[lane] = total - own;
      if (lane == kWarps - 1) span_total = total;
    }
    __syncthreads();
    std::uint32_t slot = kept + wave_totals[warp] + (prefix - count);
    kept += span_total;
#pragma unroll
    for (std::uint32_t i = 0; i < kPer; ++i) {
      if (match[i]) {
        list[slot] = pool[i];
        ++slot;
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    // The count never names a slot past the room: the compact stages read
    // up to it. A token past the room, or with fewer candidates than k
    // (the bound says it cannot happen), makes the chunk take the full path.
    cand_count[t] = std::min(kept, cand_stride);
    if (written > cand_stride || kept < k) {
      if constexpr (kMulti) {
        atomicOr(&overflow[r], 1u);
      } else {
        *overflow = 1u;
      }
    }
  }
}

// After the candidates: the pool counts the full path's kernels see. With
// no overflow they are zero, and every block of those kernels returns at
// once: the chunk's fallback costs four launches, not a host wait, and in
// the chunk that overflowed they are the true counts.
template <bool kMulti>
__global__ void prune_fallback_counts_kernel(
    const std::uint32_t* __restrict__ n_pool_t,
    const Hy4IdxMultiMeta* __restrict__ meta,
    const unsigned int* __restrict__ overflow, std::uint32_t n_tokens,
    std::uint32_t* __restrict__ fallback) {
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n_tokens) {
    if constexpr (kMulti) {
      const std::uint32_t r = meta->tok_run[t];
      fallback[t] = overflow[r] ? meta->tok_n_pool[t] : 0u;
    } else {
      fallback[t] = *overflow ? n_pool_t[t] : 0u;
    }
  }
}

// ---------------------------------------------------------------------------
// A few rows: a decode step's verify batch of two to sixteen tokens against
// every pool. The same bound as above, the products in F32 FMA: a wave
// takes a pool row, a lane one head's half of it, the row read once from
// the F32 pools (no F16 copy of a hundred thousand rows per decode step).
// At 500K tokens the rows kernel's exact scoring of every pool was two
// milliseconds of each of the twelve indexer layers of a decode cycle; the
// candidates then get their exact scores from that very kernel, on their
// own gathered rows, so the selection is the one it makes today.
constexpr std::uint32_t kPruneThinTokens = 16;       ///< The rows the thin path takes.
// The buffers are sized once for the largest pass, not grown as the pool
// count rises with the context: a growth is a device wait and a hundred
// megabytes moved, in the middle of a prompt.
constexpr std::uint32_t kPruneMaxTokens = 4096;      ///< Rows: the largest prompt chunk.
constexpr std::uint32_t kPrunePoolStep = 16384;      ///< Pools: 64K tokens of context a step.
constexpr std::uint32_t kPruneThinMinPools = 8192;  ///< Below this the rows kernel is cheap already.

using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
constexpr std::uint32_t kThinPoolsPerWave = 4;

template <bool kMulti>
__global__ __launch_bounds__(256) void prune_thin_prescores_kernel(
    const __half* __restrict__ q16,
    const unsigned short* __restrict__ signs,
    const float* __restrict__ pool_single, std::uint32_t pool_count_single,
    const std::uint32_t* __restrict__ n_pool_t,
    const Hy4IdxMultiMeta* __restrict__ meta, std::uint32_t stride,
    std::uint32_t n_tokens, float weight_scale,
    const float* __restrict__ bound, __half* __restrict__ pre,
    float* __restrict__ norms, int* __restrict__ norms_max) {
  constexpr std::uint32_t kPairs = kPruneWidth / 16;  // uint4 pairs of a lane's half: 8
  __shared__ __attribute__((aligned(16))) __half s_k[8][kPruneWidth];
  __shared__ float s_norm_max[8];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t head = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t r = kMulti ? blockIdx.y : 0u;
  const std::uint32_t pool_count =
      kMulti ? meta->run_pool_count[r] : pool_count_single;
  const float* pool = kMulti ? meta->run_pools[r] : pool_single;
  const std::uint32_t tok_begin = kMulti ? meta->run_begin[r] : 0u;
  const std::uint32_t tok_end = kMulti ? meta->run_end[r] : n_tokens;
  const std::uint32_t base = (blockIdx.x * 8 + warp) * kThinPoolsPerWave;
  float wave_max = 0.0F;
  for (std::uint32_t step = 0; step < kThinPoolsPerWave; ++step) {
    const std::uint32_t p = base + step;
    if (p >= pool_count) break;
    const float4 v = reinterpret_cast<const float4*>(
        pool + static_cast<std::uint64_t>(p) * kPruneWidth)[lane];
    const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                          __floats2half2_rn(v.z, v.w)};
    *reinterpret_cast<uint2*>(&s_k[warp][lane * 4]) =
        *reinterpret_cast<const uint2*>(h);
    float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
    }
    const float n = sqrtf(sq) * (1.0F + 9.5367432e-7F);
    if (lane == 0) {
      if constexpr (!kMulti) norms[p] = n;
      wave_max = fmaxf(wave_max, n);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const uint4* k4 = reinterpret_cast<const uint4*>(&s_k[warp][half * 64]);
    for (std::uint32_t t = tok_begin; t < tok_end; ++t) {
      const std::uint32_t n_pool_tok = kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
      if (p >= n_pool_tok) continue;
      const uint4* q4 = reinterpret_cast<const uint4*>(
          q16 + static_cast<std::uint64_t>(t) * kPruneHeads * kPruneWidth +
          head * kPruneWidth + half * 64);
      float dot = 0.0F;
#pragma unroll
      for (std::uint32_t i = 0; i < kPairs; ++i) {
        const uint4 kv = k4[i];
        const uint4 qv = q4[i];
        Half2Vec kh[4];
        Half2Vec qh[4];
        __builtin_memcpy(kh, &kv, sizeof(kh));
        __builtin_memcpy(qh, &qv, sizeof(qh));
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          dot = __builtin_amdgcn_fdot2(kh[j], qh[j], dot, false);
        }
      }
      dot += __shfl_xor_sync(0xffffffffffffffffULL, dot, 16);
      const float w = ((signs[t] >> head) & 1u) ? -1.0F : 1.0F;
      float term = fmaxf(dot, 0.0F) * w;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        term += __shfl_xor_sync(0xffffffffffffffffULL, term, off);
      }
      if (lane == 0) {
        pre[static_cast<std::uint64_t>(t) * stride + p] =
            __float2half_rn(fmaf(bound[t], n, term * weight_scale));
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  }
  if (lane == 0) s_norm_max[warp] = wave_max;
  __syncthreads();
  if (tid == 0) {
    float bm = s_norm_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_norm_max[w]);
    if (bm > 0.0F) atomicMax(&norms_max[r], __float_as_int(bm));
  }
}

constexpr std::uint32_t kWmmaWarps = 4;
constexpr std::uint32_t kWmmaPoolsPerWave = 16;

// WMMA thin pre-scores: 4 waves x 16 pools = 64 pools per workgroup,
// contracting all 16 query heads against 16 staged FP16 pools in tensor
// cores and writing 16 coalesced pre-scores per wave per token.
template <bool kMulti>
__global__ __launch_bounds__(128) void prune_thin_prescores_wmma_kernel(
    const __half* __restrict__ q16,
    const unsigned short* __restrict__ signs,
    const float* __restrict__ pool_single, std::uint32_t pool_count_single,
    const std::uint32_t* __restrict__ n_pool_t,
    const Hy4IdxMultiMeta* __restrict__ meta, std::uint32_t stride,
    std::uint32_t n_tokens, float weight_scale,
    const float* __restrict__ bound, __half* __restrict__ pre,
    float* __restrict__ norms, int* __restrict__ norms_max) {
  __shared__ __attribute__((aligned(16))) _Float16 s_k[kWmmaWarps][16][136];
  __shared__ float s_norm[kWmmaWarps][16];
  __shared__ float s_norm_max[kWmmaWarps];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t r = kMulti ? blockIdx.y : 0u;
  const std::uint32_t pool_count =
      kMulti ? meta->run_pool_count[r] : pool_count_single;
  const float* pool = kMulti ? meta->run_pools[r] : pool_single;
  const std::uint32_t tok_begin = kMulti ? meta->run_begin[r] : 0u;
  const std::uint32_t tok_end = kMulti ? meta->run_end[r] : n_tokens;
  const std::uint32_t p0 = (blockIdx.x * kWmmaWarps + warp) * kWmmaPoolsPerWave;
  float wave_max = 0.0F;
  if (p0 < pool_count) {
    const std::uint32_t pools_here =
        std::min<std::uint32_t>(kWmmaPoolsPerWave, pool_count - p0);
    for (std::uint32_t u = 0; u < pools_here; ++u) {
      const std::uint32_t p = p0 + u;
      const float4 v = reinterpret_cast<const float4*>(
          pool + static_cast<std::uint64_t>(p) * kPruneWidth)[lane];
      const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                            __floats2half2_rn(v.z, v.w)};
      *reinterpret_cast<uint2*>(&s_k[warp][u][lane * 4]) =
          *reinterpret_cast<const uint2*>(h);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
      }
      const float n = sqrtf(sq) * (1.0F + 9.5367432e-7F);
      if (lane == 0) {
        s_norm[warp][u] = n;
        if constexpr (!kMulti) norms[p] = n;
        wave_max = fmaxf(wave_max, n);
      }
    }
    if (pools_here < kWmmaPoolsPerWave) {
      for (std::uint32_t u = pools_here; u < kWmmaPoolsPerWave; ++u) {
        *reinterpret_cast<uint2*>(&s_k[warp][u][lane * 4]) = uint2{0u, 0u};
      }
      if (lane < kWmmaPoolsPerWave && lane >= pools_here) {
        s_norm[warp][lane] = 0.0F;
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    for (std::uint32_t t = tok_begin; t < tok_end; ++t) {
      const std::uint32_t n_pool_tok = kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
      if (p0 >= n_pool_tok) continue;
      PruneAcc acc{};
      const _Float16* q_head = reinterpret_cast<const _Float16*>(
          q16 +
          (static_cast<std::uint64_t>(t) * kPruneHeads + sub) * kPruneWidth);
#pragma unroll
      for (std::uint32_t c = 0; c < kPruneWidth / kPruneDepth; ++c) {
        const PruneFrag a = PruneLoadFrag(q_head + c * kPruneDepth);
        const PruneFrag b = PruneLoadFrag(&s_k[warp][sub][c * kPruneDepth]);
        acc = PruneWmma(a, b, acc);
      }
      const unsigned short s_bits = signs[t];
      float term = 0.0F;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint32_t h = 2u * e + half;
        const float w = ((s_bits >> h) & 1u) ? -1.0F : 1.0F;
        term += fmaxf(acc[e], 0.0F) * w;
      }
      term += __shfl_xor_sync(0xffffffffffffffffULL, term, 16);
      if (half == 0 && p0 + sub < n_pool_tok) {
        pre[static_cast<std::uint64_t>(t) * stride + p0 + sub] =
            __float2half_rn(fmaf(bound[t], s_norm[warp][sub],
                                 term * weight_scale));
      }
    }
  }
  if (lane == 0) s_norm_max[warp] = wave_max;
  __syncthreads();
  if (tid == 0) {
    float bm = s_norm_max[0];
#pragma unroll
    for (std::uint32_t w = 1; w < kWmmaWarps; ++w) bm = fmaxf(bm, s_norm_max[w]);
    if (bm > 0.0F) atomicMax(&norms_max[r], __float_as_int(bm));
  }
}

// The candidates' pool rows, one compact row per candidate and token, for
// the rows kernel to score exactly as it scores the whole pool cache.
__global__ void prune_gather_kernel(
    const float* __restrict__ pool, const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count, std::uint32_t room,
    float* __restrict__ compact) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t j = blockIdx.x;
  if (j >= cand_count[t]) return;
  const std::uint32_t i = threadIdx.x;  // a float4 of the row
  const auto source = static_cast<std::uint32_t>(
      cand[static_cast<std::uint64_t>(t) * room + j]);
  reinterpret_cast<float4*>(compact)[(static_cast<std::uint64_t>(t) * room + j) *
                                        (kPruneWidth / 4) +
                                    i] =
      reinterpret_cast<const float4*>(
          pool)[static_cast<std::uint64_t>(source) * (kPruneWidth / 4) + i];
}

// The exact scores of the candidates, in place of the candidates' slots.
// A workgroup of four waves takes a token; a wave sixteen candidates at a
// time, a half wave eight: a lane one head's query, all of it in
// registers, dotted with the eight rows in shared memory as eight chains.
// (With one chain the lane waited on every link, a product's four cycles;
// with four rows at a time it waited on the rows' reads.) A chain is the
// same products in the same order, so its bits are the blocked kernel's.
// The per-head results are summed over the heads in one lane's order in
// all sixteen: the chain the blocked kernel keeps in its accumulator. The
// heads' weights are read once a token.
template <bool kMulti>
__global__ __launch_bounds__(128, 1) void prune_exact_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool, const Hy4IdxMultiMeta* __restrict__ meta,
    const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count,
    std::uint32_t cand_stride, float weight_scale,
    float* __restrict__ exact) {
  constexpr std::uint32_t kGroup = 8;  // candidates a half wave takes at a time
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t n_splits = gridDim.y;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t head = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t count = cand_count[t];
  const std::int32_t* list = cand + static_cast<std::uint64_t>(t) * cand_stride;
  float* out = exact + static_cast<std::uint64_t>(t) * cand_stride;
  const floatv4* q4 = reinterpret_cast<const floatv4*>(
      iq + (static_cast<std::uint64_t>(t) * kPruneHeads + head) * kPruneWidth);
  floatv4 q[kPruneWidth / 4];
#pragma unroll
  for (std::uint32_t d = 0; d < kPruneWidth / 4; ++d) q[d] = q4[d];
  // The sixteen heads' weights, in the half wave's order of heads.
  float w[kPruneHeads];
  {
    const float own =
        weights[static_cast<std::uint64_t>(t) * kPruneHeads + head];
#pragma unroll
    for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
      w[h] = __shfl_sync(0xffffffffffffffffULL, own, h, 16);
    }
  }
  const float* pool_ptr = kMulti ? meta->run_pools[meta->tok_run[t]] : pool;
  const auto* key4 = reinterpret_cast<const floatv4*>(pool_ptr);
  __shared__ floatv4 rows[4][2][kGroup][kPruneWidth / 4];
  for (std::uint32_t j0 = (split * 8 + warp * 2 + half) * kGroup; j0 < count;
       j0 += n_splits * 8 * kGroup) {
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      // A candidate past the count reads the last one's row and is never
      // stored.
      const std::uint32_t pool =
          static_cast<std::uint32_t>(list[std::min(j0 + c, count - 1)]);
#pragma unroll
      for (std::uint32_t k = 0; k < 2; ++k) {
        rows[warp][half][c][(lane & 15u) + k * 16] =
            key4[static_cast<std::uint64_t>(pool) * (kPruneWidth / 4) +
                 (lane & 15u) + k * 16];
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float dot[kGroup] = {};
#pragma unroll
    for (std::uint32_t d = 0; d < kPruneWidth / 4; ++d) {
      floatv4 k4[kGroup];
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) k4[c] = rows[warp][half][c][d];
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        dot[c] = ExactFma(q[d].x, k4[c].x, dot[c]);
        dot[c] = ExactFma(q[d].y, k4[c].y, dot[c]);
        dot[c] = ExactFma(q[d].z, k4[c].z, dot[c]);
        dot[c] = ExactFma(q[d].w, k4[c].w, dot[c]);
      }
    }
    // The rows were read into registers before this step's products: the
    // next group is written over them an iteration later.
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const float relu = ExactRelu(dot[c]);
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
        const float r = __shfl_sync(0xffffffffffffffffULL, relu, h, 16);
        sum = ExactFma(w[h], r, sum);
      }
      if (head == 0 && j0 + c < count) out[j0 + c] = ExactMul(sum, weight_scale);
    }
  }
  if (split == 0) {
    // Slots past the count, should anything read them, hold no score.
    for (std::uint32_t j = count + threadIdx.x; j < cand_stride; j += 128) {
      out[j] = -__int_as_float(0x7f800000);
    }
  }
}

// Step 33: the same exact scores with half the LDS and a lower VGPR footprint.
// The candidate group is four instead of eight (16 KiB shared rows instead of
// 32 KiB), the head weights are shuffled from one owned value in the head
// reduction instead of pre-stored per lane, and the candidate rows are read
// one at a time inside the depth loop instead of preloaded into a register
// array. The accumulation order per candidate (depth x, y, z, w; then heads
// in order; then the final scale) is identical to prune_exact_kernel.
template <bool kMulti>
__global__ __launch_bounds__(128, 4) void prune_exact_occ_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool, const Hy4IdxMultiMeta* __restrict__ meta,
    const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count,
    std::uint32_t cand_stride, float weight_scale,
    float* __restrict__ exact) {
  constexpr std::uint32_t kGroup = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t n_splits = gridDim.y;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t head = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t count = cand_count[t];
  const std::int32_t* list = cand + static_cast<std::uint64_t>(t) * cand_stride;
  float* out = exact + static_cast<std::uint64_t>(t) * cand_stride;
  const floatv4* q4 = reinterpret_cast<const floatv4*>(
      iq + (static_cast<std::uint64_t>(t) * kPruneHeads + head) * kPruneWidth);
  floatv4 q[kPruneWidth / 4];
#pragma unroll
  for (std::uint32_t d = 0; d < kPruneWidth / 4; ++d) q[d] = q4[d];
  const float own =
      weights[static_cast<std::uint64_t>(t) * kPruneHeads + head];
  const float* pool_ptr = kMulti ? meta->run_pools[meta->tok_run[t]] : pool;
  const auto* key4 = reinterpret_cast<const floatv4*>(pool_ptr);
  __shared__ floatv4 rows[4][2][kGroup][kPruneWidth / 4];
  for (std::uint32_t j0 = (split * 8 + warp * 2 + half) * kGroup; j0 < count;
       j0 += n_splits * 8 * kGroup) {
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      // A candidate past the count reads the last one's row and is never
      // stored.
      const std::uint32_t pool =
          static_cast<std::uint32_t>(list[std::min(j0 + c, count - 1)]);
#pragma unroll
      for (std::uint32_t k = 0; k < 2; ++k) {
        rows[warp][half][c][(lane & 15u) + k * 16] =
            key4[static_cast<std::uint64_t>(pool) * (kPruneWidth / 4) +
                 (lane & 15u) + k * 16];
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float dot[kGroup] = {};
#pragma unroll
    for (std::uint32_t d = 0; d < kPruneWidth / 4; ++d) {
      const floatv4 qd = q[d];
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        const floatv4 kc = rows[warp][half][c][d];
        dot[c] = ExactFma(qd.x, kc.x, dot[c]);
        dot[c] = ExactFma(qd.y, kc.y, dot[c]);
        dot[c] = ExactFma(qd.z, kc.z, dot[c]);
        dot[c] = ExactFma(qd.w, kc.w, dot[c]);
      }
    }
    // Wait for this group's row reads before the next iteration overwrites
    // them; the memory clobber also stops the next group's global row loads
    // from being hoisted across this point.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    asm volatile("" ::: "memory");
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const float relu = ExactRelu(dot[c]);
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
        const float wh = __shfl_sync(0xffffffffffffffffULL, own, h, 16);
        const float r = __shfl_sync(0xffffffffffffffffULL, relu, h, 16);
        sum = ExactFma(wh, r, sum);
      }
      if (head == 0 && j0 + c < count) out[j0 + c] = ExactMul(sum, weight_scale);
    }
  }
  if (split == 0) {
    // Slots past the count, should anything read them, hold no score.
    for (std::uint32_t j = count + threadIdx.x; j < cand_stride; j += 128) {
      out[j] = -__int_as_float(0x7f800000);
    }
  }
}

// The selection over the candidates gave slots; the pools are in the lists.
__global__ void prune_map_kernel(std::int32_t* __restrict__ selected,
                                 const std::int32_t* __restrict__ cand,
                                 const std::uint32_t* __restrict__ cand_count,
                                 std::uint32_t n_tokens,
                                 std::uint32_t cand_stride,
                                 std::uint32_t max_pools) {
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= static_cast<std::uint64_t>(n_tokens) * max_pools) return;
  const std::uint32_t t = static_cast<std::uint32_t>(index / max_pools);
  if (index % max_pools < cand_count[t]) {
    selected[index] =
        cand[static_cast<std::uint64_t>(t) * cand_stride + selected[index]];
  }
}

// The pruned path's buffers, grown as the chunks ask for; they are not
// part of a session's state and outlive requests.
struct PruneScratch {
  std::uint32_t tokens{0};
  std::uint32_t pools{0};
  __half* q16{nullptr};
  float* bound{nullptr};
  __half* k16{nullptr};
  float* norms{nullptr};
  int* norms_max{nullptr};
  std::int32_t* cand{nullptr};
  std::uint32_t* cand_count{nullptr};
  unsigned int* overflow{nullptr};
  float* exact{nullptr};
  float* compact{nullptr};
  std::uint32_t* fallback{nullptr};
  float* bound_abs{nullptr};
  unsigned short* signs{nullptr};
};

PruneScratch g_prune;

constexpr std::uint32_t kPruneMaxRuns = 64;
constexpr std::uint32_t kPruneMaxMultiTokens = 96;
static_assert(kPruneMaxRuns ==
                  sizeof(Hy4IdxMultiMeta::run_pools) /
                      sizeof(Hy4IdxMultiMeta::run_pools[0]),
              "kPruneMaxRuns must match Hy4IdxMultiMeta::run_pools");
static_assert(kPruneMaxMultiTokens ==
                  sizeof(Hy4IdxMultiMeta::tok_run) /
                      sizeof(Hy4IdxMultiMeta::tok_run[0]),
              "kPruneMaxMultiTokens must match Hy4IdxMultiMeta::tok_run");

void PruneRelease(PruneScratch& s) {
  hipFree(s.q16);
  hipFree(s.bound);
  hipFree(s.k16);
  hipFree(s.norms);
  hipFree(s.norms_max);
  hipFree(s.cand);
  hipFree(s.cand_count);
  hipFree(s.overflow);
  hipFree(s.exact);
  hipFree(s.compact);
  hipFree(s.fallback);
  hipFree(s.bound_abs);
  hipFree(s.signs);
  s = PruneScratch{};
}

bool PruneReserve(std::uint32_t tokens, std::uint32_t pools) {
  if (g_prune.q16 != nullptr && g_prune.tokens >= tokens &&
      g_prune.pools >= pools) {
    return true;
  }
  // Sized for the largest pass at once; grown only past that, and never
  // shrunk: a buffer freed here could still be read by a kernel in flight,
  // so the new ones are allocated first.
  tokens = std::max({tokens, g_prune.tokens, kPruneMaxTokens});
  pools = std::max({(pools + kPrunePoolStep - 1) / kPrunePoolStep * kPrunePoolStep,
                    g_prune.pools});
  PruneScratch next;
  const std::uint64_t query = static_cast<std::uint64_t>(tokens) *
                              kPruneHeads * kPruneWidth;
  const std::uint64_t room = static_cast<std::uint64_t>(tokens) *
                             kPruneCandidates;
  const bool ok =
      hipMalloc(&next.q16, query * sizeof(__half)) == hipSuccess &&
      hipMalloc(&next.bound, tokens * sizeof(float)) == hipSuccess &&
      hipMalloc(&next.k16,
                static_cast<std::uint64_t>(pools) * kPruneWidth *
                    sizeof(__half)) == hipSuccess &&
      hipMalloc(&next.norms, pools * sizeof(float)) == hipSuccess &&
      hipMalloc(&next.norms_max, kPruneMaxRuns * sizeof(int)) == hipSuccess &&
      hipMalloc(&next.cand, room * sizeof(std::int32_t)) == hipSuccess &&
      hipMalloc(&next.cand_count, tokens * sizeof(std::uint32_t)) ==
          hipSuccess &&
      hipMalloc(&next.overflow, kPruneMaxRuns * sizeof(unsigned int)) ==
          hipSuccess &&
      hipMalloc(&next.exact, room * sizeof(float)) == hipSuccess &&
      hipMalloc(&next.compact,
                static_cast<std::uint64_t>(kPruneThinTokens) *
                    kPruneCandidates * kPruneWidth * sizeof(float)) ==
          hipSuccess &&
      hipMalloc(&next.fallback, tokens * sizeof(std::uint32_t)) == hipSuccess &&
      hipMalloc(&next.bound_abs, tokens * sizeof(float)) == hipSuccess &&
      hipMalloc(&next.signs, tokens * sizeof(unsigned short)) == hipSuccess;
  if (!ok) {
    PruneRelease(next);
    return false;
  }
  (void)hipMemset(next.norms_max, 0, kPruneMaxRuns * sizeof(int));
  (void)hipMemset(next.overflow, 0, kPruneMaxRuns * sizeof(unsigned int));
  next.tokens = tokens;
  next.pools = pools;
  PruneScratch old;
  std::swap(old, g_prune);
  std::swap(g_prune, next);
  // The old buffers: freed once nothing queued reads them.
  hipDeviceSynchronize();
  PruneRelease(old);
  return true;
}

// With HY4_INDEXER_PRUNE_TRACE, where a pass's time went: the conversions,
// the pre-scores, the candidates and the rest, by GPU events.
void PruneTraceTimes(hipEvent_t (&mark)[5]) {
  (void)hipEventRecord(mark[4]);
  if (hipDeviceSynchronize() != hipSuccess) return;
  float ms[4] = {};
  for (int e = 0; e < 4; ++e) {
    if (hipEventElapsedTime(&ms[e], mark[e], mark[e + 1]) != hipSuccess) return;
  }
  hipFuncAttributes attr{};
  std::uint32_t regs = 0, spill = 0;
  if (hipFuncGetAttributes(
          &attr, reinterpret_cast<const void*>(&prune_prescores_kernel)) ==
      hipSuccess) {
    regs = attr.numRegs;
    spill = static_cast<std::uint32_t>(attr.localSizeBytes);
  }
  std::fprintf(stderr,
               "[idx-prune-time] convert %.1f  pre-scores %.1f  candidates "
               "%.1f  exact+select %.1f ms  [pre-score kernel: %u vgprs, %u B "
               "spill]\n",
               ms[0], ms[1], ms[2], ms[3], regs, spill);
  for (hipEvent_t& event : mark) (void)hipEventDestroy(event);
}

// HY4_INDEXER_PRUNE_TRACE, or the file on a running server: the
// candidates of every pass and where its time went (one more wait at the
// end of each).
bool PruneTrace() {
  if (std::getenv("HY4_INDEXER_PRUNE_TRACE") != nullptr) return true;
  if (std::FILE* f = std::fopen("/tmp/hy4-indexer-prune-trace", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool PruneOff() {
  // HY4_NO_INDEXER_PRUNE=0 is not off: a test clears the switch that way.
  if (const char* value = std::getenv("HY4_NO_INDEXER_PRUNE")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-indexer-prune", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool PruneWmmaOff() {
  if (const char* value = std::getenv("HY4_NO_IDX_WMMA")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-idx-wmma", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step33PruneOccEnabled() {
  if (const char* value = std::getenv("HY4_NO_STEP33")) {
    if (value[0] != '\0' && std::strcmp(value, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step33", "r")) {
    std::fclose(f);
    return false;
  }
  if (const char* value = std::getenv("HY4_NO_STEP33_PRUNE_OCC")) {
    if (value[0] != '\0' && std::strcmp(value, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step33-prune-occ", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

bool Step43IdxMapFuseEnabled() {
  if (const char* value = std::getenv("HY4_NO_STEP43")) {
    if (value[0] != '\0' && std::strcmp(value, "0") != 0) return false;
  }
  if (const char* value = std::getenv("HY4_NO_STEP43_LONGCTX")) {
    if (value[0] != '\0' && std::strcmp(value, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step43", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step43-longctx", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

bool Step5bOff() {
  if (const char* value = std::getenv("HY4_NO_STEP5B")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step5b", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool IdxF16PoolOff() {
  if (Step5bOff()) return true;
  if (const char* value = std::getenv("HY4_NO_IDX_F16POOL")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-idx-f16pool", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool IdxExactQldsOff() {
  if (Step5bOff()) return true;
  if (const char* value = std::getenv("HY4_NO_IDX_EXACT_QLDS")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-idx-exact-qlds", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool IdxCompactFbOff() {
  if (Step5bOff()) return true;
  if (const char* value = std::getenv("HY4_NO_IDX_COMPACT_FB")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-idx-compact-fb", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step7IdxOff() {
  if (const char* value = std::getenv("HY4_NO_STEP7")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (const char* value = std::getenv("HY4_NO_STEP7_IDX")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step7", "r")) {
    std::fclose(f);
    return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step7-idx", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step13IdxOff() {
  if (const char* value = std::getenv("HY4_NO_STEP13")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (const char* value = std::getenv("HY4_NO_STEP13_IDX")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step13", "r")) {
    std::fclose(f);
    return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step13-idx", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step16IdxOff() {
  if (const char* value = std::getenv("HY4_NO_STEP16")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (const char* value = std::getenv("HY4_NO_STEP16_IDX")) {
    if (std::strcmp(value, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step16", "r")) {
    std::fclose(f);
    return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step16-idx", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

__global__ __launch_bounds__(256) void prune_norms_max_kernel(
    const float* __restrict__ norms, std::uint32_t pool_count,
    int* __restrict__ norms_max, unsigned int* __restrict__ out_of_range) {
  __shared__ float s_max[8];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t base = blockIdx.x * 1024u;
  float mx = 0.0F;
  bool oor = false;
#pragma unroll
  for (std::uint32_t u = 0; u < 4; ++u) {
    const std::uint32_t p = base + u * 256u + tid;
    if (p < pool_count) {
      const float n = norms[p];
      if (!(n >= 0.0F && n < __int_as_float(0x7f800000))) {
        oor = true;
      } else {
        mx = fmaxf(mx, n);
      }
    }
  }
  if (__ballot(oor) != 0ULL && lane == 0u) {
    atomicOr(out_of_range, 1u);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffffffffffULL, mx, off));
  }
  if (lane == 0u) s_max[warp] = mx;
  __syncthreads();
  if (tid == 0u) {
    float bm = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_max[w]);
    if (bm > 0.0F) atomicMax(norms_max, __float_as_int(bm));
  }
}

__global__ __launch_bounds__(256) void indexer_fill_pool_counts_kernel(
    std::uint32_t* __restrict__ out, std::uint32_t first_pos,
    std::uint32_t count, std::uint32_t pool_count, std::uint32_t kpool) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const std::uint32_t pos = first_pos + i;
  const std::uint32_t np = (pos + 1u) / kpool;
  out[i] = np < pool_count ? np : pool_count;
}

__global__ __launch_bounds__(256) void indexer_sync_pool_f16_kernel(
    const float* __restrict__ pool, std::uint32_t first, std::uint32_t end,
    __half* __restrict__ k16, float* __restrict__ norms) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t p = first + blockIdx.x * 8u + warp;
  if (p >= end) return;
  const float4 v = *reinterpret_cast<const float4*>(
      pool + static_cast<std::uint64_t>(p) * kPruneWidth + lane * 4u);
  const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                        __floats2half2_rn(v.z, v.w)};
  const bool oor = !(fabsf(v.x) <= 65504.0F && fabsf(v.y) <= 65504.0F &&
                     fabsf(v.z) <= 65504.0F && fabsf(v.w) <= 65504.0F);
  const bool wave_oor = __ballot(oor) != 0ULL;
  *reinterpret_cast<uint2*>(k16 + static_cast<std::uint64_t>(p) * kPruneWidth +
                            lane * 4u) = *reinterpret_cast<const uint2*>(h);
  float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
  }
  if (lane == 0u) {
    norms[p] = wave_oor ? __int_as_float(0x7f800000)
                        : sqrtf(sq) * (1.0F + 9.5367432e-7F);
  }
}

__global__ __launch_bounds__(256) void indexer_store_chunk_multi_kernel(
    const float* __restrict__ iv, const float* __restrict__ ig,
    const Hy4IdxPrepMultiMeta* __restrict__ meta, std::uint32_t width,
    std::uint32_t ring_rows) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t rows = meta->run_rows[r];
  const std::uint32_t total = rows * width;
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint32_t begin = meta->run_begin[r];
  const std::uint32_t pos0 = meta->run_pos0[r];
  const std::uint32_t t = i / width;
  const std::uint32_t d = i % width;
  const std::uint32_t row = ring_rows ? (pos0 + t) % ring_rows : (pos0 + t);
  const std::size_t src_idx = static_cast<std::size_t>(begin + t) * width + d;
  meta->dst_iv[r][static_cast<std::size_t>(row) * width + d] = iv[src_idx];
  meta->dst_ig[r][static_cast<std::size_t>(row) * width + d] = ig[src_idx];
}

__global__ __launch_bounds__(256) void indexer_pool_batch_multi_kernel(
    const float* __restrict__ ape, const float* __restrict__ norm_weight,
    const Hy4IdxPrepMultiMeta* __restrict__ meta, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, float theta_base, float eps,
    std::uint32_t ring_rows) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t p = blockIdx.x;
  if (p >= meta->run_pools[r]) return;
  const std::uint32_t group_start = meta->run_first_group[r] + p * kpool;
  const std::size_t rows =
      static_cast<std::size_t>(
          ring_rows ? group_start % ring_rows : group_start) *
      width;
  float* pool_out = meta->pool_out[r] + static_cast<std::size_t>(p) * width;
  IndexerPool(meta->dst_iv[r] + rows, meta->dst_ig[r] + rows, ape, norm_weight,
              pool_out, group_start, kpool, width, rot, theta_base, eps);
  if (meta->pool_f16_out[r] != nullptr && meta->pool_norm_out[r] != nullptr &&
      width == kPruneWidth) {
    __syncthreads();
    if (threadIdx.x < 32u) {
      const std::uint32_t lane = threadIdx.x;
      const float4 v = *reinterpret_cast<const float4*>(pool_out + lane * 4u);
      const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                            __floats2half2_rn(v.z, v.w)};
      __half* dst16 = static_cast<__half*>(meta->pool_f16_out[r]) +
                      static_cast<std::size_t>(p) * kPruneWidth + lane * 4u;
      *reinterpret_cast<uint2*>(dst16) = *reinterpret_cast<const uint2*>(h);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
      }
      if (lane == 0u) {
        meta->pool_norm_out[r][p] = sqrtf(sq) * (1.0F + 9.5367432e-7F);
      }
    }
  }
}

__global__ __launch_bounds__(256) void rope_tail_tokens_multi_kernel(
    float* __restrict__ x, const Hy4IdxPrepMultiMeta* __restrict__ meta,
    std::uint32_t heads, std::uint32_t width, std::uint32_t rot,
    float theta_base) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t rows = meta->run_rows[r];
  const std::uint32_t pairs = rot / 2u;
  const std::uint32_t total = rows * heads * pairs;
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::uint32_t p = idx % pairs;
  const std::uint32_t row = (idx / pairs) % heads;
  const std::uint32_t tok = idx / (pairs * heads);
  const std::uint32_t gtok = meta->run_begin[r] + tok;
  const std::uint32_t pos = meta->run_pos0[r] + tok;
  float* base =
      x + (static_cast<std::uint64_t>(gtok) * heads + row) * width +
      (width - rot);
  const float theta =
      static_cast<float>(pos) *
      powf(theta_base, -2.0F * static_cast<float>(p) / static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = base[2u * p];
  const float x1 = base[2u * p + 1u];
  base[2u * p] = x0 * c - x1 * s;
  base[2u * p + 1u] = x0 * s + x1 * c;
}

__global__ __launch_bounds__(256) void rope_tail_tokens_pos_kernel(
    float* __restrict__ x, const Hy4IdxTreeMeta* __restrict__ meta,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t width,
    std::uint32_t rot, float theta_base) {
  const std::uint32_t pairs = rot / 2u;
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * pairs;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t p = static_cast<std::uint32_t>(index % pairs);
  const std::uint32_t row =
      static_cast<std::uint32_t>((index / pairs) % heads);
  const std::uint32_t tok =
      static_cast<std::uint32_t>(index / (static_cast<std::uint64_t>(pairs) *
                                          heads));
  float* base = x +
                (static_cast<std::uint64_t>(tok) * heads + row) * width +
                (width - rot);
  const float theta =
      static_cast<float>(meta->rope_pos[tok]) *
      powf(theta_base, -2.0F * static_cast<float>(p) / static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = base[2u * p];
  const float x1 = base[2u * p + 1u];
  base[2u * p] = x0 * c - x1 * s;
  base[2u * p + 1u] = x0 * s + x1 * c;
}

__global__ __launch_bounds__(256) void indexer_tree_pool_kernel(
    const float* __restrict__ iv, const float* __restrict__ ig,
    const float* __restrict__ st_iv, const float* __restrict__ st_ig,
    const float* __restrict__ ape, const float* __restrict__ norm_weight,
    float* __restrict__ pool_out, void* __restrict__ pool_f16_out,
    float* __restrict__ pool_norm_out, const Hy4IdxTreeMeta* __restrict__ meta,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot,
    float theta_base, float eps) {
  const std::uint32_t p = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  __shared__ float s_iv[8u * 128u];
  __shared__ float s_ig[8u * 128u];
  if (tid < width) {
    for (std::uint32_t s = 0u; s < kpool; ++s) {
      const std::int32_t src = meta->pool_src_row[p * 8u + s];
      const std::size_t off =
          static_cast<std::size_t>(src >= 0 ? src : (-1 - src)) * width + tid;
      s_iv[s * width + tid] = src >= 0 ? iv[off] : st_iv[off];
      s_ig[s * width + tid] = src >= 0 ? ig[off] : st_ig[off];
    }
  }
  __syncthreads();
  __shared__ __align__(16) float s_pool[256];
  float* dst = pool_out + static_cast<std::size_t>(p) * width;
  const std::uint32_t group_start = meta->pool_group_start[p];
  IndexerPool(s_iv, s_ig, ape, norm_weight, s_pool, group_start, kpool, width,
              rot, theta_base, eps);
  __syncthreads();
  if (tid < width) dst[tid] = s_pool[tid];
  if (pool_f16_out != nullptr && pool_norm_out != nullptr &&
      width == kPruneWidth) {
    if (tid < 32u) {
      const std::uint32_t lane = tid;
      const float4 v = *reinterpret_cast<const float4*>(s_pool + lane * 4u);
      const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                            __floats2half2_rn(v.z, v.w)};
      const bool oor = !(fabsf(v.x) <= 65504.0F && fabsf(v.y) <= 65504.0F &&
                         fabsf(v.z) <= 65504.0F && fabsf(v.w) <= 65504.0F);
      const bool wave_oor = __ballot(oor) != 0ULL;
      __half* dst16 = static_cast<__half*>(pool_f16_out) +
                      static_cast<std::size_t>(p) * kPruneWidth + lane * 4u;
      *reinterpret_cast<uint2*>(dst16) = *reinterpret_cast<const uint2*>(h);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
      }
      if (lane == 0u) {
        pool_norm_out[p] = wave_oor ? __int_as_float(0x7f800000)
                                    : sqrtf(sq) * (1.0F + 9.5367432e-7F);
      }
    }
  }
}

__global__ __launch_bounds__(256) void mask_tree_prescores_kernel(
    __half* __restrict__ pre, const Hy4IdxTreeMeta* __restrict__ meta,
    std::uint32_t n_tokens, std::uint32_t old_pool_count,
    std::uint32_t n_tree_pools, std::uint32_t stride) {
  const std::uint32_t total = n_tokens * n_tree_pools;
  for (std::uint32_t i = threadIdx.x; i < total; i += 256u) {
    const std::uint32_t u = i / n_tree_pools;
    const std::uint32_t p = i % n_tree_pools;
    const std::uint32_t pool_idx = old_pool_count + p;
    if (pool_idx < meta->n_pool_t[u] &&
        ((meta->anc_pool_mask[u] >> p) & 1u) == 0u) {
      pre[static_cast<std::uint64_t>(u) * stride + pool_idx] =
          __ushort_as_half(0xfc00u);
    }
  }
}

__global__ __launch_bounds__(256) void mask_tree_cand_exact_kernel(
    const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count, float* __restrict__ exact,
    const Hy4IdxTreeMeta* __restrict__ meta, std::uint32_t old_pool_count,
    std::uint32_t n_tree_pools, std::uint32_t cand_stride) {
  const std::uint32_t u = blockIdx.x;
  const std::uint32_t cnt = cand_count[u];
  const std::uint32_t amask = meta->anc_pool_mask[u];
  const std::int32_t* clist = cand + static_cast<std::uint64_t>(u) * cand_stride;
  float* erow = exact + static_cast<std::uint64_t>(u) * cand_stride;
  for (std::uint32_t c = threadIdx.x; c < cnt; c += 256u) {
    const std::int32_t pidx = clist[c];
    if (pidx >= static_cast<std::int32_t>(old_pool_count) &&
        pidx < static_cast<std::int32_t>(old_pool_count + n_tree_pools)) {
      const std::uint32_t p =
          static_cast<std::uint32_t>(pidx) - old_pool_count;
      if (((amask >> p) & 1u) == 0u) {
        erow[c] = -__int_as_float(0x7f800000);
      }
    }
  }
}

__global__ __launch_bounds__(256) void mask_tree_scores_f32_kernel(
    float* __restrict__ scores, const Hy4IdxTreeMeta* __restrict__ meta,
    const std::uint32_t* __restrict__ active_n_pool, std::uint32_t n_tokens,
    std::uint32_t old_pool_count, std::uint32_t n_tree_pools,
    std::uint32_t stride) {
  const std::uint32_t total = n_tokens * n_tree_pools;
  for (std::uint32_t i = threadIdx.x; i < total; i += 256u) {
    const std::uint32_t u = i / n_tree_pools;
    const std::uint32_t p = i % n_tree_pools;
    const std::uint32_t pool_idx = old_pool_count + p;
    if (pool_idx < active_n_pool[u] &&
        ((meta->anc_pool_mask[u] >> p) & 1u) == 0u) {
      scores[static_cast<std::uint64_t>(u) * stride + pool_idx] =
          -__int_as_float(0x7f800000);
    }
  }
}

__global__ __launch_bounds__(256) void indexer_tree_cells_kernel(
    const std::int32_t* __restrict__ selected,
    const Hy4IdxTreeMeta* __restrict__ meta, std::uint32_t n_tokens,
    std::uint32_t old_pool_count, std::uint32_t max_pools,
    std::uint32_t stride, std::uint32_t kpool, std::uint32_t top_k,
    std::int32_t* __restrict__ cells) {
  const std::uint64_t total = static_cast<std::uint64_t>(n_tokens) * stride;
  const std::uint64_t index =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;
  const std::uint32_t u = static_cast<std::uint32_t>(index / stride);
  const std::uint32_t j = static_cast<std::uint32_t>(index % stride);
  const std::uint32_t pos = meta->tok_pos[u];
  std::int32_t* out = cells + static_cast<std::uint64_t>(u) * stride;
  if (pos < stride) {
    out[j] = -1;
    return;
  }
  const std::uint32_t n_real_pools = (pos + 1u) / kpool;
  const std::uint32_t n_top = std::min(n_real_pools, max_pools);
  const std::uint32_t selected_cells = n_top * kpool;
  const std::uint32_t group_cells = meta->open_tail_len[u];
  const std::uint32_t n_cells = std::min(selected_cells + group_cells, top_k);
  if (j < n_cells && j < selected_cells) {
    const std::int32_t pool =
        selected[static_cast<std::uint64_t>(u) * max_pools + j / kpool];
    const std::uint32_t s = j % kpool;
    if (pool < 0) {
      out[j] = -1;
    } else if (static_cast<std::uint32_t>(pool) < old_pool_count) {
      out[j] = pool * static_cast<std::int32_t>(kpool) +
               static_cast<std::int32_t>(s);
    } else {
      const std::uint32_t tp =
          static_cast<std::uint32_t>(pool) - old_pool_count;
      out[j] = meta->pool_kv_slots[tp * 8u + s];
    }
  } else if (j < n_cells) {
    out[j] = meta->open_tail_kv[u * 8u + (j - selected_cells)];
  } else {
    out[j] = -1;
  }
}

__global__ __launch_bounds__(128) void indexer_commit_tree_store_kernel(
    Hy4IdxTreeCommitMeta meta, std::uint32_t width, std::uint32_t start_pos,
    std::uint32_t ring_rows) {
  const std::uint32_t d = blockIdx.x;
  const std::uint32_t lay = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  if (tid >= width) return;
  const std::uint32_t u = meta.accepted_nodes[d];
  const std::uint32_t row = ring_rows ? (start_pos + d) % ring_rows
                                      : (start_pos + d);
  const std::size_t src_off = static_cast<std::size_t>(u) * width + tid;
  const std::size_t dst_off = static_cast<std::size_t>(row) * width + tid;
  meta.dst_iv[lay][dst_off] = meta.src_iv[lay][src_off];
  meta.dst_ig[lay][dst_off] = meta.src_ig[lay][src_off];
}

__global__ __launch_bounds__(256) void indexer_commit_tree_pool_kernel(
    Hy4IdxTreeCommitMeta meta, std::uint32_t first_group_start,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot, float eps,
    std::uint32_t ring_rows) {
  const std::uint32_t p = blockIdx.x;
  const std::uint32_t lay = blockIdx.y;
  const std::uint32_t group_start = first_group_start + p * kpool;
  const std::size_t rows =
      static_cast<std::size_t>(
          ring_rows ? group_start % ring_rows : group_start) *
      width;
  const std::int64_t shifted =
      static_cast<std::int64_t>(group_start) + meta.rope_delta;
  const std::uint32_t rope_group_start =
      shifted > 0 ? static_cast<std::uint32_t>(shifted) : 0u;
  __shared__ __align__(16) float s_pool[256];
  float* pool_out =
      meta.pool_out[lay] + static_cast<std::size_t>(p) * width;
  IndexerPool(meta.dst_iv[lay] + rows, meta.dst_ig[lay] + rows, meta.ape[lay],
              meta.norm_weight[lay], s_pool, rope_group_start, kpool, width,
              rot, meta.theta_base[lay], eps);
  __syncthreads();
  if (threadIdx.x < width) pool_out[threadIdx.x] = s_pool[threadIdx.x];
  if (meta.pool_f16_out[lay] != nullptr &&
      meta.pool_norm_out[lay] != nullptr && width == kPruneWidth) {
    if (threadIdx.x < 32u) {
      const std::uint32_t lane = threadIdx.x;
      const float4 v =
          *reinterpret_cast<const float4*>(s_pool + lane * 4u);
      const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                            __floats2half2_rn(v.z, v.w)};
      const bool oor = !(fabsf(v.x) <= 65504.0F && fabsf(v.y) <= 65504.0F &&
                         fabsf(v.z) <= 65504.0F && fabsf(v.w) <= 65504.0F);
      const bool wave_oor = __ballot(oor) != 0ULL;
      __half* dst16 = static_cast<__half*>(meta.pool_f16_out[lay]) +
                      static_cast<std::size_t>(p) * kPruneWidth + lane * 4u;
      *reinterpret_cast<uint2*>(dst16) = *reinterpret_cast<const uint2*>(h);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
      }
      if (lane == 0u) {
        meta.pool_norm_out[lay][p] =
            wave_oor ? __int_as_float(0x7f800000)
                     : sqrtf(sq) * (1.0F + 9.5367432e-7F);
      }
    }
  }
}

template <bool kMulti>
__global__ __launch_bounds__(128) void prune_thin_prescores_wmma_f16pool_kernel(
    const __half* __restrict__ q16, const unsigned short* __restrict__ signs,
    const __half* __restrict__ pool16_single,
    const float* __restrict__ norms_single, std::uint32_t pool_count_single,
    const std::uint32_t* __restrict__ n_pool_t,
    const Hy4IdxMultiMeta* __restrict__ meta, std::uint32_t stride,
    std::uint32_t n_tokens, float weight_scale,
    const float* __restrict__ bound, __half* __restrict__ pre,
    int* __restrict__ norms_max) {
  __shared__ __attribute__((aligned(16))) _Float16 s_k[kWmmaWarps][16][136];
  __shared__ float s_norm[kWmmaWarps][16];
  __shared__ float s_norm_max[kWmmaWarps];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t r = kMulti ? blockIdx.y : 0u;
  const std::uint32_t pool_count =
      kMulti ? meta->run_pool_count[r] : pool_count_single;
  const __half* pool16 =
      kMulti ? static_cast<const __half*>(meta->run_pools_f16[r])
             : pool16_single;
  const float* pnorms = kMulti ? meta->run_pool_norms[r] : norms_single;
  const std::uint32_t tok_begin = kMulti ? meta->run_begin[r] : 0u;
  const std::uint32_t tok_end = kMulti ? meta->run_end[r] : n_tokens;
  const std::uint32_t p0 =
      (blockIdx.x * kWmmaWarps + warp) * kWmmaPoolsPerWave;
  float wave_max = 0.0F;
  if (p0 < pool_count) {
    const std::uint32_t pools_here =
        std::min<std::uint32_t>(kWmmaPoolsPerWave, pool_count - p0);
    for (std::uint32_t u = 0; u < pools_here; u += 2u) {
      const std::uint32_t uu = u + half;
      uint4 v = uint4{0u, 0u, 0u, 0u};
      if (uu < pools_here) {
        v = *reinterpret_cast<const uint4*>(
            pool16 + static_cast<std::uint64_t>(p0 + uu) * kPruneWidth +
            sub * 8u);
      }
      *reinterpret_cast<uint4*>(&s_k[warp][uu][sub * 8u]) = v;
    }
    if (pools_here < kWmmaPoolsPerWave) {
      for (std::uint32_t u = (pools_here & ~1u); u < kWmmaPoolsPerWave;
           u += 2u) {
        const std::uint32_t uu = u + half;
        if (uu >= pools_here) {
          *reinterpret_cast<uint4*>(&s_k[warp][uu][sub * 8u]) =
              uint4{0u, 0u, 0u, 0u};
        }
      }
    }
    if (lane < kWmmaPoolsPerWave) {
      const float n = lane < pools_here ? pnorms[p0 + lane] : 0.0F;
      s_norm[warp][lane] = n;
      wave_max = n;
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      wave_max = fmaxf(wave_max, __shfl_xor_sync(0xffffffffffffffffULL,
                                                 wave_max, off));
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    std::uint32_t t = tok_begin;
    for (; t + 1u < tok_end; t += 2u) {
      const std::uint32_t np0 =
          kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
      const std::uint32_t np1 =
          kMulti ? meta->tok_n_pool[t + 1u] : n_pool_t[t + 1u];
      if (p0 >= np0 && p0 >= np1) continue;
      PruneAcc acc0{}, acc1{};
      const _Float16* qh0 = reinterpret_cast<const _Float16*>(
          q16 +
          (static_cast<std::uint64_t>(t) * kPruneHeads + sub) * kPruneWidth);
      const _Float16* qh1 = reinterpret_cast<const _Float16*>(
          q16 +
          (static_cast<std::uint64_t>(t + 1u) * kPruneHeads + sub) *
              kPruneWidth);
#pragma unroll 1
      for (std::uint32_t c = 0; c < kPruneWidth / kPruneDepth; ++c) {
        const PruneFrag b = PruneLoadFrag(&s_k[warp][sub][c * kPruneDepth]);
        acc0 = PruneWmma(PruneLoadFrag(qh0 + c * kPruneDepth), b, acc0);
        acc1 = PruneWmma(PruneLoadFrag(qh1 + c * kPruneDepth), b, acc1);
      }
      const unsigned short sb0 = signs[t];
      const unsigned short sb1 = signs[t + 1u];
      float term0 = 0.0F;
      float term1 = 0.0F;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint32_t h = 2u * e + half;
        term0 += fmaxf(acc0[e], 0.0F) * (((sb0 >> h) & 1u) ? -1.0F : 1.0F);
        term1 += fmaxf(acc1[e], 0.0F) * (((sb1 >> h) & 1u) ? -1.0F : 1.0F);
      }
      term0 += __shfl_xor_sync(0xffffffffffffffffULL, term0, 16);
      term1 += __shfl_xor_sync(0xffffffffffffffffULL, term1, 16);
      if (half == 0) {
        const float sn = s_norm[warp][sub];
        if (p0 + sub < np0) {
          pre[static_cast<std::uint64_t>(t) * stride + p0 + sub] =
              __float2half_rn(fmaf(bound[t], sn, term0 * weight_scale));
        }
        if (p0 + sub < np1) {
          pre[static_cast<std::uint64_t>(t + 1u) * stride + p0 + sub] =
              __float2half_rn(fmaf(bound[t + 1u], sn, term1 * weight_scale));
        }
      }
    }
    if (t < tok_end) {
      const std::uint32_t np = kMulti ? meta->tok_n_pool[t] : n_pool_t[t];
      if (p0 < np) {
        PruneAcc acc{};
        const _Float16* qh = reinterpret_cast<const _Float16*>(
            q16 +
            (static_cast<std::uint64_t>(t) * kPruneHeads + sub) * kPruneWidth);
#pragma unroll 1
        for (std::uint32_t c = 0; c < kPruneWidth / kPruneDepth; ++c) {
          acc = PruneWmma(PruneLoadFrag(qh + c * kPruneDepth),
                          PruneLoadFrag(&s_k[warp][sub][c * kPruneDepth]), acc);
        }
        const unsigned short sb = signs[t];
        float term = 0.0F;
#pragma unroll
        for (std::uint32_t e = 0; e < 8; ++e) {
          term += fmaxf(acc[e], 0.0F) *
                  (((sb >> (2u * e + half)) & 1u) ? -1.0F : 1.0F);
        }
        term += __shfl_xor_sync(0xffffffffffffffffULL, term, 16);
        if (half == 0 && p0 + sub < np) {
          pre[static_cast<std::uint64_t>(t) * stride + p0 + sub] =
              __float2half_rn(
                  fmaf(bound[t], s_norm[warp][sub], term * weight_scale));
        }
      }
    }
  }
  if (lane == 0) s_norm_max[warp] = wave_max;
  __syncthreads();
  if (tid == 0) {
    float bm = s_norm_max[0];
#pragma unroll
    for (std::uint32_t w = 1; w < kWmmaWarps; ++w) bm = fmaxf(bm, s_norm_max[w]);
    if (bm > 0.0F) atomicMax(&norms_max[r], __float_as_int(bm));
  }
}

template <bool kMulti>
__global__ __launch_bounds__(128) void prune_exact_qlds_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool, const Hy4IdxMultiMeta* __restrict__ meta,
    const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count, std::uint32_t cand_stride,
    float weight_scale, float* __restrict__ exact) {
  constexpr std::uint32_t kGroup = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t n_splits = gridDim.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t head = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t count = cand_count[t];
  const std::int32_t* list = cand + static_cast<std::uint64_t>(t) * cand_stride;
  float* out = exact + static_cast<std::uint64_t>(t) * cand_stride;

  __shared__ __attribute__((aligned(16))) float s_q[kPruneHeads][kPruneWidth + 4];
  __shared__ __attribute__((aligned(16)))
      floatv4 rows[4][2][kGroup][kPruneWidth / 4];

  const auto* q4_base = reinterpret_cast<const floatv4*>(
      iq + static_cast<std::uint64_t>(t) * kPruneHeads * kPruneWidth);
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    const std::uint32_t flat = tid + i * 128u;
    *reinterpret_cast<floatv4*>(&s_q[flat >> 5][(flat & 31u) * 4u]) =
        q4_base[flat];
  }
  __syncthreads();

  float w[kPruneHeads];
  {
    const float own =
        weights[static_cast<std::uint64_t>(t) * kPruneHeads + head];
#pragma unroll
    for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
      w[h] = __shfl_sync(0xffffffffffffffffULL, own, h, 16);
    }
  }
  const float* pool_ptr = kMulti ? meta->run_pools[meta->tok_run[t]] : pool;
  const auto* key4 = reinterpret_cast<const floatv4*>(pool_ptr);

  for (std::uint32_t j0 = (split * 8 + warp * 2 + half) * kGroup; j0 < count;
       j0 += n_splits * 8 * kGroup) {
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const std::uint32_t pidx =
          static_cast<std::uint32_t>(list[std::min(j0 + c, count - 1u)]);
#pragma unroll
      for (std::uint32_t k = 0; k < 2; ++k) {
        rows[warp][half][c][(lane & 15u) + k * 16] =
            key4[static_cast<std::uint64_t>(pidx) * (kPruneWidth / 4) +
                 (lane & 15u) + k * 16];
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float dot[kGroup] = {};
#pragma unroll 4
    for (std::uint32_t d = 0; d < kPruneWidth / 4; ++d) {
      const floatv4 qd =
          *reinterpret_cast<const floatv4*>(&s_q[head][d * 4u]);
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        const floatv4 k4 = rows[warp][half][c][d];
        dot[c] = ExactFma(qd.x, k4.x, dot[c]);
        dot[c] = ExactFma(qd.y, k4.y, dot[c]);
        dot[c] = ExactFma(qd.z, k4.z, dot[c]);
        dot[c] = ExactFma(qd.w, k4.w, dot[c]);
      }
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const float relu = ExactRelu(dot[c]);
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
        const float r = __shfl_sync(0xffffffffffffffffULL, relu, h, 16);
        sum = ExactFma(w[h], r, sum);
      }
      if (head == 0 && j0 + c < count) out[j0 + c] = ExactMul(sum, weight_scale);
    }
  }
  if (split == 0) {
    for (std::uint32_t j = count + tid; j < cand_stride; j += 128) {
      out[j] = -__int_as_float(0x7f800000);
    }
  }
}

template <bool kMulti>
__global__ __launch_bounds__(128, 4) void prune_exact_reg_kernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool, const Hy4IdxMultiMeta* __restrict__ meta,
    const std::int32_t* __restrict__ cand,
    const std::uint32_t* __restrict__ cand_count, std::uint32_t cand_stride,
    float weight_scale, float* __restrict__ exact) {
  constexpr std::uint32_t kGroup = 2;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t n_splits = gridDim.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t head = lane & 15u;
  const std::uint32_t half = lane >> 4;
  const std::uint32_t count = cand_count[t];
  const std::int32_t* list = cand + static_cast<std::uint64_t>(t) * cand_stride;
  float* out = exact + static_cast<std::uint64_t>(t) * cand_stride;

  const auto* q4 = reinterpret_cast<const floatv4*>(
      iq + (static_cast<std::uint64_t>(t) * kPruneHeads + head) * kPruneWidth);
  floatv4 q[32];
#pragma unroll
  for (std::uint32_t d = 0; d < 32u; ++d) q[d] = q4[d];
  const float own_w =
      weights[static_cast<std::uint64_t>(t) * kPruneHeads + head];

  __shared__ __attribute__((aligned(16))) floatv4 rows[4][2][kGroup][16];
  const float* pool_ptr = kMulti ? meta->run_pools[meta->tok_run[t]] : pool;
  const auto* key4 = reinterpret_cast<const floatv4*>(pool_ptr);

  const std::uint32_t j_start = (split * 8 + warp * 2 + half) * kGroup;
  const std::uint32_t j_step = n_splits * 8 * kGroup;
  floatv4 next_lo[kGroup];
  if (j_start < count) {
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const std::uint32_t pidx =
          static_cast<std::uint32_t>(list[std::min(j_start + c, count - 1u)]);
      next_lo[c] = key4[static_cast<std::uint64_t>(pidx) * 32u + head];
    }
  }

  for (std::uint32_t j0 = j_start; j0 < count; j0 += j_step) {
    floatv4 pf_hi[kGroup];
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const std::uint32_t pidx =
          static_cast<std::uint32_t>(list[std::min(j0 + c, count - 1u)]);
      rows[warp][half][c][head] = next_lo[c];
      pf_hi[c] = key4[static_cast<std::uint64_t>(pidx) * 32u + 16u + head];
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    float dot[kGroup] = {};
#pragma unroll
    for (std::uint32_t d = 0; d < 16u; ++d) {
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        const floatv4 k4 = rows[warp][half][c][d];
        dot[c] = ExactFma(q[d].x, k4.x, dot[c]);
        dot[c] = ExactFma(q[d].y, k4.y, dot[c]);
        dot[c] = ExactFma(q[d].z, k4.z, dot[c]);
        dot[c] = ExactFma(q[d].w, k4.w, dot[c]);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    const std::uint32_t j_next = j0 + j_step;
    if (j_next < count) {
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        const std::uint32_t pidx_n =
            static_cast<std::uint32_t>(list[std::min(j_next + c, count - 1u)]);
        next_lo[c] = key4[static_cast<std::uint64_t>(pidx_n) * 32u + head];
      }
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      rows[warp][half][c][head] = pf_hi[c];
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (std::uint32_t d = 0; d < 16u; ++d) {
#pragma unroll
      for (std::uint32_t c = 0; c < kGroup; ++c) {
        const floatv4 k4 = rows[warp][half][c][d];
        dot[c] = ExactFma(q[16u + d].x, k4.x, dot[c]);
        dot[c] = ExactFma(q[16u + d].y, k4.y, dot[c]);
        dot[c] = ExactFma(q[16u + d].z, k4.z, dot[c]);
        dot[c] = ExactFma(q[16u + d].w, k4.w, dot[c]);
      }
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (std::uint32_t c = 0; c < kGroup; ++c) {
      const float relu = ExactRelu(dot[c]);
      float sum = 0.0F;
#pragma unroll
      for (std::uint32_t h = 0; h < kPruneHeads; ++h) {
        const float wh = __shfl_sync(0xffffffffffffffffULL, own_w, h, 16);
        const float r = __shfl_sync(0xffffffffffffffffULL, relu, h, 16);
        sum = ExactFma(wh, r, sum);
      }
      if (head == 0 && j0 + c < count) out[j0 + c] = ExactMul(sum, weight_scale);
    }
  }
  if (split == 0) {
    for (std::uint32_t j = count + tid; j < cand_stride; j += 128) {
      out[j] = -__int_as_float(0x7f800000);
    }
  }
}

int SelectBatchImpl(
    const float* iq, const float* weights, const float* pool_cache,
    const __half* pool_f16, const float* pool_norm,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells,
    const Hy4IdxTreeMeta* d_tree_meta = nullptr,
    std::uint32_t tree_old_pools = 0u, std::uint32_t tree_n_pools = 0u) {
  if (iq == nullptr || weights == nullptr || pool_cache == nullptr ||
      n_pool_t == nullptr || scores == nullptr || selected == nullptr ||
      n_tokens == 0 || pool_stride == 0 || heads == 0 || width == 0 ||
      max_pools == 0 || top_k == 0 || kpool == 0 ||
      (cells != nullptr && cell_stride == 0)) {
    return 0;
  }
  const std::uint32_t total_pools =
      d_tree_meta != nullptr ? (tree_old_pools + tree_n_pools) : pool_stride;
  if (total_pools == 0 || total_pools > pool_stride) return 0;
  const std::uint32_t threads = heads <= 16 ? 512u : 1024u;
  const bool thin = n_tokens <= kPruneThinTokens;
  const std::uint32_t min_tokens_cfg =
      Step7IdxOff() ? kPruneMinTokens : 128u;
  const std::uint32_t min_pools_cfg =
      Step7IdxOff() ? kPruneMinPools : 1536u;
  if (!PruneOff() && heads == kPruneHeads && width == kPruneWidth &&
      n_tokens >= (thin ? 1u : min_tokens_cfg) &&
      pool_stride >= (thin ? kPruneThinMinPools : min_pools_cfg) &&
      PruneReserve(n_tokens, pool_stride)) {
    const bool trace = PruneTrace();
    static bool reported = false;
    if (!reported) {
      reported = true;
      std::uint32_t pools[2] = {};
      (void)hipMemcpy(pools, n_pool_t, sizeof(pools), hipMemcpyDeviceToHost);
      (void)hipMemcpy(pools + 1, n_pool_t + (n_tokens - 1), sizeof(pools[1]),
                      hipMemcpyDeviceToHost);
      std::fprintf(stderr,
                   "[idx-prune] first pass: tokens %u, pool stride %u, pools "
                   "%u..%u, max_pools %u, top_k %u, kpool %u, scale %g, "
                   "thin %d\n",
                   n_tokens, pool_stride, pools[0], pools[1], max_pools, top_k,
                   kpool, static_cast<double>(weight_scale),
                   thin ? 1 : 0);
    }
    hipEvent_t mark[5] = {};
    if (trace) {
      for (hipEvent_t& event : mark) (void)hipEventCreate(&event);
      (void)hipEventRecord(mark[0]);
    }
    if (trace || Step16IdxOff()) {
      (void)hipMemsetAsync(g_prune.norms_max, 0, sizeof(int), nullptr);
      (void)hipMemsetAsync(g_prune.overflow, 0, sizeof(unsigned int), nullptr);
    }
    const bool use_ext_f16 =
        !thin && !IdxF16PoolOff() && !Step7IdxOff() && pool_f16 != nullptr &&
        pool_norm != nullptr;
    const __half* k16_use = use_ext_f16 ? pool_f16 : g_prune.k16;
    const float* norms_use = use_ext_f16 ? pool_norm : g_prune.norms;
    if (!thin) {
      if (use_ext_f16) {
        prune_norms_max_kernel<<<(total_pools + 1023u) / 1024u, 256>>>(
            pool_norm, total_pools, g_prune.norms_max, g_prune.overflow);
      } else {
        prune_pools_kernel<<<(total_pools + 7) / 8, kPruneThreads>>>(
            pool_cache, total_pools, g_prune.k16, g_prune.norms,
            g_prune.norms_max, g_prune.overflow);
      }
    }
    prune_queries_kernel<false><<<n_tokens, kPruneThreads>>>(
        iq, weights, nullptr, g_prune.q16, g_prune.bound, g_prune.bound_abs,
        g_prune.signs, weight_scale, g_prune.overflow);
    if (trace) (void)hipEventRecord(mark[1]);
    if (thin) {
      if (!PruneWmmaOff()) {
        if (!IdxF16PoolOff() && pool_f16 != nullptr && pool_norm != nullptr) {
          prune_thin_prescores_wmma_f16pool_kernel<false>
              <<<(total_pools + 63u) / 64u, 128>>>(
                  g_prune.q16, g_prune.signs, pool_f16, pool_norm, total_pools,
                  n_pool_t, nullptr, pool_stride, n_tokens, weight_scale,
                  g_prune.bound, reinterpret_cast<__half*>(scores),
                  g_prune.norms_max);
        } else {
          prune_thin_prescores_wmma_kernel<false>
              <<<(total_pools + 63u) / 64u, 128>>>(
                  g_prune.q16, g_prune.signs, pool_cache, total_pools, n_pool_t,
                  nullptr, pool_stride, n_tokens, weight_scale, g_prune.bound,
                  reinterpret_cast<__half*>(scores), g_prune.norms,
                  g_prune.norms_max);
        }
      } else {
        prune_thin_prescores_kernel<false><<<
            (total_pools + 8 * kThinPoolsPerWave - 1) /
                (8 * kThinPoolsPerWave),
            256>>>(
            g_prune.q16, g_prune.signs, pool_cache, total_pools, n_pool_t,
            nullptr, pool_stride, n_tokens, weight_scale, g_prune.bound,
            reinterpret_cast<__half*>(scores), g_prune.norms,
            g_prune.norms_max);
      }
    } else {
      prune_prescores_kernel<<<dim3((n_tokens + kPruneTokens - 1) / kPruneTokens,
                                    (total_pools + kPrunePools - 1) /
                                        kPrunePools),
                               kPruneScoreThreads>>>(
          g_prune.q16, g_prune.signs, k16_use, n_pool_t, pool_stride,
          weight_scale, n_tokens, g_prune.bound, norms_use,
          reinterpret_cast<__half*>(scores));
    }
    if (d_tree_meta != nullptr && tree_n_pools > 0u) {
      mask_tree_prescores_kernel<<<1, 256>>>(
          reinterpret_cast<__half*>(scores), d_tree_meta, n_tokens,
          tree_old_pools, tree_n_pools, pool_stride);
    }
    if (std::getenv("HY4_INDEXER_PRUNE_STOPAFTER") != nullptr) {
      (void)hipDeviceSynchronize();
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
    if (trace) (void)hipEventRecord(mark[2]);
    prune_candidates_kernel<false><<<n_tokens, kPruneCandidateThreads>>>(
        reinterpret_cast<const __half*>(scores), n_pool_t, nullptr, pool_stride,
        g_prune.bound, g_prune.bound_abs, g_prune.norms_max, max_pools,
        g_prune.cand, g_prune.exact, kPruneCandidates, g_prune.cand_count,
        g_prune.overflow);
    if (trace) (void)hipEventRecord(mark[3]);
    prune_fallback_counts_kernel<false><<<(n_tokens + 255) / 256, 256>>>(
        n_pool_t, nullptr, g_prune.overflow, n_tokens, g_prune.fallback);
    unsigned int overflow = 0;
    if (trace) {
      (void)hipMemcpy(&overflow, g_prune.overflow, sizeof(overflow),
                      hipMemcpyDeviceToHost);
      std::vector<std::uint32_t> counts(n_tokens);
      if (hipMemcpy(counts.data(), g_prune.cand_count,
                    counts.size() * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost) == hipSuccess) {
        std::uint64_t total = 0;
        std::uint32_t least = counts[0], most = 0;
        for (const std::uint32_t c : counts) {
          total += c;
          least = std::min(least, c);
          most = std::max(most, c);
        }
        std::fprintf(stderr,
                     "[idx-prune] tokens %u pools %u k %u: candidates least "
                     "%u mean %.0f most %u%s\n",
                     n_tokens, pool_stride, max_pools, least,
                     static_cast<double>(total) / n_tokens, most,
                     overflow ? " (OVERFLOW)" : "");
      }
    }
    if (trace && overflow != 0 &&
        std::getenv("HY4_INDEXER_PRUNE_NOFALLBACK") != nullptr) {
      (void)hipMemsetAsync(g_prune.norms_max, 0, sizeof(int), nullptr);
      (void)hipMemsetAsync(g_prune.overflow, 0, sizeof(unsigned int), nullptr);
      (void)hipDeviceSynchronize();
      return 1;
    }
    {
      if (!IdxExactQldsOff()) {
        if (!Step7IdxOff() &&
            (n_tokens >= 64u || (!Step13IdxOff() && !PruneWmmaOff()))) {
          const std::uint32_t reg_splits =
              n_tokens >= 64u ? 2u : (n_tokens <= 16u ? 8u : 4u);
          prune_exact_reg_kernel<false><<<dim3(n_tokens, reg_splits), 128>>>(
              iq, weights, pool_cache, nullptr, g_prune.cand,
              g_prune.cand_count, kPruneCandidates, weight_scale,
              g_prune.exact);
        } else {
          const std::uint32_t exact_splits =
              !PruneWmmaOff()
                  ? (n_tokens <= 16u ? 8u
                                     : (n_tokens >= 256u && !Step7IdxOff() ? 1u
                                                                           : 4u))
                  : 1u;
          const dim3 exact_grid(n_tokens, exact_splits);
          prune_exact_qlds_kernel<false><<<exact_grid, 128>>>(
              iq, weights, pool_cache, nullptr, g_prune.cand,
              g_prune.cand_count, kPruneCandidates, weight_scale,
              g_prune.exact);
        }
      } else if (thin) {
        prune_gather_kernel<<<dim3(kPruneCandidates, n_tokens),
                              kPruneWidth / 4>>>(
            pool_cache, g_prune.cand, g_prune.cand_count, kPruneCandidates,
            g_prune.compact);
        indexer_scores_rows_batch_kernel<false><<<
            dim3(kPruneCandidates / (16 * kIdxRowWarps), n_tokens),
            kIdxRowWarps * 32>>>(
            iq, weights, g_prune.compact, nullptr, g_prune.cand_count,
            kPruneCandidates, heads, weight_scale, g_prune.exact,
            static_cast<std::uint64_t>(kPruneCandidates) * kIdxRowWidth4);
      } else {
        const dim3 exact_grid =
            !PruneWmmaOff() ? dim3(n_tokens, n_tokens <= 16u ? 8u : 4u)
                            : dim3(n_tokens, 1u);
        if (Step33PruneOccEnabled()) {
          prune_exact_occ_kernel<false><<<exact_grid, 128>>>(
              iq, weights, pool_cache, nullptr, g_prune.cand,
              g_prune.cand_count, kPruneCandidates, weight_scale, g_prune.exact);
        } else {
          prune_exact_kernel<false><<<exact_grid, 128>>>(
              iq, weights, pool_cache, nullptr, g_prune.cand,
              g_prune.cand_count, kPruneCandidates, weight_scale, g_prune.exact);
        }
      }
      if (d_tree_meta != nullptr && tree_n_pools > 0u) {
        mask_tree_cand_exact_kernel<<<n_tokens, 256>>>(
            g_prune.cand, g_prune.cand_count, g_prune.exact, d_tree_meta,
            tree_old_pools, tree_n_pools, kPruneCandidates);
      }
      if (Step43IdxMapFuseEnabled()) {
        indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
            g_prune.exact, selected, g_prune.cand_count, kPruneCandidates,
            max_pools, nullptr, nullptr, 0u, g_prune.cand, kPruneCandidates);
      } else {
        indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
            g_prune.exact, selected, g_prune.cand_count, kPruneCandidates,
            max_pools);
        const std::uint64_t picks =
            static_cast<std::uint64_t>(n_tokens) * max_pools;
        prune_map_kernel<<<static_cast<unsigned>((picks + 255) / 256), 256>>>(
            selected, g_prune.cand, g_prune.cand_count, n_tokens,
            kPruneCandidates, max_pools);
      }
      const std::uint64_t cells_total =
          static_cast<std::uint64_t>(n_tokens) * cell_stride;
      if (thin) {
        const std::uint32_t row_blocks =
            std::min<std::uint32_t>((pool_stride + 16 * kIdxRowWarps - 1) /
                                        (16 * kIdxRowWarps),
                                    1024u);
        const std::uint32_t fb_row_blocks =
            !IdxCompactFbOff() ? std::min<std::uint32_t>(row_blocks, 4u)
                               : row_blocks;
        indexer_scores_rows_batch_kernel<false><<<
            dim3(fb_row_blocks, n_tokens), kIdxRowWarps * 32>>>(
            iq, weights, pool_cache, nullptr, g_prune.fallback, pool_stride,
            heads, weight_scale, scores);
      } else {
        indexer_scores_tiled_kernel<<<dim3((n_tokens + kIdxTokens - 1) / kIdxTokens,
                                           (pool_stride + kIdxPools - 1) /
                                               kIdxPools),
                                      kIdxThreads>>>(
            iq, weights, pool_cache, g_prune.fallback, pool_stride, heads,
            width, weight_scale, n_tokens, scores);
      }
      if (d_tree_meta != nullptr && tree_n_pools > 0u) {
        mask_tree_scores_f32_kernel<<<1, 256>>>(
            scores, d_tree_meta, g_prune.fallback, n_tokens, tree_old_pools,
            tree_n_pools, pool_stride);
      }
      indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
          scores, selected, g_prune.fallback, pool_stride, max_pools,
          g_prune.norms_max, g_prune.overflow, 1u);
      if (cells != nullptr) {
        if (d_tree_meta != nullptr) {
          indexer_tree_cells_kernel<<<
              static_cast<unsigned>((cells_total + 255) / 256), 256>>>(
              selected, d_tree_meta, n_tokens, tree_old_pools, max_pools,
              cell_stride, kpool, top_k, cells);
        } else {
          indexer_cells_batch_kernel<false><<<
              static_cast<unsigned>((cells_total + 255) / 256), 256>>>(
              selected, n_pool_t, nullptr, n_tokens, max_pools, cell_stride,
              kpool, start_pos, top_k, cells);
        }
      }
      if (trace) PruneTraceTimes(mark);
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
  }
  const char* tiled = std::getenv("HY4_INDEXER_TILED");
  const bool tiled_off = tiled != nullptr && std::strcmp(tiled, "0") == 0;
  const std::uint32_t tiles_x = (n_tokens + kIdxTokens - 1) / kIdxTokens;
  const std::uint32_t tiles_y = (pool_stride + kIdxPools - 1) / kIdxPools;
  const char* rows = std::getenv("HY4_INDEXER_ROWS");
  const bool rows_off = rows != nullptr && std::strcmp(rows, "0") == 0;
  if (!tiled_off && !rows_off && n_tokens <= kIdxRowMaxTokens &&
      heads <= kIdxRowHeads && width == kIdxRowWidth4 * 4) {
    const std::uint32_t row_blocks =
        std::min<std::uint32_t>((pool_stride + 16 * kIdxRowWarps - 1) /
                                    (16 * kIdxRowWarps),
                                1024u);
    indexer_scores_rows_batch_kernel<false><<<dim3(row_blocks, n_tokens),
                                              kIdxRowWarps * 32>>>(
        iq, weights, pool_cache, nullptr, n_pool_t, pool_stride, heads,
        weight_scale, scores);
  } else if (!tiled_off && width % kIdxDepth == 0 && tiles_y <= 65535u) {
    indexer_scores_tiled_kernel<<<dim3(tiles_x, tiles_y), kIdxThreads>>>(
        iq, weights, pool_cache, n_pool_t, pool_stride, heads, width,
        weight_scale, n_tokens, scores);
  } else {
    indexer_scores_batch_kernel<<<dim3(pool_stride, n_tokens), threads,
                                  heads * sizeof(float)>>>(
        iq, weights, pool_cache, n_pool_t, pool_stride, heads, width,
        weight_scale, scores);
  }
  if (d_tree_meta != nullptr && tree_n_pools > 0u) {
    mask_tree_scores_f32_kernel<<<1, 256>>>(
        scores, d_tree_meta, n_pool_t, n_tokens, tree_old_pools, tree_n_pools,
        pool_stride);
  }
  indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(scores, selected,
                                                       n_pool_t, pool_stride,
                                                       max_pools);
  if (cells != nullptr) {
    const std::uint64_t total =
        static_cast<std::uint64_t>(n_tokens) * cell_stride;
    if (d_tree_meta != nullptr) {
      indexer_tree_cells_kernel<<<
          static_cast<unsigned>((total + 255) / 256), 256>>>(
          selected, d_tree_meta, n_tokens, tree_old_pools, max_pools,
          cell_stride, kpool, top_k, cells);
    } else {
      indexer_cells_batch_kernel<false>
          <<<static_cast<unsigned>((total + 255) / 256), 256>>>(
              selected, n_pool_t, nullptr, n_tokens, max_pools, cell_stride,
              kpool, start_pos, top_k, cells);
    }
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

int SelectBatchMultiImpl(
    const float* iq, const float* weights, const Hy4IdxMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t n_tokens,
    std::uint32_t max_pool_count, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells, bool allow_f16pool) {
  if (iq == nullptr || weights == nullptr || meta == nullptr ||
      scores == nullptr || selected == nullptr || cells == nullptr ||
      n_runs == 0 || n_runs > kPruneMaxRuns || n_tokens == 0 ||
      n_tokens > kPruneMaxMultiTokens || max_pool_count == 0 ||
      pool_stride < max_pool_count || heads == 0 || width == 0 ||
      max_pools == 0 || top_k == 0 || kpool == 0 || cell_stride == 0) {
    return 0;
  }
  const std::uint64_t cells_total =
      static_cast<std::uint64_t>(n_tokens) * cell_stride;
  const std::uint32_t row_blocks =
      std::min<std::uint32_t>((max_pool_count + 16 * kIdxRowWarps - 1) /
                                  (16 * kIdxRowWarps),
                              1024u);
  if (!PruneOff() && heads == kPruneHeads && width == kPruneWidth &&
      max_pool_count >= kPruneThinMinPools &&
      PruneReserve(n_tokens, pool_stride)) {
    if (Step16IdxOff()) {
      (void)hipMemsetAsync(g_prune.norms_max, 0, n_runs * sizeof(int), nullptr);
      (void)hipMemsetAsync(g_prune.overflow, 0, n_runs * sizeof(unsigned int),
                           nullptr);
    }
    prune_queries_kernel<true><<<n_tokens, kPruneThreads>>>(
        iq, weights, meta, g_prune.q16, g_prune.bound, g_prune.bound_abs,
        g_prune.signs, weight_scale, g_prune.overflow);
    const bool wmma_thin = !PruneWmmaOff();
    const std::uint32_t prescore_x =
        wmma_thin ? (max_pool_count + 63u) / 64u
                  : (max_pool_count + 8 * kThinPoolsPerWave - 1) /
                        (8 * kThinPoolsPerWave);
    if (wmma_thin && allow_f16pool && !IdxF16PoolOff()) {
      prune_thin_prescores_wmma_f16pool_kernel<true>
          <<<dim3(prescore_x, n_runs), 128>>>(
              g_prune.q16, g_prune.signs, nullptr, nullptr, 0u, nullptr, meta,
              pool_stride, n_tokens, weight_scale, g_prune.bound,
              reinterpret_cast<__half*>(scores), g_prune.norms_max);
    } else if (wmma_thin) {
      prune_thin_prescores_wmma_kernel<true><<<dim3(prescore_x, n_runs), 128>>>(
          g_prune.q16, g_prune.signs, nullptr, 0, nullptr, meta, pool_stride,
          n_tokens, weight_scale, g_prune.bound,
          reinterpret_cast<__half*>(scores), nullptr, g_prune.norms_max);
    } else {
      prune_thin_prescores_kernel<true><<<dim3(prescore_x, n_runs), 256>>>(
          g_prune.q16, g_prune.signs, nullptr, 0, nullptr, meta, pool_stride,
          n_tokens, weight_scale, g_prune.bound,
          reinterpret_cast<__half*>(scores), nullptr, g_prune.norms_max);
    }
    prune_candidates_kernel<true><<<n_tokens, kPruneCandidateThreads>>>(
        reinterpret_cast<const __half*>(scores), nullptr, meta, pool_stride,
        g_prune.bound, g_prune.bound_abs, g_prune.norms_max, max_pools,
        g_prune.cand, g_prune.exact, kPruneCandidates, g_prune.cand_count,
        g_prune.overflow);
    prune_fallback_counts_kernel<true><<<(n_tokens + 255) / 256, 256>>>(
        nullptr, meta, g_prune.overflow, n_tokens, g_prune.fallback);
    const dim3 exact_grid =
        wmma_thin ? dim3(n_tokens, n_tokens <= 16u ? 8u : 4u)
                  : dim3(n_tokens, 1u);
    if (!IdxExactQldsOff()) {
      if (!Step7IdxOff() && !Step13IdxOff() && wmma_thin) {
        prune_exact_reg_kernel<true><<<exact_grid, 128>>>(
            iq, weights, nullptr, meta, g_prune.cand, g_prune.cand_count,
            kPruneCandidates, weight_scale, g_prune.exact);
      } else {
        prune_exact_qlds_kernel<true><<<exact_grid, 128>>>(
            iq, weights, nullptr, meta, g_prune.cand, g_prune.cand_count,
            kPruneCandidates, weight_scale, g_prune.exact);
      }
    } else if (Step33PruneOccEnabled()) {
      prune_exact_occ_kernel<true><<<exact_grid, 128>>>(
          iq, weights, nullptr, meta, g_prune.cand, g_prune.cand_count,
          kPruneCandidates, weight_scale, g_prune.exact);
    } else {
      prune_exact_kernel<true><<<exact_grid, 128>>>(
          iq, weights, nullptr, meta, g_prune.cand, g_prune.cand_count,
          kPruneCandidates, weight_scale, g_prune.exact);
    }
    if (Step43IdxMapFuseEnabled()) {
      indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
          g_prune.exact, selected, g_prune.cand_count, kPruneCandidates,
          max_pools, nullptr, nullptr, 0u, g_prune.cand, kPruneCandidates);
    } else {
      indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
          g_prune.exact, selected, g_prune.cand_count, kPruneCandidates,
          max_pools);
      const std::uint64_t picks =
          static_cast<std::uint64_t>(n_tokens) * max_pools;
      prune_map_kernel<<<static_cast<unsigned>((picks + 255) / 256), 256>>>(
          selected, g_prune.cand, g_prune.cand_count, n_tokens,
          kPruneCandidates, max_pools);
    }
    const std::uint32_t fb_row_blocks =
        !IdxCompactFbOff() ? std::min<std::uint32_t>(row_blocks, 4u)
                           : row_blocks;
    indexer_scores_rows_batch_kernel<true><<<dim3(fb_row_blocks, n_tokens),
                                             kIdxRowWarps * 32>>>(
        iq, weights, nullptr, meta, g_prune.fallback, pool_stride, heads,
        weight_scale, scores);
    indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
        scores, selected, g_prune.fallback, pool_stride, max_pools,
        g_prune.norms_max, g_prune.overflow, n_runs);
    indexer_cells_batch_kernel<true><<<
        static_cast<unsigned>((cells_total + 255) / 256), 256>>>(
        selected, nullptr, meta, n_tokens, max_pools, cell_stride, kpool, 0,
        top_k, cells);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  if (heads > kIdxRowHeads || width != kIdxRowWidth4 * 4) {
    return 0;
  }
  indexer_scores_rows_batch_kernel<true><<<dim3(row_blocks, n_tokens),
                                           kIdxRowWarps * 32>>>(
      iq, weights, nullptr, meta, meta->tok_n_pool, pool_stride, heads,
      weight_scale, scores);
  indexer_topk_batch_kernel<<<n_tokens, kTopThreads>>>(
      scores, selected, meta->tok_n_pool, pool_stride, max_pools);
  indexer_cells_batch_kernel<true><<<
      static_cast<unsigned>((cells_total + 255) / 256), 256>>>(
      selected, nullptr, meta, n_tokens, max_pools, cell_stride, kpool, 0,
      top_k, cells);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

}  // namespace

// The pruned path's buffers of its last run, for a test: the candidates,
// their counts and their exact scores, and the room a token has.
extern "C" void hy4_indexer_prune_debug(const std::int32_t** cand,
                                        const std::uint32_t** count,
                                        const float** exact,
                                        std::uint32_t* room) {
  if (cand != nullptr) *cand = g_prune.cand;
  if (count != nullptr) *count = g_prune.cand_count;
  if (exact != nullptr) *exact = g_prune.exact;
  if (room != nullptr) *room = kPruneCandidates;
}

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

extern "C" int hy4_indexer_sync_pool_f16(const float* pool, void* pool_f16,
                                         float* pool_norm, std::uint32_t first,
                                         std::uint32_t count,
                                         std::uint32_t width) {
  if (pool == nullptr || pool_f16 == nullptr || pool_norm == nullptr ||
      width != kPruneWidth) {
    return 0;
  }
  if (first >= count) return 1;
  const std::uint32_t todo = count - first;
  indexer_sync_pool_f16_kernel<<<(todo + 7u) / 8u, 256>>>(
      pool, first, count, static_cast<__half*>(pool_f16), pool_norm);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_fill_pool_counts(std::uint32_t* out,
                                            std::uint32_t first_pos,
                                            std::uint32_t count,
                                            std::uint32_t pool_count,
                                            std::uint32_t kpool) {
  if (out == nullptr || count == 0u || kpool == 0u) return 0;
  indexer_fill_pool_counts_kernel<<<(count + 255u) / 256u, 256>>>(
      out, first_pos, count, pool_count, kpool);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_expand_cells(const std::int32_t* selected,
                                        const std::uint32_t* n_pool_t,
                                        std::uint32_t n_tokens,
                                        std::uint32_t max_pools,
                                        std::uint32_t cell_stride,
                                        std::uint32_t kpool,
                                        std::uint32_t start_pos,
                                        std::uint32_t top_k,
                                        std::int32_t* cells) {
  if (selected == nullptr || n_pool_t == nullptr || cells == nullptr ||
      n_tokens == 0u || max_pools == 0u || cell_stride == 0u || kpool == 0u ||
      top_k == 0u) {
    return 0;
  }
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * cell_stride;
  indexer_cells_batch_kernel<false>
      <<<static_cast<unsigned>((total + 255u) / 256u), 256>>>(
          selected, n_pool_t, nullptr, n_tokens, max_pools, cell_stride, kpool,
          start_pos, top_k, cells);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_prep_batch_multi(
    const float* iv, const float* ig, float* iq, const float* ape,
    const float* norm_weight, const Hy4IdxPrepMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t max_rows, std::uint32_t max_new_pools,
    std::uint32_t heads, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float theta_base, float eps, std::uint32_t ring_rows) {
  if (iv == nullptr || ig == nullptr || iq == nullptr || meta == nullptr ||
      n_runs == 0 || n_runs > kPruneMaxRuns || max_rows == 0 || heads == 0 ||
      kpool == 0 || kpool > 8 || width == 0 || width > 256 || rot == 0 ||
      rot % 2 != 0 || rot > width ||
      (ring_rows != 0 && ring_rows % kpool != 0) ||
      (max_new_pools > 0 && (ape == nullptr || norm_weight == nullptr))) {
    return 0;
  }
  const std::uint32_t store_x = (max_rows * width + 255u) / 256u;
  indexer_store_chunk_multi_kernel<<<dim3(store_x, n_runs), 256>>>(
      iv, ig, meta, width, ring_rows);
  if (max_new_pools > 0) {
    indexer_pool_batch_multi_kernel<<<dim3(max_new_pools, n_runs), 256>>>(
        ape, norm_weight, meta, kpool, width, rot, theta_base, eps, ring_rows);
  }
  const std::uint64_t rope_total =
      static_cast<std::uint64_t>(max_rows) * heads * (rot / 2u);
  const std::uint32_t rope_x =
      static_cast<std::uint32_t>((rope_total + 255u) / 256u);
  rope_tail_tokens_multi_kernel<<<dim3(rope_x, n_runs), 256>>>(
      iq, meta, heads, width, rot, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_select_batch(
    const float* iq, const float* weights, const float* pool_cache,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells) {
  return SelectBatchImpl(iq, weights, pool_cache, nullptr, nullptr, n_pool_t,
                         n_tokens, pool_stride, heads, width, weight_scale,
                         max_pools, top_k, kpool, start_pos, cell_stride,
                         scores, selected, cells);
}

extern "C" int hy4_indexer_select_batch_f16pool(
    const float* iq, const float* weights, const float* pool_cache,
    const void* pool_f16, const float* pool_norm,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells) {
  return SelectBatchImpl(
      iq, weights, pool_cache, static_cast<const __half*>(pool_f16), pool_norm,
      n_pool_t, n_tokens, pool_stride, heads, width, weight_scale, max_pools,
      top_k, kpool, start_pos, cell_stride, scores, selected, cells);
}

extern "C" int hy4_indexer_select_batch_multi(
    const float* iq, const float* weights, const Hy4IdxMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t n_tokens,
    std::uint32_t max_pool_count, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells) {
  return SelectBatchMultiImpl(iq, weights, meta, n_runs, n_tokens,
                              max_pool_count, pool_stride, heads, width,
                              weight_scale, max_pools, top_k, kpool,
                              cell_stride, scores, selected, cells, false);
}

extern "C" int hy4_indexer_select_batch_multi_f16pool(
    const float* iq, const float* weights, const Hy4IdxMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t n_tokens,
    std::uint32_t max_pool_count, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells) {
  return SelectBatchMultiImpl(iq, weights, meta, n_runs, n_tokens,
                              max_pool_count, pool_stride, heads, width,
                              weight_scale, max_pools, top_k, kpool,
                              cell_stride, scores, selected, cells, true);
}

extern "C" int hy4_indexer_tree_prep(
    const float* iv, const float* ig, float* iq, const float* ape,
    const float* norm_weight, const float* st_iv, const float* st_ig,
    float* pool_out, void* pool_f16_out, float* pool_norm_out,
    const Hy4IdxTreeMeta* meta, std::uint32_t n_tokens,
    std::uint32_t n_tree_pools, std::uint32_t old_pool_count,
    std::uint32_t heads, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float theta_base, float eps) {
  (void)old_pool_count;
  if (iv == nullptr || ig == nullptr || iq == nullptr || meta == nullptr ||
      n_tokens == 0 || n_tokens > 16u || heads == 0 || kpool == 0 ||
      kpool > 8u || width == 0 || width > 256u || rot == 0 || rot % 2 != 0 ||
      rot > width || n_tree_pools > 16u) {
    return 0;
  }
  const std::uint64_t rope_total =
      static_cast<std::uint64_t>(n_tokens) * heads * (rot / 2u);
  rope_tail_tokens_pos_kernel<<<
      static_cast<unsigned>((rope_total + 255u) / 256u), 256>>>(
      iq, meta, n_tokens, heads, width, rot, theta_base);
  if (n_tree_pools > 0u) {
    if (st_iv == nullptr || st_ig == nullptr || pool_out == nullptr ||
        ape == nullptr || norm_weight == nullptr || width > 128u) {
      return 0;
    }
    indexer_tree_pool_kernel<<<n_tree_pools, 256>>>(
        iv, ig, st_iv, st_ig, ape, norm_weight, pool_out, pool_f16_out,
        pool_norm_out, meta, kpool, width, rot, theta_base, eps);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_tree_select_f16pool(
    const float* iq, const float* weights, const float* pool_cache,
    const void* pool_f16, const float* pool_norm, const Hy4IdxTreeMeta* meta,
    std::uint32_t n_tokens, std::uint32_t old_pool_count,
    std::uint32_t n_tree_pools, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells) {
  if (meta == nullptr || n_tokens == 0 || n_tokens > 16u ||
      n_tree_pools > 16u) {
    return 0;
  }
  return SelectBatchImpl(
      iq, weights, pool_cache, static_cast<const __half*>(pool_f16), pool_norm,
      meta->n_pool_t, n_tokens, pool_stride, heads, width, weight_scale,
      max_pools, top_k, kpool, 0u, cell_stride, scores, selected, cells, meta,
      old_pool_count, n_tree_pools);
}

extern "C" int hy4_indexer_commit_tree(
    const Hy4IdxTreeCommitMeta* meta, std::uint32_t n_layers,
    std::uint32_t count, std::uint32_t start_pos,
    std::uint32_t first_group_start, std::uint32_t new_pools,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot, float eps,
    std::uint32_t ring_rows) {
  if (meta == nullptr || n_layers == 0 || n_layers > 32u || count == 0 ||
      count > 16u || width == 0 || width > 128u || kpool == 0 || kpool > 8u ||
      rot == 0 || rot % 2 != 0 || rot > width ||
      (ring_rows != 0 && ring_rows % kpool != 0)) {
    return 0;
  }
  const Hy4IdxTreeCommitMeta m = *meta;
  indexer_commit_tree_store_kernel<<<dim3(count, n_layers), 128>>>(
      m, width, start_pos, ring_rows);
  if (hipGetLastError() != hipSuccess) return 0;
  if (new_pools > 0u) {
    indexer_commit_tree_pool_kernel<<<dim3(new_pools, n_layers), 256>>>(
        m, first_group_start, kpool, width, rot, eps, ring_rows);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Registers, static shared memory and spill storage of the tiled scoring
// kernel, for tuning.
extern "C" int hy4_indexer_tiled_resources(std::uint32_t* regs,
                                           std::uint32_t* shared,
                                           std::uint32_t* local) {
  if (regs == nullptr || shared == nullptr || local == nullptr) return 0;
  hipFuncAttributes attr{};
  if (hipFuncGetAttributes(
          &attr, reinterpret_cast<const void*>(&indexer_scores_tiled_kernel)) !=
      hipSuccess) {
    return 0;
  }
  *regs = attr.numRegs;
  *shared = attr.sharedSizeBytes;
  *local = attr.localSizeBytes;
  return 1;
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

// hy4_indexer_pool for `pools` pools whose first group starts at
// `first_group_start`, in one launch.
extern "C" int hy4_indexer_pool_batch(
    const float* iv, const float* ig, const float* ape,
    const float* norm_weight, float* pool_out,
    std::uint32_t first_group_start, std::uint32_t pools,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot,
    float theta_base, float eps, std::uint32_t ring_rows) {
  if (iv == nullptr || ig == nullptr || ape == nullptr ||
      norm_weight == nullptr || pool_out == nullptr || pools == 0 ||
      kpool == 0 || kpool > 8 || width == 0 || width > 256 || rot == 0 ||
      rot % 2 != 0 || rot > width ||
      (ring_rows != 0 && ring_rows % kpool != 0)) {
    return 0;
  }
  indexer_pool_batch_kernel<<<pools, 256>>>(
      iv, ig, ape, norm_weight, pool_out, first_group_start, kpool, width,
      rot, theta_base, eps, ring_rows);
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
  // A lane carries at most a float4 of every head's query: beyond that the
  // pool keeps its own block.
  if (heads <= kRowMaxHeads && width % 4 == 0 && width <= 4 * 32) {
    const std::uint32_t blocks =
        std::min(kRowBlocks, (n_pool + kRowWarps - 1) / kRowWarps);
    indexer_scores_rows_kernel<<<blocks, kRowWarps * 32>>>(
        iq, weights, pool_cache, n_pool, heads, width, weight_scale, scores);
  } else {
    indexer_scores_kernel<<<n_pool, (heads <= 16 ? 512u : 1024u),
                            heads * sizeof(float)>>>(
        iq, weights, pool_cache, n_pool, heads, width, weight_scale, scores);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_topk(const float* scores, std::uint8_t* used,
                                std::int32_t* selected, std::uint32_t n_pool,
                                std::uint32_t k) {
  if (scores == nullptr || used == nullptr || selected == nullptr ||
      n_pool == 0 || k == 0 || k > n_pool) {
    return 0;
  }
  (void)used;
  indexer_topk_one_kernel<<<1, kTopThreads>>>(scores, selected, n_pool, k);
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
// A nonzero `ring_rows` keeps them in a ring, at their position modulo it.
__global__ void indexer_store_chunk_kernel(const float* __restrict__ iv,
                                           const float* __restrict__ ig,
                                           float* __restrict__ dst_iv,
                                           float* __restrict__ dst_ig,
                                           std::uint32_t total,
                                           std::uint32_t width,
                                           std::uint32_t pos0,
                                           std::uint32_t ring_rows) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const std::uint32_t t = i / width;
  const std::uint32_t d = i % width;
  const std::uint32_t row = ring_rows ? (pos0 + t) % ring_rows : pos0 + t;
  dst_iv[static_cast<std::uint64_t>(row) * width + d] = iv[i];
  dst_ig[static_cast<std::uint64_t>(row) * width + d] = ig[i];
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
                                       std::uint32_t pos0,
                                       std::uint32_t ring_rows) {
  if (iv == nullptr || ig == nullptr || dst_iv == nullptr || dst_ig == nullptr ||
      count == 0 || width == 0) {
    return 0;
  }
  const std::uint32_t total = count * width;
  indexer_store_chunk_kernel<<<(total + 255) / 256, 256>>>(
      iv, ig, dst_iv, dst_ig, total, width, pos0, ring_rows);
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

// Intra-block causal variant: every draft slot still sees the target's selected
// indexer cells, but only block rows 0..q are visible to draft slot q. Masked
// selected rows (-1) and future block rows become -1 cells; columns past
// n_sel + block are tail padding set to -1 so a uniform-stride mask build can
// read the whole row safely.
__global__ void dfly_cells_causal_kernel(
    const std::int32_t* __restrict__ selected, std::uint32_t n_sel,
    std::uint32_t block, std::int32_t* __restrict__ cells,
    std::uint32_t stride) {
  const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= block * stride) return;
  const std::uint32_t q = idx / stride;
  const std::uint32_t col = idx % stride;
  if (col < n_sel) {
    cells[idx] = (selected != nullptr && selected[col] < 0)
                     ? -1
                     : static_cast<std::int32_t>(col);
  } else if (col < n_sel + block) {
    cells[idx] = ((col - n_sel) <= q) ? static_cast<std::int32_t>(col) : -1;
  } else {
    cells[idx] = -1;
  }
}

extern "C" int hy4_dfly_cells_causal(const std::int32_t* selected,
                                     std::uint32_t n_sel, std::uint32_t block,
                                     std::int32_t* cells, std::uint32_t stride) {
  if (cells == nullptr || block == 0 || stride < n_sel + block) return 0;
  const std::uint32_t total = block * stride;
  const std::uint32_t threads = 256;
  dfly_cells_causal_kernel<<<(total + threads - 1) / threads, threads>>>(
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

namespace {

using gufo::models::hy4_flash::rocm::Hy4RopePos;

__global__ void rope_tail_tokens_mrope_kernel(
    float* x, std::uint32_t tokens, std::uint32_t heads, std::uint32_t width,
    std::uint32_t rot, std::uint32_t pos0, Hy4DeviceRope rope,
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
  const float theta =
      static_cast<float>(Hy4RopePos(rope, pos0 + token, p)) *
      powf(theta_base, -2.0F * static_cast<float>(p) / static_cast<float>(rot));
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float x0 = base[2 * p];
  const float x1 = base[2 * p + 1];
  base[2 * p] = x0 * c - x1 * s;
  base[2 * p + 1] = x0 * s + x1 * c;
}

__device__ void IndexerPoolMrope(const float* iv, const float* ig,
                                 const float* ape, const float* norm_weight,
                                 float* pool_out, std::uint32_t group_start,
                                 std::uint32_t kpool, std::uint32_t width,
                                 std::uint32_t rot, Hy4DeviceRope rope,
                                 float theta_base, float eps) {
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
    const float theta =
        static_cast<float>(Hy4RopePos(rope, group_start, d)) *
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

__global__ void indexer_pool_mrope_kernel(
    const float* iv, const float* ig, const float* ape, const float* norm_weight,
    float* pool_out, std::uint32_t group_start, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, Hy4DeviceRope rope,
    float theta_base, float eps) {
  IndexerPoolMrope(iv, ig, ape, norm_weight, pool_out, group_start, kpool,
                   width, rot, rope, theta_base, eps);
}

__global__ void indexer_pool_batch_mrope_kernel(
    const float* iv, const float* ig, const float* ape, const float* norm_weight,
    float* pool_out, std::uint32_t first_group_start, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, Hy4DeviceRope rope,
    float theta_base, float eps, std::uint32_t ring_rows) {
  const std::uint32_t group_start = first_group_start + blockIdx.x * kpool;
  const std::size_t rows =
      static_cast<std::size_t>(ring_rows ? group_start % ring_rows
                                         : group_start) *
      width;
  IndexerPoolMrope(iv + rows, ig + rows, ape, norm_weight,
                   pool_out + static_cast<std::size_t>(blockIdx.x) * width,
                   group_start, kpool, width, rot, rope, theta_base, eps);
}

__global__ __launch_bounds__(256) void indexer_kv_fused_q8_kernel(
    const float* __restrict__ ik_in, const float* __restrict__ k_norm_w,
    const std::uint8_t* __restrict__ w_val_q8,
    const std::uint8_t* __restrict__ w_gate_q8, float* __restrict__ iv_out,
    float* __restrict__ ig_out, float* __restrict__ tree_iv_out,
    float* __restrict__ tree_ig_out, std::uint32_t tokens, float rms_eps) {
  __shared__ float s_ik[16][128];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t t0 = blockIdx.y * 16u;
  const std::uint32_t rows_t = tokens - t0 < 16u ? tokens - t0 : 16u;

  const float4 wn = *reinterpret_cast<const float4*>(k_norm_w + lane * 4u);
  for (std::uint32_t r = wave; r < rows_t; r += 8u) {
    const float4 xv = *reinterpret_cast<const float4*>(
        ik_in + static_cast<std::size_t>(t0 + r) * 128u + lane * 4u);
    float sq = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
    }
    const float scale = rsqrtf(sq * (1.0f / 128.0f) + rms_eps);
    *reinterpret_cast<float4*>(&s_ik[r][lane * 4u]) =
        float4{xv.x * scale * wn.x, xv.y * scale * wn.y,
               xv.z * scale * wn.z, xv.w * scale * wn.w};
  }
  __syncthreads();

  const bool is_gate = (blockIdx.x >= 16u);
  const std::uint32_t out_row = (blockIdx.x & 15u) * 8u + wave;
  const std::uint8_t* row_ptr =
      (is_gate ? w_gate_q8 : w_val_q8) +
      static_cast<std::size_t>(out_row) * 136u;
  const std::uint32_t b = lane >> 3;
  const std::uint32_t sub = (lane & 7u) * 4u;
  std::uint16_t d_bits = 0;
  __builtin_memcpy(&d_bits, row_ptr + b * 34u, 2);
  const float d = __half2float(__ushort_as_half(d_bits));
  std::int8_t q[4];
  __builtin_memcpy(q, row_ptr + b * 34u + 2u + sub, 4);
  const float rw[4] = {d * q[0], d * q[1], d * q[2], d * q[3]};

  float* dst = is_gate ? ig_out : iv_out;
  float* tree_dst = is_gate ? tree_ig_out : tree_iv_out;
  for (std::uint32_t r = 0u; r < rows_t; ++r) {
    const float4 xv =
        *reinterpret_cast<const float4*>(&s_ik[r][b * 32u + sub]);
    float dot = rw[0] * xv.x + rw[1] * xv.y + rw[2] * xv.z + rw[3] * xv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_down_sync(0xffffffffffffffffULL, dot, off);
    }
    if (lane == 0u) {
      const std::size_t idx =
          static_cast<std::size_t>(t0 + r) * 128u + out_row;
      dst[idx] = dot;
      if (tree_dst != nullptr) tree_dst[idx] = dot;
    }
  }
}

}  // namespace

extern "C" int hy4_rope_tail_tokens_mrope(
    float* x, std::uint32_t tokens, std::uint32_t heads, std::uint32_t width,
    std::uint32_t rot, std::uint32_t pos0, Hy4DeviceRope rope,
    float theta_base) {
  if (x == nullptr || tokens == 0 || heads == 0 || width == 0 || rot == 0 ||
      rot % 2 != 0 || rot > width) {
    return 0;
  }
  const std::uint32_t threads = 128;
  const std::uint64_t total =
      static_cast<std::uint64_t>(tokens) * heads * (rot / 2);
  rope_tail_tokens_mrope_kernel<<<
      static_cast<unsigned>((total + threads - 1) / threads), threads>>>(
      x, tokens, heads, width, rot, pos0, rope, theta_base);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_pool_mrope(
    const float* iv, const float* ig, const float* ape, const float* norm_weight,
    float* pool_out, std::uint32_t group_start, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, Hy4DeviceRope rope,
    float theta_base, float eps) {
  if (iv == nullptr || ig == nullptr || ape == nullptr ||
      norm_weight == nullptr || pool_out == nullptr || kpool == 0 ||
      kpool > 8 || width == 0 || width > 256 || rot == 0 || rot % 2 != 0 ||
      rot > width) {
    return 0;
  }
  indexer_pool_mrope_kernel<<<1, 256>>>(iv, ig, ape, norm_weight, pool_out,
                                        group_start, kpool, width, rot, rope,
                                        theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_pool_batch_mrope(
    const float* iv, const float* ig, const float* ape, const float* norm_weight,
    float* pool_out, std::uint32_t first_group_start, std::uint32_t pools,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot,
    Hy4DeviceRope rope, float theta_base, float eps, std::uint32_t ring_rows) {
  if (iv == nullptr || ig == nullptr || ape == nullptr ||
      norm_weight == nullptr || pool_out == nullptr || pools == 0 ||
      kpool == 0 || kpool > 8 || width == 0 || width > 256 || rot == 0 ||
      rot % 2 != 0 || rot > width ||
      (ring_rows != 0 && ring_rows % kpool != 0)) {
    return 0;
  }
  indexer_pool_batch_mrope_kernel<<<pools, 256>>>(
      iv, ig, ape, norm_weight, pool_out, first_group_start, kpool, width, rot,
      rope, theta_base, eps, ring_rows);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_indexer_kv_fused_q8(
    const float* ik_in, const float* k_norm_w, const void* w_val_q8,
    const void* w_gate_q8, float* iv_out, float* ig_out, float* tree_iv_out,
    float* tree_ig_out, std::uint32_t tokens, std::uint32_t width,
    float rms_eps) {
  if (ik_in == nullptr || k_norm_w == nullptr || w_val_q8 == nullptr ||
      w_gate_q8 == nullptr || iv_out == nullptr || ig_out == nullptr ||
      tokens == 0u || width != 128u) {
    return 0;
  }
  const dim3 grid(32u, (tokens + 15u) / 16u);
  indexer_kv_fused_q8_kernel<<<grid, 256>>>(
      ik_in, k_norm_w, static_cast<const std::uint8_t*>(w_val_q8),
      static_cast<const std::uint8_t*>(w_gate_q8), iv_out, ig_out, tree_iv_out,
      tree_ig_out, tokens, rms_eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Step 29 Track 3: fused multi-session tree indexer commit.
//
// Hy4IdxTreeCommitBatchMeta is 11896 bytes of per-session/per-layer pointers,
// far beyond any kernel argument block, so the same lazy 8-slot pinned + device
// mirror ring used by the KV compaction carries it and each launch gets a
// single `const Hy4IdxTreeCommitBatchMeta*`. Both launches (store rows, build
// pools) are grid-3D over (slot, layer, session) and early-return per session,
// so a session with count == 0 / new_pools == 0 costs nothing.
// ---------------------------------------------------------------------------
namespace {

template <typename Meta>
struct BatchCommitMetaSlots {
  static constexpr std::uint32_t kSlots = 8;
  Meta* pinned[kSlots] = {};
  Meta* dev[kSlots] = {};
  std::uint32_t next = 0;
  bool ready = false;
  bool attempted = false;
};

template <typename Meta>
bool EnsureBatchCommitSlots(BatchCommitMetaSlots<Meta>* ring) {
  if (ring->ready) return true;
  if (ring->attempted) return false;
  ring->attempted = true;
  for (std::uint32_t i = 0; i < BatchCommitMetaSlots<Meta>::kSlots; ++i) {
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
const Meta* StageBatchCommitMeta(BatchCommitMetaSlots<Meta>* ring,
                                 const Meta* meta) {
  if (!EnsureBatchCommitSlots(ring)) return nullptr;
  const std::uint32_t slot = ring->next;
  ring->next = (slot + 1u) % BatchCommitMetaSlots<Meta>::kSlots;
  std::memcpy(ring->pinned[slot], meta, sizeof(Meta));
  if (hipMemcpyAsync(ring->dev[slot], ring->pinned[slot], sizeof(Meta),
                     hipMemcpyHostToDevice, nullptr) != hipSuccess) {
    return nullptr;
  }
  return ring->dev[slot];
}

static_assert(sizeof(Hy4IdxTreeCommitBatchMeta) > 1024u,
              "Hy4IdxTreeCommitBatchMeta must reach the kernel by pointer");

BatchCommitMetaSlots<Hy4IdxTreeCommitBatchMeta> g_idx_commit_batch;

// One block per (accept slot, layer, session): row (start_pos + d) of the
// session's ring receives the accepted node row, exactly as
// indexer_commit_tree_store_kernel does for a single session.
__global__ __launch_bounds__(128) void indexer_commit_tree_batch_store_kernel(
    const Hy4IdxTreeCommitBatchMeta* __restrict__ meta, std::uint32_t width,
    std::uint32_t ring_rows) {
  const std::uint32_t d = blockIdx.x;
  const std::uint32_t lay = blockIdx.y;
  const std::uint32_t s = blockIdx.z;
  const std::uint32_t tid = threadIdx.x;
  if (d >= meta->count[s]) return;
  if (tid >= width) return;
  const float* src_iv = meta->src_iv[s][lay];
  const float* src_ig = meta->src_ig[s][lay];
  float* dst_iv = meta->dst_iv[s][lay];
  float* dst_ig = meta->dst_ig[s][lay];
  if (src_iv == nullptr || src_ig == nullptr || dst_iv == nullptr ||
      dst_ig == nullptr) {
    return;
  }
  const std::uint32_t u = meta->accepted_nodes[s][d];
  const std::uint32_t start_pos = meta->start_pos[s];
  const std::uint32_t row = ring_rows ? (start_pos + d) % ring_rows
                                      : (start_pos + d);
  const std::size_t src_off = static_cast<std::size_t>(u) * width + tid;
  const std::size_t dst_off = static_cast<std::size_t>(row) * width + tid;
  dst_iv[dst_off] = src_iv[src_off];
  dst_ig[dst_off] = src_ig[src_off];
}

// One block per (new pool, layer, session): identical softmax + RMSNorm + RoPE
// pooling as indexer_commit_tree_pool_kernel, with the group start taken from
// the session's own first_group_start.
__global__ __launch_bounds__(256) void indexer_commit_tree_batch_pool_kernel(
    const Hy4IdxTreeCommitBatchMeta* __restrict__ meta, std::uint32_t kpool,
    std::uint32_t width, std::uint32_t rot, float eps,
    std::uint32_t ring_rows) {
  const std::uint32_t p = blockIdx.x;
  const std::uint32_t lay = blockIdx.y;
  const std::uint32_t s = blockIdx.z;
  if (p >= meta->new_pools[s]) return;
  // IndexerPool assumes a 256-thread block and a width <= 256.
  if (width > 256u) return;
  float* dst_iv = meta->dst_iv[s][lay];
  float* dst_ig = meta->dst_ig[s][lay];
  float* pool_out = meta->pool_out[s][lay];
  const float* ape = meta->ape[lay];
  const float* norm_weight = meta->norm_weight[lay];
  if (dst_iv == nullptr || dst_ig == nullptr || pool_out == nullptr ||
      ape == nullptr || norm_weight == nullptr) {
    return;
  }
  const std::uint32_t group_start = meta->first_group_start[s] + p * kpool;
  const std::size_t rows =
      static_cast<std::size_t>(
          ring_rows ? group_start % ring_rows : group_start) *
      width;
  const std::int64_t shifted =
      static_cast<std::int64_t>(group_start) + meta->rope_delta[s];
  const std::uint32_t rope_group_start =
      shifted > 0 ? static_cast<std::uint32_t>(shifted) : 0u;
  __shared__ __align__(16) float s_pool[256];
  IndexerPool(dst_iv + rows, dst_ig + rows, ape, norm_weight, s_pool,
              rope_group_start, kpool, width, rot, meta->theta_base[lay], eps);
  __syncthreads();
  if (threadIdx.x < width) {
    pool_out[static_cast<std::size_t>(p) * width + threadIdx.x] =
        s_pool[threadIdx.x];
  }
  void* pool_f16_out = meta->pool_f16_out[s][lay];
  float* pool_norm_out = meta->pool_norm_out[s][lay];
  if (pool_f16_out != nullptr && pool_norm_out != nullptr &&
      width == kPruneWidth) {
    if (threadIdx.x < 32u) {
      const std::uint32_t lane = threadIdx.x;
      const float4 v = *reinterpret_cast<const float4*>(s_pool + lane * 4u);
      const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                            __floats2half2_rn(v.z, v.w)};
      const bool oor = !(fabsf(v.x) <= 65504.0F && fabsf(v.y) <= 65504.0F &&
                         fabsf(v.z) <= 65504.0F && fabsf(v.w) <= 65504.0F);
      const bool wave_oor = __ballot(oor) != 0ULL;
      __half* dst16 = static_cast<__half*>(pool_f16_out) +
                      static_cast<std::size_t>(p) * kPruneWidth + lane * 4u;
      *reinterpret_cast<uint2*>(dst16) = *reinterpret_cast<const uint2*>(h);
      float sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffffffffffULL, sq, off);
      }
      if (lane == 0u) {
        pool_norm_out[p] = wave_oor ? __int_as_float(0x7f800000)
                                   : sqrtf(sq) * (1.0F + 9.5367432e-7F);
      }
    }
  }
}

}  // namespace

extern "C" int hy4_indexer_commit_tree_batch(
    const Hy4IdxTreeCommitBatchMeta* meta, std::uint32_t n_sessions,
    std::uint32_t n_layers, std::uint32_t max_count,
    std::uint32_t max_new_pools, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float eps, std::uint32_t ring_rows) {
  if (meta == nullptr || n_sessions == 0u ||
      n_sessions > Hy4IdxTreeCommitBatchMeta::kMaxSessions || n_layers == 0u ||
      n_layers > Hy4IdxTreeCommitBatchMeta::kMaxLayers || max_count == 0u ||
      max_count > 16u || max_new_pools > 16u || width == 0u || width > 128u ||
      kpool == 0u || kpool > 8u || rot == 0u || (rot % 2u) != 0u ||
      rot > width || (ring_rows != 0u && (ring_rows % kpool) != 0u)) {
    return 0;
  }
  for (std::uint32_t s = 0; s < n_sessions; ++s) {
    if (meta->count[s] > max_count) return 0;
    if (meta->new_pools[s] > max_new_pools) return 0;
  }
  const Hy4IdxTreeCommitBatchMeta* staged =
      StageBatchCommitMeta(&g_idx_commit_batch, meta);
  if (staged == nullptr) return 0;
  indexer_commit_tree_batch_store_kernel<<<dim3(max_count, n_layers, n_sessions),
                                           128>>>(staged, width, ring_rows);
  if (hipGetLastError() != hipSuccess) return 0;
  if (max_new_pools > 0u) {
    indexer_commit_tree_batch_pool_kernel<<<dim3(max_new_pools, n_layers,
                                                 n_sessions),
                                            256>>>(staged, kpool, width, rot,
                                                   eps, ring_rows);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
