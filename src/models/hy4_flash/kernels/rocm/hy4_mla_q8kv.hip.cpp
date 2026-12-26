// Q8 KV cache (672 B/row) for Hy4-Flash's MLA layers: store, tree
// compaction, DFly gather-dequantise, and the WMMA attention kernels.
//
// A row holds 512 group-quantised c_kv values plus the 64 exact FP16 RoPE
// keys, so only c_kv carries quantisation error:
//
//   struct alignas(16) Hy4Q8KvRow {      // 672 B = 42 x 16 B
//     std::int8_t qs[512];               // bytes   0..511: 16 groups of 32
//     __half scales[16];                 // bytes 512..543: maxabs/127 each
//     __half kpe[64];                    // bytes 544..671: exact FP16 RoPE
//   };
//
// Every section is 16-byte aligned, so a row is read and written as uint4
// vectors. Everything else - RMSNorm, RoPE theta, softmax, sinks, split-KV
// combine, tree ancestors, ring rows, out-half packing - is the FP16 path's
// arithmetic unchanged, so the only difference from the F16 kernels is the
// Q8_0 quantisation of c_kv.
#include "src/models/hy4_flash/kernels/rocm/hy4_mrope.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

using gufo::models::hy4_flash::rocm::Hy4RopePos;

using MlaHalf16 =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using MlaFloat8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr std::uint32_t kQ8Dk = 576;      // kv_width: 512 c_kv + 64 RoPE
constexpr std::uint32_t kQ8Dv = 512;      // v_width / kv_lora_rank
constexpr std::uint32_t kQ8Rot = 64;      // rotary_dim
constexpr std::uint32_t kQ8Groups = 16;   // 512 / 32
constexpr std::uint32_t kQ8RowVecs = 42;  // 672 / 16
constexpr std::uint32_t kQ8Tile = 16;     // keys per staged KV tile
constexpr std::uint32_t kQ8SplitD = 8;    // waves per head group
constexpr std::uint32_t kQ8KtPitch = kQ8Dk + 8;  // 584 halves, 16 B aligned
constexpr std::uint32_t kMaxQ8Splits = 16;

struct alignas(16) Hy4Q8KvRow {
  std::int8_t qs[kQ8Dv];
  __half scales[kQ8Groups];
  __half kpe[kQ8Rot];
};

static_assert(sizeof(Hy4Q8KvRow) == 672, "Hy4Q8KvRow must stay 672 bytes");
static_assert(sizeof(Hy4Q8KvRow) == kQ8RowVecs * 16u, "row is 42 uint4");
static_assert(offsetof(Hy4Q8KvRow, scales) == 512, "scales at 512");
static_assert(offsetof(Hy4Q8KvRow, kpe) == 544, "kpe at 544");

__device__ __forceinline__ MlaFloat8 MlaWmma(MlaHalf16 a, MlaHalf16 b,
                                             MlaFloat8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ MlaHalf16 MlaLoad16(const _Float16* p) {
  union {
    MlaHalf16 h;
    uint4 u[2];
  } v;
  v.u[0] = *reinterpret_cast<const uint4*>(p);
  v.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return v.h;
}

__device__ __forceinline__ std::uint32_t MlaOtherHalf(std::uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

// 8 halves per lane -> the 16x16 WMMA B fragment, exchanging the other half
// of the tile with lane ^ 16.
__device__ __forceinline__ MlaHalf16 MlaMakeFragFromHalf8(uint4 own) {
  const std::uint32_t o0 = MlaOtherHalf(own.x);
  const std::uint32_t o1 = MlaOtherHalf(own.y);
  const std::uint32_t o2 = MlaOtherHalf(own.z);
  const std::uint32_t o3 = MlaOtherHalf(own.w);
  if ((threadIdx.x & 31u) < 16u) {
    const std::uint32_t w[8] = {own.x, own.y, own.z, own.w, o0, o1, o2, o3};
    return __builtin_bit_cast(MlaHalf16, w);
  } else {
    const std::uint32_t w[8] = {o0, o1, o2, o3, own.x, own.y, own.z, own.w};
    return __builtin_bit_cast(MlaHalf16, w);
  }
}

// fp32 -> fp16 round-to-nearest-even. This file is built without
// -ffast-math, so the HIP conversions below keep the RNE instruction instead
// of the v_cvt_pkrtz that __FAST_MATH__ would select.
__device__ __forceinline__ std::uint32_t Q8PackHalf2Rne(float v0, float v1) {
  const __half2 h = __floats2half2_rn(v0, v1);
  return __builtin_bit_cast(std::uint32_t, h);
}

__device__ __forceinline__ __half Q8FloatToHalfRne(float v) {
  return __float2half_rn(v);
}

__device__ __forceinline__ void MlaLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ std::int32_t Q8SignByte(std::uint32_t w,
                                                   std::uint32_t shift) {
  return static_cast<std::int32_t>(w << shift) >> 24;
}

// 16 signed Q8 codes (4 words) scaled by one group scale -> 16 fp16 values.
__device__ __forceinline__ void Q8Dequant16(uint4 raw, float f,
                                            _Float16* __restrict__ dst) {
  const std::uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
  std::uint32_t o[8];
#pragma unroll
  for (std::uint32_t j = 0; j < 8u; ++j) {
    const std::uint32_t wi = w[j >> 1u];
    const std::uint32_t shift = 24u - 16u * (j & 1u);
    const std::int32_t b0 = Q8SignByte(wi, shift);
    const std::int32_t b1 = Q8SignByte(wi, shift - 8u);
    o[j] = Q8PackHalf2Rne(static_cast<float>(b0) * f,
                          static_cast<float>(b1) * f);
  }
  *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
  *reinterpret_cast<uint4*>(dst + 8) = make_uint4(o[4], o[5], o[6], o[7]);
}

// 8 signed Q8 codes (2 words) scaled by one group scale -> 8 fp16 values.
__device__ __forceinline__ uint4 Q8Dequant8(uint2 raw, float f) {
  const std::uint32_t w[2] = {raw.x, raw.y};
  std::uint32_t o[4];
#pragma unroll
  for (std::uint32_t j = 0; j < 4u; ++j) {
    const std::uint32_t shift = 24u - 16u * (j & 1u);
    o[j] = Q8PackHalf2Rne(
        static_cast<float>(Q8SignByte(w[j >> 1u], shift)) * f,
        static_cast<float>(Q8SignByte(w[j >> 1u], shift - 8u)) * f);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ float Q8Value(const Hy4Q8KvRow* __restrict__ row,
                                         std::uint32_t d) {
  return static_cast<float>(static_cast<std::int8_t>(row->qs[d])) *
         __half2float(row->scales[d >> 5u]);
}

// The key position of slot j of token t, or -1 when the slot holds no visible
// key: an empty selection slot, a future key or a key outside the window.
__device__ __forceinline__ std::int32_t Q8Key(const std::int32_t* sel_t,
                                              std::int32_t first,
                                              std::uint32_t j,
                                              std::uint32_t count,
                                              std::int32_t p) {
  if (j >= count) return -1;
  if (!sel_t) return first + static_cast<std::int32_t>(j);
  const std::int32_t k = sel_t[j];
  return k >= first && k <= p ? k : -1;
}

// ---------------------------------------------------------------------------
// Store: RMSNorm -> 16 Q8_0 groups -> exact FP16 RoPE.
// One block per token, 256 threads 1..4 (mode) pick the row and the position.
// ---------------------------------------------------------------------------
constexpr int kStorePos0 = 0;    // po2 = pos0 + token
constexpr int kStorePosArr = 1;  // po2 = pos[token]
constexpr int kStoreMrope = 2;   // M-RoPE from a Hy4DeviceRope
constexpr int kStoreMulti = 3;   // per-token state pointer and row

template <int kMode>
__global__ __launch_bounds__(256) void KvStoreQ8Kernel(
    const float* __restrict__ kv, const float* __restrict__ norm_weight,
    Hy4Q8KvRow* __restrict__ cache_single,
    Hy4Q8KvRow* const* __restrict__ cache_by_state,
    const std::uint32_t* __restrict__ tok_state,
    const std::int32_t* __restrict__ cache_row_t,
    const std::int32_t* __restrict__ pos_t,
    const std::uint32_t* __restrict__ rope_pos_t, Hy4DeviceRope rope,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t pos0,
    std::uint32_t cache_row0, std::uint32_t ring_capacity, float theta_base,
    float eps) {
  const std::uint32_t token = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const float* src = kv + static_cast<std::uint64_t>(token) * (v_width + rot);
  Hy4Q8KvRow* dst = nullptr;
  std::uint32_t row = 0u;
  std::uint32_t pos = 0u;
  if constexpr (kMode == kStoreMulti) {
    const std::uint32_t raw_row =
        static_cast<std::uint32_t>(cache_row_t[token]);
    row = ring_capacity != 0u ? (raw_row % ring_capacity) : raw_row;
    dst = cache_by_state[tok_state[token]] + row;
    pos = rope_pos_t[token];
  } else {
    row = ring_capacity != 0u ? (cache_row0 + token) % ring_capacity
                              : cache_row0 + token;
    dst = cache_single + row;
    if constexpr (kMode == kStorePosArr) {
      pos = static_cast<std::uint32_t>(pos_t[token]);
    } else {
      pos = pos0 + token;
    }
  }

  __shared__ float s_ckv[kQ8Dv];
  __shared__ float partial[256];
  float sum = 0.0f;
  if (tid < v_width) sum += src[tid] * src[tid];
  if (tid + 256u < v_width) sum += src[tid + 256u] * src[tid + 256u];
  partial[tid] = sum;
  __syncthreads();
  for (std::uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
    if (tid < stride) partial[tid] += partial[tid + stride];
    __syncthreads();
  }
  const float norm = rsqrtf(partial[0] / static_cast<float>(v_width) + eps);
  if (tid < v_width) s_ckv[tid] = src[tid] * norm * norm_weight[tid];
  if (tid + 256u < v_width) {
    s_ckv[tid + 256u] = src[tid + 256u] * norm * norm_weight[tid + 256u];
  }
  __syncthreads();

  // 16 threads per group of 32: max over two elements each, then a 16-lane
  // butterfly (lane ^ o with o < 16 stays inside the group's half wave).
  const std::uint32_t group = tid >> 4u;
  const std::uint32_t slot = tid & 15u;
  const std::uint32_t e0 = group * 32u + slot * 2u;
  const float a = s_ckv[e0];
  const float b = s_ckv[e0 + 1u];
  float mx = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (std::uint32_t o = 1u; o < 16u; o <<= 1u) {
    mx = fmaxf(mx, __shfl_xor(mx, o));
  }
  const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
  const float q0 = __builtin_rintf(a * inv);
  const float q1 = __builtin_rintf(b * inv);
  const int c0 = q0 > 127.0f ? 127 : (q0 < -127.0f ? -127 : static_cast<int>(q0));
  const int c1 = q1 > 127.0f ? 127 : (q1 < -127.0f ? -127 : static_cast<int>(q1));
  const std::uint32_t packed = (static_cast<std::uint32_t>(c0) & 0xffu) |
                               ((static_cast<std::uint32_t>(c1) & 0xffu) << 8u);
  *reinterpret_cast<std::uint16_t*>(dst->qs + e0) =
      static_cast<std::uint16_t>(packed);
  if (slot == 0u) {
    dst->scales[group] = __float2half(mx > 0.0f ? mx / 127.0f : 0.0f);
  }

  const std::uint32_t pairs = rot / 2u;
  if (tid < pairs) {
    const std::uint32_t i = tid * 2u;
    const float theta =
        static_cast<float>(kMode == kStoreMrope ? Hy4RopePos(rope, pos, tid)
                                                : pos) *
        powf(theta_base, -2.0f * static_cast<float>(tid) /
                             static_cast<float>(rot));
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = src[v_width + i];
    const float x1 = src[v_width + i + 1u];
    dst->kpe[i] = __float2half(x0 * c - x1 * s);
    dst->kpe[i + 1u] = __float2half(x0 * s + x1 * c);
  }
}

// ---------------------------------------------------------------------------
// Tree KV compaction: row d <- row accepted_nodes[d] (672 B, 42 uint4).
// accepted_nodes is non-decreasing and accepted_nodes[d] >= d, and whole rows
// never overlap, so copying in depth order is safe in place.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void CompactTreeKvQ8Kernel(
    Hy4TreeKvCompactMeta meta, std::uint32_t start_pos, std::uint32_t count) {
  const std::uint32_t il = blockIdx.x;
  Hy4Q8KvRow* base = static_cast<Hy4Q8KvRow*>(meta.caches[il]);
  if (base == nullptr) return;
  const std::uint32_t ring = meta.ring_cap[il];
  const std::uint32_t tid = threadIdx.x;
  for (std::uint32_t d = 0; d < count; ++d) {
    const std::uint32_t u = meta.accepted_nodes[d];
    if (u != d) {
      const std::uint32_t src_row =
          ring != 0u ? (start_pos + u) % ring : (start_pos + u);
      const std::uint32_t dst_row =
          ring != 0u ? (start_pos + d) % ring : (start_pos + d);
      const uint4* src = reinterpret_cast<const uint4*>(base + src_row);
      uint4* dst = reinterpret_cast<uint4*>(base + dst_row);
      for (std::uint32_t i = tid; i < kQ8RowVecs; i += 256u) dst[i] = src[i];
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// DFly gather-dequantise: selected Q8 rows -> packed FP16 key rows.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void DflyGatherQ8Kernel(
    const Hy4Q8KvRow* __restrict__ src, const std::int32_t* __restrict__ sel,
    std::uint32_t ring, __half* __restrict__ dst) {
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::int32_t pos = sel != nullptr ? sel[r] : static_cast<std::int32_t>(r);
  __half* out = dst + static_cast<std::uint64_t>(r) * kQ8Dk;
  if (pos < 0) {
    if (tid < kQ8Dk) out[tid] = __float2half(0.0f);
    if (tid + 256u < kQ8Dk) out[tid + 256u] = __float2half(0.0f);
    if (tid + 512u < kQ8Dk) out[tid + 512u] = __float2half(0.0f);
    return;
  }
  const std::uint32_t row = sel != nullptr
                                ? static_cast<std::uint32_t>(pos) % ring
                                : static_cast<std::uint32_t>(pos);
  const Hy4Q8KvRow* krow = src + row;
  if (tid < kQ8Dv) out[tid] = __float2half(Q8Value(krow, tid));
  if (tid + 256u < kQ8Dv) {
    out[tid + 256u] = __float2half(Q8Value(krow, tid + 256u));
  }
  if (tid < kQ8Rot) out[kQ8Dv + tid] = krow->kpe[tid];
}

// ---------------------------------------------------------------------------
// Fallback attention over an explicit cell list / a ring: materialised scores
// (one warp per (token, head, cell)) then softmax and a Q8 value pass.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void Q8ScoresKernel(
    const float* __restrict__ q, const Hy4Q8KvRow* __restrict__ k_cache,
    const std::int32_t* __restrict__ cells, std::uint32_t n_tokens,
    std::uint32_t n_raw, std::uint32_t q_pos0, std::uint32_t cache_start,
    std::uint32_t heads, std::uint32_t window, std::uint32_t ring_capacity,
    float scale, float* __restrict__ scores) {
  constexpr std::uint32_t kWarps = 8u;
  const std::uint32_t warp = threadIdx.x >> 5u;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * n_raw;
  const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * kWarps +
                              warp;
  if (index >= total) return;
  const std::uint32_t j = static_cast<std::uint32_t>(index % n_raw);
  const std::uint64_t rest = index / n_raw;
  const std::uint32_t h = static_cast<std::uint32_t>(rest % heads);
  const std::uint32_t t = static_cast<std::uint32_t>(rest / heads);
  std::int32_t code = -1;
  if (cells != nullptr) {
    code = cells[j];
  } else {
    const std::uint32_t pos = q_pos0 + t;
    const bool visible = j <= pos && (window == 0u || j + window > pos);
    if (visible) {
      code = static_cast<std::int32_t>(ring_capacity != 0u
                                           ? (cache_start + j) % ring_capacity
                                           : cache_start + j);
    }
  }
  float dot = 0.0f;
  if (code >= 0) {
    const float* qrow =
        q + (static_cast<std::uint64_t>(t) * heads + h) * kQ8Dk;
    const Hy4Q8KvRow* krow = k_cache + code;
#pragma unroll
    for (std::uint32_t g = 0; g < kQ8Groups; ++g) {
      const std::uint32_t d = g * 32u + lane;
      const float sc = __half2float(krow->scales[g]);
      dot += (qrow[d] * static_cast<float>(static_cast<std::int8_t>(krow->qs[d]))) * sc;
    }
#pragma unroll
    for (std::uint32_t g = 0; g < 2u; ++g) {
      const std::uint32_t d = kQ8Dv + g * 32u + lane;
      dot += qrow[d] * __half2float(krow->kpe[g * 32u + lane]);
    }
  }
#pragma unroll
  for (std::uint32_t o = 16u; o > 0u; o >>= 1u) {
    dot += __shfl_xor(dot, o);
  }
  if (lane == 0u) {
    scores[index] = code >= 0 ? dot * scale : -INFINITY;
  }
}

template <int kHeads>
__global__ __launch_bounds__(128) void Q8MqaValueKernel(
    const float* __restrict__ weights, const Hy4Q8KvRow* __restrict__ v_cache,
    const std::int32_t* __restrict__ cells, std::uint32_t n,
    std::uint32_t ring_capacity, std::uint32_t cache_start,
    float* __restrict__ out) {
  constexpr std::uint32_t kCells = 32u;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t v0 = blockIdx.y * blockDim.x + threadIdx.x;
  const bool active = v0 < kQ8Dv;
  const std::uint32_t v = active ? v0 : 0u;
  float acc[kHeads];
#pragma unroll
  for (int h = 0; h < kHeads; ++h) acc[h] = 0.0f;
  const float* wrow = weights + static_cast<std::uint64_t>(t) * kHeads * n;
  __shared__ float wsh[kCells][kHeads];
  for (std::uint32_t j0 = 0; j0 < n; j0 += kCells) {
    const std::uint32_t jn = (n - j0) < kCells ? (n - j0) : kCells;
    float vv[kCells];
#pragma unroll
    for (std::uint32_t jj = 0; jj < kCells; ++jj) {
      const std::uint32_t j = j0 + (jj < jn ? jj : jn - 1u);
      std::uint32_t row;
      if (cells != nullptr) {
        const std::int32_t c = cells[j];
        row = c >= 0 ? static_cast<std::uint32_t>(c) : 0u;
      } else {
        row = ring_capacity != 0u ? (cache_start + j) % ring_capacity
                                  : cache_start + j;
      }
      vv[jj] = Q8Value(v_cache + row, v);
    }
    for (std::uint32_t idx = threadIdx.x; idx < jn * kHeads;
         idx += blockDim.x) {
      const std::uint32_t jj = idx / kHeads;
      const std::uint32_t h = idx % kHeads;
      wsh[jj][h] = wrow[h * n + j0 + jj];
    }
    __syncthreads();
    if (active) {
      for (std::uint32_t jj = 0; jj < kCells; ++jj) {
        if (jj >= jn) break;
        if (cells != nullptr && cells[j0 + jj] < 0) continue;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) acc[h] += wsh[jj][h] * vv[jj];
      }
    }
    __syncthreads();
  }
  if (!active) return;
  float* dst = out + static_cast<std::uint64_t>(t) * kHeads * kQ8Dv + v;
#pragma unroll
  for (int h = 0; h < kHeads; ++h) dst[h * kQ8Dv] = acc[h];
}

int LaunchQ8MqaValue(const float* weights, const Hy4Q8KvRow* v_cache,
                     const std::int32_t* cells, std::uint32_t n_tokens,
                     std::uint32_t n, std::uint32_t heads,
                     std::uint32_t ring_capacity, std::uint32_t cache_start,
                     float* out) {
  constexpr std::uint32_t kThreads = 128u;
  const dim3 grid(n_tokens, (kQ8Dv + kThreads - 1u) / kThreads, 1u);
  if (heads == 64u) {
    Q8MqaValueKernel<64><<<grid, kThreads>>>(weights, v_cache, cells, n,
                                             ring_capacity, cache_start, out);
  } else if (heads == 32u) {
    Q8MqaValueKernel<32><<<grid, kThreads>>>(weights, v_cache, cells, n,
                                             ring_capacity, cache_start, out);
  } else {
    Q8MqaValueKernel<16><<<grid, kThreads>>>(weights, v_cache, cells, n,
                                             ring_capacity, cache_start, out);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Chunk-wide sparse cells: one (cells, count) pair per token at a fixed
// stride, mirroring cells_scores_batch_kernel / cells_out_batch_kernel.
__global__ __launch_bounds__(256) void Q8ScoresBatchKernel(
    const float* __restrict__ q, const Hy4Q8KvRow* __restrict__ k_cache,
    const std::int32_t* __restrict__ cells,
    const std::uint32_t* __restrict__ counts, std::uint32_t n_tokens,
    std::uint32_t stride, std::uint32_t heads, float scale,
    float* __restrict__ scores) {
  constexpr std::uint32_t kWarps = 8u;
  const std::uint32_t warp = threadIdx.x >> 5u;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint64_t total =
      static_cast<std::uint64_t>(n_tokens) * heads * stride;
  const std::uint64_t index = static_cast<std::uint64_t>(blockIdx.x) * kWarps +
                              warp;
  if (index >= total) return;
  const std::uint32_t j = static_cast<std::uint32_t>(index % stride);
  const std::uint64_t rest = index / stride;
  const std::uint32_t h = static_cast<std::uint32_t>(rest % heads);
  const std::uint32_t t = static_cast<std::uint32_t>(rest / heads);
  std::int32_t code = -1;
  if (j < counts[t]) code = cells[static_cast<std::uint64_t>(t) * stride + j];
  float dot = 0.0f;
  if (code >= 0) {
    const float* qrow =
        q + (static_cast<std::uint64_t>(t) * heads + h) * kQ8Dk;
    const Hy4Q8KvRow* krow = k_cache + code;
#pragma unroll
    for (std::uint32_t g = 0; g < kQ8Groups; ++g) {
      const std::uint32_t d = g * 32u + lane;
      const float sc = __half2float(krow->scales[g]);
      dot += (qrow[d] * static_cast<float>(static_cast<std::int8_t>(krow->qs[d]))) * sc;
    }
#pragma unroll
    for (std::uint32_t g = 0; g < 2u; ++g) {
      const std::uint32_t d = kQ8Dv + g * 32u + lane;
      dot += qrow[d] * __half2float(krow->kpe[g * 32u + lane]);
    }
  }
#pragma unroll
  for (std::uint32_t o = 16u; o > 0u; o >>= 1u) {
    dot += __shfl_xor(dot, o);
  }
  if (lane == 0u) scores[index] = code >= 0 ? dot * scale : -INFINITY;
}

__global__ __launch_bounds__(32) void Q8OutBatchKernel(
    float* __restrict__ scores, const float* __restrict__ sinks,
    const Hy4Q8KvRow* __restrict__ k_cache, const std::int32_t* __restrict__ cells,
    const std::uint32_t* __restrict__ counts, std::uint32_t stride,
    std::uint32_t heads, float* __restrict__ out) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t n = counts[t];
  float* row = scores + (static_cast<std::uint64_t>(t) * heads + h) * stride;
  float m = sinks[h];
  for (std::uint32_t j = lane; j < n; j += 32u) m = fmaxf(m, row[j]);
  for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor(m, off));
  float part = 0.0f;
  for (std::uint32_t j = lane; j < n; j += 32u) part += expf(row[j] - m);
  for (int off = 16; off > 0; off >>= 1) part += __shfl_xor(part, off);
  const float inv = 1.0f / (expf(sinks[h] - m) + part);
  for (std::uint32_t j = lane; j < n; j += 32u) {
    row[j] = expf(row[j] - m) * inv;
  }
  __syncwarp();
  constexpr std::uint32_t kVec = 8u;
  for (std::uint32_t v0 = lane * kVec; v0 < kQ8Dv; v0 += 32u * kVec) {
    float acc[kVec];
#pragma unroll
    for (std::uint32_t i = 0; i < kVec; ++i) acc[i] = 0.0f;
    for (std::uint32_t j = 0; j < n; ++j) {
      const std::int32_t c = cells[static_cast<std::uint64_t>(t) * stride + j];
      if (c < 0) continue;
      const Hy4Q8KvRow* src = k_cache + c;
      const float f = __half2float(src->scales[v0 >> 5u]) * row[j];
      const std::uint32_t w0 = *reinterpret_cast<const std::uint32_t*>(
          src->qs + v0);
      const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(
          src->qs + v0 + 4u);
      const std::uint32_t w[2] = {w0, w1};
#pragma unroll
      for (std::uint32_t i = 0; i < kVec; ++i) {
        acc[i] += static_cast<float>(
                      Q8SignByte(w[i >> 2u], 24u - 8u * (i & 3u))) *
                  f;
      }
    }
    float* dst = out + (static_cast<std::uint64_t>(t) * heads + h) * kQ8Dv + v0;
#pragma unroll
    for (std::uint32_t i = 0; i < kVec; ++i) dst[i] = acc[i];
  }
}

// ---------------------------------------------------------------------------
// MLA prefill / decode / multi-session / tree verify. One workgroup per
// (token, 16 heads, KV split): 8 waves each own 64 c_kv columns plus 16 RoPE
// columns, stage the key tile in LDS once (dequantised, coalesced Q8 reads),
// run QK on WMMA split across the waves, do the FP32 online softmax in LDS
// and accumulate P.V on WMMA.
// ---------------------------------------------------------------------------
// Dequantise one staged key tile: 42 uint4 per key (32 x 16 c_kv codes with
// one scale each, then 8 x 8 exact RoPE keys).
template <std::uint32_t kThreads, std::uint32_t kTile>
__device__ __forceinline__ void StageQ8Tile(
    const Hy4Q8KvRow* __restrict__ keys, const std::int32_t* __restrict__ rows,
    _Float16* __restrict__ kt) {
  constexpr std::uint32_t kUnits = kTile * kQ8RowVecs;
  constexpr std::uint32_t kGroups = (kUnits + kThreads - 1u) / kThreads;
  uint4 raw[kGroups];
  __half sc[kGroups];
#pragma unroll
  for (std::uint32_t g = 0; g < kGroups; ++g) {
    const std::uint32_t i = threadIdx.x + g * kThreads;
    raw[g] = make_uint4(0, 0, 0, 0);
    sc[g] = __float2half(0.0f);
    if (i < kUnits) {
      const std::uint32_t r = i / kQ8RowVecs;
      const std::uint32_t u = i % kQ8RowVecs;
      const std::int32_t rr = rows[r];
      if (rr >= 0) {
        const Hy4Q8KvRow* krow = keys + static_cast<std::uint64_t>(rr);
        if (u < 32u) {
          raw[g] = *reinterpret_cast<const uint4*>(krow->qs + u * 16u);
          sc[g] = krow->scales[u >> 1u];
        } else if (u < 40u) {
          raw[g] = *reinterpret_cast<const uint4*>(krow->kpe + (u - 32u) * 8u);
        }
      }
    }
  }
  // Empty slots are written as zeros (raw/sc default to zero above) so the
  // P.V pass multiplies a real zero instead of whatever the previous tile
  // left in LDS.
#pragma unroll
  for (std::uint32_t g = 0; g < kGroups; ++g) {
    const std::uint32_t i = threadIdx.x + g * kThreads;
    if (i >= kUnits) continue;
    const std::uint32_t r = i / kQ8RowVecs;
    const std::uint32_t u = i % kQ8RowVecs;
    _Float16* dst = kt + r * kQ8KtPitch;
    if (u < 32u) {
      Q8Dequant16(raw[g], __half2float(sc[g]), dst + u * 16u);
    } else if (u < 40u) {
      *reinterpret_cast<uint4*>(dst + kQ8Dv + (u - 32u) * 8u) = raw[g];
    }
  }
}

template <bool kMulti, bool kSplit, bool kOutHalf, bool kTree>
__global__ __launch_bounds__(256) void MlaPrefillQ8Kernel(
    const _Float16* __restrict__ q, const Hy4Q8KvRow* __restrict__ keys_single,
    const Hy4Q8KvRow* const* __restrict__ keys_by_state,
    const std::uint32_t* __restrict__ tok_state,
    const std::int32_t* __restrict__ q_pos_t, std::uint32_t ring,
    std::int32_t lo, std::int32_t q_pos0, std::uint32_t window,
    const std::int32_t* __restrict__ sel, std::uint32_t n_sel_in,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    float* __restrict__ part_out, float* __restrict__ part_m,
    float* __restrict__ part_l, std::uint32_t total_heads,
    std::uint32_t n_splits, const std::uint64_t* __restrict__ anc_packed,
    std::int32_t tree_base, std::uint32_t n_tokens_in) {
  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kTile = kQ8Tile;
  constexpr std::uint32_t kSplitD = kQ8SplitD;
  constexpr std::uint32_t kProbPitch = kTile + 8u;
  constexpr std::uint32_t kPvTiles = kQ8Dv / kSplitD / 16u;
  constexpr std::uint32_t kThreads = 256u;
  static_assert(32u * kSplitD == kThreads, "8 waves of 32 lanes");

  __shared__ __align__(16) _Float16 kt[kTile * kQ8KtPitch];
  __shared__ __align__(16) _Float16 probs[kHeads * kProbPitch];
  __shared__ float part[kSplitD][kHeads][kTile];
  __shared__ std::int32_t rows[kTile];
  __shared__ float m_s[kHeads], l_s[kHeads], alpha_s[kHeads];

  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h0 = blockIdx.y * kHeads;
  const std::uint32_t split = kSplit ? blockIdx.z : 0u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t sub = tid >> 5u;
  const std::uint32_t row = lane & 15u;
  const std::uint32_t half = lane >> 4u;

  const std::int32_t p =
      (kMulti || kTree) ? q_pos_t[t] : (q_pos0 + static_cast<std::int32_t>(t));
  const std::uint64_t anc_u = kTree ? anc_packed[t] : 0ull;
  const std::int32_t tree_end =
      kTree ? (tree_base + static_cast<std::int32_t>(n_tokens_in)) : 0;
  const Hy4Q8KvRow* keys =
      kMulti ? keys_by_state[tok_state[t]] : keys_single;
  const std::int32_t lo_t =
      window ? max(lo, p - static_cast<std::int32_t>(window) + 1) : lo;
  const std::int32_t* sel_t =
      (sel != nullptr && p >= static_cast<std::int32_t>(n_sel_in))
          ? (sel + static_cast<std::uint64_t>(t) * n_sel_in)
          : nullptr;
  const std::uint32_t count =
      sel_t != nullptr
          ? n_sel_in
          : (p >= lo_t ? static_cast<std::uint32_t>(p - lo_t + 1) : 0u);

  std::uint32_t j_begin = 0u;
  std::uint32_t j_end = count;
  if constexpr (kSplit) {
    const std::uint32_t n_tiles = (count + kTile - 1u) / kTile;
    const std::uint32_t tiles_per_split = (n_tiles + n_splits - 1u) / n_splits;
    const std::uint32_t tile_begin = split * tiles_per_split;
    const std::uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0u && j_begin >= j_end) {
      if (tid < kHeads) {
        const std::uint64_t slot =
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + tid)) *
                n_splits +
            split;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.0f;
      }
      return;
    }
  }

  const auto get_ridx = [&](std::uint32_t j) -> std::int32_t {
    std::int32_t k_idx = -1;
    if constexpr (kTree) {
      if (j < j_end) {
        if (sel_t != nullptr) {
          const std::int32_t s = sel_t[j];
          if (s >= lo_t && s < tree_end) k_idx = s;
        } else {
          const std::int32_t lk = lo_t + static_cast<std::int32_t>(j);
          if (lk < tree_base) {
            k_idx = lk;
          } else {
            const std::uint32_t d = static_cast<std::uint32_t>(lk - tree_base);
            k_idx = tree_base + static_cast<std::int32_t>((anc_u >> (4u * d)) & 0xfu);
          }
        }
      }
    } else {
      k_idx = Q8Key(sel_t, lo_t, j, j_end, p);
    }
    return k_idx >= 0
               ? static_cast<std::int32_t>(static_cast<std::uint32_t>(k_idx) % ring)
               : -1;
  };

  MlaHalf16 qa[5];
  {
    const _Float16* qr = q + static_cast<std::uint64_t>(t) * total_heads * kQ8Dk +
                         static_cast<std::uint64_t>(h0 + row) * kQ8Dk;
#pragma unroll
    for (std::uint32_t s = 0; s < 4u; ++s) {
      qa[s] = MlaLoad16(qr + sub * 64u + s * 16u);
    }
    qa[4] = sub < 4u ? MlaLoad16(qr + kQ8Dv + sub * 16u) : MlaHalf16{};
  }
  if (tid < kHeads) {
    const bool use_sink = (sinks != nullptr) && (!kSplit || split == 0u);
    m_s[tid] = use_sink ? sinks[h0 + tid] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};
  MlaLdsBarrier();

  if (j_begin < j_end) {
    for (std::uint32_t j = j_begin; j < j_end; j += kTile) {
      if (tid < kTile) rows[tid] = get_ridx(j + tid);
      __syncthreads();
      StageQ8Tile<kThreads, kTile>(keys, rows, kt);
      __syncthreads();

      {
        MlaFloat8 sc = {};
        const _Float16* kr = kt + row * kQ8KtPitch;
#pragma unroll
        for (std::uint32_t s = 0; s < 4u; ++s) {
          sc = MlaWmma(qa[s], MlaLoad16(kr + sub * 64u + s * 16u), sc);
        }
        if (sub < 4u) {
          sc = MlaWmma(qa[4], MlaLoad16(kr + kQ8Dv + sub * 16u), sc);
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8u; ++i) {
          part[sub][2u * i + half][row] = sc[i];
        }
      }
      __syncthreads();

      {
        constexpr std::uint32_t kLanes = kThreads / kHeads;
        constexpr std::uint32_t kKeys = kTile / kLanes;
        static_assert(kHeads * kLanes == kThreads, "one key per lane pair");
        const std::uint32_t h = tid / kLanes;
        const std::uint32_t k0 = (tid % kLanes) * kKeys;
        const float m_old = m_s[h];
        float x[kKeys];
        float mx = m_old;
#pragma unroll
        for (std::uint32_t k = 0; k < kKeys; ++k) {
          float v = -INFINITY;
          if (rows[k0 + k] >= 0) {
            float psum = 0.0f;
#pragma unroll
            for (std::uint32_t sd = 0; sd < kSplitD; ++sd) {
              psum += part[sd][h][k0 + k];
            }
            v = psum * scale;
          }
          x[k] = v;
          mx = fmaxf(mx, v);
        }
#pragma unroll
        for (std::uint32_t o = 1; o < kLanes; o <<= 1) {
          mx = fmaxf(mx, __shfl_xor(mx, o));
        }
        float sum = 0.0f;
#pragma unroll
        for (std::uint32_t k = 0; k < kKeys; ++k) {
          const float e = x[k] == -INFINITY ? 0.0f : __expf(x[k] - mx);
          sum += e;
          probs[h * kProbPitch + k0 + k] = static_cast<_Float16>(e);
        }
#pragma unroll
        for (std::uint32_t o = 1; o < kLanes; o <<= 1) sum += __shfl_xor(sum, o);
        if (tid % kLanes == 0u) {
          const float alpha =
              (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
          l_s[h] = l_s[h] * alpha + sum;
          m_s[h] = mx;
          alpha_s[h] = alpha;
        }
      }
      __syncthreads();

#pragma unroll
      for (std::uint32_t i = 0; i < 8u; ++i) {
        const float a = alpha_s[2u * i + half];
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
      }
      {
        const MlaHalf16 pa = MlaLoad16(probs + row * kProbPitch);
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
          const std::uint32_t d = sub * (kQ8Dv / kSplitD) + c * 16u + 2u * row;
          std::uint32_t ev[8], od[8];
#pragma unroll
          for (std::uint32_t k = 0; k < 16u; k += 2u) {
            const std::uint32_t w0 =
                *reinterpret_cast<const std::uint32_t*>(kt + k * kQ8KtPitch + d);
            const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(
                kt + (k + 1u) * kQ8KtPitch + d);
            ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
            od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
          }
          acc[c] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[c]);
          acc[c + 1u] =
              MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[c + 1u]);
        }
      }
      __syncthreads();
    }
  }

  if constexpr (kSplit) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t h = 2u * i + half;
      const std::uint64_t slot =
          (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * n_splits +
          split;
      float* prow = part_out + slot * kQ8Dv + sub * (kQ8Dv / kSplitD) + 2u * row;
#pragma unroll
      for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
        prow[c * 16u] = acc[c][i];
        prow[c * 16u + 1u] = acc[c + 1u][i];
      }
    }
    if (tid < kHeads) {
      const std::uint64_t slot =
          (static_cast<std::uint64_t>(t) * total_heads + (h0 + tid)) * n_splits +
          split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t h = 2u * i + half;
      const float l = l_s[h];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      if constexpr (kOutHalf) {
        __half* orow =
            static_cast<__half*>(out) +
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * kQ8Dv +
            sub * (kQ8Dv / kSplitD) + 2u * row;
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
          *reinterpret_cast<std::uint32_t*>(orow + c * 16u) =
              Q8PackHalf2Rne(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      } else {
        float* orow =
            static_cast<float*>(out) +
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * kQ8Dv +
            sub * (kQ8Dv / kSplitD) + 2u * row;
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
          *reinterpret_cast<float2*>(orow + c * 16u) =
              make_float2(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      }
    }
  }
}

// Register-direct Q8 variant: each wave only ever reads its own 64 c_kv
// columns and 16 RoPE columns, so the key tile is dequantised straight into
// the WMMA B fragments and the wave-private V transpose slot, with no kt
// staging and no extra barriers. The Q8 row cuts the bytes each lane pulls per
// key from 80 to 34.
template <bool kMulti, bool kSplit, bool kOutHalf, bool kTree>
__global__ __launch_bounds__(256, 4) void MlaPrefillQ8FastKernel(
    const _Float16* __restrict__ q, const Hy4Q8KvRow* __restrict__ keys_single,
    const Hy4Q8KvRow* const* __restrict__ keys_by_state,
    const std::uint32_t* __restrict__ tok_state,
    const std::int32_t* __restrict__ q_pos_t, std::uint32_t ring,
    std::int32_t lo, std::int32_t q_pos0, std::uint32_t window,
    const std::int32_t* __restrict__ sel, std::uint32_t n_sel_in,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    float* __restrict__ part_out, float* __restrict__ part_m,
    float* __restrict__ part_l, std::uint32_t total_heads,
    std::uint32_t n_splits, const std::uint64_t* __restrict__ anc_packed,
    std::int32_t tree_base, std::uint32_t n_tokens_in) {
  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kTile = kQ8Tile;
  constexpr std::uint32_t kSplitD = kQ8SplitD;
  constexpr std::uint32_t kProbPitch = 24u;
  constexpr std::uint32_t kPvTiles = kQ8Dv / kSplitD / 16u;
  union WaveSlot {
    float part[kHeads][kTile];
    _Float16 v_tr[kTile][36];
  };
  __shared__ __align__(16) WaveSlot ws[kSplitD];
  __shared__ __align__(16) _Float16 probs[kHeads * kProbPitch];
  __shared__ std::int32_t rows_s[kTile];
  __shared__ float m_s[kHeads], l_s[kHeads], alpha_s[kHeads];

  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h0 = blockIdx.y * kHeads;
  const std::uint32_t split = kSplit ? blockIdx.z : 0u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t sub = tid >> 5u;
  const std::uint32_t row = lane & 15u;
  const std::uint32_t half = lane >> 4u;

  const std::int32_t p =
      (kMulti || kTree) ? q_pos_t[t] : (q_pos0 + static_cast<std::int32_t>(t));
  const std::uint64_t anc_u = kTree ? anc_packed[t] : 0ull;
  const std::int32_t tree_end =
      kTree ? (tree_base + static_cast<std::int32_t>(n_tokens_in)) : 0;
  const Hy4Q8KvRow* keys =
      kMulti ? keys_by_state[tok_state[t]] : keys_single;
  const std::int32_t lo_t =
      window ? max(lo, p - static_cast<std::int32_t>(window) + 1) : lo;
  const std::int32_t* sel_t =
      (sel != nullptr && p >= static_cast<std::int32_t>(n_sel_in))
          ? (sel + static_cast<std::uint64_t>(t) * n_sel_in)
          : nullptr;
  const std::uint32_t count =
      sel_t != nullptr
          ? n_sel_in
          : (p >= lo_t ? static_cast<std::uint32_t>(p - lo_t + 1) : 0u);

  std::uint32_t j_begin = 0u;
  std::uint32_t j_end = count;
  if constexpr (kSplit) {
    const std::uint32_t n_tiles = (count + kTile - 1u) / kTile;
    const std::uint32_t tiles_per_split = (n_tiles + n_splits - 1u) / n_splits;
    const std::uint32_t tile_begin = split * tiles_per_split;
    const std::uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0u && j_begin >= j_end) {
      if (tid < kHeads) {
        const std::uint64_t slot =
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + tid)) *
                n_splits +
            split;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.0f;
      }
      return;
    }
  }

  const auto get_ridx = [&](std::uint32_t j) -> std::int32_t {
    std::int32_t k_idx = -1;
    if constexpr (kTree) {
      if (j < j_end) {
        if (sel_t != nullptr) {
          const std::int32_t s = sel_t[j];
          if (s >= lo_t && s < tree_end) k_idx = s;
        } else {
          const std::int32_t lk = lo_t + static_cast<std::int32_t>(j);
          if (lk < tree_base) {
            k_idx = lk;
          } else {
            const std::uint32_t d = static_cast<std::uint32_t>(lk - tree_base);
            k_idx = tree_base + static_cast<std::int32_t>((anc_u >> (4u * d)) & 0xfu);
          }
        }
      }
    } else {
      k_idx = Q8Key(sel_t, lo_t, j, j_end, p);
    }
    return k_idx >= 0
               ? static_cast<std::int32_t>(static_cast<std::uint32_t>(k_idx) % ring)
               : -1;
  };

  MlaHalf16 qa[5];
  if (row < kHeads) {
    const _Float16* qr = q + (static_cast<std::uint64_t>(t) * total_heads +
                              (h0 + row)) * kQ8Dk;
#pragma unroll
    for (std::uint32_t s = 0; s < 4u; ++s) {
      qa[s] = MlaMakeFragFromHalf8(
          *reinterpret_cast<const uint4*>(qr + sub * 64u + s * 16u + half * 8u));
    }
    qa[4] = sub < 4u ? MlaMakeFragFromHalf8(*reinterpret_cast<const uint4*>(
                           qr + kQ8Dv + sub * 16u + half * 8u))
                     : MlaHalf16{};
  } else {
#pragma unroll
    for (std::uint32_t s = 0; s < 5u; ++s) qa[s] = MlaHalf16{};
  }
  if (tid < kHeads) {
    const bool active_h = tid < kHeads;
    const bool use_sink =
        active_h && (sinks != nullptr) && (!kSplit || split == 0u);
    m_s[tid] = use_sink ? sinks[h0 + tid] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};
  MlaLdsBarrier();

  // One 8-code chunk and its group scale per 64-column quarter, plus the
  // 16-column RoPE tail for waves 0..3.
  const std::uint32_t qs_base = sub * 64u + half * 8u;
  const std::uint32_t g0 = sub * 2u;
  uint2 n_q0 = make_uint2(0, 0), n_q1 = make_uint2(0, 0);
  uint2 n_q2 = make_uint2(0, 0), n_q3 = make_uint2(0, 0);
  uint4 n_kpe = make_uint4(0, 0, 0, 0);
  __half n_s0 = __float2half(0.0f), n_s1 = __float2half(0.0f);
  std::int32_t n_ridx = -1;
  const auto prefetch_tile = [&](std::uint32_t j_tile) {
    n_ridx = get_ridx(j_tile + row);
    if (n_ridx >= 0) {
      const Hy4Q8KvRow* krow = keys + static_cast<std::uint64_t>(n_ridx);
      const std::int8_t* p8 = krow->qs + qs_base;
      n_q0 = *reinterpret_cast<const uint2*>(p8 + 0u);
      n_q1 = *reinterpret_cast<const uint2*>(p8 + 16u);
      n_q2 = *reinterpret_cast<const uint2*>(p8 + 32u);
      n_q3 = *reinterpret_cast<const uint2*>(p8 + 48u);
      n_s0 = krow->scales[g0];
      n_s1 = krow->scales[g0 + 1u];
      n_kpe = sub < 4u ? *reinterpret_cast<const uint4*>(krow->kpe +
                                                         sub * 16u + half * 8u)
                       : make_uint4(0, 0, 0, 0);
    } else {
      n_q0 = n_q1 = n_q2 = n_q3 = make_uint2(0, 0);
      n_kpe = make_uint4(0, 0, 0, 0);
      n_s0 = __float2half(0.0f);
      n_s1 = __float2half(0.0f);
    }
  };

  if (j_begin < j_end) prefetch_tile(j_begin);

  for (std::uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
    const std::int32_t r_idx = n_ridx;
    const uint2 q0 = n_q0, q1 = n_q1, q2 = n_q2, q3 = n_q3;
    const uint4 kpe = n_kpe;
    const float f0 = __half2float(n_s0);
    const float f1 = __half2float(n_s1);
    if (tid < kTile) rows_s[tid] = r_idx;
    if (j0 + kTile < j_end) prefetch_tile(j0 + kTile);

    const uint4 dv0 = Q8Dequant8(q0, f0);
    const uint4 dv1 = Q8Dequant8(q1, f0);
    const uint4 dv2 = Q8Dequant8(q2, f1);
    const uint4 dv3 = Q8Dequant8(q3, f1);

    MlaFloat8 sc = {};
    sc = MlaWmma(qa[0], MlaMakeFragFromHalf8(dv0), sc);
    sc = MlaWmma(qa[1], MlaMakeFragFromHalf8(dv1), sc);
    sc = MlaWmma(qa[2], MlaMakeFragFromHalf8(dv2), sc);
    sc = MlaWmma(qa[3], MlaMakeFragFromHalf8(dv3), sc);
    if (sub < 4u) {
      sc = MlaWmma(qa[4], MlaMakeFragFromHalf8(kpe), sc);
    }
#pragma unroll
    for (std::uint32_t i = 0u; i < 8u; ++i) {
      ws[sub].part[2u * i + half][row] = sc[i];
    }
    MlaLdsBarrier();

    {
      const std::uint32_t h = tid >> 4u;
      const std::uint32_t kk = tid & 15u;
      if (h < kHeads) {
        const float m_old = m_s[h];
        float v_sc = -INFINITY;
        if (rows_s[kk] >= 0) {
          float psum = 0.0f;
#pragma unroll
          for (std::uint32_t sd = 0u; sd < kSplitD; ++sd) psum += ws[sd].part[h][kk];
          v_sc = psum * scale;
        }
        float mx = fmaxf(m_old, v_sc);
#pragma unroll
        for (std::uint32_t o = 1u; o < 16u; o <<= 1) {
          mx = fmaxf(mx, __shfl_xor(mx, o));
        }
        const float e = v_sc == -INFINITY ? 0.0f : __expf(v_sc - mx);
        probs[h * kProbPitch + kk] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (std::uint32_t o = 1u; o < 16u; o <<= 1) sum += __shfl_xor(sum, o);
        if (kk == 0u) {
          const float alpha =
              (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
          l_s[h] = l_s[h] * alpha + sum;
          m_s[h] = mx;
          alpha_s[h] = alpha;
        }
      } else {
        probs[h * kProbPitch + kk] = static_cast<_Float16>(0.0f);
        if (kk == 0u) alpha_s[h] = 0.0f;
      }
    }
    MlaLdsBarrier();

#pragma unroll
    for (std::uint32_t i = 0u; i < 8u; ++i) {
      const float a = alpha_s[2u * i + half];
#pragma unroll
      for (std::uint32_t c = 0u; c < kPvTiles; ++c) acc[c][i] *= a;
    }
    const MlaHalf16 pa = MlaMakeFragFromHalf8(
        *reinterpret_cast<const uint4*>(probs + row * kProbPitch + half * 8u));

    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][0u + half * 8u]) = dv0;
    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][16u + half * 8u]) = dv1;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      std::uint32_t ev[8], od[8];
#pragma unroll
      for (std::uint32_t k = 0u; k < 16u; k += 2u) {
        const std::uint32_t w0 =
            *reinterpret_cast<const std::uint32_t*>(&ws[sub].v_tr[k][2u * row]);
        const std::uint32_t w1 =
            *reinterpret_cast<const std::uint32_t*>(&ws[sub].v_tr[k + 1u][2u * row]);
        ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
        od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
      }
      acc[0] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[0]);
      acc[1] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[1]);
    }

    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][0u + half * 8u]) = dv2;
    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][16u + half * 8u]) = dv3;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      std::uint32_t ev[8], od[8];
#pragma unroll
      for (std::uint32_t k = 0u; k < 16u; k += 2u) {
        const std::uint32_t w0 =
            *reinterpret_cast<const std::uint32_t*>(&ws[sub].v_tr[k][2u * row]);
        const std::uint32_t w1 =
            *reinterpret_cast<const std::uint32_t*>(&ws[sub].v_tr[k + 1u][2u * row]);
        ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
        od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
      }
      acc[2] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[2]);
      acc[3] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[3]);
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  }

  if constexpr (kSplit) {
#pragma unroll
    for (std::uint32_t i = 0u; i < 8u; ++i) {
      const std::uint32_t h = 2u * i + half;
      const std::uint64_t slot =
          (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * n_splits +
          split;
      float* prow = part_out + slot * kQ8Dv + sub * 64u + 2u * row;
#pragma unroll
      for (std::uint32_t c = 0u; c < kPvTiles; c += 2u) {
        *reinterpret_cast<float2*>(prow + c * 16u) =
            make_float2(acc[c][i], acc[c + 1u][i]);
      }
    }
    if (tid < kHeads) {
      const std::uint64_t slot =
          (static_cast<std::uint64_t>(t) * total_heads + (h0 + tid)) * n_splits +
          split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (std::uint32_t i = 0u; i < 8u; ++i) {
      const std::uint32_t h = 2u * i + half;
      const float l = l_s[h];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      if constexpr (kOutHalf) {
        __half* orow =
            static_cast<__half*>(out) +
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * kQ8Dv +
            sub * 64u + 2u * row;
#pragma unroll
        for (std::uint32_t c = 0u; c < kPvTiles; c += 2u) {
          *reinterpret_cast<std::uint32_t*>(orow + c * 16u) =
              Q8PackHalf2Rne(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      } else {
        float* orow =
            static_cast<float*>(out) +
            (static_cast<std::uint64_t>(t) * total_heads + (h0 + h)) * kQ8Dv +
            sub * 64u + 2u * row;
#pragma unroll
        for (std::uint32_t c = 0u; c < kPvTiles; c += 2u) {
          *reinterpret_cast<float2*>(orow + c * 16u) =
              make_float2(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      }
    }
  }
}

template <bool kOutHalf>
__global__ __launch_bounds__(256) void MlaSplitCombineQ8(
    const float* __restrict__ part_out, const float* __restrict__ part_m,
    const float* __restrict__ part_l, void* __restrict__ out,
    std::uint32_t heads, std::uint32_t n_splits) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t d0 = threadIdx.x;
  const std::uint64_t base_ml =
      (static_cast<std::uint64_t>(t) * heads + h) * n_splits;
  float m_max = -INFINITY;
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    if (part_l[base_ml + s] > 0.0f) m_max = fmaxf(m_max, part_m[base_ml + s]);
  }
  float l_tot = 0.0f;
  float w[kMaxQ8Splits];
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    const float ls = part_l[base_ml + s];
    if (ls > 0.0f) {
      const float e = __expf(part_m[base_ml + s] - m_max);
      w[s] = e;
      l_tot += ls * e;
    } else {
      w[s] = 0.0f;
    }
  }
  const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (std::uint32_t s = 0; s < n_splits; ++s) {
    if (w[s] != 0.0f) {
      const float* p = part_out + (base_ml + s) * kQ8Dv;
      acc0 += w[s] * p[d0];
      acc1 += w[s] * p[d0 + 256u];
    }
  }
  if constexpr (kOutHalf) {
    __half* dst = static_cast<__half*>(out) +
                  (static_cast<std::uint64_t>(t) * heads + h) * kQ8Dv;
    dst[d0] = Q8FloatToHalfRne(acc0 * inv);
    dst[d0 + 256u] = Q8FloatToHalfRne(acc1 * inv);
  } else {
    float* dst = static_cast<float*>(out) +
                 (static_cast<std::uint64_t>(t) * heads + h) * kQ8Dv;
    dst[d0] = acc0 * inv;
    dst[d0 + 256u] = acc1 * inv;
  }
}

struct Q8SplitScratch {
  float* part_out{nullptr};
  float* part_m{nullptr};
  float* part_l{nullptr};
  std::uint32_t cap_head_splits{0};
};

Q8SplitScratch g_q8_split;

bool EnsureQ8SplitScratch(std::uint32_t need_head_splits) {
  if (g_q8_split.part_out != nullptr &&
      g_q8_split.cap_head_splits >= need_head_splits) {
    return true;
  }
  const std::uint32_t next_cap = std::max<std::uint32_t>(need_head_splits, 4096u);
  Q8SplitScratch next;
  const bool ok =
      hipMalloc(&next.part_out,
                static_cast<size_t>(next_cap) * kQ8Dv * sizeof(float)) ==
          hipSuccess &&
      hipMalloc(&next.part_m, static_cast<size_t>(next_cap) * sizeof(float)) ==
          hipSuccess &&
      hipMalloc(&next.part_l, static_cast<size_t>(next_cap) * sizeof(float)) ==
          hipSuccess;
  if (!ok) {
    (void)hipFree(next.part_out);
    (void)hipFree(next.part_m);
    (void)hipFree(next.part_l);
    return false;
  }
  next.cap_head_splits = next_cap;
  Q8SplitScratch old = g_q8_split;
  g_q8_split = next;
  if (old.part_out != nullptr) {
    (void)hipDeviceSynchronize();
    (void)hipFree(old.part_out);
    (void)hipFree(old.part_m);
    (void)hipFree(old.part_l);
  }
  return true;
}

// Mirrors the F16 dispatcher's split-KV policy: only short passes (n_tokens
// <= 64) split, and never more splits than the ring of part slots allows.
std::uint32_t PickQ8Splits(std::uint32_t n_tokens, std::uint32_t max_keys,
                           bool has_sel, bool tree) {
  if (n_tokens == 0u || n_tokens > 64u || max_keys == 0u) return 1u;
  const std::uint32_t cap = std::min<std::uint32_t>(
      kMaxQ8Splits, std::max<std::uint32_t>(1u, 512u / n_tokens));
  const std::uint32_t by_tiles =
      std::max<std::uint32_t>(1u, (max_keys + kQ8Tile - 1u) / kQ8Tile);
  const std::uint32_t lim = std::min(cap, by_tiles);
  if (lim <= 1u) return 1u;
  if (tree) {
    const std::uint32_t want =
        (has_sel || max_keys > 512u) ? 8u : 4u;
    return std::max<std::uint32_t>(1u, std::min(want, lim));
  }
  // The F16 dispatcher's short-pass branch: up to 8 KV splits for a handful of
  // tokens over a long enough history.
  if (n_tokens <= 16u && max_keys >= 512u) {
    return std::min<std::uint32_t>(8u, lim);
  }
  if (max_keys <= 128u) return 1u;
  std::uint32_t want = 1u;
  if (n_tokens == 1u) {
    want = has_sel ? 8u : 4u;
  } else if (n_tokens <= 8u) {
    want = has_sel ? 5u : 4u;
  } else if (n_tokens <= 24u) {
    want = 4u;
  } else {
    want = has_sel ? 4u : 2u;
  }
  return std::max<std::uint32_t>(1u, std::min(want, lim));
}

// The register-direct kernel is the default; HY4_Q8_STAGED=1 selects the
// LDS-staged one (kept for A/B work and for the parity suite).
bool Q8UseStaged() {
  const char* v = std::getenv("HY4_Q8_STAGED");
  return v != nullptr && v[0] != '0';
}

template <bool kMulti, bool kOutHalf, bool kTree>
int DispatchMlaPrefillQ8(const _Float16* qh, const Hy4Q8KvRow* keys_single,
                         const Hy4Q8KvRow* const* keys_by_state,
                         const std::uint32_t* tok_state,
                         const std::int32_t* q_pos_t, std::uint32_t ring,
                         std::int32_t lo, std::int32_t q_pos0,
                         std::uint32_t window, const std::int32_t* sel,
                         std::uint32_t n_sel, const float* sinks, float scale,
                         void* out, std::uint32_t n_tokens, std::uint32_t heads,
                         std::uint32_t max_keys,
                         const std::uint64_t* anc_packed = nullptr,
                         std::int32_t tree_base = 0) {
  std::uint32_t n_splits =
      PickQ8Splits(n_tokens, max_keys, sel != nullptr, kTree);
  if (n_splits > 1u &&
      !EnsureQ8SplitScratch(n_tokens * heads * n_splits)) {
    n_splits = 1u;
  }
  const dim3 grid(n_tokens, heads / 16u, n_splits);
  float* part_out = n_splits > 1u ? g_q8_split.part_out : nullptr;
  float* part_m = n_splits > 1u ? g_q8_split.part_m : nullptr;
  float* part_l = n_splits > 1u ? g_q8_split.part_l : nullptr;
  const bool staged = Q8UseStaged();
  if (n_splits > 1u) {
    if (staged) {
      MlaPrefillQ8Kernel<kMulti, true, kOutHalf, kTree><<<grid, 256>>>(
          qh, keys_single, keys_by_state, tok_state, q_pos_t, ring, lo, q_pos0,
          window, sel, n_sel, sinks, scale, out, part_out, part_m, part_l,
          heads, n_splits, anc_packed, tree_base, n_tokens);
    } else {
      MlaPrefillQ8FastKernel<kMulti, true, kOutHalf, kTree><<<grid, 256>>>(
          qh, keys_single, keys_by_state, tok_state, q_pos_t, ring, lo, q_pos0,
          window, sel, n_sel, sinks, scale, out, part_out, part_m, part_l,
          heads, n_splits, anc_packed, tree_base, n_tokens);
    }
  } else {
    if (staged) {
      MlaPrefillQ8Kernel<kMulti, false, kOutHalf, kTree><<<grid, 256>>>(
          qh, keys_single, keys_by_state, tok_state, q_pos_t, ring, lo, q_pos0,
          window, sel, n_sel, sinks, scale, out, nullptr, nullptr, nullptr,
          heads, 1u, anc_packed, tree_base, n_tokens);
    } else {
      MlaPrefillQ8FastKernel<kMulti, false, kOutHalf, kTree><<<grid, 256>>>(
          qh, keys_single, keys_by_state, tok_state, q_pos_t, ring, lo, q_pos0,
          window, sel, n_sel, sinks, scale, out, nullptr, nullptr, nullptr,
          heads, 1u, anc_packed, tree_base, n_tokens);
    }
  }
  if (n_splits > 1u) {
    MlaSplitCombineQ8<kOutHalf><<<dim3(n_tokens, heads), 256>>>(
        part_out, part_m, part_l, out, heads, n_splits);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

std::uint32_t Q8MaxKeysDense(std::int32_t q_pos0, std::uint32_t n_tokens,
                             std::int32_t lo, std::uint32_t window) {
  const std::int32_t last_p = q_pos0 + static_cast<std::int32_t>(n_tokens) - 1;
  if (last_p < lo) return 0u;
  const std::uint32_t span = static_cast<std::uint32_t>(last_p - lo + 1);
  return window != 0u ? std::min(window, span) : span;
}

// ---------------------------------------------------------------------------
// DFly2 block attention: Q8 target history + the FP16 draft block. One
// workgroup handles 8 block tokens x 4 heads = 32 query rows, staging each key
// (dequantised Q8 row or FP16 block row) once for all of them.
// ---------------------------------------------------------------------------
template <bool kSplit, bool kCausal = false>
__global__ __launch_bounds__(512) void DflyMlaQ8Kernel(
    const _Float16* __restrict__ q_abs, const _Float16* __restrict__ block_kv,
    Hy4DflyMlaMeta12 meta, std::uint32_t ring, const float* __restrict__ sinks,
    float scale, float* __restrict__ out, float* __restrict__ part_out,
    float* __restrict__ part_m, float* __restrict__ part_l, std::uint32_t heads,
    std::uint32_t n_splits) {
  constexpr std::uint32_t kBlock = 8u;
  constexpr std::uint32_t kHeadsWg = 4u;
  constexpr std::uint32_t kQRows = kBlock * kHeadsWg;
  constexpr std::uint32_t kTile = kQ8Tile;
  constexpr std::uint32_t kSplitD = kQ8SplitD;
  constexpr std::uint32_t kProbPitch = kTile + 8u;
  constexpr std::uint32_t kThreads = 512u;
  constexpr std::uint32_t kPvTiles = kQ8Dv / kSplitD / 16u;
  constexpr std::uint32_t kUnits = kTile * (kQ8Dk / 8u);  // 16 * 72
  constexpr std::uint32_t kGroups = (kUnits + kThreads - 1u) / kThreads;

  __shared__ __align__(16) _Float16 kt[kTile * kQ8KtPitch];
  __shared__ __align__(16) _Float16 probs[kQRows * kProbPitch];
  __shared__ float part[kSplitD][kQRows][kTile];
  __shared__ std::int32_t rows[kTile];
  __shared__ float m_s[kQRows], l_s[kQRows], alpha_s[kQRows];

  const std::uint32_t s = blockIdx.x;
  const std::uint32_t h0 = blockIdx.y * kHeadsWg;
  const std::uint32_t split = kSplit ? blockIdx.z : 0u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t row = lane & 15u;
  const std::uint32_t half = lane >> 4u;
  const std::uint32_t hg = (wave / kSplitD) * 16u;
  const std::uint32_t sub = wave % kSplitD;

  const Hy4Q8KvRow* keys_s =
      static_cast<const Hy4Q8KvRow*>(meta.kv_by_session[s]);
  const std::int32_t* sel_s = meta.sel_by_session[s];
  const std::uint32_t n_sel = meta.n_sel[s];
  const std::uint32_t count = n_sel + kBlock;

  std::uint32_t j_begin = 0u;
  std::uint32_t j_end = count;
  if constexpr (kSplit) {
    const std::uint32_t n_tiles = (count + kTile - 1u) / kTile;
    const std::uint32_t tiles_per_split = (n_tiles + n_splits - 1u) / n_splits;
    const std::uint32_t tile_begin = split * tiles_per_split;
    const std::uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0u && j_begin >= j_end) {
      if (tid < kQRows) {
        const std::uint32_t b_tok = tid >> 2u;
        const std::uint32_t head = h0 + (tid & 3u);
        const std::uint64_t slot =
            ((static_cast<std::uint64_t>(s) * kBlock + b_tok) * heads + head) *
                n_splits +
            split;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.0f;
      }
      return;
    }
  }

  MlaHalf16 qa[5];
  {
    const std::uint32_t qr_idx = hg + row;
    const std::uint32_t b_tok = qr_idx >> 2u;
    const std::uint32_t head = h0 + (qr_idx & 3u);
    const _Float16* qr =
        q_abs + ((static_cast<std::uint64_t>(s) * kBlock + b_tok) * heads +
                 head) *
                    kQ8Dk;
#pragma unroll
    for (std::uint32_t st = 0; st < 4u; ++st) {
      qa[st] = MlaLoad16(qr + sub * 64u + st * 16u);
    }
    qa[4] = sub < 4u ? MlaLoad16(qr + kQ8Dv + sub * 16u) : MlaHalf16{};
  }

  if (tid < kQRows) {
    const bool use_sink = (sinks != nullptr) && (!kSplit || split == 0u);
    const std::uint32_t head = h0 + (tid & 3u);
    m_s[tid] = use_sink ? sinks[head] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};
  MlaLdsBarrier();

  if (j_begin < j_end) {
    for (std::uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
      if (tid < kTile) {
        const std::uint32_t j = j0 + tid;
        std::int32_t code = -1;
        if (j < j_end) {
          if (j < n_sel) {
            if (sel_s != nullptr) {
              const std::int32_t p = sel_s[j];
              code = p >= 0
                         ? static_cast<std::int32_t>(
                               static_cast<std::uint32_t>(p) % ring)
                         : -1;
            } else if (keys_s != nullptr) {
              code = static_cast<std::int32_t>(j % ring);
            }
          } else {
            code = -2 - static_cast<std::int32_t>(j - n_sel);
          }
        }
        rows[tid] = code;
      }
      __syncthreads();

      {
        uint4 raw[kGroups];
        __half sc[kGroups];
#pragma unroll
        for (std::uint32_t g = 0; g < kGroups; ++g) {
          const std::uint32_t i = tid + g * kThreads;
          raw[g] = make_uint4(0, 0, 0, 0);
          sc[g] = __float2half(0.0f);
          if (i < kUnits) {
            const std::uint32_t r = i / (kQ8Dk / 8u);
            const std::uint32_t u = i % (kQ8Dk / 8u);
            const std::int32_t code = rows[r];
            if (code >= 0) {
              const Hy4Q8KvRow* krow = keys_s + static_cast<std::uint64_t>(code);
              if (u < 32u) {
                raw[g] = *reinterpret_cast<const uint4*>(krow->qs + u * 16u);
                sc[g] = krow->scales[u >> 1u];
              } else if (u < 40u) {
                raw[g] = *reinterpret_cast<const uint4*>(krow->kpe +
                                                         (u - 32u) * 8u);
              }
            } else if (code <= -2) {
              const std::uint32_t b_key = static_cast<std::uint32_t>(-2 - code);
              raw[g] = *reinterpret_cast<const uint4*>(
                  block_kv +
                  (static_cast<std::uint64_t>(s) * kBlock + b_key) * kQ8Dk +
                  u * 8u);
            }
          }
        }
#pragma unroll
        for (std::uint32_t g = 0; g < kGroups; ++g) {
          const std::uint32_t i = tid + g * kThreads;
          if (i >= kUnits) continue;
          const std::uint32_t r = i / (kQ8Dk / 8u);
          const std::uint32_t u = i % (kQ8Dk / 8u);
          const std::int32_t code = rows[r];
          _Float16* dst = kt + r * kQ8KtPitch;
          if (code >= 0) {
            if (u < 32u) {
              Q8Dequant16(raw[g], __half2float(sc[g]), dst + u * 16u);
            } else if (u < 40u) {
              *reinterpret_cast<uint4*>(dst + kQ8Dv + (u - 32u) * 8u) = raw[g];
            }
          } else {
            // FP16 draft-block row, or zeros for an empty slot (raw is then
            // all zero, so P.V sees 0 * 0 rather than stale LDS).
            *reinterpret_cast<uint4*>(dst + u * 8u) = raw[g];
          }
        }
      }
      __syncthreads();

      {
        MlaFloat8 sc = {};
        const _Float16* kr = kt + row * kQ8KtPitch;
#pragma unroll
        for (std::uint32_t st = 0; st < 4u; ++st) {
          sc = MlaWmma(qa[st], MlaLoad16(kr + sub * 64u + st * 16u), sc);
        }
        if (sub < 4u) {
          sc = MlaWmma(qa[4], MlaLoad16(kr + kQ8Dv + sub * 16u), sc);
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8u; ++i) {
          part[sub][hg + 2u * i + half][row] = sc[i];
        }
      }
      __syncthreads();

      {
        constexpr std::uint32_t kLanes = kThreads / kQRows;  // 16
        const std::uint32_t qr_idx = tid / kLanes;
        const std::uint32_t k_idx = tid % kLanes;
        const float m_old = m_s[qr_idx];
        float v = -INFINITY;
        const std::int32_t code = rows[k_idx];
        const bool keep =
            kCausal ? (code >= 0 ||
                       (code <= -2 &&
                        static_cast<std::uint32_t>(-2 - code) <= (qr_idx >> 2u)))
                    : (code != -1);
        if (keep) {
          float psum = 0.0f;
#pragma unroll
          for (std::uint32_t sd = 0; sd < kSplitD; ++sd) {
            psum += part[sd][qr_idx][k_idx];
          }
          v = psum * scale;
        }
        float mx = fmaxf(m_old, v);
#pragma unroll
        for (std::uint32_t o = 1u; o < kLanes; o <<= 1u) {
          mx = fmaxf(mx, __shfl_xor(mx, o));
        }
        const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
        probs[qr_idx * kProbPitch + k_idx] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (std::uint32_t o = 1u; o < kLanes; o <<= 1u) {
          sum += __shfl_xor(sum, o);
        }
        if (k_idx == 0u) {
          const float alpha =
              (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
          l_s[qr_idx] = l_s[qr_idx] * alpha + sum;
          m_s[qr_idx] = mx;
          alpha_s[qr_idx] = alpha;
        }
      }
      __syncthreads();

#pragma unroll
      for (std::uint32_t i = 0; i < 8u; ++i) {
        const float a = alpha_s[hg + 2u * i + half];
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
      }
      {
        const MlaHalf16 pa = MlaLoad16(probs + (hg + row) * kProbPitch);
#pragma unroll
        for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
          const std::uint32_t d = sub * (kQ8Dv / kSplitD) + c * 16u + 2u * row;
          std::uint32_t ev[8], od[8];
#pragma unroll
          for (std::uint32_t k = 0; k < 16u; k += 2u) {
            const std::uint32_t w0 =
                *reinterpret_cast<const std::uint32_t*>(kt + k * kQ8KtPitch + d);
            const std::uint32_t w1 = *reinterpret_cast<const std::uint32_t*>(
                kt + (k + 1u) * kQ8KtPitch + d);
            ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
            od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
          }
          acc[c] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[c]);
          acc[c + 1u] =
              MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[c + 1u]);
        }
      }
      __syncthreads();
    }
  }

  if constexpr (kSplit) {
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t qr_idx = hg + 2u * i + half;
      const std::uint32_t b_tok = qr_idx >> 2u;
      const std::uint32_t head = h0 + (qr_idx & 3u);
      const std::uint64_t slot =
          ((static_cast<std::uint64_t>(s) * kBlock + b_tok) * heads + head) *
              n_splits +
          split;
      float* prow =
          part_out + slot * kQ8Dv + sub * (kQ8Dv / kSplitD) + 2u * row;
#pragma unroll
      for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
        prow[c * 16u] = acc[c][i];
        prow[c * 16u + 1u] = acc[c + 1u][i];
      }
    }
    if (tid < kQRows) {
      const std::uint32_t b_tok = tid >> 2u;
      const std::uint32_t head = h0 + (tid & 3u);
      const std::uint64_t slot =
          ((static_cast<std::uint64_t>(s) * kBlock + b_tok) * heads + head) *
              n_splits +
          split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t qr_idx = hg + 2u * i + half;
      const std::uint32_t b_tok = qr_idx >> 2u;
      const std::uint32_t head = h0 + (qr_idx & 3u);
      const float l = l_s[qr_idx];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      float* orow = out + ((static_cast<std::uint64_t>(s) * kBlock + b_tok) *
                               heads +
                           head) *
                              kQ8Dv +
                    sub * (kQ8Dv / kSplitD) + 2u * row;
#pragma unroll
      for (std::uint32_t c = 0; c < kPvTiles; c += 2u) {
        orow[c * 16u] = acc[c][i] * inv;
        orow[c * 16u + 1u] = acc[c + 1u][i] * inv;
      }
    }
  }
}

bool Q8AttnArgs(const void* q, const void* keys, const void* out,
                std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t ring,
                std::uint32_t dk, std::uint32_t dv) {
  return q != nullptr && keys != nullptr && out != nullptr && n_tokens != 0u &&
         heads != 0u && ring != 0u && dk == kQ8Dk && dv == kQ8Dv &&
         (heads == 16u || heads == 32u);
}

}  // namespace

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------
extern "C" int hy4_kv_store_q8kv(const float* kv, const float* norm_weight,
                                 void* cache, std::uint32_t n_tokens,
                                 std::uint32_t kv_width, std::uint32_t v_width,
                                 std::uint32_t rot, std::uint32_t pos0,
                                 std::uint32_t cache_row0,
                                 std::uint32_t ring_capacity, float theta_base,
                                 float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      n_tokens == 0u || v_width != kQ8Dv || rot != kQ8Rot ||
      kv_width != v_width + rot) {
    return 0;
  }
  KvStoreQ8Kernel<kStorePos0><<<n_tokens, 256>>>(
      kv, norm_weight, static_cast<Hy4Q8KvRow*>(cache), nullptr, nullptr,
      nullptr, nullptr, nullptr, Hy4DeviceRope{}, v_width, rot, pos0,
      cache_row0, ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_q8kv_mrope(
    const float* kv, const float* norm_weight, void* cache,
    std::uint32_t n_tokens, std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t rot, std::uint32_t pos0, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, const void* rope_meta, float theta_base,
    float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      rope_meta == nullptr || n_tokens == 0u || v_width != kQ8Dv ||
      rot != kQ8Rot || kv_width != v_width + rot) {
    return 0;
  }
  const Hy4DeviceRope rope = *static_cast<const Hy4DeviceRope*>(rope_meta);
  KvStoreQ8Kernel<kStoreMrope><<<n_tokens, 256>>>(
      kv, norm_weight, static_cast<Hy4Q8KvRow*>(cache), nullptr, nullptr,
      nullptr, nullptr, nullptr, rope, v_width, rot, pos0, cache_row0,
      ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_q8kv_pos(
    const float* kv, const float* norm_weight, void* cache,
    const std::int32_t* pos, std::uint32_t n_tokens, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache == nullptr ||
      pos == nullptr || n_tokens == 0u || v_width != kQ8Dv || rot != kQ8Rot ||
      kv_width != v_width + rot) {
    return 0;
  }
  KvStoreQ8Kernel<kStorePosArr><<<n_tokens, 256>>>(
      kv, norm_weight, static_cast<Hy4Q8KvRow*>(cache), nullptr, nullptr,
      nullptr, pos, nullptr, Hy4DeviceRope{}, v_width, rot, 0u, cache_row0,
      ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_kv_store_q8kv_multi(
    const float* kv, const float* norm_weight, void* const* cache_by_state,
    const std::uint32_t* tok_state, const std::int32_t* cache_row_t,
    const std::uint32_t* rope_pos_t, std::uint32_t n_tokens,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t ring_capacity, float theta_base, float eps) {
  if (kv == nullptr || norm_weight == nullptr || cache_by_state == nullptr ||
      tok_state == nullptr || cache_row_t == nullptr || rope_pos_t == nullptr ||
      n_tokens == 0u || v_width != kQ8Dv || rot != kQ8Rot ||
      kv_width != v_width + rot) {
    return 0;
  }
  KvStoreQ8Kernel<kStoreMulti><<<n_tokens, 256>>>(
      kv, norm_weight, nullptr,
      reinterpret_cast<Hy4Q8KvRow* const*>(cache_by_state), tok_state,
      cache_row_t, nullptr, rope_pos_t, Hy4DeviceRope{}, v_width, rot, 0u, 0u,
      ring_capacity, theta_base, eps);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Tree compaction + DFly gather
// ---------------------------------------------------------------------------
extern "C" int hy4_compact_tree_kv_q8kv(const Hy4TreeKvCompactMeta* meta,
                                        std::uint32_t n_layers,
                                        std::uint32_t base,
                                        std::uint32_t count_acc) {
  if (meta == nullptr || n_layers == 0u || n_layers > 64u || count_acc == 0u ||
      count_acc > 16u) {
    return 0;
  }
  const Hy4TreeKvCompactMeta m = *meta;
  CompactTreeKvQ8Kernel<<<n_layers, 256>>>(m, base, count_acc);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_gather_q8kv_to_half(const void* kv_q8,
                                            const std::int32_t* sel,
                                            std::uint32_t n_sel,
                                            std::uint32_t kv_width,
                                            std::uint32_t ring, void* out_f16) {
  if (kv_q8 == nullptr || out_f16 == nullptr || n_sel == 0u ||
      kv_width != kQ8Dk || ring == 0u) {
    return 0;
  }
  DflyGatherQ8Kernel<<<dim3(1u, n_sel), 256>>>(
      static_cast<const Hy4Q8KvRow*>(kv_q8), sel, ring,
      static_cast<__half*>(out_f16));
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// ---------------------------------------------------------------------------
// MLA prefill / decode / multi / tree
// ---------------------------------------------------------------------------
extern "C" int hy4_mla_prefill_q8kv(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (!Q8AttnArgs(q, keys, out, n_tokens, heads, ring, dk, dv) ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const std::int32_t last_p = q_pos0 + static_cast<std::int32_t>(n_tokens) - 1;
  std::uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<std::int32_t>(n_sel)) {
    max_keys = n_sel;
  } else {
    max_keys = Q8MaxKeysDense(q_pos0, n_tokens, lo, window);
  }
  return DispatchMlaPrefillQ8<false, false, false>(
      static_cast<const _Float16*>(q), static_cast<const Hy4Q8KvRow*>(keys),
      nullptr, nullptr, nullptr, ring, lo, q_pos0, window, sel, n_sel, sinks,
      scale, out, n_tokens, heads, max_keys);
}

extern "C" int hy4_mla_prefill_q8kv_out_half(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (!Q8AttnArgs(q, keys, out_f16, n_tokens, heads, ring, dk, dv) ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const std::int32_t last_p = q_pos0 + static_cast<std::int32_t>(n_tokens) - 1;
  std::uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<std::int32_t>(n_sel)) {
    max_keys = n_sel;
  } else {
    max_keys = Q8MaxKeysDense(q_pos0, n_tokens, lo, window);
  }
  return DispatchMlaPrefillQ8<false, true, false>(
      static_cast<const _Float16*>(q), static_cast<const Hy4Q8KvRow*>(keys),
      nullptr, nullptr, nullptr, ring, lo, q_pos0, window, sel, n_sel, sinks,
      scale, out_f16, n_tokens, heads, max_keys);
}

extern "C" int hy4_mla_prefill_q8kv_multi(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint) {
  if (!Q8AttnArgs(q, keys_by_state, out, n_tokens, heads, ring, dk, dv) ||
      tok_state == nullptr || q_pos_t == nullptr ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  std::uint32_t max_keys = max_keys_hint;
  if (max_keys == 0u) {
    max_keys = sel != nullptr ? n_sel : (window != 0u ? window : 2048u);
  }
  return DispatchMlaPrefillQ8<true, false, false>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const Hy4Q8KvRow* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out, n_tokens,
      heads, max_keys);
}

extern "C" int hy4_mla_prefill_q8kv_multi_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint) {
  if (!Q8AttnArgs(q, keys_by_state, out_f16, n_tokens, heads, ring, dk, dv) ||
      tok_state == nullptr || q_pos_t == nullptr ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  std::uint32_t max_keys = max_keys_hint;
  if (max_keys == 0u) {
    max_keys = sel != nullptr ? n_sel : (window != 0u ? window : 2048u);
  }
  return DispatchMlaPrefillQ8<true, true, false>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const Hy4Q8KvRow* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out_f16, n_tokens,
      heads, max_keys);
}

extern "C" int hy4_mla_prefill_tree_q8kv(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base, std::uint32_t ring,
    std::int32_t lo, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (!Q8AttnArgs(q, keys, out, n_tokens, heads, ring, dk, dv) ||
      q_pos_t == nullptr || anc_packed == nullptr || n_tokens > 16u ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const std::int32_t last_p = tree_base + static_cast<std::int32_t>(n_tokens) - 1;
  std::uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<std::int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const std::uint32_t span = static_cast<std::uint32_t>(last_p - lo + 1);
    max_keys = window != 0u ? std::min(window, span) : span;
  }
  return DispatchMlaPrefillQ8<false, false, true>(
      static_cast<const _Float16*>(q), static_cast<const Hy4Q8KvRow*>(keys),
      nullptr, nullptr, q_pos_t, ring, lo, tree_base, window, sel, n_sel, sinks,
      scale, out, n_tokens, heads, max_keys, anc_packed, tree_base);
}

extern "C" int hy4_mla_prefill_tree_q8kv_out_half(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base, std::uint32_t ring,
    std::int32_t lo, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (!Q8AttnArgs(q, keys, out_f16, n_tokens, heads, ring, dk, dv) ||
      q_pos_t == nullptr || anc_packed == nullptr || n_tokens > 16u ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const std::int32_t last_p = tree_base + static_cast<std::int32_t>(n_tokens) - 1;
  std::uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<std::int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const std::uint32_t span = static_cast<std::uint32_t>(last_p - lo + 1);
    max_keys = window != 0u ? std::min(window, span) : span;
  }
  return DispatchMlaPrefillQ8<false, true, true>(
      static_cast<const _Float16*>(q), static_cast<const Hy4Q8KvRow*>(keys),
      nullptr, nullptr, q_pos_t, ring, lo, tree_base, window, sel, n_sel, sinks,
      scale, out_f16, n_tokens, heads, max_keys, anc_packed, tree_base);
}

// ---------------------------------------------------------------------------
// Sparse cells / ring fallback attention
// ---------------------------------------------------------------------------
extern "C" int hy4_mla_attention_cells_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells, const std::int32_t* cells,
    std::uint32_t heads, std::uint32_t kv_width, std::uint32_t v_width,
    float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      cells == nullptr || out == nullptr || scores == nullptr ||
      n_tokens == 0u || n_cells == 0u || heads == 0u || kv_width != kQ8Dk ||
      v_width != kQ8Dv) {
    return 0;
  }
  const auto* cache = static_cast<const Hy4Q8KvRow*>(k_cache);
  constexpr std::uint32_t kWarps = 8u;
  const std::uint64_t warps =
      static_cast<std::uint64_t>(n_tokens) * heads * n_cells;
  Q8ScoresKernel<<<static_cast<unsigned>((warps + kWarps - 1u) / kWarps),
                   256>>>(q, cache, cells, n_tokens, n_cells, 0u, 0u, heads,
                          0u, 0u, scale, scores);
  if (!hy4_softmax_rows(scores, sinks, n_tokens, heads, n_cells)) return 0;
  return LaunchQ8MqaValue(scores, cache, cells, n_tokens, n_cells, heads, 0u,
                          0u, out);
}

extern "C" int hy4_mla_attention_cells_batch_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t stride, const std::int32_t* cells,
    const std::uint32_t* counts, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      cells == nullptr || counts == nullptr || out == nullptr ||
      scores == nullptr || n_tokens == 0u || stride == 0u || heads == 0u ||
      kv_width != kQ8Dk || v_width != kQ8Dv) {
    return 0;
  }
  const auto* cache = static_cast<const Hy4Q8KvRow*>(k_cache);
  constexpr std::uint32_t kWarps = 8u;
  const std::uint64_t warps =
      static_cast<std::uint64_t>(n_tokens) * heads * stride;
  Q8ScoresBatchKernel<<<static_cast<unsigned>((warps + kWarps - 1u) / kWarps),
                        256>>>(q, cache, cells, counts, n_tokens, stride, heads,
                               scale, scores);
  Q8OutBatchKernel<<<dim3(n_tokens, heads), 32>>>(
      scores, sinks, cache, cells, counts, stride, heads, out);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_mla_attention_ring_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window, std::uint32_t ring_capacity,
    float scale, float* out, float* scores) {
  if (q == nullptr || k_cache == nullptr || sinks == nullptr ||
      out == nullptr || scores == nullptr || n_tokens == 0u || n_raw == 0u ||
      heads == 0u || kv_width != kQ8Dk || v_width != kQ8Dv) {
    return 0;
  }
  const auto* cache = static_cast<const Hy4Q8KvRow*>(k_cache);
  constexpr std::uint32_t kWarps = 8u;
  const std::uint64_t warps =
      static_cast<std::uint64_t>(n_tokens) * heads * n_raw;
  Q8ScoresKernel<<<static_cast<unsigned>((warps + kWarps - 1u) / kWarps),
                   256>>>(q, cache, nullptr, n_tokens, n_raw, q_pos0,
                          cache_start, heads, window, ring_capacity, scale,
                          scores);
  if (!hy4_softmax_rows(scores, sinks, n_tokens, heads, n_raw)) return 0;
  return LaunchQ8MqaValue(scores, cache, nullptr, n_tokens, n_raw, heads,
                          ring_capacity, cache_start, out);
}

// ---------------------------------------------------------------------------
// DFly2 block attention, 1..16 sessions
// ---------------------------------------------------------------------------
template <bool kCausal>
int LaunchDflyMlaQ8(const void* q_abs_f16, const void* block_kv_f16,
                    const Hy4DflyMlaMeta12* meta, std::uint32_t n_sessions,
                    std::uint32_t block_size, std::uint32_t ring,
                    const float* sinks, float scale, float* out,
                    std::uint32_t heads, std::uint32_t dk, std::uint32_t dv) {
  if (q_abs_f16 == nullptr || block_kv_f16 == nullptr || meta == nullptr ||
      out == nullptr || n_sessions == 0u || n_sessions > 16u ||
      block_size != 8u || ring == 0u || dk != kQ8Dk || dv != kQ8Dv ||
      (heads != 16u && heads != 32u)) {
    return 0;
  }
  std::uint32_t max_keys = block_size;
  for (std::uint32_t s = 0; s < n_sessions; ++s) {
    max_keys = std::max(max_keys, meta->n_sel[s] + block_size);
  }
  const std::uint32_t max_by_tiles =
      std::max<std::uint32_t>(1u, (max_keys + kQ8Tile - 1u) / kQ8Tile);
  const std::uint32_t n_tokens = n_sessions * block_size;
  std::uint32_t n_splits = 1u;
  if (max_keys > 128u) {
    const std::uint32_t want = n_sessions <= 2u ? 8u : 4u;
    const std::uint32_t cap = std::min<std::uint32_t>(
        kMaxQ8Splits, std::max<std::uint32_t>(1u, 512u / n_tokens));
    n_splits = std::max<std::uint32_t>(1u, std::min({want, max_by_tiles, cap}));
  }
  if (n_splits > 1u && !EnsureQ8SplitScratch(n_tokens * heads * n_splits)) {
    n_splits = 1u;
  }
  const dim3 grid(n_sessions, heads / 4u, n_splits);
  const Hy4DflyMlaMeta12 m = *meta;
  const auto* qh = static_cast<const _Float16*>(q_abs_f16);
  const auto* bkv = static_cast<const _Float16*>(block_kv_f16);
  if (n_splits > 1u) {
    DflyMlaQ8Kernel<true, kCausal><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, g_q8_split.part_out,
        g_q8_split.part_m, g_q8_split.part_l, heads, n_splits);
    MlaSplitCombineQ8<false><<<dim3(n_tokens, heads), 256>>>(
        g_q8_split.part_out, g_q8_split.part_m, g_q8_split.part_l, out, heads,
        n_splits);
  } else {
    DflyMlaQ8Kernel<false, kCausal><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, nullptr, nullptr, nullptr, heads,
        1u);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_mla_q8kv(const void* q_abs_f16, const void* block_kv_f16,
                                 const Hy4DflyMlaMeta12* meta,
                                 std::uint32_t n_sessions,
                                 std::uint32_t block_size, std::uint32_t ring,
                                 const float* sinks, float scale, float* out,
                                 std::uint32_t heads, std::uint32_t dk,
                                 std::uint32_t dv) {
  return LaunchDflyMlaQ8<false>(q_abs_f16, block_kv_f16, meta, n_sessions,
                                block_size, ring, sinks, scale, out, heads, dk,
                                dv);
}

extern "C" int hy4_dfly_mla_q8kv_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta12* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  return LaunchDflyMlaQ8<true>(q_abs_f16, block_kv_f16, meta, n_sessions,
                               block_size, ring, sinks, scale, out, heads, dk,
                               dv);
}
