// Fused MLA prefill attention for Hy4 Flash, adapted from the
// franzmoca/hy4-gufo-extension MlaPrefill kernel (MIT).  One block handles
// one token and a group of 16 or 32 heads: it walks that token's own keys in
// 32-key tiles, keeps Q in registers, stages each key tile in LDS, runs
// QK on WMMA split across waves, does the FP32 online softmax in LDS, and
// accumulates P.V on WMMA.  No score or probability matrix reaches DRAM.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace {

using MlaHalf16 =
    __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using MlaFloat8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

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

__device__ __forceinline__ uint32_t MlaOtherHalf(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

__device__ __forceinline__ MlaHalf16 MlaMakeFragFromHalf8(uint4 own) {
  const uint32_t o0 = MlaOtherHalf(own.x);
  const uint32_t o1 = MlaOtherHalf(own.y);
  const uint32_t o2 = MlaOtherHalf(own.z);
  const uint32_t o3 = MlaOtherHalf(own.w);
  if ((threadIdx.x & 31u) < 16u) {
    const uint32_t w[8] = {own.x, own.y, own.z, own.w, o0, o1, o2, o3};
    return __builtin_bit_cast(MlaHalf16, w);
  } else {
    const uint32_t w[8] = {o0, o1, o2, o3, own.x, own.y, own.z, own.w};
    return __builtin_bit_cast(MlaHalf16, w);
  }
}

__device__ __forceinline__ void MlaLdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Hardware IEEE-754 Round-to-Nearest-Even conversion unaffected by -ffast-math
// (under __FAST_MATH__, ROCm's __floats2half2_rn emits v_cvt_pkrtz_f16_f32!).
__device__ __forceinline__ uint32_t PackHalf2Rne(float v0, float v1) {
  asm volatile("" : "+v"(v0), "+v"(v1));
  uint16_t h0, h1;
  asm volatile("v_cvt_f16_f32_e32 %0, %1" : "=v"(h0) : "v"(v0));
  asm volatile("v_cvt_f16_f32_e32 %0, %1" : "=v"(h1) : "v"(v1));
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
}

__device__ __forceinline__ __half FloatToHalfRne(float v) {
  asm volatile("" : "+v"(v));
  uint16_t h;
  asm volatile("v_cvt_f16_f32_e32 %0, %1" : "=v"(h) : "v"(v));
  return __ushort_as_half(h);
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src,
                                  _Float16* __restrict__ dst,
                                  std::uint64_t count) {
  const std::uint64_t i =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = static_cast<_Float16>(src[i]);
}

// The key position of slot j of token t, or -1 when the slot holds no visible
// key: an empty selection slot, a future key or a key outside the window.
__device__ __forceinline__ int32_t MlaKey(const int32_t* sel_t, int32_t first,
                                          uint32_t j, uint32_t count, int32_t p,
                                          int32_t lo_t) {
  if (j >= count) return -1;
  if (!sel_t) return first + (int32_t)j;
  const int32_t k = sel_t[j];
  return k >= lo_t && k <= p ? k : -1;
}

constexpr uint32_t kMlaDk = 576;
constexpr uint32_t kMlaDv = 512;
constexpr uint32_t kMlaSplit = 4;
constexpr uint32_t kMlaKtPitch = kMlaDk + 8;
constexpr uint32_t kMlaQkSteps = kMlaDk / kMlaSplit / 16;
constexpr uint32_t kMlaPvTiles = kMlaDv / kMlaSplit / 16;
constexpr uint32_t kMaxMlaSplits = 16;
constexpr uint32_t kMaxMlaSplitSlots = 512;
// Step 29 Track 3: at most 6 sessions x 16 tree nodes reach the fused
// multi-session tree attention kernel in one launch.
constexpr uint32_t kMultiTreeMaxTokens = 96;

template <uint32_t kHeads, uint32_t kTile, bool kMulti, bool kSplit,
          uint32_t kSplitD = 4, bool kOutHalf = false, bool kTree = false>
__global__ __launch_bounds__(32 * (kHeads / 16) * kSplitD)
    void MlaPrefillKernel(const _Float16* q, const _Float16* keys_single,
                          const _Float16* const* keys_by_state,
                          const uint32_t* tok_state, const int32_t* q_pos_t,
                          uint32_t ring, int32_t lo, int32_t q_pos0,
                          uint32_t window, const int32_t* sel,
                          uint32_t n_sel_in, const float* sinks, float scale,
                          void* out, float* part_out, float* part_m,
                          float* part_l, uint32_t heads, uint32_t n_splits,
                          const uint64_t* anc_packed = nullptr,
                          int32_t tree_base = 0, uint32_t n_tokens_in = 0,
                          const int32_t* tree_base_by_state = nullptr,
                          const int32_t* tree_end_by_state = nullptr) {
  static_assert(kTile == 16 || kTile == 32);
  static_assert(kSplitD == 4 || kSplitD == 8);
  constexpr uint32_t kProbPitch = kTile + 8;
  constexpr uint32_t kWaves = (kHeads / 16) * kSplitD;
  constexpr uint32_t kThreads = 32 * kWaves;
  constexpr uint32_t kPvTiles = kMlaDv / kSplitD / 16;
  constexpr uint32_t kQkSlots = (kSplitD == 4) ? kMlaQkSteps : 5u;
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[kHeads * kProbPitch];
  __shared__ float part[kSplitD][kHeads][kTile];
  __shared__ int32_t rows[kTile];
  __shared__ float m_s[kHeads], l_s[kHeads], alpha_s[kHeads];

  const uint32_t t = blockIdx.x;
  const uint32_t h0 = blockIdx.y * kHeads;
  const uint32_t split = kSplit ? blockIdx.z : 0u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t wave = tid / 32;
  const uint32_t row = lane % 16;
  const uint32_t half = lane / 16;
  const uint32_t hg = (wave / kSplitD) * 16;
  const uint32_t sub = wave % kSplitD;

  const int32_t p =
      (kMulti || kTree) ? q_pos_t[t] : (q_pos0 + static_cast<int32_t>(t));
  const uint64_t anc_u = kTree ? anc_packed[t] : 0ull;
  // Step 29 Track 3: with kMulti the tree window is per session; the
  // `kMulti && kTree` reads vanish at compile time for every other variant, so
  // single-session tree and linear kernels keep identical machine code.
  const uint32_t st_idx = kMulti ? tok_state[t] : 0u;
  const int32_t tbase =
      (kMulti && kTree) ? tree_base_by_state[st_idx] : tree_base;
  const int32_t t_end =
      (kMulti && kTree)
          ? tree_end_by_state[st_idx]
          : (kTree ? (tree_base + static_cast<int32_t>(n_tokens_in)) : 0);
  const _Float16* keys = kMulti ? keys_by_state[st_idx] : keys_single;
  const int32_t lo_t = window ? max(lo, p - (int32_t)window + 1) : lo;
  // A token below n_sel sees at most n_sel earlier positions and selects all
  // of them; the selection buffer is ignored there.
  const int32_t* sel_t =
      sel && p >= (int32_t)n_sel_in ? sel + static_cast<uint64_t>(t) * n_sel_in
                                    : nullptr;
  const uint32_t count = sel_t       ? n_sel_in
                         : p >= lo_t ? static_cast<uint32_t>(p - lo_t + 1)
                                     : 0u;

  uint32_t j_begin = 0;
  uint32_t j_end = count;
  if constexpr (kSplit) {
    const uint32_t n_tiles = (count + kTile - 1) / kTile;
    const uint32_t tiles_per_split = (n_tiles + n_splits - 1) / n_splits;
    const uint32_t tile_begin = split * tiles_per_split;
    const uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0 && j_begin >= j_end) {
      if (tid < kHeads) {
        const uint64_t slot =
            (static_cast<uint64_t>(t) * heads + h0 + tid) * n_splits + split;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.0f;
      }
      return;
    }
  }

  MlaHalf16 qa[kQkSlots];
  if constexpr (kSplitD == 4) {
    const _Float16* qr =
        q + (static_cast<uint64_t>(t) * heads + h0 + hg + row) * kMlaDk +
        sub * (kMlaDk / kSplitD);
#pragma unroll
    for (uint32_t s = 0; s < kMlaQkSteps; ++s) qa[s] = MlaLoad16(qr + s * 16);
  } else {
    const _Float16* qr =
        q + (static_cast<uint64_t>(t) * heads + h0 + hg + row) * kMlaDk;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) qa[s] = MlaLoad16(qr + sub * 64 + s * 16);
    if (sub < 4) qa[4] = MlaLoad16(qr + kMlaDv + sub * 16);
  }
  if (tid < kHeads) {
    // Only split 0 includes the attention sink so log-sum-exp combine never
    // double-counts it across KV splits.
    const bool use_sink = (sinks != nullptr) && (!kSplit || split == 0);
    m_s[tid] = use_sink ? sinks[h0 + tid] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};

  if (j_begin >= j_end) __syncthreads();
  for (uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
    if (tid < kTile) {
      int32_t k = -1;
      if constexpr (kTree) {
        const uint32_t j = j0 + tid;
        if (j < j_end) {
          if (sel_t != nullptr) {
            const int32_t s = sel_t[j];
            if (s >= lo_t && s < t_end) k = s;
          } else {
            const int32_t lk = lo_t + static_cast<int32_t>(j);
            if (lk < tbase) {
              k = lk;
            } else {
              const uint32_t d = static_cast<uint32_t>(lk - tbase);
              k = tbase + static_cast<int32_t>((anc_u >> (4u * d)) & 0xfu);
            }
          }
        }
      } else {
        k = MlaKey(sel_t, lo_t, j0 + tid, j_end, p, lo_t);
      }
      rows[tid] = k >= 0 ? static_cast<int32_t>(static_cast<uint32_t>(k) %
                                                ring)
                         : -1;
    }
    __syncthreads();
    {
      constexpr uint32_t kTotal = kTile * (kMlaDk / 8);
      constexpr uint32_t kGroups = (kTotal + kThreads - 1) / kThreads;
      uint4 v[kGroups];
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        v[g] = make_uint4(0, 0, 0, 0);
        if (i < kTotal) {
          const uint32_t r = i / (kMlaDk / 8);
          const uint32_t c = (i % (kMlaDk / 8)) * 8;
          if (rows[r] >= 0) {
            v[g] = *reinterpret_cast<const uint4*>(
                keys + static_cast<uint64_t>(rows[r]) * kMlaDk + c);
          }
        }
      }
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        if (i < kTotal) {
          *reinterpret_cast<uint4*>(kt + i / (kMlaDk / 8) * kMlaKtPitch +
                                    (i % (kMlaDk / 8)) * 8) = v[g];
        }
      }
    }
    __syncthreads();

    {
      constexpr uint32_t kB = kTile / 16;
      MlaFloat8 sc[kB] = {};
      if constexpr (kSplitD == 4) {
        const _Float16* kr =
            kt + row * kMlaKtPitch + sub * (kMlaDk / kSplitD);
#pragma unroll
        for (uint32_t s = 0; s < kMlaQkSteps; ++s)
#pragma unroll
          for (uint32_t b = 0; b < kB; ++b)
            sc[b] = MlaWmma(qa[s],
                            MlaLoad16(kr + b * 16 * kMlaKtPitch + s * 16),
                            sc[b]);
      } else {
        const _Float16* kr = kt + row * kMlaKtPitch;
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s)
#pragma unroll
          for (uint32_t b = 0; b < kB; ++b)
            sc[b] = MlaWmma(
                qa[s], MlaLoad16(kr + b * 16 * kMlaKtPitch + sub * 64 + s * 16),
                sc[b]);
        if (sub < 4) {
#pragma unroll
          for (uint32_t b = 0; b < kB; ++b)
            sc[b] = MlaWmma(
                qa[4], MlaLoad16(kr + b * 16 * kMlaKtPitch + kMlaDv + sub * 16),
                sc[b]);
        }
      }
#pragma unroll
      for (uint32_t b = 0; b < kB; ++b)
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i)
          part[sub][hg + 2 * i + half][b * 16 + row] = sc[b][i];
    }
    __syncthreads();

    {
      constexpr uint32_t kLanes = kThreads / kHeads;
      constexpr uint32_t kKeys = kTile / kLanes;
      static_assert(kHeads * kLanes == kThreads);
      const uint32_t h = tid / kLanes;
      const uint32_t k0 = tid % kLanes * kKeys;
      const float m_old = m_s[h];
      float x[kKeys];
      float mx = m_old;
#pragma unroll
      for (uint32_t k = 0; k < kKeys; ++k) {
        float v = -INFINITY;
        if (rows[k0 + k] >= 0) {
          float psum = 0.0f;
#pragma unroll
          for (uint32_t sd = 0; sd < kSplitD; ++sd) {
            psum += part[sd][h][k0 + k];
          }
          v = psum * scale;
        }
        x[k] = v;
        mx = fmaxf(mx, v);
      }
#pragma unroll
      for (uint32_t o = 1; o < kLanes; o <<= 1)
        mx = fmaxf(mx, __shfl_xor(mx, o));
      float sum = 0.0f;
#pragma unroll
      for (uint32_t k = 0; k < kKeys; ++k) {
        const float e = x[k] == -INFINITY ? 0.0f : __expf(x[k] - mx);
        sum += e;
        probs[h * kProbPitch + k0 + k] = static_cast<_Float16>(e);
      }
#pragma unroll
      for (uint32_t o = 1; o < kLanes; o <<= 1) sum += __shfl_xor(sum, o);
      if (tid % kLanes == 0) {
        const float alpha =
            (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
        l_s[h] = l_s[h] * alpha + sum;
        m_s[h] = mx;
        alpha_s[h] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const float a = alpha_s[hg + 2 * i + half];
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
    }
#pragma unroll
    for (uint32_t b = 0; b < kTile / 16; ++b) {
      const MlaHalf16 pa = MlaLoad16(probs + (hg + row) * kProbPitch + b * 16);
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2) {
        const uint32_t d = sub * (kMlaDv / kSplitD) + c * 16 + 2 * row;
        uint32_t ev[8], od[8];
#pragma unroll
        for (uint32_t k = 0; k < 16; k += 2) {
          const uint32_t w0 = *reinterpret_cast<const uint32_t*>(
              kt + (b * 16 + k) * kMlaKtPitch + d);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
              kt + (b * 16 + k + 1) * kMlaKtPitch + d);
          ev[k / 2] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
          od[k / 2] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
        }
        acc[c] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[c]);
        acc[c + 1] =
            MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[c + 1]);
      }
    }
    __syncthreads();
  }

  if constexpr (kSplit) {
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t h = hg + 2 * i + half;
      const uint64_t slot =
          (static_cast<uint64_t>(t) * heads + h0 + h) * n_splits + split;
      float* prow = part_out + slot * kMlaDv +
                    sub * (kMlaDv / kSplitD) + 2 * row;
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2) {
        prow[c * 16] = acc[c][i];
        prow[c * 16 + 1] = acc[c + 1][i];
      }
    }
    if (tid < kHeads) {
      const uint64_t slot =
          (static_cast<uint64_t>(t) * heads + h0 + tid) * n_splits + split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const uint32_t h = hg + 2 * i + half;
      const float l = l_s[h];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      if constexpr (kOutHalf) {
        __half* orow =
            static_cast<__half*>(out) +
            (static_cast<uint64_t>(t) * heads + h0 + h) * kMlaDv +
            sub * (kMlaDv / kSplitD) + 2 * row;
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; c += 2) {
          *reinterpret_cast<uint32_t*>(orow + c * 16) =
              PackHalf2Rne(acc[c][i] * inv, acc[c + 1][i] * inv);
        }
      } else {
        float* orow =
            static_cast<float*>(out) +
            (static_cast<uint64_t>(t) * heads + h0 + h) * kMlaDv +
            sub * (kMlaDv / kSplitD) + 2 * row;
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; c += 2) {
          orow[c * 16] = acc[c][i] * inv;
          orow[c * 16 + 1] = acc[c + 1][i] * inv;
        }
      }
    }
  }
}

// Flash-SWA / dense causal prefill block kernel: one workgroup owns 16
// consecutive query tokens (t0..t0+15) for one head h, splitting dk=576 and
// dv=512 across 8 waves (256 threads, 27.2 KiB LDS -> 2 WGs/WGP = 16
// waves/WGP). Every 16-key KV tile is staged into LDS once and shared across
// all 16 consecutive queries instead of being re-read 16x per query token.
template <bool kOutHalf = false>
__global__ __launch_bounds__(256) void SwaPrefillBlockKernel(
    const _Float16* __restrict__ q, const _Float16* __restrict__ keys,
    uint32_t ring, int32_t lo, int32_t q_pos0, uint32_t window,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    uint32_t n_tokens, uint32_t heads) {
  constexpr uint32_t kQBlock = 16;
  constexpr uint32_t kTile = 16;
  constexpr uint32_t kSplitD = 8;
  constexpr uint32_t kThreads = 256;
  constexpr uint32_t kProbPitch = kTile + 8;
  constexpr uint32_t kPvTiles = kMlaDv / kSplitD / 16;  // 4
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[kQBlock * kProbPitch];
  __shared__ float part[kSplitD][kQBlock][kTile];
  __shared__ int32_t rows[kTile];
  __shared__ int32_t k_pos_s[kTile];
  __shared__ float m_s[kQBlock], l_s[kQBlock], alpha_s[kQBlock];

  const uint32_t t0 = blockIdx.x * kQBlock;
  if (t0 >= n_tokens) return;
  const uint32_t q_count = min(kQBlock, n_tokens - t0);
  const uint32_t h = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t sub = tid >> 5;  // 0..7
  const uint32_t row = lane & 15u;
  const uint32_t half = lane >> 4;

  const int32_t p_first = q_pos0 + static_cast<int32_t>(t0);
  const int32_t p_last = q_pos0 + static_cast<int32_t>(t0 + q_count - 1u);
  const int32_t k_begin =
      window ? max(lo, p_first - static_cast<int32_t>(window) + 1) : lo;
  const int32_t k_end = p_last + 1;

  MlaHalf16 qa[5];
  if (row < q_count) {
    const _Float16* qr =
        q + (static_cast<uint64_t>(t0 + row) * heads + h) * kMlaDk;
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) qa[s] = MlaLoad16(qr + sub * 64u + s * 16u);
    qa[4] = sub < 4u ? MlaLoad16(qr + kMlaDv + sub * 16u) : MlaHalf16{};
  } else {
#pragma unroll
    for (uint32_t s = 0; s < 5; ++s) qa[s] = MlaHalf16{};
  }

  if (tid < kQBlock) {
    const bool use_sink = (sinks != nullptr);
    m_s[tid] = use_sink ? sinks[h] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};

  for (int32_t k0 = k_begin; k0 < k_end; k0 += static_cast<int32_t>(kTile)) {
    if (tid < kTile) {
      const int32_t kp = k0 + static_cast<int32_t>(tid);
      if (kp < k_end) {
        k_pos_s[tid] = kp;
        rows[tid] = static_cast<int32_t>(static_cast<uint32_t>(kp) % ring);
      } else {
        k_pos_s[tid] = -1;
        rows[tid] = -1;
      }
    }
    __syncthreads();
    {
      constexpr uint32_t kTotal = kTile * (kMlaDk / 8);  // 16 * 72 = 1152
      constexpr uint32_t kGroups = (kTotal + kThreads - 1) / kThreads;  // 5
      uint4 v[kGroups];
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        v[g] = make_uint4(0, 0, 0, 0);
        if (i < kTotal) {
          const uint32_t r = i / (kMlaDk / 8);
          const uint32_t c = (i % (kMlaDk / 8)) * 8u;
          if (rows[r] >= 0) {
            v[g] = *reinterpret_cast<const uint4*>(
                keys + static_cast<uint64_t>(rows[r]) * kMlaDk + c);
          }
        }
      }
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        if (i < kTotal) {
          *reinterpret_cast<uint4*>(kt + (i / (kMlaDk / 8)) * kMlaKtPitch +
                                    (i % (kMlaDk / 8)) * 8u) = v[g];
        }
      }
    }
    __syncthreads();

    {
      MlaFloat8 sc = {};
      const _Float16* kr = kt + row * kMlaKtPitch;
#pragma unroll
      for (uint32_t s = 0; s < 4; ++s) {
        sc = MlaWmma(qa[s], MlaLoad16(kr + sub * 64u + s * 16u), sc);
      }
      if (sub < 4u) {
        sc = MlaWmma(qa[4], MlaLoad16(kr + kMlaDv + sub * 16u), sc);
      }
#pragma unroll
      for (uint32_t i = 0; i < 8; ++i) {
        part[sub][2u * i + half][row] = sc[i];
      }
    }
    __syncthreads();

    {
      // 256 threads = 16 queries x 16 keys (1 key per lane).
      const uint32_t rq = tid >> 4;
      const uint32_t kk = tid & 15u;
      const float m_old = m_s[rq];
      float v = -INFINITY;
      if (rq < q_count) {
        const int32_t kp = k_pos_s[kk];
        const int32_t qp = q_pos0 + static_cast<int32_t>(t0 + rq);
        const int32_t q_lo =
            window ? max(lo, qp - static_cast<int32_t>(window) + 1) : lo;
        if (kp >= q_lo && kp <= qp) {
          float psum = 0.0f;
#pragma unroll
          for (uint32_t sd = 0; sd < kSplitD; ++sd) {
            psum += part[sd][rq][kk];
          }
          v = psum * scale;
        }
      }
      float mx = fmaxf(m_old, v);
#pragma unroll
      for (uint32_t o = 1; o < 16u; o <<= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, o, 32));
      }
      const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
      probs[rq * kProbPitch + kk] = static_cast<_Float16>(e);
      float sum = e;
#pragma unroll
      for (uint32_t o = 1; o < 16u; o <<= 1) {
        sum += __shfl_xor(sum, o, 32);
      }
      if (kk == 0u) {
        const float alpha =
            (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
        l_s[rq] = l_s[rq] * alpha + sum;
        m_s[rq] = mx;
        alpha_s[rq] = alpha;
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
      const float a = alpha_s[2u * i + half];
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
    }
    {
      const MlaHalf16 pa = MlaLoad16(probs + row * kProbPitch);
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2) {
        const uint32_t d = sub * (kMlaDv / kSplitD) + c * 16u + 2u * row;
        uint32_t ev[8], od[8];
#pragma unroll
        for (uint32_t k = 0; k < 16; k += 2) {
          const uint32_t w0 =
              *reinterpret_cast<const uint32_t*>(kt + k * kMlaKtPitch + d);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
              kt + (k + 1u) * kMlaKtPitch + d);
          ev[k / 2] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
          od[k / 2] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
        }
        acc[c] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[c]);
        acc[c + 1] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[c + 1]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t rq = 2u * i + half;
    if (rq < q_count) {
      const float l = l_s[rq];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      if constexpr (kOutHalf) {
        __half* orow =
            static_cast<__half*>(out) +
            (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
            sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; c += 2) {
          *reinterpret_cast<uint32_t*>(orow + c * 16u) =
              PackHalf2Rne(acc[c][i] * inv, acc[c + 1][i] * inv);
        }
      } else {
        float* orow =
            static_cast<float*>(out) +
            (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
            sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; c += 2) {
          *reinterpret_cast<float2*>(orow + c * 16u) =
              make_float2(acc[c][i] * inv, acc[c + 1][i] * inv);
        }
      }
    }
  }
}

// 1024-thread (32 waves = 100% WGP occupancy) Flash-SWA kernel: one workgroup
// owns 16 consecutive query tokens x 4 heads = 64 query rows, staging each
// 16-key KV tile into LDS once for all 64 query rows with register-pipelined
// KV prefetching across iterations and lgkmcnt-only barriers.
template <bool kOutHalf, bool kMulti = false>
__global__ __launch_bounds__(1024, 1) void SwaPrefill64Kernel(
    const _Float16* __restrict__ q, const _Float16* __restrict__ keys,
    uint32_t ring, int32_t lo, int32_t q_pos0, uint32_t window,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    uint32_t n_tokens, uint32_t heads,
    const _Float16* const* __restrict__ keys_by_state = nullptr,
    const uint32_t* __restrict__ tok_state = nullptr,
    const int32_t* __restrict__ q_pos_t = nullptr) {
  constexpr uint32_t kQBlock = 16u;
  constexpr uint32_t kHeadsWg = 4u;
  constexpr uint32_t kQRows = kQBlock * kHeadsWg;  // 64
  constexpr uint32_t kTile = 16u;
  constexpr uint32_t kSplitD = 8u;
  constexpr uint32_t kThreads = 1024u;
  constexpr uint32_t kProbPitch = kTile + 8u;
  constexpr uint32_t kPvTiles = kMlaDv / kSplitD / 16u;  // 4
  constexpr uint32_t kTotal = kTile * (kMlaDk / 8u);     // 1152
  constexpr uint32_t kGroups = (kTotal + kThreads - 1u) / kThreads;  // 2
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[kQRows * kProbPitch];
  __shared__ float part[kSplitD][kQRows][kTile];
  __shared__ int32_t rows[kTile];
  __shared__ int32_t k_pos_s[kTile];
  __shared__ float m_s[kQRows], l_s[kQRows], alpha_s[kQRows];
  // Step 32: multi-session token metadata lives in LDS (128 B) on top of
  // SwaPrefill64Kernel's 174-VGPR budget so kMulti=true stays zero-spill.
  __shared__ int32_t s_st[kMulti ? kQBlock : 1u];
  __shared__ int32_t s_pos[kMulti ? kQBlock : 1u];

  const uint32_t t0 = blockIdx.x * kQBlock;
  if (t0 >= n_tokens) return;
  const uint32_t q_count = min(kQBlock, n_tokens - t0);
  const uint32_t h0 = blockIdx.y * kHeadsWg;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t wave = tid >> 5;            // 0..31
  const uint32_t qg = (wave >> 3) * 16u;     // 0, 16, 32, 48
  const uint32_t sub = wave & 7u;            // 0..7
  const uint32_t row = lane & 15u;
  const uint32_t half = lane >> 4;

  if constexpr (kMulti) {
    if (tid < kQBlock) {
      if (tid < q_count) {
        s_st[tid] = static_cast<int32_t>(tok_state[t0 + tid]);
        s_pos[tid] = q_pos_t[t0 + tid];
      } else {
        s_st[tid] = 0;
        s_pos[tid] = 0;
      }
    }
    __syncthreads();
  }

  uint32_t run_begin = 0u;
  for (;;) {
    uint32_t run_end = q_count;
    const _Float16* keys_s = keys;
    int32_t run_pos = q_pos0 + static_cast<int32_t>(t0);
    if constexpr (kMulti) {
      const int32_t st0 = __builtin_amdgcn_readfirstlane(s_st[run_begin]);
      run_pos = __builtin_amdgcn_readfirstlane(s_pos[run_begin]);
      keys_s = keys_by_state[static_cast<uint32_t>(st0)];
      run_end = run_begin + 1u;
      while (run_end < q_count && s_st[run_end] == st0 &&
             s_pos[run_end] ==
                 run_pos + static_cast<int32_t>(run_end - run_begin)) {
        ++run_end;
      }
      run_end = __builtin_amdgcn_readfirstlane(run_end);
    }
    const int32_t p_first = run_pos;
    const int32_t p_last =
        run_pos + static_cast<int32_t>(run_end - run_begin) - 1;
    const int32_t k_begin =
        window ? max(lo, p_first - static_cast<int32_t>(window) + 1) : lo;
    const int32_t k_end = p_last + 1;

    uint4 qa_raw[5] = {};
    {
      const uint32_t qr_idx = qg + row;
      const uint32_t rq = qr_idx >> 2;
      const uint32_t h = h0 + (qr_idx & 3u);
      const bool load_q =
          kMulti ? (rq >= run_begin && rq < run_end) : (rq < q_count);
      if (load_q) {
        const _Float16* qr =
            q + (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDk;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
          qa_raw[s] = *reinterpret_cast<const uint4*>(
              qr + sub * 64u + s * 16u + half * 8u);
        }
        if (sub < 4u) {
          qa_raw[4] = *reinterpret_cast<const uint4*>(
              qr + kMlaDv + sub * 16u + half * 8u);
        }
      }
    }

    if (tid < kQRows) {
      const bool use_sink = (sinks != nullptr);
      const uint32_t h = h0 + (tid & 3u);
      m_s[tid] = use_sink ? sinks[h] : -INFINITY;
      l_s[tid] = use_sink ? 1.0f : 0.0f;
    }
    MlaFloat8 acc[kPvTiles] = {};
    if (k_begin >= k_end) __syncthreads();

    for (int32_t k0 = k_begin; k0 < k_end; k0 += static_cast<int32_t>(kTile)) {
      if (tid < kTile) {
        const int32_t kp = k0 + static_cast<int32_t>(tid);
        if (kp < k_end) {
          k_pos_s[tid] = kp;
          rows[tid] = static_cast<int32_t>(static_cast<uint32_t>(kp) % ring);
        } else {
          k_pos_s[tid] = -1;
          rows[tid] = -1;
        }
      }
      __syncthreads();
      {
        uint4 v[kGroups];
#pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
          const uint32_t i = tid + g * kThreads;
          v[g] = make_uint4(0, 0, 0, 0);
          if (i < kTotal) {
            const uint32_t r = i / (kMlaDk / 8u);
            const uint32_t c = (i % (kMlaDk / 8u)) * 8u;
            if (rows[r] >= 0) {
              v[g] = *reinterpret_cast<const uint4*>(
                  keys_s + static_cast<uint64_t>(rows[r]) * kMlaDk + c);
            }
          }
        }
#pragma unroll
        for (uint32_t g = 0u; g < kGroups; ++g) {
          const uint32_t i = tid + g * kThreads;
          if (i < kTotal) {
            *reinterpret_cast<uint4*>(kt + (i / (kMlaDk / 8u)) * kMlaKtPitch +
                                      (i % (kMlaDk / 8u)) * 8u) = v[g];
          }
        }
      }
      __syncthreads();

      {
        MlaFloat8 sc = {};
        const _Float16* kr = kt + row * kMlaKtPitch;
#pragma unroll
        for (uint32_t s = 0; s < 4u; ++s) {
          sc = MlaWmma(MlaMakeFragFromHalf8(qa_raw[s]),
                       MlaLoad16(kr + sub * 64u + s * 16u), sc);
        }
        if (sub < 4u) {
          sc = MlaWmma(MlaMakeFragFromHalf8(qa_raw[4]),
                       MlaLoad16(kr + kMlaDv + sub * 16u), sc);
        }
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
          part[sub][qg + 2u * i + half][row] = sc[i];
        }
      }
      __syncthreads();

      {
        // 1024 threads = 64 query rows x 16 keys (1 key per lane).
        const uint32_t qr_idx = tid >> 4;
        const uint32_t kk = tid & 15u;
        const uint32_t rq = qr_idx >> 2;
        const float m_old = m_s[qr_idx];
        float v = -INFINITY;
        const bool rq_active =
            kMulti ? (rq >= run_begin && rq < run_end) : (rq < q_count);
        if (rq_active) {
          const int32_t kp = k_pos_s[kk];
          const int32_t qp =
              kMulti ? s_pos[rq] : (q_pos0 + static_cast<int32_t>(t0 + rq));
          const int32_t q_lo =
              window ? max(lo, qp - static_cast<int32_t>(window) + 1) : lo;
          if (kp >= q_lo && kp <= qp) {
            float psum = 0.0f;
#pragma unroll
            for (uint32_t sd = 0; sd < kSplitD; ++sd) {
              psum += part[sd][qr_idx][kk];
            }
            v = psum * scale;
          }
        }
        float mx = fmaxf(m_old, v);
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) {
          mx = fmaxf(mx, __shfl_xor(mx, o, 32));
        }
        const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
        probs[qr_idx * kProbPitch + kk] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) {
          sum += __shfl_xor(sum, o, 32);
        }
        if (kk == 0u) {
          const float alpha =
              (m_old == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(m_old - mx);
          l_s[qr_idx] = l_s[qr_idx] * alpha + sum;
          m_s[qr_idx] = mx;
          alpha_s[qr_idx] = alpha;
        }
      }
      __syncthreads();

#pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) {
        const float a = alpha_s[qg + 2u * i + half];
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
      }
      {
        const MlaHalf16 pa = MlaLoad16(probs + (qg + row) * kProbPitch);
#pragma unroll
        for (uint32_t c = 0; c < kPvTiles; c += 2u) {
          const uint32_t d = sub * (kMlaDv / kSplitD) + c * 16u + 2u * row;
          uint32_t ev[8], od[8];
#pragma unroll
          for (uint32_t k = 0; k < 16u; k += 2u) {
            const uint32_t w0 =
                *reinterpret_cast<const uint32_t*>(kt + k * kMlaKtPitch + d);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
                kt + (k + 1u) * kMlaKtPitch + d);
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

#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t qr_idx = qg + 2u * i + half;
      const uint32_t rq = qr_idx >> 2;
      const uint32_t h = h0 + (qr_idx & 3u);
      const bool rq_active =
          kMulti ? (rq >= run_begin && rq < run_end) : (rq < q_count);
      if (rq_active) {
        const float l = l_s[qr_idx];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        if constexpr (kOutHalf) {
          __half* orow =
              static_cast<__half*>(out) +
              (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
              sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
          for (uint32_t c = 0; c < kPvTiles; c += 2u) {
            *reinterpret_cast<uint32_t*>(orow + c * 16u) =
                PackHalf2Rne(acc[c][i] * inv, acc[c + 1u][i] * inv);
          }
        } else {
          float* orow =
              static_cast<float*>(out) +
              (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
              sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
          for (uint32_t c = 0; c < kPvTiles; c += 2u) {
            *reinterpret_cast<float2*>(orow + c * 16u) =
                make_float2(acc[c][i] * inv, acc[c + 1u][i] * inv);
          }
        }
      }
    }
    if constexpr (!kMulti) {
      break;
    } else {
      run_begin = run_end;
      if (run_begin >= q_count) break;
      __syncthreads();
    }
  }
}

template <bool kOutHalf = false>
__global__ __launch_bounds__(256) void MlaSplitCombineF32(
    const float* __restrict__ part_out, const float* __restrict__ part_m,
    const float* __restrict__ part_l, void* __restrict__ out,
    uint32_t heads, uint32_t n_splits) {
  const uint32_t t = blockIdx.x;
  const uint32_t h = blockIdx.y;
  const uint32_t d0 = threadIdx.x;
  const uint64_t base_ml =
      (static_cast<uint64_t>(t) * heads + h) * n_splits;
  float m_max = -INFINITY;
  for (uint32_t s = 0; s < n_splits; ++s) {
    const float ls = part_l[base_ml + s];
    if (ls > 0.0f) m_max = fmaxf(m_max, part_m[base_ml + s]);
  }
  float l_tot = 0.0f;
  float w[kMaxMlaSplits];
  for (uint32_t s = 0; s < n_splits; ++s) {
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
  for (uint32_t s = 0; s < n_splits; ++s) {
    if (w[s] != 0.0f) {
      const float* p = part_out + (base_ml + s) * kMlaDv;
      acc0 += w[s] * p[d0];
      acc1 += w[s] * p[d0 + 256];
    }
  }
  if constexpr (kOutHalf) {
    __half* dst =
        static_cast<__half*>(out) + (static_cast<uint64_t>(t) * heads + h) * kMlaDv;
    dst[d0] = FloatToHalfRne(acc0 * inv);
    dst[d0 + 256] = FloatToHalfRne(acc1 * inv);
  } else {
    float* dst =
        static_cast<float*>(out) + (static_cast<uint64_t>(t) * heads + h) * kMlaDv;
    dst[d0] = acc0 * inv;
    dst[d0 + 256] = acc1 * inv;
  }
}

struct MlaSplitScratch {
  float* part_out{nullptr};
  float* part_m{nullptr};
  float* part_l{nullptr};
  uint32_t cap_head_splits{0};
};

MlaSplitScratch g_mla_split;

bool EnsureMlaSplitScratch(uint32_t need_head_splits) {
  if (g_mla_split.part_out != nullptr &&
      g_mla_split.cap_head_splits >= need_head_splits) {
    return true;
  }
  const uint32_t next_cap = std::max<uint32_t>(need_head_splits, 4096u);
  MlaSplitScratch next;
  const bool ok =
      hipMalloc(&next.part_out,
                static_cast<size_t>(next_cap) * kMlaDv * sizeof(float)) ==
          hipSuccess &&
      hipMalloc(&next.part_m, static_cast<size_t>(next_cap) * sizeof(float)) ==
          hipSuccess &&
      hipMalloc(&next.part_l, static_cast<size_t>(next_cap) * sizeof(float)) ==
          hipSuccess;
  if (!ok) {
    hipFree(next.part_out);
    hipFree(next.part_m);
    hipFree(next.part_l);
    return false;
  }
  next.cap_head_splits = next_cap;
  MlaSplitScratch old = g_mla_split;
  g_mla_split = next;
  if (old.part_out != nullptr) {
    (void)hipDeviceSynchronize();
    hipFree(old.part_out);
    hipFree(old.part_m);
    hipFree(old.part_l);
  }
  return true;
}

bool PickMlaTile32(uint32_t heads) {
  bool tile32 = (heads == 32);
  if (const char* v = std::getenv("HY4_MLA_TILE")) {
    tile32 = (std::atoi(v) == 32);
  } else if (std::FILE* f = std::fopen("/tmp/hy4-mla-tile", "r")) {
    int val = 0;
    if (std::fscanf(f, "%d", &val) == 1 && (val == 16 || val == 32)) {
      tile32 = (val == 32);
    }
    std::fclose(f);
  } else if (std::FILE* f = std::fopen("/tmp/hy4-mla-tile32", "r")) {
    std::fclose(f);
    tile32 = true;
  }
  return tile32;
}

int ForcedMlaSplits() {
  int forced = 0;
  if (const char* v = std::getenv("HY4_MLA_SPLITS")) {
    forced = std::atoi(v);
  } else if (std::FILE* f = std::fopen("/tmp/hy4-mla-splits", "r")) {
    (void)std::fscanf(f, "%d", &forced);
    std::fclose(f);
  }
  return forced;
}

bool NoMlaSplit8() {
  auto env_on = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "0") != 0;
  };
  auto file_on = [](const char* path) {
    if (std::FILE* f = std::fopen(path, "r")) {
      std::fclose(f);
      return true;
    }
    return false;
  };
  return env_on("HY4_NO_STEP5B") || env_on("HY4_NO_MLA_SPLIT8") ||
         file_on("/tmp/hy4-no-step5b") || file_on("/tmp/hy4-no-mla-split8");
}

uint32_t PickMlaSplitCap(uint32_t n_tokens, uint32_t max_keys, uint32_t k_tile) {
  if (n_tokens == 0 || n_tokens > 64 || max_keys == 0) return 1u;
  const uint32_t max_by_slots =
      std::min<uint32_t>(kMaxMlaSplits, kMaxMlaSplitSlots / n_tokens);
  const uint32_t max_by_tiles =
      std::max<uint32_t>(1u, (max_keys + k_tile - 1) / k_tile);
  return std::min(max_by_slots, max_by_tiles);
}

uint32_t PickMlaSplits(uint32_t n_tokens, uint32_t max_keys, bool has_sel,
                       uint32_t k_tile) {
  const uint32_t cap = PickMlaSplitCap(n_tokens, max_keys, k_tile);
  if (cap <= 1u) return 1u;
  const int forced = ForcedMlaSplits();
  if (forced > 0) {
    return std::max<uint32_t>(1u, std::min<uint32_t>(forced, cap));
  }
  if (max_keys <= 128u) return 1u;
  uint32_t splits = 1u;
  if (n_tokens == 1u) {
    splits = has_sel ? 8u : 4u;
  } else if (n_tokens <= 8u) {
    splits = has_sel ? 5u : 4u;
  } else if (n_tokens <= 24u) {
    splits = 4u;
  } else {
    splits = has_sel ? 4u : 2u;
  }
  return std::max<uint32_t>(1u, std::min(splits, cap));
}

bool NoStep7Mla() {
  if (const char* v = std::getenv("HY4_NO_STEP7")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step7", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool NoFlashSwa() {
  if (NoStep7Mla()) return true;
  if (const char* v = std::getenv("HY4_NO_FLASH_SWA")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-flash-swa", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool NoMlaPfSplit8() {
  if (NoStep7Mla()) return true;
  if (const char* v = std::getenv("HY4_NO_MLA_PF_SPLIT8")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-mla-pf-split8", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool NoMlaPfSplit16() {
  if (NoMlaPfSplit8()) return true;
  if (const char* v = std::getenv("HY4_NO_MLA_S16")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-mla-s16", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

// Register-direct Sparse MLA / SWA kernel for heads=16 or 32 (grid.y=heads/16),
// kTile=16, kSplitD=8: eliminates the 18.7 KiB kt LDS buffer (each wave
// sub=0..7 only ever reads its own 64 V/K_nope columns + 16 K_pe columns),
// halves scattered global KV loads per lane via MlaMakeFragFromHalf8, reuses
// wave-private ws.v_tr for PV transpose without cross-wave barriers, and
// achieves 0-bit-diff parity across prefill, multi-session decode, SWA,
// split-KV, and speculative tree verify.
template <bool kMulti, bool kSplit, bool kOutHalf, bool kTree,
          uint32_t kHeadsPerWg = 16u>
__global__ __launch_bounds__(256, 4) void MlaPrefillFastKernel(
    const _Float16* __restrict__ q, const _Float16* __restrict__ keys_single,
    const _Float16* const* __restrict__ keys_by_state,
    const uint32_t* __restrict__ tok_state, const int32_t* __restrict__ q_pos_t,
    uint32_t ring, int32_t lo, int32_t q_pos0, uint32_t window,
    const int32_t* __restrict__ sel, uint32_t n_sel_in,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    float* __restrict__ part_out, float* __restrict__ part_m,
    float* __restrict__ part_l, uint32_t total_heads, uint32_t n_splits,
    const uint64_t* __restrict__ anc_packed = nullptr, int32_t tree_base = 0,
    uint32_t n_tokens_in = 0,
    const int32_t* __restrict__ tree_base_by_state = nullptr,
    const int32_t* __restrict__ tree_end_by_state = nullptr) {
  constexpr uint32_t kHeads = 16u;
  constexpr uint32_t kTile = 16u;
  constexpr uint32_t kSplitD = 8u;
  constexpr uint32_t kProbPitch = 24u;
  static_assert(kHeadsPerWg <= kHeads && (kHeadsPerWg % 2u) == 0u);
  union WaveSlot {
    float part[kHeads][kTile];
    _Float16 v_tr[kTile][36];
  };
  __shared__ __align__(16) WaveSlot ws[kSplitD];
  __shared__ __align__(16) _Float16 probs[kHeads * kProbPitch];
  __shared__ int32_t rows_s[kTile];
  __shared__ float m_s[kHeads], l_s[kHeads], alpha_s[kHeads];

  const uint32_t t = blockIdx.x;
  const uint32_t h0 = blockIdx.y * kHeadsPerWg;
  const uint32_t split = kSplit ? blockIdx.z : 0u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t sub = tid >> 5;
  const uint32_t row = lane & 15u;
  const uint32_t half = lane >> 4;

  const int32_t p =
      (kMulti || kTree) ? q_pos_t[t] : (q_pos0 + static_cast<int32_t>(t));
  const uint64_t anc_u = kTree ? anc_packed[t] : 0ull;
  // Step 29 Track 3: per-session tree window for the fused multi-session tree
  // variant; compile-time dead for kMulti=false / kTree=false, so the existing
  // single-session kernels keep byte-identical code and zero extra registers.
  const uint32_t st_idx = kMulti ? tok_state[t] : 0u;
  const int32_t tbase =
      (kMulti && kTree) ? tree_base_by_state[st_idx] : tree_base;
  const int32_t t_end =
      (kMulti && kTree)
          ? tree_end_by_state[st_idx]
          : (kTree ? (tree_base + static_cast<int32_t>(n_tokens_in)) : 0);
  const _Float16* keys = kMulti ? keys_by_state[st_idx] : keys_single;
  const int32_t lo_t =
      window ? max(lo, p - static_cast<int32_t>(window) + 1) : lo;
  const int32_t* sel_t =
      (sel != nullptr && p >= static_cast<int32_t>(n_sel_in))
          ? (sel + static_cast<uint64_t>(t) * n_sel_in)
          : nullptr;
  const uint32_t count = sel_t != nullptr
                             ? n_sel_in
                             : (p >= lo_t ? static_cast<uint32_t>(p - lo_t + 1)
                                          : 0u);

  uint32_t j_begin = 0u;
  uint32_t j_end = count;
  if constexpr (kSplit) {
    const uint32_t n_tiles = (count + kTile - 1u) / kTile;
    const uint32_t tiles_per_split = (n_tiles + n_splits - 1u) / n_splits;
    const uint32_t tile_begin = split * tiles_per_split;
    const uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0u && j_begin >= j_end) {
      if (tid < kHeadsPerWg) {
        const uint64_t slot =
            (static_cast<uint64_t>(t) * total_heads + (h0 + tid)) * n_splits +
            split;
        part_m[slot] = -INFINITY;
        part_l[slot] = 0.0f;
      }
      return;
    }
  }

  const auto get_ridx = [&](uint32_t j) -> int32_t {
    int32_t k_idx = -1;
    if constexpr (kTree) {
      if (j < j_end) {
        if (sel_t != nullptr) {
          const int32_t s = sel_t[j];
          if (s >= lo_t && s < t_end) k_idx = s;
        } else {
          const int32_t lk = lo_t + static_cast<int32_t>(j);
          if (lk < tbase) {
            k_idx = lk;
          } else {
            const uint32_t d = static_cast<uint32_t>(lk - tbase);
            k_idx = tbase + static_cast<int32_t>((anc_u >> (4u * d)) & 0xfu);
          }
        }
      }
    } else {
      k_idx = MlaKey(sel_t, lo_t, j, j_end, p, lo_t);
    }
    return k_idx >= 0 ? static_cast<int32_t>(static_cast<uint32_t>(k_idx) % ring)
                      : -1;
  };

  MlaHalf16 qa[5];
  if (row < kHeadsPerWg) {
    const _Float16* qr =
        q + (static_cast<uint64_t>(t) * total_heads + (h0 + row)) * kMlaDk;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
      qa[s] = MlaMakeFragFromHalf8(
          *reinterpret_cast<const uint4*>(qr + sub * 64u + s * 16u + half * 8u));
    }
    qa[4] = sub < 4u ? MlaMakeFragFromHalf8(*reinterpret_cast<const uint4*>(
                           qr + kMlaDv + sub * 16u + half * 8u))
                     : MlaHalf16{};
  } else {
#pragma unroll
    for (uint32_t s = 0u; s < 5u; ++s) qa[s] = MlaHalf16{};
  }
  if (tid < kHeads) {
    const bool active_h = tid < kHeadsPerWg;
    const bool use_sink = active_h && (sinks != nullptr) && (!kSplit || split == 0u);
    m_s[tid] = use_sink ? sinks[h0 + tid] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[4] = {};
  MlaLdsBarrier();

  uint4 n_kv0 = make_uint4(0, 0, 0, 0), n_kv1 = make_uint4(0, 0, 0, 0);
  uint4 n_kv2 = make_uint4(0, 0, 0, 0), n_kv3 = make_uint4(0, 0, 0, 0);
  uint4 n_kpe = make_uint4(0, 0, 0, 0);
  int32_t n_ridx = -1;
  const auto prefetch_tile = [&](uint32_t j_tile) {
    n_ridx = get_ridx(j_tile + row);
    if (n_ridx >= 0) {
      const _Float16* kbase =
          keys + static_cast<uint64_t>(n_ridx) * kMlaDk;
      const _Float16* kv_ptr = kbase + sub * 64u + half * 8u;
      n_kv0 = *reinterpret_cast<const uint4*>(kv_ptr + 0u);
      n_kv1 = *reinterpret_cast<const uint4*>(kv_ptr + 16u);
      n_kv2 = *reinterpret_cast<const uint4*>(kv_ptr + 32u);
      n_kv3 = *reinterpret_cast<const uint4*>(kv_ptr + 48u);
      n_kpe = sub < 4u ? *reinterpret_cast<const uint4*>(kbase + kMlaDv +
                                                         sub * 16u + half * 8u)
                       : make_uint4(0, 0, 0, 0);
    } else {
      n_kv0 = n_kv1 = n_kv2 = n_kv3 = n_kpe = make_uint4(0, 0, 0, 0);
    }
  };

  if (j_begin < j_end) prefetch_tile(j_begin);

  for (uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
    const int32_t r_idx = n_ridx;
    const uint4 kv0 = n_kv0, kv1 = n_kv1, kv2 = n_kv2, kv3 = n_kv3, kpe = n_kpe;
    if (tid < kTile) rows_s[tid] = r_idx;
    if (j0 + kTile < j_end) prefetch_tile(j0 + kTile);

    MlaFloat8 sc = {};
    sc = MlaWmma(qa[0], MlaMakeFragFromHalf8(kv0), sc);
    sc = MlaWmma(qa[1], MlaMakeFragFromHalf8(kv1), sc);
    sc = MlaWmma(qa[2], MlaMakeFragFromHalf8(kv2), sc);
    sc = MlaWmma(qa[3], MlaMakeFragFromHalf8(kv3), sc);
    if (sub < 4u) {
      sc = MlaWmma(qa[4], MlaMakeFragFromHalf8(kpe), sc);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      ws[sub].part[2u * i + half][row] = sc[i];
    }
    MlaLdsBarrier();

    {
      const uint32_t h = tid >> 4;
      const uint32_t kk = tid & 15u;
      if (h < kHeadsPerWg) {
        const float m_old = m_s[h];
        float v_sc = -INFINITY;
        if (rows_s[kk] >= 0) {
          float psum = 0.0f;
#pragma unroll
          for (uint32_t sd = 0u; sd < kSplitD; ++sd) psum += ws[sd].part[h][kk];
          v_sc = psum * scale;
        }
        float mx = fmaxf(m_old, v_sc);
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) mx = fmaxf(mx, __shfl_xor(mx, o));
        const float e = v_sc == -INFINITY ? 0.0f : __expf(v_sc - mx);
        probs[h * kProbPitch + kk] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) sum += __shfl_xor(sum, o);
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
    for (uint32_t i = 0u; i < 8u; ++i) {
      const float a = alpha_s[2u * i + half];
#pragma unroll
      for (uint32_t c = 0u; c < 4u; ++c) acc[c][i] *= a;
    }
    const MlaHalf16 pa = MlaMakeFragFromHalf8(
        *reinterpret_cast<const uint4*>(probs + row * kProbPitch + half * 8u));

    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][0u + half * 8u]) = kv0;
    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][16u + half * 8u]) = kv1;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      uint32_t ev[8], od[8];
#pragma unroll
      for (uint32_t k = 0u; k < 16u; k += 2u) {
        const uint32_t w0 =
            *reinterpret_cast<const uint32_t*>(&ws[sub].v_tr[k][2u * row]);
        const uint32_t w1 =
            *reinterpret_cast<const uint32_t*>(&ws[sub].v_tr[k + 1u][2u * row]);
        ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
        od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
      }
      acc[0] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, ev), acc[0]);
      acc[1] = MlaWmma(pa, __builtin_bit_cast(MlaHalf16, od), acc[1]);
    }

    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][0u + half * 8u]) = kv2;
    *reinterpret_cast<uint4*>(&ws[sub].v_tr[row][16u + half * 8u]) = kv3;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    {
      uint32_t ev[8], od[8];
#pragma unroll
      for (uint32_t k = 0u; k < 16u; k += 2u) {
        const uint32_t w0 =
            *reinterpret_cast<const uint32_t*>(&ws[sub].v_tr[k][2u * row]);
        const uint32_t w1 =
            *reinterpret_cast<const uint32_t*>(&ws[sub].v_tr[k + 1u][2u * row]);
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
    for (uint32_t i = 0u; i < kHeadsPerWg / 2u; ++i) {
      const uint32_t h = 2u * i + half;
      const uint64_t slot =
          (static_cast<uint64_t>(t) * total_heads + (h0 + h)) * n_splits +
          split;
      float* prow = part_out + slot * kMlaDv + sub * 64u + 2u * row;
#pragma unroll
      for (uint32_t c = 0u; c < 4u; c += 2u) {
        *reinterpret_cast<float2*>(prow + c * 16u) =
            make_float2(acc[c][i], acc[c + 1u][i]);
      }
    }
    if (tid < kHeadsPerWg) {
      const uint64_t slot =
          (static_cast<uint64_t>(t) * total_heads + (h0 + tid)) * n_splits +
          split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (uint32_t i = 0u; i < kHeadsPerWg / 2u; ++i) {
      const uint32_t h = 2u * i + half;
      const float l = l_s[h];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      if constexpr (kOutHalf) {
        __half* orow =
            static_cast<__half*>(out) +
            (static_cast<uint64_t>(t) * total_heads + (h0 + h)) * kMlaDv +
            sub * 64u + 2u * row;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; c += 2u) {
          *reinterpret_cast<uint32_t*>(orow + c * 16u) =
              PackHalf2Rne(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      } else {
        float* orow =
            static_cast<float*>(out) +
            (static_cast<uint64_t>(t) * total_heads + (h0 + h)) * kMlaDv +
            sub * 64u + 2u * row;
#pragma unroll
        for (uint32_t c = 0u; c < 4u; c += 2u) {
          *reinterpret_cast<float2*>(orow + c * 16u) =
              make_float2(acc[c][i] * inv, acc[c + 1u][i] * inv);
        }
      }
    }
  }
}

// 128-query-row (8 heads x 16 tokens) zero-spill 1024-thread SWA prefill kernel:
// shares each staged 16-key kt tile across 8 heads (halving global KV loads and
// V transposes) while keeping VGPRs <= 186 (0 spills) and 0-bit-diff parity.
template <bool kOutHalf>
__global__ __launch_bounds__(1024, 1) void SwaPrefill128Kernel(
    const _Float16* __restrict__ q, const _Float16* __restrict__ keys,
    uint32_t ring, int32_t lo, int32_t q_pos0, uint32_t window,
    const float* __restrict__ sinks, float scale, void* __restrict__ out,
    uint32_t n_tokens, uint32_t heads) {
  constexpr uint32_t kQBlock = 16u, kHeadsWg = 8u, kQRowsHalf = 64u,
                     kTile = 16u;
  constexpr uint32_t kSplitD = 8u, kProbPitch = 24u, kTotal = 1152u;
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[2][kQRowsHalf * kProbPitch];
  __shared__ float part[kSplitD][kQRowsHalf][kTile];
  __shared__ float m_s[2][kQRowsHalf], l_s[2][kQRowsHalf],
      alpha_s[2][kQRowsHalf];

  const uint32_t t0 = blockIdx.x * kQBlock;
  if (t0 >= n_tokens) return;
  const uint32_t q_count = min(kQBlock, n_tokens - t0);
  const uint32_t h_base = blockIdx.y * kHeadsWg;
  const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
  const uint32_t qg = (wave >> 3) * 16u, sub = wave & 7u, row = lane & 15u,
                 half = lane >> 4;

  const int32_t p_first = q_pos0 + static_cast<int32_t>(t0);
  const int32_t p_last = q_pos0 + static_cast<int32_t>(t0 + q_count - 1u);
  const int32_t k_begin =
      window ? max(lo, p_first - static_cast<int32_t>(window) + 1) : lo;
  const int32_t k_end = p_last + 1;

  MlaHalf16 qa[2][2];
  uint4 qa_raw[2][3] = {};
#pragma unroll
  for (uint32_t hg = 0u; hg < 2u; ++hg) {
    const uint32_t qr_idx = qg + row, rq = qr_idx >> 2,
                   h = h_base + hg * 4u + (qr_idx & 3u);
    if (rq < q_count) {
      const _Float16* qr =
          q + (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDk;
      qa[hg][0] = MlaLoad16(qr + sub * 64u + 0u);
      qa[hg][1] = MlaLoad16(qr + sub * 64u + 16u);
      qa_raw[hg][0] =
          *reinterpret_cast<const uint4*>(qr + sub * 64u + 32u + half * 8u);
      qa_raw[hg][1] =
          *reinterpret_cast<const uint4*>(qr + sub * 64u + 48u + half * 8u);
      if (sub < 4u) {
        qa_raw[hg][2] =
            *reinterpret_cast<const uint4*>(qr + kMlaDv + sub * 16u + half * 8u);
      }
    } else {
      qa[hg][0] = MlaHalf16{};
      qa[hg][1] = MlaHalf16{};
    }
  }
  if (tid < kQRowsHalf) {
    const uint32_t h0 = h_base + (tid & 3u), h1 = h_base + 4u + (tid & 3u);
    m_s[0][tid] = sinks != nullptr ? sinks[h0] : -INFINITY;
    l_s[0][tid] = sinks != nullptr ? 1.0f : 0.0f;
    m_s[1][tid] = sinks != nullptr ? sinks[h1] : -INFINITY;
    l_s[1][tid] = sinks != nullptr ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[2][4] = {};

  const uint32_t kv_r0 = tid / 72u, kv_c0 = (tid % 72u) * 8u;
  const uint32_t kv_i1 = tid + 1024u, kv_r1 = kv_i1 / 72u,
                 kv_c1 = (kv_i1 % 72u) * 8u;

  uint4 pf0 = make_uint4(0, 0, 0, 0), pf1 = make_uint4(0, 0, 0, 0);
  const auto fetch_kt = [&](int32_t kb) {
    const int32_t kp0 = kb + static_cast<int32_t>(kv_r0);
    pf0 = kp0 < k_end
              ? *reinterpret_cast<const uint4*>(
                    keys +
                    static_cast<uint64_t>(static_cast<uint32_t>(kp0) % ring) *
                        kMlaDk +
                    kv_c0)
              : make_uint4(0, 0, 0, 0);
    if (kv_i1 < kTotal) {
      const int32_t kp1 = kb + static_cast<int32_t>(kv_r1);
      pf1 = kp1 < k_end
                ? *reinterpret_cast<const uint4*>(
                      keys +
                      static_cast<uint64_t>(static_cast<uint32_t>(kp1) % ring) *
                          kMlaDk +
                      kv_c1)
                : make_uint4(0, 0, 0, 0);
    }
  };
  if (k_begin < k_end) fetch_kt(k_begin);
  MlaLdsBarrier();

  for (int32_t k0 = k_begin; k0 < k_end; k0 += static_cast<int32_t>(kTile)) {
    *reinterpret_cast<uint4*>(kt + kv_r0 * kMlaKtPitch + kv_c0) = pf0;
    if (kv_i1 < kTotal) {
      *reinterpret_cast<uint4*>(kt + kv_r1 * kMlaKtPitch + kv_c1) = pf1;
    }
    MlaLdsBarrier();
    if (k0 + static_cast<int32_t>(kTile) < k_end) {
      fetch_kt(k0 + static_cast<int32_t>(kTile));
    }

    {
      MlaFloat8 sc0 = {}, sc1 = {};
      const _Float16* kr = kt + row * kMlaKtPitch;
      {
        const MlaHalf16 kb0 = MlaLoad16(kr + sub * 64u + 0u);
        sc0 = MlaWmma(qa[0][0], kb0, sc0);
        sc1 = MlaWmma(qa[1][0], kb0, sc1);
        const MlaHalf16 kb1 = MlaLoad16(kr + sub * 64u + 16u);
        sc0 = MlaWmma(qa[0][1], kb1, sc0);
        sc1 = MlaWmma(qa[1][1], kb1, sc1);
        const MlaHalf16 kb2 = MlaLoad16(kr + sub * 64u + 32u);
        sc0 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[0][0]), kb2, sc0);
        sc1 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[1][0]), kb2, sc1);
        const MlaHalf16 kb3 = MlaLoad16(kr + sub * 64u + 48u);
        sc0 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[0][1]), kb3, sc0);
        sc1 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[1][1]), kb3, sc1);
      }
      if (sub < 4u) {
        const MlaHalf16 kb4 = MlaLoad16(kr + kMlaDv + sub * 16u);
        sc0 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[0][2]), kb4, sc0);
        sc1 = MlaWmma(MlaMakeFragFromHalf8(qa_raw[1][2]), kb4, sc1);
      }

      const uint32_t qr_idx = tid >> 4, kk = tid & 15u, rq = qr_idx >> 2;
      const int32_t kp = k0 + static_cast<int32_t>(kk);
      const int32_t qp = q_pos0 + static_cast<int32_t>(t0 + rq);
      const int32_t q_lo =
          window ? max(lo, qp - static_cast<int32_t>(window) + 1) : lo;
      const bool valid_k =
          (rq < q_count) && (kp < k_end) && (kp >= q_lo) && (kp <= qp);

#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i)
        part[sub][qg + 2u * i + half][row] = sc0[i];
      MlaLdsBarrier();
      {
        const float m_old = m_s[0][qr_idx];
        float v = -INFINITY;
        if (valid_k) {
          float psum = 0.0f;
#pragma unroll
          for (uint32_t sd = 0u; sd < kSplitD; ++sd)
            psum += part[sd][qr_idx][kk];
          v = psum * scale;
        }
        float mx = fmaxf(m_old, v);
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1)
          mx = fmaxf(mx, __shfl_xor(mx, o));
        const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
        probs[0][qr_idx * kProbPitch + kk] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) sum += __shfl_xor(sum, o);
        if (kk == 0u) {
          const float alpha = (m_old == -INFINITY || mx == -INFINITY)
                                  ? 0.0f
                                  : __expf(m_old - mx);
          l_s[0][qr_idx] = l_s[0][qr_idx] * alpha + sum;
          m_s[0][qr_idx] = mx;
          alpha_s[0][qr_idx] = alpha;
        }
      }
      MlaLdsBarrier();

#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i)
        part[sub][qg + 2u * i + half][row] = sc1[i];
      MlaLdsBarrier();
      {
        const float m_old = m_s[1][qr_idx];
        float v = -INFINITY;
        if (valid_k) {
          float psum = 0.0f;
#pragma unroll
          for (uint32_t sd = 0u; sd < kSplitD; ++sd)
            psum += part[sd][qr_idx][kk];
          v = psum * scale;
        }
        float mx = fmaxf(m_old, v);
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1)
          mx = fmaxf(mx, __shfl_xor(mx, o));
        const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
        probs[1][qr_idx * kProbPitch + kk] = static_cast<_Float16>(e);
        float sum = e;
#pragma unroll
        for (uint32_t o = 1u; o < 16u; o <<= 1) sum += __shfl_xor(sum, o);
        if (kk == 0u) {
          const float alpha = (m_old == -INFINITY || mx == -INFINITY)
                                  ? 0.0f
                                  : __expf(m_old - mx);
          l_s[1][qr_idx] = l_s[1][qr_idx] * alpha + sum;
          m_s[1][qr_idx] = mx;
          alpha_s[1][qr_idx] = alpha;
        }
      }
      MlaLdsBarrier();
    }

#pragma unroll
    for (uint32_t hg = 0u; hg < 2u; ++hg) {
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        const float a = alpha_s[hg][qg + 2u * i + half];
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) acc[hg][c][i] *= a;
      }
    }
    {
      for (uint32_t c = 0u; c < 4u; c += 2u) {
        asm volatile("" ::: "memory");
        const uint32_t d = sub * 64u + c * 16u + 2u * row;
        uint32_t ev[8], od[8];
#pragma unroll
        for (uint32_t k = 0u; k < 16u; k += 2u) {
          const uint32_t w0 =
              *reinterpret_cast<const uint32_t*>(kt + k * kMlaKtPitch + d);
          const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
              kt + (k + 1u) * kMlaKtPitch + d);
          ev[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
          od[k / 2u] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
        }
        const MlaHalf16 vev = __builtin_bit_cast(MlaHalf16, ev);
        const MlaHalf16 vod = __builtin_bit_cast(MlaHalf16, od);
        const MlaHalf16 pa0 = MlaLoad16(&probs[0][(qg + row) * kProbPitch]);
        acc[0][c] = MlaWmma(pa0, vev, acc[0][c]);
        acc[0][c + 1u] = MlaWmma(pa0, vod, acc[0][c + 1u]);
        const MlaHalf16 pa1 = MlaLoad16(&probs[1][(qg + row) * kProbPitch]);
        acc[1][c] = MlaWmma(pa1, vev, acc[1][c]);
        acc[1][c + 1u] = MlaWmma(pa1, vod, acc[1][c + 1u]);
      }
    }
    MlaLdsBarrier();
  }

#pragma unroll
  for (uint32_t hg = 0u; hg < 2u; ++hg) {
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
      const uint32_t qr_idx = qg + 2u * i + half, rq = qr_idx >> 2,
                     h = h_base + hg * 4u + (qr_idx & 3u);
      if (rq < q_count) {
        const float l = l_s[hg][qr_idx];
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        if constexpr (kOutHalf) {
          __half* orow =
              static_cast<__half*>(out) +
              (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
              sub * 64u + 2u * row;
#pragma unroll
          for (uint32_t c = 0u; c < 4u; c += 2u) {
            *reinterpret_cast<uint32_t*>(orow + c * 16u) =
                PackHalf2Rne(acc[hg][c][i] * inv, acc[hg][c + 1u][i] * inv);
          }
        } else {
          float* orow =
              static_cast<float*>(out) +
              (static_cast<uint64_t>(t0 + rq) * heads + h) * kMlaDv +
              sub * 64u + 2u * row;
#pragma unroll
          for (uint32_t c = 0u; c < 4u; c += 2u) {
            *reinterpret_cast<float2*>(orow + c * 16u) =
                make_float2(acc[hg][c][i] * inv, acc[hg][c + 1u][i] * inv);
          }
        }
      }
    }
  }
}

bool NoSwa128() {
  if (NoFlashSwa()) return true;
  if (const char* v = std::getenv("HY4_NO_SWA_128")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-swa-128", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool NoSwa64() {
  if (NoFlashSwa()) return true;
  if (const char* v = std::getenv("HY4_NO_SWA_64")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-swa-64", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step32FlagOn(const char* env_name, const char* file_path) {
  const char* v = std::getenv(env_name);
  if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  if (std::FILE* f = std::fopen(file_path, "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step32Disabled() {
  return Step32FlagOn("HY4_NO_STEP32", "/tmp/hy4-no-step32");
}

bool Step32MlaFastAllEnabled() {
  return !Step32Disabled() &&
         !Step32FlagOn("HY4_NO_STEP32_MLA_FAST",
                       "/tmp/hy4-no-step32-mla-fast");
}

// Step 32 Honesty Gate: SwaPrefill64Kernel<*, true> is zero-spill (VGPR=183,
// PRIV=0) and bit-exact, but its 1024-thread barrier loop is +26.9% slower
// than register-direct MlaPrefillFastKernel at T=3600 (6.04 vs 4.76 ms).
// Keep opt-in via HY4_STEP32_SWA_MULTI=1 or /tmp/hy4-step32-swa-multi so the
// default path routes to MlaPrefillFastKernel.
bool Step32SwaMultiEnabled() {
  return !Step32Disabled() &&
         Step32FlagOn("HY4_STEP32_SWA_MULTI",
                      "/tmp/hy4-step32-swa-multi");
}

template <bool kMulti, bool kOutHalf = false, bool kTree = false>
int DispatchMlaPrefill(const _Float16* qh, const _Float16* keys_single,
                       const _Float16* const* keys_by_state,
                       const uint32_t* tok_state, const int32_t* q_pos_t,
                       uint32_t ring, int32_t lo, int32_t q_pos0,
                       uint32_t window, const int32_t* sel, uint32_t n_sel,
                       const float* sinks, float scale, void* out,
                       uint32_t n_tokens, uint32_t heads, uint32_t max_keys,
                       const uint64_t* anc_packed = nullptr,
                       int32_t tree_base = 0,
                       const int32_t* tree_base_by_state = nullptr,
                       const int32_t* tree_end_by_state = nullptr) {
  const bool step32_mla_fast_all = Step32MlaFastAllEnabled();
  const bool step32_swa_multi = Step32SwaMultiEnabled();
  if constexpr (kMulti && !kTree) {
    if (step32_swa_multi && sel == nullptr && window > 0u &&
        n_tokens >= 256u && (heads % 4u) == 0u && !NoSwa64()) {
      SwaPrefill64Kernel<kOutHalf, true>
          <<<dim3((n_tokens + 15u) / 16u, heads / 4u), 1024>>>(
              qh, keys_single, ring, lo, 0, window, sinks, scale, out, n_tokens,
              heads, keys_by_state, tok_state, q_pos_t);
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
  }
  if constexpr (!kMulti && !kTree) {
    if (sel != nullptr && window == 0u && q_pos0 >= 0 &&
        static_cast<uint32_t>(q_pos0) < n_sel && (heads % 4u) == 0u &&
        !NoSwa64()) {
      const uint32_t dense_n =
          std::min<uint32_t>(n_tokens,
                             n_sel - static_cast<uint32_t>(q_pos0)) &
          ~15u;
      if (dense_n >= 512u) {
        if ((heads % 8u) == 0u && !NoSwa128()) {
          SwaPrefill128Kernel<kOutHalf>
              <<<dim3(dense_n / 16u, heads / 8u), 1024>>>(
                  qh, keys_single, ring, lo, q_pos0, 0u, sinks, scale, out,
                  dense_n, heads);
        } else {
          SwaPrefill64Kernel<kOutHalf>
              <<<dim3(dense_n / 16u, heads / 4u), 1024>>>(
                  qh, keys_single, ring, lo, q_pos0, 0u, sinks, scale, out,
                  dense_n, heads);
        }
        if (dense_n == n_tokens) {
          return hipGetLastError() == hipSuccess ? 1 : 0;
        }
        qh += static_cast<uint64_t>(dense_n) * heads * kMlaDk;
        out = static_cast<char*>(out) +
              static_cast<uint64_t>(dense_n) * heads * kMlaDv *
                  (kOutHalf ? sizeof(__half) : sizeof(float));
        sel += static_cast<uint64_t>(dense_n) * n_sel;
        q_pos0 += static_cast<int32_t>(dense_n);
        n_tokens -= dense_n;
      }
    }
    if (sel == nullptr && n_tokens >= 512u && (heads % 8u) == 0u &&
        !NoSwa128() && !NoSwa64()) {
      SwaPrefill128Kernel<kOutHalf>
          <<<dim3((n_tokens + 15u) / 16u, heads / 8u), 1024>>>(
              qh, keys_single, ring, lo, q_pos0, window, sinks, scale, out,
              n_tokens, heads);
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
    if (sel == nullptr && n_tokens >= 512u && (heads % 4u) == 0u &&
        !NoSwa64()) {
      const dim3 swa_grid((n_tokens + 15u) / 16u, heads / 4u);
      SwaPrefill64Kernel<kOutHalf><<<swa_grid, 1024>>>(
          qh, keys_single, ring, lo, q_pos0, window, sinks, scale, out,
          n_tokens, heads);
      return hipGetLastError() == hipSuccess ? 1 : 0;
    }
  }
  const int forced_splits = ForcedMlaSplits();
  const bool split8_allowed = !NoMlaSplit8() && forced_splits <= 0;
  const bool step13_mla_off = []() {
    auto env_on = [](const char* name) {
      const char* v = std::getenv(name);
      return v != nullptr && std::strcmp(v, "0") != 0;
    };
    auto file_on = [](const char* path) {
      if (std::FILE* f = std::fopen(path, "r")) {
        std::fclose(f);
        return true;
      }
      return false;
    };
    return env_on("HY4_NO_STEP13") || env_on("HY4_NO_STEP13_MLA") ||
           file_on("/tmp/hy4-no-step13") || file_on("/tmp/hy4-no-step13-mla");
  }();
  auto step16_flag_off = [](const char* env_sub, const char* file_sub) {
    auto env_on = [](const char* name) {
      const char* v = std::getenv(name);
      return v != nullptr && std::strcmp(v, "0") != 0;
    };
    auto file_on = [](const char* path) {
      if (std::FILE* f = std::fopen(path, "r")) {
        std::fclose(f);
        return true;
      }
      return false;
    };
    return env_on("HY4_NO_STEP16") || env_on(env_sub) ||
           file_on("/tmp/hy4-no-step16") || file_on(file_sub);
  };
  const bool step16_mla_off =
      step16_flag_off("HY4_NO_STEP16_MLA", "/tmp/hy4-no-step16-mla");
  const bool step16_swa_off =
      step16_flag_off("HY4_NO_STEP16_SWA", "/tmp/hy4-no-step16-swa");
  const bool step32_mla_fast =
      step32_mla_fast_all && split8_allowed && !step16_mla_off && heads == 16u;
  // Step 32 Honesty Gate: single-stream (!kMulti) SWA T=65..511 is +2.7..6.0%
  // slower on MlaPrefillFastKernel than MlaPrefillKernel<32,32> and perturbs
  // the T=254 trailing chunk reduction order, whereas multi-session (kMulti)
  // SWA at conc 12 (T=84) is -13.2% faster (-0.35 ms/step). Restrict wide SWA
  // to kMulti only.
  const bool step32_swa_wide =
      step32_mla_fast_all && !step16_swa_off && kMulti && heads == 32u &&
      sel == nullptr && max_keys <= 512u && n_tokens >= 1u;
  const bool use_b3 =
      (split8_allowed && heads == 32u && sel == nullptr &&
       n_tokens >= (step13_mla_off ? 24u : 1u) && n_tokens <= 64u &&
       max_keys <= 512u) ||
      (split8_allowed && step32_swa_wide);
  const bool use_c3 = split8_allowed && heads == 16u && n_tokens >= 1u &&
                      n_tokens <= 16u && max_keys >= 512u;
  const bool use_dec_batch_split8 =
      split8_allowed && !step13_mla_off && heads == 16u && n_tokens >= 17u &&
      n_tokens <= 64u && max_keys >= 512u;
  const bool use_pf_split8 =
      split8_allowed && !NoMlaPfSplit8() && heads == 16u &&
      (step13_mla_off ? (n_tokens > 16u) : (!kMulti && n_tokens >= 128u)) &&
      max_keys >= 512u;
  const bool use_split8 = kTree || use_b3 || use_c3 ||
                          use_dec_batch_split8 || use_pf_split8 ||
                          step32_mla_fast;
  const bool tile32 = use_split8 ? false : PickMlaTile32(heads);
  const uint32_t k_tile = tile32 ? 32u : 16u;
  uint32_t n_splits = 1u;
  if constexpr (kTree) {
    if (forced_splits > 0) {
      n_splits = std::min<uint32_t>(
          kMaxMlaSplits, static_cast<uint32_t>(forced_splits));
    } else {
      const uint32_t cap = PickMlaSplitCap(n_tokens, max_keys, 16u);
      const uint32_t want = (sel == nullptr && max_keys <= 512u) ? 4u : 8u;
      n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(want, cap));
    }
  } else if (use_b3 || use_pf_split8) {
    n_splits = 1u;
  } else if (use_c3) {
    const uint32_t cap = PickMlaSplitCap(n_tokens, max_keys, 16u);
    n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(8u, cap));
  } else if (use_dec_batch_split8) {
    n_splits = PickMlaSplits(n_tokens, max_keys, sel != nullptr, 16u);
  } else if (step32_mla_fast) {
    if (n_tokens <= 16u) {
      const uint32_t cap = PickMlaSplitCap(n_tokens, max_keys, 16u);
      n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(8u, cap));
    } else if (n_tokens <= 96u) {
      n_splits = PickMlaSplits(n_tokens, max_keys, sel != nullptr, 16u);
    } else if (n_tokens < 128u) {
      n_splits = (max_keys >= 512u)
                     ? PickMlaSplits(n_tokens, max_keys, sel != nullptr, 16u)
                     : 1u;
    } else {
      n_splits = 1u;
    }
  } else {
    n_splits = PickMlaSplits(n_tokens, max_keys, sel != nullptr, k_tile);
  }
  if (n_splits > 1u &&
      !EnsureMlaSplitScratch(n_tokens * heads * n_splits)) {
    n_splits = 1u;
  }
  const uint32_t split_d = use_split8 ? 8u : 4u;
  const uint32_t threads = 32u * (heads / 16u) * split_d;
  const dim3 grid(n_tokens, 1u, n_splits);
  float* part_out = n_splits > 1u ? g_mla_split.part_out : nullptr;
  float* part_m = n_splits > 1u ? g_mla_split.part_m : nullptr;
  float* part_l = n_splits > 1u ? g_mla_split.part_l : nullptr;

  auto launch = [&](auto h_tag, auto t_tag, auto s_tag, auto sd_tag) {
    constexpr uint32_t kH = decltype(h_tag)::value;
    constexpr uint32_t kT = decltype(t_tag)::value;
    constexpr bool kS = decltype(s_tag)::value;
    constexpr uint32_t kSD = decltype(sd_tag)::value;
    MlaPrefillKernel<kH, kT, kMulti, kS, kSD, kOutHalf, kTree>
        <<<grid, threads>>>(qh, keys_single, keys_by_state, tok_state, q_pos_t,
                            ring, lo, q_pos0, window, sel, n_sel, sinks, scale,
                            out, part_out, part_m, part_l, heads, n_splits,
                            anc_packed, tree_base, n_tokens,
                            tree_base_by_state, tree_end_by_state);
  };

  if (use_split8) {
    const bool use_fast_32 = heads == 32u && !step16_swa_off;
    const bool use_fast_16 =
        heads == 16u &&
        (step32_mla_fast ||
         (!kMulti && !kTree && use_pf_split8 && n_splits == 1u &&
          !NoMlaPfSplit16()) ||
         !step16_mla_off);
    if (use_fast_32 || use_fast_16) {
      if (n_splits > 1u) {
        const dim3 fast_grid(n_tokens, heads / 16u, n_splits);
        MlaPrefillFastKernel<kMulti, true, kOutHalf, kTree, 16u>
            <<<fast_grid, 256>>>(qh, keys_single, keys_by_state, tok_state,
                                 q_pos_t, ring, lo, q_pos0, window, sel, n_sel,
                                 sinks, scale, out, part_out, part_m, part_l,
                                 heads, n_splits, anc_packed, tree_base,
                                 n_tokens, tree_base_by_state,
                                 tree_end_by_state);
      } else if (use_fast_32 && !kTree && n_tokens <= 2u) {
        const dim3 fast_grid(n_tokens, heads / 4u, 1u);
        MlaPrefillFastKernel<kMulti, false, kOutHalf, kTree, 4u>
            <<<fast_grid, 256>>>(qh, keys_single, keys_by_state, tok_state,
                                 q_pos_t, ring, lo, q_pos0, window, sel, n_sel,
                                 sinks, scale, out, nullptr, nullptr, nullptr,
                                 heads, 1u, anc_packed, tree_base, n_tokens,
                                 tree_base_by_state, tree_end_by_state);
      } else if (use_fast_32 && !kTree && n_tokens <= 8u) {
        const dim3 fast_grid(n_tokens, heads / 8u, 1u);
        MlaPrefillFastKernel<kMulti, false, kOutHalf, kTree, 8u>
            <<<fast_grid, 256>>>(qh, keys_single, keys_by_state, tok_state,
                                 q_pos_t, ring, lo, q_pos0, window, sel, n_sel,
                                 sinks, scale, out, nullptr, nullptr, nullptr,
                                 heads, 1u, anc_packed, tree_base, n_tokens,
                                 tree_base_by_state, tree_end_by_state);
      } else {
        const dim3 fast_grid(n_tokens, heads / 16u, 1u);
        MlaPrefillFastKernel<kMulti, false, kOutHalf, kTree, 16u>
            <<<fast_grid, 256>>>(qh, keys_single, keys_by_state, tok_state,
                                 q_pos_t, ring, lo, q_pos0, window, sel, n_sel,
                                 sinks, scale, out, nullptr, nullptr, nullptr,
                                 heads, 1u, anc_packed, tree_base, n_tokens,
                                 tree_base_by_state, tree_end_by_state);
      }
    } else if (heads == 32u) {
      if (n_splits > 1u) {
        launch(std::integral_constant<uint32_t, 32>{},
               std::integral_constant<uint32_t, 16>{}, std::true_type{},
               std::integral_constant<uint32_t, 8>{});
      } else {
        launch(std::integral_constant<uint32_t, 32>{},
               std::integral_constant<uint32_t, 16>{}, std::false_type{},
               std::integral_constant<uint32_t, 8>{});
      }
    } else if (n_splits > 1u) {
      launch(std::integral_constant<uint32_t, 16>{},
             std::integral_constant<uint32_t, 16>{}, std::true_type{},
             std::integral_constant<uint32_t, 8>{});
    } else {
      launch(std::integral_constant<uint32_t, 16>{},
             std::integral_constant<uint32_t, 16>{}, std::false_type{},
             std::integral_constant<uint32_t, 8>{});
    }
  } else if constexpr (!kTree) {
    if (heads == 32) {
      if (tile32) {
        if (n_splits > 1u) {
          launch(std::integral_constant<uint32_t, 32>{},
                 std::integral_constant<uint32_t, 32>{}, std::true_type{},
                 std::integral_constant<uint32_t, 4>{});
        } else {
          launch(std::integral_constant<uint32_t, 32>{},
                 std::integral_constant<uint32_t, 32>{}, std::false_type{},
                 std::integral_constant<uint32_t, 4>{});
        }
      } else {
        if (n_splits > 1u) {
          launch(std::integral_constant<uint32_t, 32>{},
                 std::integral_constant<uint32_t, 16>{}, std::true_type{},
                 std::integral_constant<uint32_t, 4>{});
        } else {
          launch(std::integral_constant<uint32_t, 32>{},
                 std::integral_constant<uint32_t, 16>{}, std::false_type{},
                 std::integral_constant<uint32_t, 4>{});
        }
      }
    } else {
      if (tile32) {
        if (n_splits > 1u) {
          launch(std::integral_constant<uint32_t, 16>{},
                 std::integral_constant<uint32_t, 32>{}, std::true_type{},
                 std::integral_constant<uint32_t, 4>{});
        } else {
          launch(std::integral_constant<uint32_t, 16>{},
                 std::integral_constant<uint32_t, 32>{}, std::false_type{},
                 std::integral_constant<uint32_t, 4>{});
        }
      } else {
        if (n_splits > 1u) {
          launch(std::integral_constant<uint32_t, 16>{},
                 std::integral_constant<uint32_t, 16>{}, std::true_type{},
                 std::integral_constant<uint32_t, 4>{});
        } else {
          launch(std::integral_constant<uint32_t, 16>{},
                 std::integral_constant<uint32_t, 16>{}, std::false_type{},
                 std::integral_constant<uint32_t, 4>{});
        }
      }
    }
  }
  if (n_splits > 1u) {
    MlaSplitCombineF32<kOutHalf><<<dim3(n_tokens, heads), 256>>>(
        part_out, part_m, part_l, out, heads, n_splits);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Block-shared DFly2 WMMA attention: all 8 queries of a session's draft block
// share the exact same selected prefix keys + 8 block keys, so one workgroup
// processes 8 block tokens x 4 heads = 32 query rows at once, loading each KV
// tile from `kv_by_session[s]` and `block_kv` once for all 8 queries.
template <bool kSplit, bool kCausal = false>
__global__ __launch_bounds__(512) void DflyMlaBlockKernel(
    const _Float16* __restrict__ q_abs, const _Float16* __restrict__ block_kv,
    Hy4DflyMlaMeta meta, uint32_t ring, const float* __restrict__ sinks,
    float scale, float* __restrict__ out, float* __restrict__ part_out,
    float* __restrict__ part_m, float* __restrict__ part_l, uint32_t heads,
    uint32_t n_splits) {
  constexpr uint32_t kBlock = 8u;
  constexpr uint32_t kHeadsWg = 4u;
  constexpr uint32_t kQRows = kBlock * kHeadsWg;  // 32
  constexpr uint32_t kTile = 16u;
  constexpr uint32_t kSplitD = 8u;
  constexpr uint32_t kProbPitch = kTile + 8u;
  constexpr uint32_t kThreads = 512u;
  constexpr uint32_t kPvTiles = kMlaDv / kSplitD / 16u;  // 4
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[kQRows * kProbPitch];
  __shared__ float part[kSplitD][kQRows][kTile];
  __shared__ int32_t rows[kTile];
  __shared__ float m_s[kQRows], l_s[kQRows], alpha_s[kQRows];

  const uint32_t s = blockIdx.x;
  const uint32_t h0 = blockIdx.y * kHeadsWg;
  const uint32_t split = kSplit ? blockIdx.z : 0u;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % 32u;
  const uint32_t wave = tid / 32u;
  const uint32_t row = lane % 16u;
  const uint32_t half = lane / 16u;
  const uint32_t hg = (wave / kSplitD) * 16u;  // 0 or 16
  const uint32_t sub = wave % kSplitD;         // 0..7

  const _Float16* keys_s =
      static_cast<const _Float16*>(meta.kv_by_session[s]);
  const int32_t* sel_s = meta.sel_by_session[s];
  const uint32_t n_sel = meta.n_sel[s];
  const uint32_t count = n_sel + kBlock;

  uint32_t j_begin = 0u;
  uint32_t j_end = count;
  if constexpr (kSplit) {
    const uint32_t n_tiles = (count + kTile - 1u) / kTile;
    const uint32_t tiles_per_split = (n_tiles + n_splits - 1u) / n_splits;
    const uint32_t tile_begin = split * tiles_per_split;
    const uint32_t tile_end = min(n_tiles, tile_begin + tiles_per_split);
    j_begin = tile_begin * kTile;
    j_end = min(count, tile_end * kTile);
    if (split > 0u && j_begin >= j_end) {
      if (tid < kQRows) {
        const uint32_t b_tok = tid >> 2u;
        const uint32_t head = h0 + (tid & 3u);
        const uint64_t slot =
            ((static_cast<uint64_t>(s) * kBlock + b_tok) * heads + head) *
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
    const uint32_t qr_idx = hg + row;
    const uint32_t b_tok = qr_idx >> 2u;
    const uint32_t head = h0 + (qr_idx & 3u);
    const _Float16* qr =
        q_abs +
        ((static_cast<uint64_t>(s) * kBlock + b_tok) * heads + head) * kMlaDk;
#pragma unroll
    for (uint32_t st = 0; st < 4u; ++st) {
      qa[st] = MlaLoad16(qr + sub * 64u + st * 16u);
    }
    if (sub < 4u) {
      qa[4] = MlaLoad16(qr + kMlaDv + sub * 16u);
    }
  }

  if (tid < kQRows) {
    const bool use_sink = (sinks != nullptr) && (!kSplit || split == 0u);
    const uint32_t head = h0 + (tid & 3u);
    m_s[tid] = use_sink ? sinks[head] : -INFINITY;
    l_s[tid] = use_sink ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kPvTiles] = {};

  for (uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
    if (tid < kTile) {
      const uint32_t j = j0 + tid;
      int32_t code = -1;
      if (j < j_end) {
        if (j < n_sel) {
          if (sel_s != nullptr) {
            const int32_t p = sel_s[j];
            code = p >= 0 ? static_cast<int32_t>(static_cast<uint32_t>(p) % ring)
                          : -1;
          } else if (keys_s != nullptr) {
            code = static_cast<int32_t>(j % ring);
          }
        } else {
          code = -2 - static_cast<int32_t>(j - n_sel);
        }
      }
      rows[tid] = code;
    }
    __syncthreads();

    {
      constexpr uint32_t kTotal = kTile * (kMlaDk / 8u);  // 1152
      constexpr uint32_t kGroups = (kTotal + kThreads - 1u) / kThreads;  // 3
      uint4 v[kGroups];
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        v[g] = make_uint4(0, 0, 0, 0);
        if (i < kTotal) {
          const uint32_t r = i / (kMlaDk / 8u);
          const uint32_t c = (i % (kMlaDk / 8u)) * 8u;
          const int32_t code = rows[r];
          if (code >= 0) {
            v[g] = *reinterpret_cast<const uint4*>(
                keys_s + static_cast<uint64_t>(code) * kMlaDk + c);
          } else if (code <= -2) {
            const uint32_t b_key = static_cast<uint32_t>(-2 - code);
            v[g] = *reinterpret_cast<const uint4*>(
                block_kv +
                (static_cast<uint64_t>(s) * kBlock + b_key) * kMlaDk + c);
          }
        }
      }
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        const uint32_t i = tid + g * kThreads;
        if (i < kTotal) {
          *reinterpret_cast<uint4*>(kt + i / (kMlaDk / 8u) * kMlaKtPitch +
                                    (i % (kMlaDk / 8u)) * 8u) = v[g];
        }
      }
    }
    __syncthreads();

    {
      MlaFloat8 sc = {};
      const _Float16* kr = kt + row * kMlaKtPitch;
#pragma unroll
      for (uint32_t st = 0; st < 4u; ++st) {
        sc = MlaWmma(qa[st], MlaLoad16(kr + sub * 64u + st * 16u), sc);
      }
      if (sub < 4u) {
        sc = MlaWmma(qa[4], MlaLoad16(kr + kMlaDv + sub * 16u), sc);
      }
#pragma unroll
      for (uint32_t i = 0; i < 8u; ++i) {
        part[sub][hg + 2u * i + half][row] = sc[i];
      }
    }
    __syncthreads();

    {
      constexpr uint32_t kLanes = kThreads / kQRows;  // 16
      const uint32_t qr_idx = tid / kLanes;
      const uint32_t k_idx = tid % kLanes;
      const float m_old = m_s[qr_idx];
      float v = -INFINITY;
      const int32_t code = rows[k_idx];
      const bool keep =
          kCausal ? (code >= 0 ||
                     (code <= -2 &&
                      static_cast<uint32_t>(-2 - code) <= (qr_idx >> 2u)))
                  : (code != -1);
      if (keep) {
        float psum = 0.0f;
#pragma unroll
        for (uint32_t sd = 0; sd < kSplitD; ++sd) {
          psum += part[sd][qr_idx][k_idx];
        }
        v = psum * scale;
      }
      float mx = fmaxf(m_old, v);
#pragma unroll
      for (uint32_t o = 1u; o < kLanes; o <<= 1u) {
        mx = fmaxf(mx, __shfl_xor(mx, o));
      }
      const float e = v == -INFINITY ? 0.0f : __expf(v - mx);
      probs[qr_idx * kProbPitch + k_idx] = static_cast<_Float16>(e);
      float sum = e;
#pragma unroll
      for (uint32_t o = 1u; o < kLanes; o <<= 1u) {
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
    for (uint32_t i = 0; i < 8u; ++i) {
      const float a = alpha_s[hg + 2u * i + half];
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; ++c) acc[c][i] *= a;
    }
    {
      const MlaHalf16 pa = MlaLoad16(probs + (hg + row) * kProbPitch);
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2u) {
        const uint32_t d = sub * (kMlaDv / kSplitD) + c * 16u + 2u * row;
        uint32_t ev[8], od[8];
#pragma unroll
        for (uint32_t k = 0; k < 16u; k += 2u) {
          const uint32_t w0 =
              *reinterpret_cast<const uint32_t*>(kt + k * kMlaKtPitch + d);
          const uint32_t w1 =
              *reinterpret_cast<const uint32_t*>(kt + (k + 1u) * kMlaKtPitch + d);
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

  if constexpr (kSplit) {
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t qr_idx = hg + 2u * i + half;
      const uint32_t b_tok = qr_idx >> 2u;
      const uint32_t head = h0 + (qr_idx & 3u);
      const uint64_t slot =
          ((static_cast<uint64_t>(s) * kBlock + b_tok) * heads + head) *
              n_splits +
          split;
      float* prow =
          part_out + slot * kMlaDv + sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2u) {
        prow[c * 16u] = acc[c][i];
        prow[c * 16u + 1u] = acc[c + 1u][i];
      }
    }
    if (tid < kQRows) {
      const uint32_t b_tok = tid >> 2u;
      const uint32_t head = h0 + (tid & 3u);
      const uint64_t slot =
          ((static_cast<uint64_t>(s) * kBlock + b_tok) * heads + head) *
              n_splits +
          split;
      part_m[slot] = m_s[tid];
      part_l[slot] = l_s[tid];
    }
  } else {
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
      const uint32_t qr_idx = hg + 2u * i + half;
      const uint32_t b_tok = qr_idx >> 2u;
      const uint32_t head = h0 + (qr_idx & 3u);
      const float l = l_s[qr_idx];
      const float inv = l > 0.0f ? 1.0f / l : 0.0f;
      float* orow =
          out + ((static_cast<uint64_t>(s) * kBlock + b_tok) * heads + head) *
                    kMlaDv +
          sub * (kMlaDv / kSplitD) + 2u * row;
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2u) {
        orow[c * 16u] = acc[c][i] * inv;
        orow[c * 16u + 1u] = acc[c + 1u][i] * inv;
      }
    }
  }
}

}  // namespace

extern "C" int hy4_f32_to_f16_flat_stream(const float* src, void* dst,
                                          std::uint64_t count,
                                          void* stream) {
  if (src == nullptr || dst == nullptr || count == 0) return 0;
  const std::uint32_t threads = 256;
  const std::uint64_t blocks = (count + threads - 1) / threads;
  f32_to_f16_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                       static_cast<hipStream_t>(stream)>>>(
      src, static_cast<_Float16*>(dst), count);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_f32_to_f16_flat(const float* src, void* dst,
                                   std::uint64_t count) {
  return hy4_f32_to_f16_flat_stream(src, dst, count, nullptr);
}

extern "C" int hy4_mla_prefill_f16(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (q == nullptr || keys == nullptr || out == nullptr || n_tokens == 0 ||
      heads == 0 || ring == 0 || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16 && heads != 32) || (sel != nullptr && n_sel == 0)) {
    return 0;
  }
  const int32_t last_p = q_pos0 + static_cast<int32_t>(n_tokens) - 1;
  uint32_t max_keys = 0;
  if (sel != nullptr && last_p >= static_cast<int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const uint32_t span = static_cast<uint32_t>(last_p - lo + 1);
    max_keys = window != 0 ? std::min(window, span) : span;
  }
  return DispatchMlaPrefill<false, false>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(keys),
      nullptr, nullptr, nullptr, ring, lo, q_pos0, window, sel, n_sel, sinks,
      scale, out, n_tokens, heads, max_keys);
}

extern "C" int hy4_mla_prefill_f16_out_half(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  if (q == nullptr || keys == nullptr || out_f16 == nullptr || n_tokens == 0 ||
      heads == 0 || ring == 0 || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16 && heads != 32) || (sel != nullptr && n_sel == 0)) {
    return 0;
  }
  const int32_t last_p = q_pos0 + static_cast<int32_t>(n_tokens) - 1;
  uint32_t max_keys = 0;
  if (sel != nullptr && last_p >= static_cast<int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const uint32_t span = static_cast<uint32_t>(last_p - lo + 1);
    max_keys = window != 0 ? std::min(window, span) : span;
  }
  return DispatchMlaPrefill<false, true>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(keys),
      nullptr, nullptr, nullptr, ring, lo, q_pos0, window, sel, n_sel, sinks,
      scale, out_f16, n_tokens, heads, max_keys);
}

extern "C" int hy4_mla_prefill_f16_multi(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint) {
  if (q == nullptr || keys_by_state == nullptr || tok_state == nullptr ||
      q_pos_t == nullptr || out == nullptr || n_tokens == 0 || heads == 0 ||
      ring == 0 || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16 && heads != 32) || (sel != nullptr && n_sel == 0)) {
    return 0;
  }
  uint32_t max_keys = max_keys_hint;
  if (max_keys == 0) {
    max_keys = sel != nullptr ? n_sel : (window != 0 ? window : 2048u);
  }
  return DispatchMlaPrefill<true>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const _Float16* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out, n_tokens,
      heads, max_keys);
}

extern "C" int hy4_mla_prefill_f16_multi_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint) {
  if (q == nullptr || keys_by_state == nullptr || tok_state == nullptr ||
      q_pos_t == nullptr || out_f16 == nullptr || n_tokens == 0 || heads == 0 ||
      ring == 0 || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16 && heads != 32) || (sel != nullptr && n_sel == 0)) {
    return 0;
  }
  uint32_t max_keys = max_keys_hint;
  if (max_keys == 0) {
    max_keys = sel != nullptr ? n_sel : (window != 0 ? window : 2048u);
  }
  return DispatchMlaPrefill<true, true>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const _Float16* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out_f16, n_tokens,
      heads, max_keys);
}

template <bool kCausal>
int LaunchDflyMlaF16(const void* q_abs_f16, const void* block_kv_f16,
                     const Hy4DflyMlaMeta* meta, std::uint32_t n_sessions,
                     std::uint32_t block_size, std::uint32_t ring,
                     const float* sinks, float scale, float* out,
                     std::uint32_t heads, std::uint32_t dk, std::uint32_t dv) {
  if (q_abs_f16 == nullptr || block_kv_f16 == nullptr || meta == nullptr ||
      out == nullptr || n_sessions == 0u || n_sessions > 16u ||
      block_size != 8u || ring == 0u || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16u && heads != 32u)) {
    return 0;
  }
  uint32_t max_keys = block_size;
  for (uint32_t s = 0; s < n_sessions; ++s) {
    max_keys = std::max(max_keys, meta->n_sel[s] + block_size);
  }
  const uint32_t max_by_tiles = std::max<uint32_t>(1u, (max_keys + 15u) / 16u);
  const uint32_t n_tokens = n_sessions * block_size;
  uint32_t n_splits = 1u;
  if (max_keys > 128u) {
    const uint32_t want = n_sessions <= 2u ? 8u : 4u;
    const uint32_t cap =
        std::min<uint32_t>(kMaxMlaSplits, std::max<uint32_t>(1u, 512u / n_tokens));
    n_splits = std::max<uint32_t>(1u, std::min({want, max_by_tiles, cap}));
  }
  if (n_splits > 1u && !EnsureMlaSplitScratch(n_tokens * heads * n_splits)) {
    n_splits = 1u;
  }
  const dim3 grid(n_sessions, heads / 4u, n_splits);
  const Hy4DflyMlaMeta m = *meta;
  const auto* qh = static_cast<const _Float16*>(q_abs_f16);
  const auto* bkv = static_cast<const _Float16*>(block_kv_f16);
  if (n_splits > 1u) {
    DflyMlaBlockKernel<true, kCausal><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, g_mla_split.part_out,
        g_mla_split.part_m, g_mla_split.part_l, heads, n_splits);
    MlaSplitCombineF32<<<dim3(n_tokens, heads), 256>>>(
        g_mla_split.part_out, g_mla_split.part_m, g_mla_split.part_l, out,
        heads, n_splits);
  } else {
    DflyMlaBlockKernel<false, kCausal><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, nullptr, nullptr, nullptr, heads,
        1u);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_dfly_mla_f16(const void* q_abs_f16,
                                const void* block_kv_f16,
                                const Hy4DflyMlaMeta* meta,
                                std::uint32_t n_sessions,
                                std::uint32_t block_size, std::uint32_t ring,
                                const float* sinks, float scale, float* out,
                                std::uint32_t heads, std::uint32_t dk,
                                std::uint32_t dv) {
  return LaunchDflyMlaF16<false>(q_abs_f16, block_kv_f16, meta, n_sessions,
                                 block_size, ring, sinks, scale, out, heads, dk,
                                 dv);
}

extern "C" int hy4_dfly_mla_f16_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv) {
  return LaunchDflyMlaF16<true>(q_abs_f16, block_kv_f16, meta, n_sessions,
                                block_size, ring, sinks, scale, out, heads, dk,
                                dv);
}

extern "C" int hy4_mla_prefill_tree_f16(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv) {
  if (q == nullptr || keys == nullptr || q_pos_t == nullptr ||
      anc_packed == nullptr || out == nullptr || n_tokens == 0u ||
      n_tokens > 16u || heads == 0u || ring == 0u || dk != kMlaDk ||
      dv != kMlaDv || (heads != 16u && heads != 32u) ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const int32_t last_p = tree_base + static_cast<int32_t>(n_tokens) - 1;
  uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const uint32_t span = static_cast<uint32_t>(last_p - lo + 1);
    max_keys = window != 0u ? std::min(window, span) : span;
  }
  return DispatchMlaPrefill<false, false, true>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(keys),
      nullptr, nullptr, q_pos_t, ring, lo, tree_base, window, sel, n_sel, sinks,
      scale, out, n_tokens, heads, max_keys, anc_packed, tree_base);
}

extern "C" int hy4_mla_prefill_tree_f16_out_half(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv) {
  if (q == nullptr || keys == nullptr || q_pos_t == nullptr ||
      anc_packed == nullptr || out_f16 == nullptr || n_tokens == 0u ||
      n_tokens > 16u || heads == 0u || ring == 0u || dk != kMlaDk ||
      dv != kMlaDv || (heads != 16u && heads != 32u) ||
      (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const int32_t last_p = tree_base + static_cast<int32_t>(n_tokens) - 1;
  uint32_t max_keys = 0u;
  if (sel != nullptr && last_p >= static_cast<int32_t>(n_sel)) {
    max_keys = n_sel;
  } else if (last_p >= lo) {
    const uint32_t span = static_cast<uint32_t>(last_p - lo + 1);
    max_keys = window != 0u ? std::min(window, span) : span;
  }
  return DispatchMlaPrefill<false, true, true>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(keys),
      nullptr, nullptr, q_pos_t, ring, lo, tree_base, window, sel, n_sel, sinks,
      scale, out_f16, n_tokens, heads, max_keys, anc_packed, tree_base);
}

// ---------------------------------------------------------------------------
// Step 29 Track 3: fused multi-session batch-tree MLA attention.
//
// One launch serves up to 6 sessions of speculative tree verify. Token t is
// bound to its session by `tok_state[t]`, so the KV base pointer, the tree
// window (`tree_base_by_state`/`tree_end_by_state`) and the selected-key row
// (`sel + t * n_sel`) are all per token. Sessions (and individual tokens) whose
// position stays below `n_sel` fall back to the dense tree path inside the same
// launch, which is why a mixed dense/sparse batch needs a single kernel.
// ---------------------------------------------------------------------------
extern "C" int hy4_mla_prefill_tree_multi_f16(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, const std::int32_t* tree_base_by_state,
    const std::int32_t* tree_end_by_state, std::uint32_t ring, std::int32_t lo,
    std::uint32_t window, const std::int32_t* sel, std::uint32_t n_sel,
    const float* sinks, float scale, float* out, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t dk, std::uint32_t dv,
    std::uint32_t max_keys_hint) {
  if (q == nullptr || keys_by_state == nullptr || tok_state == nullptr ||
      q_pos_t == nullptr || anc_packed == nullptr ||
      tree_base_by_state == nullptr || tree_end_by_state == nullptr ||
      out == nullptr || n_tokens == 0u || n_tokens > kMultiTreeMaxTokens ||
      ring == 0u || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16u && heads != 32u) || (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const uint32_t max_keys =
      max_keys_hint != 0u
          ? max_keys_hint
          : (sel != nullptr ? n_sel : (window != 0u ? window : 2048u));
  return DispatchMlaPrefill<true, false, true>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const _Float16* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out, n_tokens,
      heads, max_keys, anc_packed, 0, tree_base_by_state, tree_end_by_state);
}

extern "C" int hy4_mla_prefill_tree_multi_f16_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, const std::int32_t* tree_base_by_state,
    const std::int32_t* tree_end_by_state, std::uint32_t ring, std::int32_t lo,
    std::uint32_t window, const std::int32_t* sel, std::uint32_t n_sel,
    const float* sinks, float scale, void* out_f16, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t dk, std::uint32_t dv,
    std::uint32_t max_keys_hint) {
  if (q == nullptr || keys_by_state == nullptr || tok_state == nullptr ||
      q_pos_t == nullptr || anc_packed == nullptr ||
      tree_base_by_state == nullptr || tree_end_by_state == nullptr ||
      out_f16 == nullptr || n_tokens == 0u || n_tokens > kMultiTreeMaxTokens ||
      ring == 0u || dk != kMlaDk || dv != kMlaDv ||
      (heads != 16u && heads != 32u) || (sel != nullptr && n_sel == 0u)) {
    return 0;
  }
  const uint32_t max_keys =
      max_keys_hint != 0u
          ? max_keys_hint
          : (sel != nullptr ? n_sel : (window != 0u ? window : 2048u));
  return DispatchMlaPrefill<true, true, true>(
      static_cast<const _Float16*>(q), nullptr,
      reinterpret_cast<const _Float16* const*>(keys_by_state), tok_state,
      q_pos_t, ring, lo, 0, window, sel, n_sel, sinks, scale, out_f16, n_tokens,
      heads, max_keys, anc_packed, 0, tree_base_by_state, tree_end_by_state);
}
