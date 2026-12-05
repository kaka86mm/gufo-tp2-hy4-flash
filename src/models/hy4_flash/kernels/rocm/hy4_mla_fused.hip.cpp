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

template <uint32_t kHeads, uint32_t kTile, bool kMulti, bool kSplit,
          uint32_t kSplitD = 4>
__global__ __launch_bounds__(32 * (kHeads / 16) * kSplitD)
    void MlaPrefillKernel(const _Float16* q, const _Float16* keys_single,
                          const _Float16* const* keys_by_state,
                          const uint32_t* tok_state, const int32_t* q_pos_t,
                          uint32_t ring, int32_t lo, int32_t q_pos0,
                          uint32_t window, const int32_t* sel,
                          uint32_t n_sel_in, const float* sinks, float scale,
                          float* out, float* part_out, float* part_m,
                          float* part_l, uint32_t heads, uint32_t n_splits) {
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

  const int32_t p = kMulti ? q_pos_t[t] : (q_pos0 + static_cast<int32_t>(t));
  const _Float16* keys =
      kMulti ? keys_by_state[tok_state[t]] : keys_single;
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

  for (uint32_t j0 = j_begin; j0 < j_end; j0 += kTile) {
    if (tid < kTile) {
      const int32_t k = MlaKey(sel_t, lo_t, j0 + tid, j_end, p, lo_t);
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
      float* orow =
          out + (static_cast<uint64_t>(t) * heads + h0 + h) * kMlaDv +
          sub * (kMlaDv / kSplitD) + 2 * row;
#pragma unroll
      for (uint32_t c = 0; c < kPvTiles; c += 2) {
        orow[c * 16] = acc[c][i] * inv;
        orow[c * 16 + 1] = acc[c + 1][i] * inv;
      }
    }
  }
}

__global__ __launch_bounds__(256) void MlaSplitCombineF32(
    const float* __restrict__ part_out, const float* __restrict__ part_m,
    const float* __restrict__ part_l, float* __restrict__ out,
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
  float* dst = out + (static_cast<uint64_t>(t) * heads + h) * kMlaDv;
  dst[d0] = acc0 * inv;
  dst[d0 + 256] = acc1 * inv;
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

template <bool kMulti>
int DispatchMlaPrefill(const _Float16* qh, const _Float16* keys_single,
                       const _Float16* const* keys_by_state,
                       const uint32_t* tok_state, const int32_t* q_pos_t,
                       uint32_t ring, int32_t lo, int32_t q_pos0,
                       uint32_t window, const int32_t* sel, uint32_t n_sel,
                       const float* sinks, float scale, float* out,
                       uint32_t n_tokens, uint32_t heads, uint32_t max_keys) {
  const int forced_splits = ForcedMlaSplits();
  const bool split8_allowed = !NoMlaSplit8() && forced_splits <= 0;
  const bool use_b3 = split8_allowed && heads == 32u && sel == nullptr &&
                      n_tokens >= 24u && n_tokens <= 64u && max_keys <= 512u;
  const bool use_c3 = split8_allowed && heads == 16u && n_tokens >= 1u &&
                      n_tokens <= 16u && max_keys >= 512u;
  const bool use_split8 = use_b3 || use_c3;
  const bool tile32 = use_split8 ? false : PickMlaTile32(heads);
  const uint32_t k_tile = tile32 ? 32u : 16u;
  uint32_t n_splits = 1u;
  if (use_b3) {
    n_splits = 1u;
  } else if (use_c3) {
    const uint32_t cap = PickMlaSplitCap(n_tokens, max_keys, 16u);
    n_splits = std::max<uint32_t>(1u, std::min<uint32_t>(8u, cap));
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
    MlaPrefillKernel<kH, kT, kMulti, kS, kSD><<<grid, threads>>>(
        qh, keys_single, keys_by_state, tok_state, q_pos_t, ring, lo, q_pos0,
        window, sel, n_sel, sinks, scale, out, part_out, part_m, part_l, heads,
        n_splits);
  };

  if (use_split8) {
    if (heads == 32u) {
      if (n_splits > 1u) {
        launch(std::integral_constant<uint32_t, 32>{},
               std::integral_constant<uint32_t, 16>{}, std::true_type{},
               std::integral_constant<uint32_t, 8>{});
      } else {
        launch(std::integral_constant<uint32_t, 32>{},
               std::integral_constant<uint32_t, 16>{}, std::false_type{},
               std::integral_constant<uint32_t, 8>{});
      }
    } else {
      if (n_splits > 1u) {
        launch(std::integral_constant<uint32_t, 16>{},
               std::integral_constant<uint32_t, 16>{}, std::true_type{},
               std::integral_constant<uint32_t, 8>{});
      } else {
        launch(std::integral_constant<uint32_t, 16>{},
               std::integral_constant<uint32_t, 16>{}, std::false_type{},
               std::integral_constant<uint32_t, 8>{});
      }
    }
  } else if (heads == 32) {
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
  if (n_splits > 1u) {
    MlaSplitCombineF32<<<dim3(n_tokens, heads), 256>>>(
        part_out, part_m, part_l, out, heads, n_splits);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Block-shared DFly2 WMMA attention: all 8 queries of a session's draft block
// share the exact same selected prefix keys + 8 block keys, so one workgroup
// processes 8 block tokens x 4 heads = 32 query rows at once, loading each KV
// tile from `kv_by_session[s]` and `block_kv` once for all 8 queries.
template <bool kSplit>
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
      if (rows[k_idx] != -1) {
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

extern "C" int hy4_f32_to_f16_flat(const float* src, void* dst,
                                   std::uint64_t count) {
  if (src == nullptr || dst == nullptr || count == 0) return 0;
  const std::uint32_t threads = 256;
  const std::uint64_t blocks = (count + threads - 1) / threads;
  f32_to_f16_kernel<<<static_cast<unsigned>(blocks), threads>>>(
      src, static_cast<_Float16*>(dst), count);
  return hipGetLastError() == hipSuccess ? 1 : 0;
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
  return DispatchMlaPrefill<false>(
      static_cast<const _Float16*>(q), static_cast<const _Float16*>(keys),
      nullptr, nullptr, nullptr, ring, lo, q_pos0, window, sel, n_sel, sinks,
      scale, out, n_tokens, heads, max_keys);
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

extern "C" int hy4_dfly_mla_f16(const void* q_abs_f16,
                                const void* block_kv_f16,
                                const Hy4DflyMlaMeta* meta,
                                std::uint32_t n_sessions,
                                std::uint32_t block_size, std::uint32_t ring,
                                const float* sinks, float scale, float* out,
                                std::uint32_t heads, std::uint32_t dk,
                                std::uint32_t dv) {
  if (q_abs_f16 == nullptr || block_kv_f16 == nullptr || meta == nullptr ||
      out == nullptr || n_sessions == 0u || n_sessions > 8u ||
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
    DflyMlaBlockKernel<true><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, g_mla_split.part_out,
        g_mla_split.part_m, g_mla_split.part_l, heads, n_splits);
    MlaSplitCombineF32<<<dim3(n_tokens, heads), 256>>>(
        g_mla_split.part_out, g_mla_split.part_m, g_mla_split.part_l, out,
        heads, n_splits);
  } else {
    DflyMlaBlockKernel<false><<<grid, 512>>>(
        qh, bkv, m, ring, sinks, scale, out, nullptr, nullptr, nullptr, heads,
        1u);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
