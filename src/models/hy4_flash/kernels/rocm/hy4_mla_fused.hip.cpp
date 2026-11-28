// Fused MLA prefill attention for Hy4 Flash, adapted from the
// franzmoca/hy4-gufo-extension MlaPrefill kernel (MIT).  One block handles
// one token and a group of 16 or 32 heads: it walks that token's own keys in
// 32-key tiles, keeps Q in registers, stages each key tile in LDS, runs
// QK on WMMA split across waves, does the FP32 online softmax in LDS, and
// accumulates P.V on WMMA.  No score or probability matrix reaches DRAM.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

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

template <uint32_t kHeads, uint32_t kTile>
__global__ __launch_bounds__(32 * (kHeads / 16) * kMlaSplit)
    void MlaPrefillF32(const _Float16* q, const _Float16* keys, uint32_t ring,
                       int32_t lo, int32_t q_pos0, uint32_t window,
                       const int32_t* sel, uint32_t n_sel_in,
                       const float* sinks, float scale, float* out,
                       uint32_t heads) {
  static_assert(kTile == 16 || kTile == 32);
  constexpr uint32_t kProbPitch = kTile + 8;
  constexpr uint32_t kWaves = (kHeads / 16) * kMlaSplit;
  constexpr uint32_t kThreads = 32 * kWaves;
  __shared__ __align__(16) _Float16 kt[kTile * kMlaKtPitch];
  __shared__ __align__(16) _Float16 probs[kHeads * kProbPitch];
  __shared__ float part[kMlaSplit][kHeads][kTile];
  __shared__ int32_t rows[kTile];
  __shared__ float m_s[kHeads], l_s[kHeads], alpha_s[kHeads];

  const uint32_t t = blockIdx.x;
  const uint32_t h0 = blockIdx.y * kHeads;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t wave = tid / 32;
  const uint32_t row = lane % 16;
  const uint32_t half = lane / 16;
  const uint32_t hg = (wave / kMlaSplit) * 16;
  const uint32_t sub = wave % kMlaSplit;

  const int32_t p = q_pos0 + static_cast<int32_t>(t);
  const int32_t lo_t = window ? max(lo, p - (int32_t)window + 1) : lo;
  // A token below n_sel sees at most n_sel earlier positions and selects all
  // of them; the selection buffer is ignored there.
  const int32_t* sel_t =
      sel && p >= (int32_t)n_sel_in ? sel + static_cast<uint64_t>(t) * n_sel_in
                                    : nullptr;
  const uint32_t count = sel_t       ? n_sel_in
                         : p >= lo_t ? static_cast<uint32_t>(p - lo_t + 1)
                                     : 0u;

  MlaHalf16 qa[kMlaQkSteps];
  {
    const _Float16* qr =
        q + (static_cast<uint64_t>(t) * heads + h0 + hg + row) * kMlaDk +
        sub * (kMlaDk / kMlaSplit);
#pragma unroll
    for (uint32_t s = 0; s < kMlaQkSteps; ++s)
      qa[s] = MlaLoad16(qr + s * 16);
  }
  if (tid < kHeads) {
    m_s[tid] = sinks ? sinks[h0 + tid] : -INFINITY;
    l_s[tid] = sinks ? 1.0f : 0.0f;
  }
  MlaFloat8 acc[kMlaPvTiles] = {};

  for (uint32_t j0 = 0; j0 < count; j0 += kTile) {
    if (tid < kTile) {
      const int32_t k = MlaKey(sel_t, lo_t, j0 + tid, count, p, lo_t);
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
      const _Float16* kr =
          kt + row * kMlaKtPitch + sub * (kMlaDk / kMlaSplit);
#pragma unroll
      for (uint32_t s = 0; s < kMlaQkSteps; ++s)
#pragma unroll
        for (uint32_t b = 0; b < kB; ++b)
          sc[b] = MlaWmma(qa[s],
                          MlaLoad16(kr + b * 16 * kMlaKtPitch + s * 16), sc[b]);
#pragma unroll
      for (uint32_t b = 0; b < kB; ++b)
#pragma unroll
        for (uint32_t i = 0; i < 8; ++i)
          part[sub][hg + 2 * i + half][b * 16 + row] = sc[b][i];
    }
    __syncthreads();

    {
      constexpr uint32_t kLanes = 8, kKeys = kTile / kLanes;
      static_assert(kHeads * kLanes == kThreads);
      const uint32_t h = tid / kLanes;
      const uint32_t k0 = tid % kLanes * kKeys;
      const float m_old = m_s[h];
      float x[kKeys];
      float mx = m_old;
#pragma unroll
      for (uint32_t k = 0; k < kKeys; ++k) {
        float v = -INFINITY;
        if (rows[k0 + k] >= 0)
          v = (part[0][h][k0 + k] + part[1][h][k0 + k] +
               part[2][h][k0 + k] + part[3][h][k0 + k]) *
              scale;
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
        const float alpha = mx == -INFINITY ? 1.0f : __expf(m_old - mx);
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
      for (uint32_t c = 0; c < kMlaPvTiles; ++c) acc[c][i] *= a;
    }
#pragma unroll
    for (uint32_t b = 0; b < kTile / 16; ++b) {
      const MlaHalf16 pa = MlaLoad16(probs + (hg + row) * kProbPitch + b * 16);
#pragma unroll
      for (uint32_t c = 0; c < kMlaPvTiles; c += 2) {
        const uint32_t d = sub * (kMlaDv / kMlaSplit) + c * 16 + 2 * row;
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

#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const uint32_t h = hg + 2 * i + half;
    const float l = l_s[h];
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    float* orow = out + (static_cast<uint64_t>(t) * heads + h0 + h) * kMlaDv +
                  sub * (kMlaDv / kMlaSplit) + 2 * row;
#pragma unroll
    for (uint32_t c = 0; c < kMlaPvTiles; c += 2) {
      orow[c * 16] = acc[c][i] * inv;
      orow[c * 16 + 1] = acc[c + 1][i] * inv;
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
  const auto* qh = static_cast<const _Float16*>(q);
  const auto* kh = static_cast<const _Float16*>(keys);
  bool tile32 = (heads == 32);
  if (const char* v = std::getenv("HY4_MLA_TILE")) {
    tile32 = (std::atoi(v) == 32);
  } else if (std::FILE* f = std::fopen("/tmp/hy4-mla-tile32", "r")) {
    std::fclose(f);
    tile32 = true;
  }
  if (heads == 32) {
    if (tile32) {
      MlaPrefillF32<32, 32><<<dim3(n_tokens, 1), 32 * 8>>>(
          qh, kh, ring, lo, q_pos0, window, sel, n_sel, sinks, scale, out,
          heads);
    } else {
      MlaPrefillF32<32, 16><<<dim3(n_tokens, 1), 32 * 8>>>(
          qh, kh, ring, lo, q_pos0, window, sel, n_sel, sinks, scale, out,
          heads);
    }
  } else {
    if (tile32) {
      MlaPrefillF32<16, 32><<<dim3(n_tokens, 1), 32 * 4>>>(
          qh, kh, ring, lo, q_pos0, window, sel, n_sel, sinks, scale, out,
          heads);
    } else {
      MlaPrefillF32<16, 16><<<dim3(n_tokens, 1), 32 * 4>>>(
          qh, kh, ring, lo, q_pos0, window, sel, n_sel, sinks, scale, out,
          heads);
    }
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
