// Compiled without -ffast-math so fused RoPE powf/cosf/sinf match
// rope_pairs_kernel and kv_store_f16_kernel (hy4_layer.hip.cpp) bit-for-bit,
// while preserving no-real-true16 on WMMA FP16 query absorption.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

#include <hip/hip_runtime.h>

#include "src/models/hy4_flash/kernels/rocm/hy4_rdna_isa.hip.hpp"

#include <cmath>
#include <cstdint>

namespace {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kSmallThreads = 128;
constexpr int kSmallRows = 64;
constexpr int kStageK = 64;
constexpr int kPitch = kStageK + 8;
constexpr uint32_t kHalfMagic = 0x64646464u;

/* Eight unsigned values (one byte each, < 1024) as four half2 1024 + v. */
__device__ __forceinline__ void magic8(uint32_t b0, uint32_t b1, uint32_t* p) {
  p[0] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u);
  p[1] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u);
  p[2] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u);
  p[3] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u);
}

#if !HY4_IS_GFX12
/* Lane L's word from lane L ^ 16. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}
#endif

/* Four words (eight FP16 weights or activations) as one WMMA operand: the
 * lane's half of the 16 K values. gfx11 lanes hold all 16, the second eight
 * fetched from the opposite half with permlanex16; gfx12 lanes hold only their
 * half's eight, so no duplication happens (each lane already loaded them). */
__device__ __forceinline__ hy4_isa::wmma_f16_frag frag8(uint32_t w0,
                                                        uint32_t w1,
                                                        uint32_t w2,
                                                        uint32_t w3) {
  const hy4_isa::u32_vec4 lo{w0, w1, w2, w3};
#if HY4_IS_GFX12
  return __builtin_bit_cast(hy4_isa::wmma_f16_frag, lo);
#else
  const hy4_isa::u32_vec4 hi{other_half(w0), other_half(w1), other_half(w2),
                             other_half(w3)};
  union {
    hy4_isa::wmma_f16_frag f;
    hy4_isa::u32_vec4 u[2];
  } cvt;
  cvt.u[0] = lo;
  cvt.u[1] = hi;
  return cvt.f;
#endif
}

/* A decoded weight's eight values (k = 8 h .. 8 h + 7 of the 16-value step). */
__device__ __forceinline__ hy4_isa::wmma_f16_frag wei_frag(
    const uint32_t* words) {
  return frag8(words[0], words[1], words[2], words[3]);
}

/* The activation fragment of a 16-value step: half h reads values 8 h .. 8 h +
 * 7 of its token row and (gfx11) takes the other eight from the opposite
 * half. */
__device__ __forceinline__ hy4_isa::wmma_f16_frag act_frag(const _Float16* p,
                                                           int h) {
  const uint4 own = *reinterpret_cast<const uint4*>(p + 8 * h);
  return frag8(own.x, own.y, own.z, own.w);
}

__device__ __forceinline__ void lds_barrier() { hy4_isa::lds_barrier(); }

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

template<int kBlocks>
struct Q8AbsLane {
  static_assert(kBlocks % 2 == 0);
  static constexpr int kStages = kBlocks / 2;
  static constexpr uint64_t kRowBytes = static_cast<uint64_t>(kBlocks) * 34ull;
  uint2 qs[kBlocks][2];
  uint32_t d[kBlocks / 2];
  static __device__ __forceinline__ Q8AbsLane load(const uint8_t* b, int h) {
    Q8AbsLane q;
#pragma unroll
    for (int j = 0; j < kBlocks; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < kBlocks / 2; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Q8AbsLane& q, int j) {
    const uint32_t d = (q.d[j / 2] >> (16 * (j % 2))) & 0xffffu;
    return d | (d << 16);
  }
  static __device__ __forceinline__ void decode8(const Q8AbsLane& q, int j,
                                                 int part, uint32_t affine,
                                                 uint32_t* out) {
    const uint32_t b0 = q.qs[j][part].x ^ 0x80808080u;
    const uint32_t b1 = q.qs[j][part].y ^ 0x80808080u;
    const half2_t scale = __builtin_bit_cast(half2_t, affine);
    const half2_t magic = {static_cast<_Float16>(-1152.0f),
                           static_cast<_Float16>(-1152.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

template<int kTiles, int kBlocks>
__global__ __launch_bounds__(kSmallThreads) void absorb_q_f16_kernel(
    const float* __restrict__ q_nope, const float* __restrict__ q_pe,
    uint32_t q_nope_stride, uint32_t q_pe_stride,
    const uint8_t* __restrict__ wk_b, _Float16* __restrict__ out, uint32_t n,
    uint32_t heads, uint32_t kv_width, uint32_t rot,
    const uint32_t* __restrict__ rope_pos, uint32_t rope_pos0, int has_rope,
    float rope_theta) {
  using Lane = Q8AbsLane<kBlocks>;
  constexpr int kTok = 16 * kTiles;
  constexpr int kStages = Lane::kStages;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t bg = blockIdx.y;
  const uint32_t z = bg % heads;
  const uint32_t block = bg / heads;
  const uint32_t t0 = blockIdx.x * kTok;
  const uint32_t rem = n > t0 ? n - t0 : 0u;
  const uint32_t rows16 = (rem + 15) / 16;
  int live = __builtin_amdgcn_readfirstlane(
      (int)(rows16 < kTiles ? rows16 : kTiles));
  asm volatile("" : "+s"(live));

  const uint32_t row = block * kSmallRows + wave * 16 + lane % 16;
  const uint8_t* wr = wk_b + ((uint64_t)z * kv_width + row) * Lane::kRowBytes;
  const Lane q = Lane::load(wr, h);

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const uint64_t x_stride = (uint64_t)heads * q_nope_stride;
  const float* xbase = q_nope + (uint64_t)z * q_nope_stride + 8u * sh;
  const float* xp[kTiles];
#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    const uint32_t tok = min(t0 + 16u * (uint32_t)c + r0, n - 1u);
    xp[c] = xbase + (uint64_t)tok * x_stride;
  }
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    const float4 a = *reinterpret_cast<const float4*>(xp[c]);
    const float4 b = *reinterpret_cast<const float4*>(xp[c] + 4);
    *reinterpret_cast<half8*>(as0 + c * 16 * kPitch) = half8{
        (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
        (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  }
  lds_barrier();

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  float4 next_a[kTiles], next_b[kTiles];
#pragma unroll
  for (int s = 0; s < kStages; ++s) {
    if (s > 0) {
      _Float16* as = (s & 1) ? as1 : as0;
#pragma unroll
      for (int c = 0; c < kTiles; ++c) {
        *reinterpret_cast<half8*>(as + c * 16 * kPitch) = half8{
            (_Float16)next_a[c].x, (_Float16)next_a[c].y, (_Float16)next_a[c].z,
            (_Float16)next_a[c].w, (_Float16)next_b[c].x, (_Float16)next_b[c].y,
            (_Float16)next_b[c].z, (_Float16)next_b[c].w};
      }
      lds_barrier();
    }
    if (s + 1 < kStages) {
      const uint32_t k0 = (uint32_t)(s + 1) * 64u;
#pragma unroll
      for (int c = 0; c < kTiles; ++c) {
        const float* xp_k = xp[c] + k0;
        next_a[c] = *reinterpret_cast<const float4*>(xp_k);
        next_b[c] = *reinterpret_cast<const float4*>(xp_k + 4);
      }
    }
    const _Float16* cur = act + (s & 1) * kTok * kPitch;
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int j = s * 2 + jj;
      const uint32_t affine = Lane::affine(q, j);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        uint32_t words[8];
        Lane::decode8(q, j, e, affine, words);
        const hy4_isa::wmma_f16_frag b = wei_frag(words);
        const int kk = jj * 32 + e * 16;
        if (live > 0) {
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            if (t < live) {
              acc[t] = hy4_isa::wmma_f16(
                  b, act_frag(cur + (t * 16 + lane % 16) * kPitch + kk, h),
                  acc[t]);
            }
          }
        }
      }
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint64_t out_stride = (uint64_t)heads * (kv_width + rot);
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
  float inv_freq[4] = {};
  if (block == 0 && has_rope != 0 && s_col < rot) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      inv_freq[k] = powf(rope_theta,
                         -2.0f * static_cast<float>((s_col >> 1) + k) /
                             static_cast<float>(rot));
    }
  }
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + hy4_isa::wmma_row(h, e)] =
          acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if (token < n) {
      const float* sp = stage + s_token * kStagePitch + s_col;
      const float4 lo = *reinterpret_cast<const float4*>(sp);
      const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
      const uint64_t out_base =
          (uint64_t)token * out_stride + (uint64_t)z * (kv_width + rot);
      *reinterpret_cast<half8*>(out + out_base + block * kSmallRows + s_col) =
          half8{(_Float16)finite_or_zero(lo.x), (_Float16)finite_or_zero(lo.y),
                (_Float16)finite_or_zero(lo.z), (_Float16)finite_or_zero(lo.w),
                (_Float16)finite_or_zero(hi.x), (_Float16)finite_or_zero(hi.y),
                (_Float16)finite_or_zero(hi.z), (_Float16)finite_or_zero(hi.w)};
      if (block == 0 && s_col < rot) {
        const float* pe =
            q_pe + ((uint64_t)token * heads + z) * q_pe_stride + s_col;
        const float4 p0 = *reinterpret_cast<const float4*>(pe);
        const float4 p1 = *reinterpret_cast<const float4*>(pe + 4);
        float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
        if (has_rope != 0) {
          const float pos_f = static_cast<float>(
              rope_pos != nullptr ? rope_pos[token] : (rope_pos0 + token));
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float theta = pos_f * inv_freq[k];
            const float c = cosf(theta);
            const float s = sinf(theta);
            const float x0 = v[2 * k];
            const float x1 = v[2 * k + 1];
            v[2 * k] = x0 * c - x1 * s;
            v[2 * k + 1] = x0 * s + x1 * c;
          }
        }
        *reinterpret_cast<half8*>(out + out_base + kv_width + s_col) = half8{
            (_Float16)finite_or_zero(v[0]), (_Float16)finite_or_zero(v[1]),
            (_Float16)finite_or_zero(v[2]), (_Float16)finite_or_zero(v[3]),
            (_Float16)finite_or_zero(v[4]), (_Float16)finite_or_zero(v[5]),
            (_Float16)finite_or_zero(v[6]), (_Float16)finite_or_zero(v[7])};
      }
    }
  }
}

/* Coalesced WMMA per-head value projection: attn_heads [n, heads, kv_width]
 * (FP32) * wv_b [heads, v_head_dim, kv_width] (Q8_0) -> out [n, heads,
 * v_head_dim] (FP16), streaming kv_width in 128-element (4 Q8_0 block) chunks
 * and staging 64-col tiles through LDS into 16-byte half8 stores. */
template<int kTiles>
__global__ __launch_bounds__(kSmallThreads) void wv_b_f16_kernel(
    const float* __restrict__ attn, const uint8_t* __restrict__ wv_b,
    _Float16* __restrict__ out, uint32_t n, uint32_t heads, uint32_t kv_width,
    uint32_t v_head_dim) {
  using Lane = Q8AbsLane<4>;  // 128 K-elements = 2 stages of 64 per chunk
  constexpr int kTok = 16 * kTiles;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t bg = blockIdx.y;
  const uint32_t z = bg % heads;
  const uint32_t block = bg / heads;
  const uint32_t t0 = blockIdx.x * kTok;
  const uint32_t rem = n > t0 ? n - t0 : 0u;
  const uint32_t rows16 = (rem + 15u) / 16u;
  int live = __builtin_amdgcn_readfirstlane(
      (int)(rows16 < kTiles ? rows16 : kTiles));
  asm volatile("" : "+s"(live));

  const uint32_t row = min(block * (uint32_t)kSmallRows + wave * 16u + lane % 16,
                           v_head_dim - 1u);
  const uint64_t row_bytes = (uint64_t)(kv_width / 32u) * 34ull;
  const uint8_t* wr =
      wv_b + ((uint64_t)z * v_head_dim + row) * row_bytes;

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const uint64_t x_stride = (uint64_t)heads * kv_width;
  const float* xbase = attn + (uint64_t)z * kv_width + 8u * sh;
  const float* xp[kTiles];
#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    const uint32_t tok = min(t0 + 16u * (uint32_t)c + r0, n - 1u);
    xp[c] = xbase + (uint64_t)tok * x_stride;
  }
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  float4 next_a[kTiles], next_b[kTiles];
  const auto fetch_x = [&](uint32_t k0) {
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      const float* xp_k = xp[c] + k0;
      next_a[c] = *reinterpret_cast<const float4*>(xp_k);
      next_b[c] = *reinterpret_cast<const float4*>(xp_k + 4);
    }
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      *reinterpret_cast<half8*>(as + c * 16 * kPitch) = half8{
          (_Float16)next_a[c].x, (_Float16)next_a[c].y, (_Float16)next_a[c].z,
          (_Float16)next_a[c].w, (_Float16)next_b[c].x, (_Float16)next_b[c].y,
          (_Float16)next_b[c].z, (_Float16)next_b[c].w};
    }
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  const uint32_t chunks = kv_width / 128u;
  Lane w_next = Lane::load(wr, h);
  fetch_x(0u);
  int g = 0;
  for (uint32_t ch = 0; ch < chunks; ++ch) {
    const Lane q = w_next;
    if (ch + 1u < chunks) {
      w_next = Lane::load(wr + (uint64_t)(ch + 1u) * Lane::kRowBytes, h);
    }
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint32_t k0 = ch * 128u + (uint32_t)s * 64u;
      store_x(g);
      lds_barrier();
      if (k0 + 64u < kv_width) {
        fetch_x(k0 + 64u);
      }
      const _Float16* cur = act + (g & 1) * kTok * kPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = s * 2 + jj;
        const uint32_t affine = Lane::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          Lane::decode8(q, j, e, affine, words);
          const hy4_isa::wmma_f16_frag b = wei_frag(words);
          const int kk = jj * 32 + e * 16;
          if (live > 0) {
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
              if (t < live) {
                acc[t] = hy4_isa::wmma_f16(
                    b, act_frag(cur + (t * 16 + lane % 16) * kPitch + kk, h),
                    acc[t]);
              }
            }
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid_cols =
      min((uint32_t)kSmallRows, v_head_dim - block * (uint32_t)kSmallRows);
  const uint64_t out_stride = (uint64_t)heads * v_head_dim;
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + hy4_isa::wmma_row(h, e)] =
          acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if (token < n && s_col < valid_cols) {
      const float* sp = stage + s_token * kStagePitch + s_col;
      const float4 lo = *reinterpret_cast<const float4*>(sp);
      const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
      const uint64_t out_base =
          (uint64_t)token * out_stride + (uint64_t)z * v_head_dim;
      *reinterpret_cast<half8*>(out + out_base + block * kSmallRows + s_col) =
          half8{(_Float16)finite_or_zero(lo.x), (_Float16)finite_or_zero(lo.y),
                (_Float16)finite_or_zero(lo.z), (_Float16)finite_or_zero(lo.w),
                (_Float16)finite_or_zero(hi.x), (_Float16)finite_or_zero(hi.y),
                (_Float16)finite_or_zero(hi.z), (_Float16)finite_or_zero(hi.w)};
    }
  }
}

template<int kBlocks>
int absorb_q_launch(const float* q_nope, const float* q_pe,
                    uint32_t q_nope_stride, uint32_t q_pe_stride,
                    const uint8_t* wk_b, _Float16* out_f16, uint32_t n_tokens,
                    uint32_t heads, uint32_t kv_width, uint32_t rot,
                    const uint32_t* rope_pos, uint32_t rope_pos0, int has_rope,
                    float rope_theta, hipStream_t stream) {
  const uint32_t row_blocks = (kv_width / kSmallRows) * heads;
  if (n_tokens <= 16) {
    absorb_q_f16_kernel<1, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_pos0, has_rope, rope_theta);
  } else if (n_tokens <= 32) {
    absorb_q_f16_kernel<2, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_pos0, has_rope, rope_theta);
  } else if (n_tokens <= 48) {
    absorb_q_f16_kernel<3, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_pos0, has_rope, rope_theta);
  } else if (n_tokens <= 64) {
    absorb_q_f16_kernel<2, kBlocks>
        <<<dim3(2u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_pos0, has_rope, rope_theta);
  } else {
    const uint32_t x_blocks = (n_tokens + 63u) / 64u;
    absorb_q_f16_kernel<4, kBlocks>
        <<<dim3(x_blocks, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_pos0, has_rope, rope_theta);
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

}  // namespace

extern "C" {

int hy4_f16_absorb_q_f16(const float* q_nope, const float* q_pe,
                         const void* wk_b, uint32_t n_tokens, uint32_t heads,
                         uint32_t nope, uint32_t kv_width, uint32_t rot,
                         void* out_f16, hipStream_t stream) {
  if (q_nope == nullptr || q_pe == nullptr || wk_b == nullptr ||
      out_f16 == nullptr || (nope != 128 && nope != 192) || kv_width == 0 ||
      kv_width % kSmallRows != 0 || rot == 0 || rot > 64 || rot % 8 != 0 ||
      n_tokens == 0 || heads == 0) {
    return 1;
  }
  const auto* w = static_cast<const uint8_t*>(wk_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  if (nope == 128) {
    return absorb_q_launch<4>(q_nope, q_pe, nope, rot, w, dst, n_tokens, heads,
                              kv_width, rot, nullptr, 0u, 0, 0.0f, stream);
  }
  return absorb_q_launch<6>(q_nope, q_pe, nope, rot, w, dst, n_tokens, heads,
                            kv_width, rot, nullptr, 0u, 0, 0.0f, stream);
}

int hy4_f16_absorb_q_packed_f16(const float* q_packed, const void* wk_b,
                                uint32_t n_tokens, uint32_t heads,
                                uint32_t nope, uint32_t kv_width, uint32_t rot,
                                const uint32_t* rope_pos, float rope_theta,
                                void* out_f16, hipStream_t stream) {
  if (q_packed == nullptr || wk_b == nullptr || rope_pos == nullptr ||
      out_f16 == nullptr || (nope != 128 && nope != 192) || kv_width == 0 ||
      kv_width % kSmallRows != 0 || rot == 0 || rot > 64 || rot % 8 != 0 ||
      n_tokens == 0 || heads == 0) {
    return 1;
  }
  const uint32_t q_stride = nope + rot;
  const auto* w = static_cast<const uint8_t*>(wk_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  if (nope == 128) {
    return absorb_q_launch<4>(q_packed, q_packed + nope, q_stride, q_stride, w,
                              dst, n_tokens, heads, kv_width, rot, rope_pos, 0u,
                              1, rope_theta, stream);
  }
  return absorb_q_launch<6>(q_packed, q_packed + nope, q_stride, q_stride, w,
                            dst, n_tokens, heads, kv_width, rot, rope_pos, 0u,
                            1, rope_theta, stream);
}

int hy4_f16_absorb_q_packed_pos0_f16(const float* q_packed, const void* wk_b,
                                     uint32_t n_tokens, uint32_t heads,
                                     uint32_t nope, uint32_t kv_width,
                                     uint32_t rot, uint32_t pos0,
                                     float rope_theta, void* out_f16,
                                     hipStream_t stream) {
  if (q_packed == nullptr || wk_b == nullptr || out_f16 == nullptr ||
      (nope != 128 && nope != 192) || kv_width == 0 ||
      kv_width % kSmallRows != 0 || rot == 0 || rot > 64 || rot % 8 != 0 ||
      n_tokens == 0 || heads == 0) {
    return 1;
  }
  const uint32_t q_stride = nope + rot;
  const auto* w = static_cast<const uint8_t*>(wk_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  if (nope == 128) {
    return absorb_q_launch<4>(q_packed, q_packed + nope, q_stride, q_stride, w,
                              dst, n_tokens, heads, kv_width, rot, nullptr,
                              pos0, 1, rope_theta, stream);
  }
  return absorb_q_launch<6>(q_packed, q_packed + nope, q_stride, q_stride, w,
                            dst, n_tokens, heads, kv_width, rot, nullptr, pos0,
                            1, rope_theta, stream);
}

int hy4_f16_wv_b_f16(const float* attn, const void* wv_b, uint32_t n_tokens,
                     uint32_t heads, uint32_t kv_width, uint32_t v_head_dim,
                     void* out_f16, hipStream_t stream) {
  if (attn == nullptr || wv_b == nullptr || out_f16 == nullptr ||
      n_tokens == 0 || heads == 0 || kv_width == 0 || kv_width % 128 != 0 ||
      v_head_dim == 0 || v_head_dim % 16 != 0) {
    return 1;
  }
  const auto* w = static_cast<const uint8_t*>(wv_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  const uint32_t blocks_per_head = (v_head_dim + kSmallRows - 1u) / kSmallRows;
  const uint32_t row_blocks = blocks_per_head * heads;
  if (n_tokens <= 16u) {
    wv_b_f16_kernel<1><<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
        attn, w, dst, n_tokens, heads, kv_width, v_head_dim);
  } else if (n_tokens <= 32u) {
    wv_b_f16_kernel<2><<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
        attn, w, dst, n_tokens, heads, kv_width, v_head_dim);
  } else if (n_tokens <= 48u) {
    wv_b_f16_kernel<3><<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
        attn, w, dst, n_tokens, heads, kv_width, v_head_dim);
  } else if (n_tokens <= 64u) {
    wv_b_f16_kernel<2><<<dim3(2u, row_blocks), kSmallThreads, 0, stream>>>(
        attn, w, dst, n_tokens, heads, kv_width, v_head_dim);
  } else {
    const uint32_t x_blocks = (n_tokens + 63u) / 64u;
    wv_b_f16_kernel<4><<<dim3(x_blocks, row_blocks), kSmallThreads, 0, stream>>>(
        attn, w, dst, n_tokens, heads, kv_width, v_head_dim);
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

}  // extern "C"
