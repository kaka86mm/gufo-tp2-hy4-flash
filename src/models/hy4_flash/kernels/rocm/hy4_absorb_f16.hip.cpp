// Compiled without -ffast-math so fused RoPE powf/cosf/sinf match
// rope_pairs_kernel and kv_store_f16_kernel (hy4_layer.hip.cpp) bit-for-bit,
// while preserving no-real-true16 on WMMA FP16 query absorption.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

#include <hip/hip_runtime.h>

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

/* Lane L's word from lane L ^ 16. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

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
    const uint32_t* __restrict__ rope_pos, float rope_theta) {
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
#pragma unroll
        for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
        const half16 b = __builtin_bit_cast(half16, words);
        const int kk = jj * 32 + e * 16;
        if (live > 0) {
#pragma unroll
          for (int t = 0; t < kTiles; ++t) {
            const uint4 own = *reinterpret_cast<const uint4*>(
                cur + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
            uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
            acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                b, __builtin_bit_cast(half16, v), acc[t]);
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
  if (block == 0 && rope_pos != nullptr && s_col < rot) {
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
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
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
        if (rope_pos != nullptr) {
          const float pos_f = static_cast<float>(rope_pos[token]);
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

template<int kBlocks>
int absorb_q_launch(const float* q_nope, const float* q_pe,
                    uint32_t q_nope_stride, uint32_t q_pe_stride,
                    const uint8_t* wk_b, _Float16* out_f16, uint32_t n_tokens,
                    uint32_t heads, uint32_t kv_width, uint32_t rot,
                    const uint32_t* rope_pos, float rope_theta,
                    hipStream_t stream) {
  const uint32_t row_blocks = (kv_width / kSmallRows) * heads;
  if (n_tokens <= 16) {
    absorb_q_f16_kernel<1, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_theta);
  } else if (n_tokens <= 32) {
    absorb_q_f16_kernel<2, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_theta);
  } else if (n_tokens <= 48) {
    absorb_q_f16_kernel<3, kBlocks>
        <<<dim3(1u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_theta);
  } else {
    absorb_q_f16_kernel<2, kBlocks>
        <<<dim3(2u, row_blocks), kSmallThreads, 0, stream>>>(
            q_nope, q_pe, q_nope_stride, q_pe_stride, wk_b, out_f16, n_tokens,
            heads, kv_width, rot, rope_pos, rope_theta);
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
      n_tokens == 0 || n_tokens > 64 || heads == 0) {
    return 1;
  }
  const auto* w = static_cast<const uint8_t*>(wk_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  if (nope == 128) {
    return absorb_q_launch<4>(q_nope, q_pe, nope, rot, w, dst, n_tokens, heads,
                              kv_width, rot, nullptr, 0.0f, stream);
  }
  return absorb_q_launch<6>(q_nope, q_pe, nope, rot, w, dst, n_tokens, heads,
                            kv_width, rot, nullptr, 0.0f, stream);
}

int hy4_f16_absorb_q_packed_f16(const float* q_packed, const void* wk_b,
                                uint32_t n_tokens, uint32_t heads,
                                uint32_t nope, uint32_t kv_width, uint32_t rot,
                                const uint32_t* rope_pos, float rope_theta,
                                void* out_f16, hipStream_t stream) {
  if (q_packed == nullptr || wk_b == nullptr || rope_pos == nullptr ||
      out_f16 == nullptr || (nope != 128 && nope != 192) || kv_width == 0 ||
      kv_width % kSmallRows != 0 || rot == 0 || rot > 64 || rot % 8 != 0 ||
      n_tokens == 0 || n_tokens > 64 || heads == 0) {
    return 1;
  }
  const uint32_t q_stride = nope + rot;
  const auto* w = static_cast<const uint8_t*>(wk_b);
  auto* dst = static_cast<_Float16*>(out_f16);
  if (nope == 128) {
    return absorb_q_launch<4>(q_packed, q_packed + nope, q_stride, q_stride, w,
                              dst, n_tokens, heads, kv_width, rot, rope_pos,
                              rope_theta, stream);
  }
  return absorb_q_launch<6>(q_packed, q_packed + nope, q_stride, q_stride, w,
                            dst, n_tokens, heads, kv_width, rot, rope_pos,
                            rope_theta, stream);
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

}  // extern "C"
