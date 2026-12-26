#include <atomic>
#include <mutex>
#include <type_traits>

// LLVM generates gfx11 code with real-true16 by default and moves f16 values
// through register halves, which slows these kernels (DS41 measured 2.5-13%).
// The attribute covers every function defined from here on; the HIP math
// wrappers are included before this line and would not inline into it, so
// these kernels call the builtins directly.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

/* Batched Q4_K, Q6_K and Q8_0 projections on the FP16 matrix cores, dense and
 * routed. Adapted from the DeepSeek V4.1 Flash extension's dense FP16 kernel
 * (ds41_dense_f16.hip.cpp, MIT). The activations are rounded to FP16 as they
 * are staged (11-bit mantissa, against the 8-bit block quantization of MMQ's
 * Q8_1 inputs), or arrive as FP16, and each weight decodes to FP16 as
 * (d sc) q - dmin m (Q6_K: (d sc) (q - 32), Q8_0: d q), so the K loop has no
 * per-block scale arithmetic beside the matrix-core products; the products
 * accumulate in FP32.
 *
 * Each wave holds 16 weight rows as the B operand (lane = weight row) against
 * up to eight 16-token tiles. A K16 step covers two 8-value groups of a
 * 32-value sub-block; each half-wave loads and decodes one of them (half h:
 * group 2 e + h of step e) and takes the other from the opposite half with
 * permlanex16, so half 1 holds every step with its groups swapped and reads
 * its activation fragment swapped to match. */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool f16_file_exists(const char* path) {
  if (std::FILE* f = std::fopen(path, "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

inline bool step31_flag(const char* env_name, const char* path) {
  if (const char* v = std::getenv(env_name)) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return true;
  }
  return f16_file_exists(path);
}

inline bool step41_disabled() {
  return step31_flag("HY4_NO_STEP41", "/tmp/hy4-no-step41");
}

inline bool step41_f16_swizzle_enabled() {
  return !step41_disabled() &&
         !step31_flag("HY4_NO_STEP41_F16_SWIZZLE",
                      "/tmp/hy4-no-step41-f16-swizzle");
}

inline bool step41_head_screen_enabled() {
  return !step41_disabled() &&
         !step31_flag("HY4_NO_STEP41_HEAD_SCREEN",
                      "/tmp/hy4-no-step41-head-screen");
}

enum {
  HY4_TYPE_F32 = 0,
  HY4_TYPE_F16 = 1,
  HY4_TYPE_Q8_0 = 8,
  HY4_TYPE_Q4_K = 12,
  HY4_TYPE_Q6_K = 14,
  HY4_TYPE_BF16 = 30,
};
#define HY4_F16_X_HALF 1u
#define HY4_F16_OUT_HALF 2u

#ifndef HY4_STEP37_DFLY21_OPS_DECLARED
#define HY4_STEP37_DFLY21_OPS_DECLARED
struct Hy4Dfly21BaseMap {
  std::uint32_t row[16];
};
#endif

namespace {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 512;  // 16 waves
constexpr int kStageK = 64;    // activation values per LDS stage
constexpr int kPitch =
    kStageK + 8;  // halves; token rows land on distinct banks
constexpr uint32_t kHalfMagic = 0x64646464u;

/* Step 41C: 64-value activation rows in unpadded XOR-swizzled LDS. Each row
 * holds eight 8-half chunks; chunk c of row r lands at chunk c ^ (r & 7), so
 * the 8-half (16-byte) loads of the WMMA fragment are bank-conflict free and
 * a fragment reads its own and the opposite half's chunk directly instead of
 * exchanging four words with permlanex16. */
template <bool kSwizzle>
__device__ __forceinline__ uint32_t act_at(uint32_t row, uint32_t col) {
  if constexpr (kSwizzle) {
    return row * 64u + (((col >> 3u) ^ (row & 7u)) << 3u) + (col & 7u);
  } else {
    return row * static_cast<uint32_t>(kPitch) + col;
  }
}

__device__ __forceinline__ uint32_t scale_byte(const u32x4& head, int i) {
  const uint32_t word = i < 4   ? head.y
                        : i < 8 ? head.z
                                : head.w;  // scales start at byte 4
  return (word >> (8 * (i % 4))) & 0xffu;
}

/* (scale, bias) of K-quant sub-block j as a half2: weight = scale q - bias. */
__device__ __forceinline__ uint32_t k_affine(const u32x4& head, int j) {
  uint32_t sc, mn;
  if (j < 4) {
    sc = scale_byte(head, j) & 63;
    mn = scale_byte(head, j + 4) & 63;
  } else {
    sc =
        (scale_byte(head, j + 4) & 0xf) | ((scale_byte(head, j - 4) >> 6) << 4);
    mn = (scale_byte(head, j + 4) >> 4) | ((scale_byte(head, j) >> 6) << 4);
  }
  const float d = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x & 0xffffu)));
  const float dmin = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x >> 16)));
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(d * static_cast<float>(sc)),
                        static_cast<_Float16>(-dmin * static_cast<float>(mn))});
}

/* Eight unsigned values (one byte each, < 1024) as four half2 1024 + v. */
__device__ __forceinline__ void magic8(uint32_t b0, uint32_t b1, uint32_t* p) {
  p[0] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u);
  p[1] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u);
  p[2] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u);
  p[3] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u);
}

/* Q4_K (144 bytes: d, dmin, scales[12], qs[128]). A half-wave keeps the
 * header and, for value offsets 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7
 * of each sub-block pair, the nibble bytes (low nibble: sub-block 2 p, high:
 * 2 p + 1). */
struct Q4Lane {
  u32x4 head;
  uint2 qs[4][2];  // [pair][part]
};

struct Q4K {
  static constexpr int kBlockBytes = 144;
  static constexpr bool kWide = false;
  static constexpr bool kHalfBlock = false;
  using Lane = Q4Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
    q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[pair][part] = *reinterpret_cast<const uint2*>(b + 16 + 32 * pair +
                                                           16 * part + 8 * h);
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return k_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.qs[j / 2][part];
    const uint32_t b0 = (low.x >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const uint32_t b1 = (low.y >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
  }
};

/* Q6_K (210 bytes: ql[128], qh[64], scales[16], d). For value offsets
 * 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7 of each 32-value sub-block
 * j = 4 n + g: the ql bytes of both ql vectors of half n (low nibbles for
 * g < 2, high for g >= 2) and the qh bytes of half n (bits 2 g), with the
 * 16 signed scales and d. Blocks are 210 bytes, so these loads are only
 * 2-byte aligned. */
struct Q6Lane {
  uint2 ql[2][2][2];  // [n][g & 1][part]
  uint2 qh[2][2];     // [n][part]
  u32x4 sc;
  uint32_t d;
};

struct Q6K {
  static constexpr int kBlockBytes = 210;
  static constexpr bool kWide = true;
  static constexpr bool kHalfBlock = false;
  using Lane = Q6Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
          q.ql[n][a][part] = *reinterpret_cast<const uint2*>(
              b + 64 * n + 32 * a + 16 * part + 8 * h);
        q.qh[n][part] = *reinterpret_cast<const uint2*>(b + 128 + 32 * n +
                                                        16 * part + 8 * h);
      }
    q.sc = *reinterpret_cast<const u32x4*>(b + 192);
    q.d = *reinterpret_cast<const uint16_t*>(b + 208);
    return q;
  }
  /* The scales of parts 0 and 1 of sub-block j (scales 8 n + 2 g and the
   * next one) as a half2. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const int i = 8 * (j >> 2) + 2 * (j & 3);
    const uint32_t word = q.sc[i / 4] >> (8 * (i % 4));
    const float d = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(q.d)));
    return __builtin_bit_cast(
        uint32_t,
        half2_t{
            static_cast<_Float16>(
                d * static_cast<float>(static_cast<int8_t>(word & 0xffu))),
            static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(
                                          (word >> 8) & 0xffu)))});
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const int n = j >> 2, g = j & 3;
    const uint2 low = q.ql[n][g & 1][part];
    const uint2 high = q.qh[n][part];
    const int shift = 4 * (g >> 1);
    const uint32_t b0 = ((low.x >> shift) & 0x0f0f0f0fu) |
                        (((high.x >> (2 * g)) & 0x03030303u) << 4);
    const uint32_t b1 = ((low.y >> shift) & 0x0f0f0f0fu) |
                        (((high.y >> (2 * g)) & 0x03030303u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const _Float16 sc = part ? s.y : s.x;
    const half2_t scale = {sc, sc};
    /* 1024 + q - 1056 = q - 32, exact in FP16. */
    const half2_t magic = {static_cast<_Float16>(-1056.0f),
                           static_cast<_Float16>(-1056.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

/* Eight Q8_0 blocks (d, qs[32]) as one 256-value block: sub-block j is
 * Q8_0 block j. A half-wave keeps the value bytes 8 h .. 8 h + 7 and
 * 16 + 8 h .. 16 + 8 h + 7 of each, and the eight scales two per word.
 * Blocks are 34 bytes, so these loads are only 2-byte aligned. */
struct Q8Lane {
  uint2 qs[8][2];  // [j][part]
  uint32_t d[4];
};

struct Q8 {
  static constexpr int kBlockBytes = 8 * 34;
  static constexpr bool kWide = true;
  static constexpr bool kHalfBlock = false;
  using Lane = Q8Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  /* d of sub-block j in both halves. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const uint32_t d = (q.d[j / 2] >> (16 * (j % 2))) & 0xffffu;
    return d | d << 16;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    /* Flipping the sign bit maps q to q + 128 in 0 .. 255; 1024 + q + 128 -
     * 1152 = q, exact in FP16. */
    const uint32_t b0 = q.qs[j][part].x ^ 0x80808080u,
                   b1 = q.qs[j][part].y ^ 0x80808080u;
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

/* Step 41C half-block Q8_0 loader: four Q8_0 blocks (128 values) per lane,
 * loaded for stages 0-1 (blocks 0..3) and again at stage 2 for stages 2-3
 * (blocks 4..7). The decode and affine math are bit-identical to Q8; only the
 * live weight VGPR footprint halves (~20 -> ~10). `j` is the global sub-block
 * index 0..7, mapped to local block j & 3. */
struct Q8HalfLane {
  uint2 qs[4][2];  // [j & 3][part]
  uint32_t d[2];
};

struct Q8Half {
  static constexpr int kBlockBytes = 8 * 34;
  static constexpr bool kWide = true;
  static constexpr bool kHalfBlock = true;
  using Lane = Q8HalfLane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const int jl = j & 3;
    const uint32_t d = (q.d[jl / 2] >> (16 * (jl % 2))) & 0xffffu;
    return d | d << 16;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const int jl = j & 3;
    const uint32_t b0 = q.qs[jl][part].x ^ 0x80808080u,
                   b1 = q.qs[jl][part].y ^ 0x80808080u;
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

/* Lane L's word from lane L ^ 16. With fetch-inactive and bound-control set
 * the instruction does not keep its destination's old value (every lane is
 * active here), so the compiler copies no register for it. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

/* A barrier that waits only for LDS traffic: __syncthreads also waits for
 * every outstanding global load, which would wait for the weight and
 * activation prefetches at once. */
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

/* The shared K loop: rows of `wr` (this lane's weight row) against `kTiles`
 * 16-token tiles of activations staged through LDS. Thread `tid` stages
 * kPer values of token row `st` at offset kPer sh of each stage from xs
 * (null: the row is past the batch and stays unstaged). */
template<typename F, int kTiles, typename X, int kBlockThreads = kThreads,
         bool kLazyWeight = false, bool kStep41 = false>
struct KLoop {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  static constexpr int kTok = 16 * kTiles;
  static constexpr int kPer = kStageK * kTok / kBlockThreads;
  static constexpr int kVec = kPer * sizeof(X) / 16;  // 16-byte loads per stage
  static constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  static_assert(kBlockThreads >= kTok && kBlockThreads % kTok == 0 &&
                kPer >= 8 && kPer % 8 == 0 && (kPer * sizeof(X)) % 16 == 0);
  /* Wide formats hold more weight bytes per lane, and wide activation vectors
   * (kVec >= 4) otherwise inflate the prefetch ring to 64 VGPRs: cap ring so
   * kAhead=4/2 stays intact when kVec=2 while kVec>=4 shrinks cleanly. */
  static constexpr int kMaxAhead = F::kWide ? 2 : 4;
  static constexpr int kRingCap = F::kWide ? 4 : 8;
  static constexpr int kAheadRaw = kRingCap / kVec;
  static constexpr int kAhead =
      (kAheadRaw >= 4 && kMaxAhead >= 4) ? 4 : (kAheadRaw >= 2 ? 2 : 1);

  static __device__ __forceinline__ void run(_Float16* act, const uint8_t* wr,
                                             const X* xs, uint32_t k, int live,
                                             float8 (&acc)[kTiles]) {
    const int tid = threadIdx.x, lane = tid % 32, h = lane / 16;
    const uint32_t st = tid % kTok, sh = tid / kTok;
    u32x4 ring[kAhead][kVec];
    const auto fetch = [&](u32x4(&slot)[kVec], uint32_t k0) {
      if (xs) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          slot[c] = reinterpret_cast<const u32x4*>(xs + k0)[c];
      }
    };
    int g = 0;
    const auto store = [&](const u32x4(&slot)[kVec]) {
      if (xs) {
        _Float16* base = act + (g & 1) * kTok * kActPitch;
#pragma unroll
        for (int c = 0; c < kPer / 8; ++c) {
          _Float16* as =
              base + act_at<kStep41>(st, static_cast<uint32_t>(kPer * sh + 8 * c));
          if constexpr (sizeof(X) == 2) {
            *reinterpret_cast<u32x4*>(as) = slot[c];
          } else {
            const float4 a = __builtin_bit_cast(float4, slot[2 * c]),
                         b = __builtin_bit_cast(float4, slot[2 * c + 1]);
            *reinterpret_cast<half8*>(as) = half8{
                (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
                (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
          }
        }
      }
    };

    const uint32_t blocks = k / 256;
    typename FH::Lane next{};
    if constexpr (!FH::kHalfBlock && !kLazyWeight)
      next = FH::load(wr, h);
#pragma unroll
    for (int a = 0; a < kAhead; ++a)
      if (a * kStageK < k)
        fetch(ring[a], a * kStageK);
    for (uint32_t sb = 0; sb < blocks; ++sb) {
      typename FH::Lane q{};
      if constexpr (!FH::kHalfBlock) {
        if constexpr (kLazyWeight) {
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
        } else {
          q = next;
          if (sb + 1 < blocks)
            next = FH::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h);
        }
      }
#pragma unroll
      for (int stage = 0; stage < 4; ++stage) {
        if constexpr (FH::kHalfBlock) {
          if (stage == 0)
            q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
          else if (stage == 2)
            q = FH::load(wr + (uint64_t)sb * F::kBlockBytes + 4 * 34, h);
        }
        const uint32_t k0 = sb * 256 + stage * kStageK;
        store(ring[stage % kAhead]);
        /* Stage g stores into buffer g & 1 while stage g-1 still reads the
         * other one: one barrier per stage instead of two. */
        lds_barrier();
        if (k0 + kAhead * kStageK < k)
          fetch(ring[stage % kAhead], k0 + kAhead * kStageK);
        const _Float16* cur = act + (g & 1) * kTok * kActPitch;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = stage * 2 + jj;
          const uint32_t affine = FH::affine(q, j);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            uint32_t words[8];
            FH::decode8(q, j, e, affine, words);
#pragma unroll
            for (int i = 0; i < 4; ++i)
              words[4 + i] = other_half(words[i]);
            const half16 b = __builtin_bit_cast(half16, words);
            const int kk = jj * 32 + e * 16;
            /* Half h reads values 8 h .. 8 h + 7 of its token row and takes
             * the other eight from the opposite half. When kLazyWeight is on
             * for non-half-block formats (Q4K/Q6K in routed_f16_64_kernel),
             * keeping both `own` and `oth` live simultaneously pushes VGPRs
             * past 256; keep XOR-swizzled LDS but exchange `own` via
             * permlanex16 so those specializations stay spill-free. */
            const auto frag = [&](int t) {
              constexpr bool kWholeFrag =
                  kStep41 && (!kLazyWeight || FH::kHalfBlock);
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              if constexpr (kWholeFrag) {
                const uint4 own = *reinterpret_cast<const uint4*>(
                    cur + act_at<true>(a_row,
                                       static_cast<uint32_t>(kk + 8 * h)));
                const uint4 oth = *reinterpret_cast<const uint4*>(
                    cur + act_at<true>(
                              a_row, static_cast<uint32_t>(kk + 8 * (1 - h))));
                const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                       oth.x, oth.y, oth.z, oth.w};
                return __builtin_bit_cast(half16, v);
              } else {
                const uint4 own = *reinterpret_cast<const uint4*>(
                    cur + act_at<kStep41>(a_row,
                                          static_cast<uint32_t>(kk + 8 * h)));
                uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
                  v[4 + i] = other_half(v[i]);
                return __builtin_bit_cast(half16, v);
              }
            };
#pragma unroll
            for (int t = 0; t < kTiles; ++t)
              if (t < live)
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                    acc[t]);
          }
        }
        ++g;
      }
    }
  }
};

/* ---- Dense: a workgroup takes 256 weight rows and 128 tokens. ---- */

constexpr int kRows = 256;
constexpr int kTile = 128;

template<typename Y>
__device__ __forceinline__ void store_dense_vec(
    Y* o, const float* stage_ptr, const float* gate_ptr, int gate_mode) {
  const float4 lo = *reinterpret_cast<const float4*>(stage_ptr);
  const float4 hi = *reinterpret_cast<const float4*>(stage_ptr + 4);
  float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  if (gate_ptr) {
    const float4 g0 = *reinterpret_cast<const float4*>(gate_ptr);
    const float4 g1 = *reinterpret_cast<const float4*>(gate_ptr + 4);
    const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (gate_mode == 3)
        v[i] += g[i];
      else if (gate_mode == 2)
        v[i] = g[i] / (1.0f + __builtin_expf(-v[i]));
      else
        v[i] *= 1.0f / (1.0f + __builtin_expf(-g[i]));
    }
  }
  if constexpr (sizeof(Y) == 4) {
    *reinterpret_cast<float4*>(o) =
        float4{finite_or_zero(v[0]), finite_or_zero(v[1]),
               finite_or_zero(v[2]), finite_or_zero(v[3])};
    *reinterpret_cast<float4*>(o + 4) =
        float4{finite_or_zero(v[4]), finite_or_zero(v[5]),
               finite_or_zero(v[6]), finite_or_zero(v[7])};
  } else {
    half8 hv;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      hv[i] = (_Float16)finite_or_zero(v[i]);
    *reinterpret_cast<half8*>(o) = hv;
  }
}

/* out[t, z m + r] = sum_c W_z[r, c] x[t, z k + c] for group z; x rows are
 * groups * k values of X, out rows groups * m of Y. Row blocks past the first
 * matrix's row blocks take a second [m2][k] matrix w2 of one group on the same
 * rows of x, into out2. Rows past m (m a multiple of 16) are computed from the
 * last row and not stored, and rows past both take a third [m3][k] matrix w3
 * into out3. With `gate` (FP32, the layout of out), `gate_mode` 0/1 writes
 * out *= sigmoid(gate) while `gate_mode == 2` writes gate * sigmoid(out). */
template<typename F, bool kFull, typename X, typename Y, bool kStep41 = false>
__global__ __launch_bounds__(kThreads) void dense_f16_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups, uint32_t tile0,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    const uint8_t* __restrict__ w3, Y* __restrict__ out3, uint32_t m3,
    uint32_t row_blocks, uint32_t tiles, uint32_t chunk_rows,
    uint32_t chunk_tiles, const float* __restrict__ gate, int gate_mode) {
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActHalves = 2 * kTile * kActPitch;
  constexpr int kEpiHalves = 16 * (kRows + 4) * 2;
  __shared__ __attribute__((aligned(16))) _Float16
      act[kActHalves > kEpiHalves ? kActHalves : kEpiHalves];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  /* Workgroups run in index order: chunks of chunk_tiles token tiles, chunks
   * of chunk_rows row blocks, tiles, row blocks, and the group fastest, so
   * that the workgroups in flight read and write neighbouring parts of the
   * same token rows. */
  const uint32_t z = blockIdx.x % groups;
  uint32_t index = blockIdx.x / groups;
  const uint32_t tile_chunk = index / (row_blocks * chunk_tiles);
  index -= tile_chunk * row_blocks * chunk_tiles;
  const uint32_t tiles_here =
      min(chunk_tiles, tiles - tile_chunk * chunk_tiles);
  const uint32_t row_chunk = index / (chunk_rows * tiles_here);
  index -= row_chunk * chunk_rows * tiles_here;
  const uint32_t rows_here =
      min(chunk_rows, row_blocks - row_chunk * chunk_rows);
  const uint32_t tile = tile_chunk * chunk_tiles + index / rows_here;
  uint32_t block = row_chunk * chunk_rows + index % rows_here;
  const uint32_t blocks1 = (m + kRows - 1) / kRows;
  if (block >= blocks1) {
    block -= blocks1;
    const uint32_t blocks2 = (m2 + kRows - 1) / kRows;
    if (m3 != 0u && block >= blocks2) {
      block -= blocks2;
      w = w3;
      out = out3;
      m = m3;
      gate = nullptr;
    } else {
      w = w2;
      out = out2;
      m = m2;
      gate = nullptr;
    }
  }
  const uint32_t row0 = block * kRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + ((uint64_t)z * m + row) * row_bytes;
  const uint32_t t0 = (tile0 + tile) * kTile;
  /* Live 16-token tiles; a runtime count even for full tiles, since a
   * constant one makes the compiler hoist every fragment load and spill. */
  const uint32_t rows16 = (n - t0 + 15) / 16;
  const int live = (int)(rows16 < 8 ? rows16 : 8);
  const uint64_t x_stride = (uint64_t)groups * k;
  using L = KLoop<F, 8, X, kThreads, false, kStep41>;
  const uint32_t st = tid % kTile, sh = tid / kTile;
  const X* xs = kFull || t0 + st < n
                    ? x + (t0 + st) * x_stride + (uint64_t)z * k + L::kPer * sh
                    : nullptr;

  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    acc[t] = float8{};
  L::run(act, wr, xs, k, live, acc);

  /* Accumulator element e of a lane is (row 2 e + lane / 16, token lane % 16).
   * Each 16-token tile goes through LDS, so that a token's 256 rows leave as
   * contiguous 16-byte stores rather than 2 floats per token per store. */
  float* stage = reinterpret_cast<float*>(act);  // [16 tokens][kRows + 4]
  constexpr int kStagePitch = kRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kRows, m - block * kRows);
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t s_token = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live)  // uniform; a runtime-bounded loop sent acc to scratch
      break;
    __syncthreads();  // the K loop's or the previous tile's reads are done
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if ((kFull || token < n) && s_col < valid) {
      const uint64_t at =
          token * out_stride + (uint64_t)z * m + block * kRows + s_col;
      store_dense_vec(out + at, stage + s_token * kStagePitch + s_col,
                      gate ? gate + at : nullptr, gate_mode);
    }
  }
}

/* High-occupancy small-batch dense kernel: 4 waves take 64 weight rows against
 * 16/32/64 tokens, 4x the workgroups and 2-4x smaller LDS/VGPR footprint. */
constexpr int kSmallThreads = 128;
constexpr int kSmallRows = 64;

template<typename F, int kTiles, typename X, typename Y, bool kStep41 = false>
__global__ __launch_bounds__(kSmallThreads) void dense_f16_small_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    const float* __restrict__ gate, int gate_mode,
    const uint8_t* __restrict__ w3, Y* __restrict__ out3, uint32_t m3) {
  constexpr int kTok = 16 * kTiles;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActHalves = 2 * kTok * kActPitch;
  constexpr int kEpiHalves = 16 * (kSmallRows + 4) * 2;
  __shared__ __attribute__((aligned(16))) _Float16
      act[kActHalves > kEpiHalves ? kActHalves : kEpiHalves];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t bg = blockIdx.y;
  const uint32_t z = bg % groups;
  uint32_t block = bg / groups;
  const uint32_t blocks1 = (m + kSmallRows - 1) / kSmallRows;
  if (block >= blocks1) {
    block -= blocks1;
    const uint32_t blocks2 = (m2 + kSmallRows - 1) / kSmallRows;
    if (m3 != 0u && block >= blocks2) {
      block -= blocks2;
      w = w3;
      out = out3;
      m = m3;
      gate = nullptr;
    } else {
      w = w2;
      out = out2;
      m = m2;
      gate = nullptr;
    }
  }
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + ((uint64_t)z * m + row) * row_bytes;
  const uint32_t t0 = blockIdx.x * kTok;
  const uint32_t rem = n > t0 ? n - t0 : 0u;
  const uint32_t rows16 = (rem + 15) / 16;
  const int live = (int)(rows16 < kTiles ? rows16 : kTiles);
  const uint64_t x_stride = (uint64_t)groups * k;
  using L = KLoop<F, kTiles, X, kSmallThreads, false, kStep41>;
  const uint32_t st = tid % kTok, sh = tid / kTok;
  const X* xs =
      t0 + st < n
          ? x + (t0 + st) * x_stride + (uint64_t)z * k + L::kPer * sh
          : nullptr;

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t)
    acc[t] = float8{};
  L::run(act, wr, xs, k, live, acc);

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live)
      break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if (token < n && s_col < valid) {
      const uint64_t at =
          token * out_stride + (uint64_t)z * m + block * kSmallRows + s_col;
      store_dense_vec(out + at, stage + s_token * kStagePitch + s_col,
                      gate ? gate + at : nullptr, gate_mode);
    }
  }
}

struct DenseArgs {
  const uint8_t* w;
  const void* x;
  void* out;
  uint32_t m, n, k, groups;
  const uint8_t* w2;
  void* out2;
  uint32_t m2;
  const float* gate = nullptr;
  int gate_mode = 0;
  const uint8_t* w3 = nullptr;
  void* out3 = nullptr;
  uint32_t m3 = 0;
};

struct DenseChunks {
  uint32_t rows, tiles;
};

/* gfx1151 reads its 32 MiB last-level cache about four times faster than
 * DRAM. A batch sweeps the weights once per token tile, so a matrix larger
 * than the cache is taken in row chunks that stay cached across the tiles,
 * each with the activations it rereads (DS41's measured rule). The order does
 * not change any result. */
DenseChunks dense_chunks(uint64_t block_bytes, uint64_t tile_bytes,
                         uint32_t blocks, uint32_t tiles) {
  constexpr uint64_t kCache = 32ull << 20, kRowChunk = 5ull << 20,
                     kTileChunk = 12ull << 20;
  const uint64_t weights = block_bytes * blocks;
  const auto fit = [](uint64_t budget, uint64_t unit, uint32_t count) {
    return (uint32_t)std::min<uint64_t>(count,
                                        std::max<uint64_t>(1, budget / unit));
  };
  if (weights <= kCache)
    return {blocks, 1};
  if (tile_bytes * tiles <= kCache / 4 && block_bytes * 8 <= kRowChunk)
    return {fit(kRowChunk, block_bytes, blocks), tiles};
  if (weights >= 2 * kCache)
    return {fit(kRowChunk, block_bytes, blocks),
            fit(kTileChunk, tile_bytes, tiles)};
  return {blocks, 1};
}

template<typename F, typename X, typename Y, bool kStep41 = false>
__global__ __launch_bounds__(kSmallThreads) void dense_f16_small3_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    const float* __restrict__ gate, int gate_mode,
    const uint8_t* __restrict__ w3, Y* __restrict__ out3, uint32_t m3) {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  constexpr int kTok = 48;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActHalves = 2 * kTok * kActPitch;
  constexpr int kEpiHalves = 16 * (kSmallRows + 4) * 2;
  __shared__ __attribute__((aligned(16))) _Float16
      act[kActHalves > kEpiHalves ? kActHalves : kEpiHalves];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t bg = blockIdx.x;
  const uint32_t z = bg % groups;
  uint32_t block = bg / groups;
  const uint32_t blocks1 = (m + kSmallRows - 1) / kSmallRows;
  if (block >= blocks1) {
    block -= blocks1;
    const uint32_t blocks2 = (m2 + kSmallRows - 1) / kSmallRows;
    if (m3 != 0u && block >= blocks2) {
      block -= blocks2;
      w = w3;
      out = out3;
      m = m3;
      gate = nullptr;
    } else {
      w = w2;
      out = out2;
      m = m2;
      gate = nullptr;
    }
  }
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + ((uint64_t)z * m + row) * row_bytes;
  const uint32_t rows16 = (n + 15) / 16;
  int live = (int)(rows16 < 3 ? rows16 : 3);
  asm volatile("" : "+s"(live));
  const uint64_t x_stride = (uint64_t)groups * k;
  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const X* xbase = x + (uint64_t)z * k + 8u * sh;
  const X* xp0 = xbase + (uint64_t)min(r0, n - 1u) * x_stride;
  const X* xp1 = xbase + (uint64_t)min(16u + r0, n - 1u) * x_stride;
  const X* xp2 = xbase + (uint64_t)min(32u + r0, n - 1u) * x_stride;
  _Float16* as0 = act + act_at<kStep41>(r0, 8u * sh);
  _Float16* as1 = act + kTok * kActPitch + act_at<kStep41>(r0, 8u * sh);

  constexpr int kAhead = (!F::kWide && sizeof(X) == 2) ? 2 : 1;
  constexpr int kSlotVecs = sizeof(X) == 2 ? 3 : 6;
  u32x4 ring[kAhead][kSlotVecs];
  const auto fetch = [&](u32x4 (&slot)[kSlotVecs], uint32_t k0) {
    const X* ptrs[3] = {xp0 + k0, xp1 + k0, xp2 + k0};
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const u32x4* xp = reinterpret_cast<const u32x4*>(ptrs[c]);
      if constexpr (sizeof(X) == 2) {
        slot[c] = xp[0];
      } else {
        slot[2 * c] = xp[0];
        slot[2 * c + 1] = xp[1];
      }
    }
  };
  int g = 0;
  const auto store = [&](const u32x4 (&slot)[kSlotVecs]) {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      _Float16* dst = as + c * 16 * kActPitch;
      if constexpr (sizeof(X) == 2) {
        *reinterpret_cast<u32x4*>(dst) = slot[c];
      } else {
        const float4 a = __builtin_bit_cast(float4, slot[2 * c]);
        const float4 b = __builtin_bit_cast(float4, slot[2 * c + 1]);
        *reinterpret_cast<half8*>(dst) = half8{
            (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
            (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
      }
    }
  };

  float8 acc[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) acc[t] = float8{};

  const uint32_t blocks = k / 256;
  typename FH::Lane next{};
  if constexpr (!FH::kHalfBlock) next = FH::load(wr, h);
#pragma unroll
  for (int a = 0; a < kAhead; ++a)
    if ((uint32_t)(a * kStageK) < k) fetch(ring[a], (uint32_t)(a * kStageK));
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename FH::Lane q{};
    if constexpr (!FH::kHalfBlock) {
      q = next;
      if (sb + 1 < blocks)
        next = FH::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes + 4 * 34, h);
      }
      const uint32_t k0 = sb * 256 + stage * kStageK;
      store(ring[stage % kAhead]);
      lds_barrier();
      if (k0 + kAhead * kStageK < k)
        fetch(ring[stage % kAhead], k0 + kAhead * kStageK);
      const _Float16* cur = act + (g & 1) * kTok * kActPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
          if (live > 0) {
#pragma unroll
            for (int t = 0; t < 3; ++t)
              acc[t] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t), acc[t]);
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t * 16 + s_token;
    if (token < n && s_col < valid) {
      const uint64_t at =
          token * out_stride + (uint64_t)z * m + block * kSmallRows + s_col;
      store_dense_vec(out + at, stage + s_token * kStagePitch + s_col,
                      gate ? gate + at : nullptr, gate_mode);
    }
  }
}

template<typename F, int kTiles, typename X, typename Y>
void launch_small(const DenseArgs& a, uint32_t y_tiles, hipStream_t stream) {
  const uint32_t blocks =
      (a.m + kSmallRows - 1) / kSmallRows +
      (a.m2 ? (a.m2 + kSmallRows - 1) / kSmallRows : 0u) +
      (a.m3 ? (a.m3 + kSmallRows - 1) / kSmallRows : 0u);
  const auto launch = [&]<bool kStep41>() {
    dense_f16_small_kernel<F, kTiles, X, Y, kStep41>
        <<<dim3(y_tiles, blocks * a.groups), kSmallThreads, 0, stream>>>(
            a.w, static_cast<const X*>(a.x), static_cast<Y*>(a.out), a.m, a.n,
            a.k, a.groups, a.w2, static_cast<Y*>(a.out2), a.m2, a.gate,
            a.gate_mode, a.w3, static_cast<Y*>(a.out3), a.m3);
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

template<typename F, typename X, typename Y>
void launch_small3(const DenseArgs& a, hipStream_t stream) {
  const uint32_t blocks =
      (a.m + kSmallRows - 1) / kSmallRows +
      (a.m2 ? (a.m2 + kSmallRows - 1) / kSmallRows : 0u) +
      (a.m3 ? (a.m3 + kSmallRows - 1) / kSmallRows : 0u);
  const auto launch = [&]<bool kStep41>() {
    dense_f16_small3_kernel<F, X, Y, kStep41>
        <<<dim3(blocks * a.groups), kSmallThreads, 0, stream>>>(
            a.w, static_cast<const X*>(a.x), static_cast<Y*>(a.out), a.m, a.n,
            a.k, a.groups, a.w2, static_cast<Y*>(a.out2), a.m2, a.gate,
            a.gate_mode, a.w3, static_cast<Y*>(a.out3), a.m3);
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

struct Small3Sk2Scratch {
  static constexpr uint32_t kMaxBlocks = 160u;
  static constexpr uint32_t kSplitK = 2u;
  static constexpr uint64_t kTileFloats = 16ull * kSmallRows;  // 1024
  static constexpr size_t kPartBytes =
      kMaxBlocks * kSplitK * 3ull * kTileFloats * sizeof(float);  // 3.75 MiB
  static constexpr size_t kCountersBytes = kMaxBlocks * sizeof(uint32_t);
  float* part = nullptr;
  uint32_t* counters = nullptr;
};

Small3Sk2Scratch& small3_sk2_scratch() {
  static Small3Sk2Scratch s;
  static std::once_flag once;
  std::call_once(once, []() {
    if (hipMalloc(&s.part, Small3Sk2Scratch::kPartBytes) != hipSuccess ||
        hipMalloc(&s.counters, Small3Sk2Scratch::kCountersBytes) != hipSuccess ||
        hipMemset(s.counters, 0, Small3Sk2Scratch::kCountersBytes) !=
            hipSuccess) {
      if (s.part) (void)hipFree(s.part);
      if (s.counters) (void)hipFree(s.counters);
      s.part = nullptr;
      s.counters = nullptr;
    }
  });
  return s;
}

inline bool step9_sk2_enabled() {
  return std::getenv("HY4_NO_STEP9") == nullptr &&
         !f16_file_exists("/tmp/hy4-no-step9") &&
         !f16_file_exists("/tmp/hy4-no-step9-sk2");
}

inline bool step15_mm_enabled() {
  if (const char* v = std::getenv("HY4_NO_STEP15")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP15_MM")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !f16_file_exists("/tmp/hy4-no-step15") &&
         !f16_file_exists("/tmp/hy4-no-step15-mm");
}

inline bool step31_disabled() {
  return step31_flag("HY4_NO_STEP31", "/tmp/hy4-no-step31");
}

// Honesty-gated Step 31 head paths (default OFF after same-boot ABBA):
// Q8_0 head GEMV was 0.0% vs WMMA (already bandwidth-bound on LPDDR5X),
// Q8 streaming kTiles=4 regressed conc 12 by -1.1%..-2.7%, and wide Q4_K
// GEMV (7..12 tokens) regressed conc 12 by -3.0%. All remain compiled,
// zero-spill, and unit-tested behind explicit opt-in switches.
inline bool step31_head_enabled() {
  return !step31_disabled() &&
         step31_flag("HY4_STEP31_HEAD", "/tmp/hy4-step31-head");
}

inline bool step31_head_t4_enabled() {
  return !step31_disabled() &&
         (step31_head_enabled() ||
          step31_flag("HY4_STEP31_HEAD_T4", "/tmp/hy4-step31-head-t4"));
}

inline bool step31_head_q8_gemv_enabled() {
  return !step31_disabled() &&
         (step31_head_enabled() ||
          step31_flag("HY4_STEP31_HEAD_Q8", "/tmp/hy4-step31-head-q8"));
}

inline bool step31_head_q4k_wide_enabled() {
  return !step31_disabled() &&
         (step31_head_enabled() ||
          step31_flag("HY4_STEP31_HEAD_Q4K_WIDE",
                      "/tmp/hy4-step31-head-q4k-wide"));
}

// Default ON: fixes dense_f16_kernel m3/w3 support above T=64 (VGPR=189, PRIV=0).
inline bool step31_dense_triple_enabled() {
  return !step31_disabled() &&
         !step31_flag("HY4_NO_STEP31_DENSE_TRIPLE",
                      "/tmp/hy4-no-step31-dense-triple");
}

template<typename Y>
__device__ __forceinline__ void store_dense_regs(
    Y* o, const float (&vin)[8], const float* gate_ptr, int gate_mode) {
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = vin[i];
  if (gate_ptr) {
    const float4 g0 = *reinterpret_cast<const float4*>(gate_ptr);
    const float4 g1 = *reinterpret_cast<const float4*>(gate_ptr + 4);
    const float g[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (gate_mode == 3)
        v[i] += g[i];
      else if (gate_mode == 2)
        v[i] = g[i] / (1.0f + __builtin_expf(-v[i]));
      else
        v[i] *= 1.0f / (1.0f + __builtin_expf(-g[i]));
    }
  }
  if constexpr (sizeof(Y) == 4) {
    *reinterpret_cast<float4*>(o) =
        float4{finite_or_zero(v[0]), finite_or_zero(v[1]),
               finite_or_zero(v[2]), finite_or_zero(v[3])};
    *reinterpret_cast<float4*>(o + 4) =
        float4{finite_or_zero(v[4]), finite_or_zero(v[5]),
               finite_or_zero(v[6]), finite_or_zero(v[7])};
  } else {
    half8 hv;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      hv[i] = (_Float16)finite_or_zero(v[i]);
    *reinterpret_cast<half8*>(o) = hv;
  }
}

/* Split-K=2 companion to dense_f16_small_kernel / dense_f16_small3_kernel for
 * deep-K, <=64-block Q8_0 projections at n=1..48 (kTiles = 1, 2, 3), filling
 * all 40 CUs without re-reading weights and reducing splits in fixed ascending
 * order for deterministic results. */
template<int kTiles, typename X, typename Y, bool kStep41 = false>
__global__ __launch_bounds__(kSmallThreads) void dense_f16_small_sk2_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x,
    Y* __restrict__ out, uint32_t m, uint32_t n, uint32_t k,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    const float* __restrict__ gate, int gate_mode,
    float* __restrict__ part, uint32_t* __restrict__ counters,
    const uint8_t* __restrict__ w3, Y* __restrict__ out3, uint32_t m3) {
  using FH = std::conditional_t<kStep41, Q8Half, Q8>;
  constexpr int kTok = 16 * kTiles;
  constexpr int kSplitK = Small3Sk2Scratch::kSplitK;
  static_assert(kSmallRows == 64);
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActHalves = 2 * kTok * kActPitch;
  constexpr int kEpiHalves = 16 * (kSmallRows + 4) * 2;
  __shared__ __attribute__((aligned(16))) _Float16
      act[kActHalves > kEpiHalves ? kActHalves : kEpiHalves];
  __shared__ uint32_t s_done;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t bg = blockIdx.x;
  const uint32_t split = blockIdx.y;
  uint32_t block = bg;
  const uint32_t blocks1 = (m + kSmallRows - 1) / kSmallRows;
  if (block >= blocks1) {
    block -= blocks1;
    const uint32_t blocks2 = (m2 + kSmallRows - 1) / kSmallRows;
    if (m3 != 0u && block >= blocks2) {
      block -= blocks2;
      w = w3;
      out = out3;
      m = m3;
      gate = nullptr;
    } else {
      w = w2;
      out = out2;
      m = m2;
      gate = nullptr;
    }
  }
  const uint64_t row_bytes = (uint64_t)k / 256 * Q8::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + (uint64_t)row * row_bytes;
  const uint32_t rows16 = (n + 15) / 16;
  int live = __builtin_amdgcn_readfirstlane(
      (int)(rows16 < static_cast<uint32_t>(kTiles)
                ? rows16
                : static_cast<uint32_t>(kTiles)));
  asm volatile("" : "+s"(live));

  const uint64_t x_stride = k;
  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const X* xbase = x + 8u * sh;
  const X* xp[kTiles];
#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    xp[c] = xbase + (uint64_t)min(16u * c + r0, n - 1u) * x_stride;
  }
  _Float16* as0 = act + act_at<kStep41>(r0, 8u * sh);
  _Float16* as1 = act + kTok * kActPitch + act_at<kStep41>(r0, 8u * sh);

  constexpr int kSlotVecs = (sizeof(X) == 2 ? 1 : 2) * kTiles;
  u32x4 ring[kSlotVecs];
  const auto fetch = [&](uint32_t k0) {
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      const u32x4* p = reinterpret_cast<const u32x4*>(xp[c] + k0);
      if constexpr (sizeof(X) == 2) {
        ring[c] = p[0];
      } else {
        ring[2 * c] = p[0];
        ring[2 * c + 1] = p[1];
      }
    }
  };
  int g = 0;
  const auto store = [&]() {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      _Float16* dst = as + c * 16 * kActPitch;
      if constexpr (sizeof(X) == 2) {
        *reinterpret_cast<u32x4*>(dst) = ring[c];
      } else {
        const float4 a = __builtin_bit_cast(float4, ring[2 * c]);
        const float4 b = __builtin_bit_cast(float4, ring[2 * c + 1]);
        *reinterpret_cast<half8*>(dst) = half8{
            (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
            (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
      }
    }
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  const uint32_t blocks_k = k / 256;
  typename FH::Lane next{};
  if constexpr (!FH::kHalfBlock) {
    if (split < blocks_k)
      next = FH::load(wr + (uint64_t)split * Q8::kBlockBytes, h);
  }
  if (split < blocks_k) fetch(split * 256u);
  for (uint32_t sb = split; sb < blocks_k; sb += kSplitK) {
    typename FH::Lane q{};
    if constexpr (!FH::kHalfBlock) {
      q = next;
      if (sb + kSplitK < blocks_k)
        next = FH::load(wr + (uint64_t)(sb + kSplitK) * Q8::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + (uint64_t)sb * Q8::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + (uint64_t)sb * Q8::kBlockBytes + 4 * 34, h);
      }
      store();
      lds_barrier();
      if (stage < 3)
        fetch(sb * 256u + (uint32_t)(stage + 1) * kStageK);
      else if (sb + kSplitK < blocks_k)
        fetch((sb + kSplitK) * 256u);
      const _Float16* cur = act + (g & 1) * kTok * kActPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
          if (live > 0) {
#pragma unroll
            for (int t = 0; t < kTiles; ++t)
              acc[t] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t), acc[t]);
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
  constexpr uint64_t kTileFloats = Small3Sk2Scratch::kTileFloats;
  constexpr uint64_t kTilesU = static_cast<uint64_t>(kTiles);
  const uint64_t split_base =
      (static_cast<uint64_t>(bg) * kSplitK + split) * kTilesU * kTileFloats;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t * 16 + s_token;
    if (token < n && s_col < valid) {
      const float* sp = stage + s_token * kStagePitch + s_col;
      float* dp = part + split_base + t * kTileFloats + s_token * kSmallRows + s_col;
      *reinterpret_cast<float4*>(dp) = *reinterpret_cast<const float4*>(sp);
      *reinterpret_cast<float4*>(dp + 4) = *reinterpret_cast<const float4*>(sp + 4);
    }
  }
  __threadfence();
  if (tid == 0) s_done = atomicAdd(&counters[bg], 1u);
  __syncthreads();
  if (s_done != kSplitK - 1u) return;
  __threadfence();
  if (tid == 0) counters[bg] = 0u;
  if (s_col >= valid) return;

  const uint64_t bg_base = static_cast<uint64_t>(bg) * kSplitK * kTilesU * kTileFloats;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    const uint32_t token = t * 16 + s_token;
    if (token >= n) break;
    float v[8] = {};
#pragma unroll
    for (int s = 0; s < kSplitK; ++s) {
      const float* sp = part + bg_base +
                        (static_cast<uint64_t>(s) * kTilesU + t) * kTileFloats +
                        s_token * kSmallRows + s_col;
      const uint64_t* sp64 = reinterpret_cast<const uint64_t*>(sp);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint64_t w64 = __hip_atomic_load(
            &sp64[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float2 f2 = __builtin_bit_cast(float2, w64);
        v[2 * i] += f2.x;
        v[2 * i + 1] += f2.y;
      }
    }
    const uint64_t at = (uint64_t)token * m + block * kSmallRows + s_col;
    store_dense_regs<Y>(out + at, v, gate ? (gate + at) : nullptr, gate_mode);
  }
}

template<int kTiles, typename X, typename Y>
void launch_small_sk2(const DenseArgs& a, const X* xt, Y* yt, Y* y2, Y* y3,
                      uint32_t blocks, float* part, uint32_t* counters,
                      hipStream_t stream) {
  const auto launch = [&]<bool kStep41>() {
    dense_f16_small_sk2_kernel<kTiles, X, Y, kStep41>
        <<<dim3(blocks, Small3Sk2Scratch::kSplitK), kSmallThreads, 0, stream>>>(
            a.w, xt, yt, a.m, a.n, a.k, a.w2, y2, a.m2, a.gate, a.gate_mode,
            part, counters, a.w3, y3, a.m3);
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
}

/* Fused dual-matrix (gate, up) + SwiGLU for 1..128 tokens: 1 WG reads x once
 * into LDS while Waves 0..1 compute 32 rows of w_gate and Waves 2..3 compute
 * 32 matching rows of w_up. When kSplit2 is true (e.g. 1536-row shared_expert
 * with k>=3072), Split-K=2 spreads 48 blocks -> 96 WGs over the 40 CUs. */
constexpr int kDualRows = 32;

__device__ __forceinline__ float swiglu_step9(float g, float u, float limit) {
  if (limit > 0.0f && __builtin_isfinite(limit)) {
    g = __builtin_fminf(g, limit);
    u = __builtin_fminf(__builtin_fmaxf(u, -limit), limit);
  }
  return (g / (1.0f + __builtin_expf(-g))) * u;
}

template<typename F, int kTiles, typename X, typename Y, bool kSplit2,
         bool kStep41 = false>
__global__ __launch_bounds__(kSmallThreads) void dense_f16_small_swiglu_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const X* __restrict__ x, Y* __restrict__ out, uint32_t m, uint32_t n,
    uint32_t k, float limit, float* __restrict__ part,
    uint32_t* __restrict__ counters) {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  constexpr int kTok = 16 * kTiles;
  constexpr int kStepK = kSplit2 ? 2 : 1;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActHalves = 2 * kTok * kActPitch;
  constexpr int kEpiHalves = 16 * (64 + 4) * 2;
  __shared__ __attribute__((aligned(16))) _Float16
      act[kActHalves > kEpiHalves ? kActHalves : kEpiHalves];
  __shared__ uint32_t s_done;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = kSplit2 ? blockIdx.x : blockIdx.y;
  const uint32_t split = kSplit2 ? blockIdx.y : 0u;
  const uint32_t t0 = kSplit2 ? 0u : (blockIdx.x * kTok);

  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const bool is_up = (wave >= 2);
  const uint32_t local_row = static_cast<uint32_t>((wave & 1) * 16 + (lane % 16));
  const uint32_t row = min(block * kDualRows + local_row, m - 1);
  const uint8_t* wr = (is_up ? w_up : w_gate) + (uint64_t)row * row_bytes;

  const uint32_t rem = n > t0 ? n - t0 : 0u;
  const uint32_t rows16 = (rem + 15) / 16;
  int live = __builtin_amdgcn_readfirstlane(
      (int)(rows16 < static_cast<uint32_t>(kTiles)
                ? rows16
                : static_cast<uint32_t>(kTiles)));
  asm volatile("" : "+s"(live));

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const X* xbase = x + 8u * sh;
  const X* xp[kTiles];
#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    xp[c] = xbase + (uint64_t)min(t0 + 16u * c + r0, n - 1u) * k;
  }
  _Float16* as0 = act + act_at<kStep41>(r0, 8u * sh);
  _Float16* as1 = act + kTok * kActPitch + act_at<kStep41>(r0, 8u * sh);

  constexpr int kSlotVecs = (sizeof(X) == 2 ? 1 : 2) * kTiles;
  u32x4 ring[kSlotVecs];
  const auto fetch = [&](uint32_t k0) {
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      const u32x4* p = reinterpret_cast<const u32x4*>(xp[c] + k0);
      if constexpr (sizeof(X) == 2) {
        ring[c] = p[0];
      } else {
        ring[2 * c] = p[0];
        ring[2 * c + 1] = p[1];
      }
    }
  };
  int g = 0;
  const auto store = [&]() {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      _Float16* dst = as + c * 16 * kActPitch;
      if constexpr (sizeof(X) == 2) {
        *reinterpret_cast<u32x4*>(dst) = ring[c];
      } else {
        const float4 a = __builtin_bit_cast(float4, ring[2 * c]);
        const float4 b = __builtin_bit_cast(float4, ring[2 * c + 1]);
        *reinterpret_cast<half8*>(dst) = half8{
            (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
            (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
      }
    }
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  const uint32_t blocks_k = k / 256u;
  typename FH::Lane next{};
  if constexpr (!FH::kHalfBlock) {
    if (split < blocks_k) {
      next = FH::load(wr + (uint64_t)split * F::kBlockBytes, h);
    }
  }
  if (split < blocks_k) fetch(split * 256u);
  for (uint32_t sb = split; sb < blocks_k; sb += kStepK) {
    typename FH::Lane q{};
    if constexpr (!FH::kHalfBlock) {
      q = next;
      if (sb + kStepK < blocks_k)
        next = FH::load(wr + (uint64_t)(sb + kStepK) * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes + 4 * 34, h);
      }
      store();
      lds_barrier();
      if (stage < 3)
        fetch(sb * 256u + (uint32_t)(stage + 1) * kStageK);
      else if (sb + kStepK < blocks_k)
        fetch((sb + kStepK) * 256u);
      const _Float16* cur = act + (g & 1) * kTok * kActPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
          if (live > 0) {
#pragma unroll
            for (int t = 0; t < kTiles; ++t)
              acc[t] =
                  __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t), acc[t]);
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kDualPitch = 64 + 4;
  static_assert(16 * kDualPitch * 4 <= sizeof(act));
  constexpr uint64_t kTileFloats = Small3Sk2Scratch::kTileFloats;
  constexpr uint64_t kTilesU = static_cast<uint64_t>(kTiles);
  const uint64_t split_base =
      (static_cast<uint64_t>(block) * kStepK + split) * kTilesU * kTileFloats;

  if constexpr (!kSplit2) {
    const uint32_t valid = min(static_cast<uint32_t>(kDualRows), m - block * kDualRows);
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      if (t >= live) break;
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stage[(lane % 16) * kDualPitch + wave * 16 + 2 * e + h] = acc[t][e];
      __syncthreads();
      if (tid < 64) {
        const uint32_t s_token = static_cast<uint32_t>(tid) / 4u;
        const uint32_t s_col = (static_cast<uint32_t>(tid) % 4u) * 8u;
        const uint32_t token = t0 + static_cast<uint32_t>(t) * 16u + s_token;
        if (token < n && s_col < valid) {
          const float* gp = stage + s_token * kDualPitch + s_col;
          const float* up = gp + 32;
          const float4 g0 = *reinterpret_cast<const float4*>(gp);
          const float4 g1 = *reinterpret_cast<const float4*>(gp + 4);
          const float4 u0 = *reinterpret_cast<const float4*>(up);
          const float4 u1 = *reinterpret_cast<const float4*>(up + 4);
          const float v[8] = {
              swiglu_step9(g0.x, u0.x, limit), swiglu_step9(g0.y, u0.y, limit),
              swiglu_step9(g0.z, u0.z, limit), swiglu_step9(g0.w, u0.w, limit),
              swiglu_step9(g1.x, u1.x, limit), swiglu_step9(g1.y, u1.y, limit),
              swiglu_step9(g1.z, u1.z, limit), swiglu_step9(g1.w, u1.w, limit)};
          const uint64_t at =
              static_cast<uint64_t>(token) * m + block * kDualRows + s_col;
          store_dense_regs<Y>(out + at, v, nullptr, 0);
        }
      }
    }
  } else {
    const uint32_t s_tok_w = static_cast<uint32_t>(tid) / 8u;
    const uint32_t s_c64 = (static_cast<uint32_t>(tid) % 8u) * 8u;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      if (t >= live) break;
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stage[(lane % 16) * kDualPitch + wave * 16 + 2 * e + h] = acc[t][e];
      __syncthreads();
      if (static_cast<uint32_t>(t) * 16u + s_tok_w < n) {
        const float* sp = stage + s_tok_w * kDualPitch + s_c64;
        float* dp = part + split_base + t * kTileFloats + s_tok_w * 64u + s_c64;
        *reinterpret_cast<float4*>(dp) = *reinterpret_cast<const float4*>(sp);
        *reinterpret_cast<float4*>(dp + 4) =
            *reinterpret_cast<const float4*>(sp + 4);
      }
    }
    __threadfence();
    if (tid == 0) s_done = atomicAdd(&counters[block], 1u);
    __syncthreads();
    if (s_done != 1u) return;
    __threadfence();
    if (tid == 0) counters[block] = 0u;
    if (tid >= 64) return;
    const uint32_t valid = min(static_cast<uint32_t>(kDualRows), m - block * kDualRows);
    const uint32_t s_token = static_cast<uint32_t>(tid) / 4u;
    const uint32_t s_col = (static_cast<uint32_t>(tid) % 4u) * 8u;
    if (s_col >= valid) return;
    const uint64_t bg_base = static_cast<uint64_t>(block) * 2ull * kTilesU * kTileFloats;
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
      if (t >= live) break;
      const uint32_t token = static_cast<uint32_t>(t) * 16u + s_token;
      if (token >= n) break;
      float gv[8] = {};
      float uv[8] = {};
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const float* sp = part + bg_base +
                          (static_cast<uint64_t>(s) * kTilesU + t) * kTileFloats +
                          s_token * 64u + s_col;
        const uint64_t* gp64 = reinterpret_cast<const uint64_t*>(sp);
        const uint64_t* up64 = reinterpret_cast<const uint64_t*>(sp + 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 gf = __builtin_bit_cast(
              float2, __hip_atomic_load(&gp64[i], __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT));
          const float2 uf = __builtin_bit_cast(
              float2, __hip_atomic_load(&up64[i], __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT));
          gv[2 * i] += gf.x;
          gv[2 * i + 1] += gf.y;
          uv[2 * i] += uf.x;
          uv[2 * i + 1] += uf.y;
        }
      }
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = swiglu_step9(gv[i], uv[i], limit);
      const uint64_t at =
          static_cast<uint64_t>(token) * m + block * kDualRows + s_col;
      store_dense_regs<Y>(out + at, v, nullptr, 0);
    }
  }
}

template<typename F, typename X, typename Y>
int dense_swiglu_launch(const void* gate_w, const void* up_w, const void* x,
                        void* out, uint32_t m, uint32_t n, uint32_t k,
                        float limit, hipStream_t stream) {
  const auto* g = static_cast<const uint8_t*>(gate_w);
  const auto* u = static_cast<const uint8_t*>(up_w);
  const auto* xt = static_cast<const X*>(x);
  auto* yt = static_cast<Y*>(out);
  const uint32_t blocks = (m + kDualRows - 1u) / kDualRows;
  const uint32_t max_sw_blocks =
      (step15_mm_enabled() && (n == 8u || n >= 16u)) ? 160u : 64u;
  const bool try_split2 =
      std::is_same_v<F, Q8> && std::is_same_v<X, _Float16> && n <= 48u &&
      stream == nullptr && blocks > 0u && blocks <= max_sw_blocks &&
      k >= 3072u && step9_sk2_enabled() &&
      std::getenv("HY4_NO_F16_SMALL3_SK2") == nullptr &&
      !f16_file_exists("/tmp/hy4-no-f16-small3-sk2");
  Small3Sk2Scratch* sk2 = try_split2 ? &small3_sk2_scratch() : nullptr;
  const bool use_split2 =
      sk2 != nullptr && sk2->part != nullptr && sk2->counters != nullptr;

  const auto launch = [&]<bool kStep41>() {
    if (n <= 16u) {
      if (use_split2) {
        dense_f16_small_swiglu_kernel<F, 1, X, Y, true, kStep41>
            <<<dim3(blocks, 2u), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, sk2->part, sk2->counters);
      } else {
        dense_f16_small_swiglu_kernel<F, 1, X, Y, false, kStep41>
            <<<dim3(1u, blocks), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, nullptr, nullptr);
      }
    } else if (n <= 32u) {
      if (use_split2) {
        dense_f16_small_swiglu_kernel<F, 2, X, Y, true, kStep41>
            <<<dim3(blocks, 2u), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, sk2->part, sk2->counters);
      } else {
        dense_f16_small_swiglu_kernel<F, 2, X, Y, false, kStep41>
            <<<dim3(1u, blocks), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, nullptr, nullptr);
      }
    } else if (n <= 48u) {
      if (use_split2) {
        dense_f16_small_swiglu_kernel<F, 3, X, Y, true, kStep41>
            <<<dim3(blocks, 2u), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, sk2->part, sk2->counters);
      } else {
        dense_f16_small_swiglu_kernel<F, 3, X, Y, false, kStep41>
            <<<dim3(1u, blocks), kSmallThreads, 0, stream>>>(
                g, u, xt, yt, m, n, k, limit, nullptr, nullptr);
      }
    } else {
      const uint32_t y_tiles = (n + 31u) / 32u;
      dense_f16_small_swiglu_kernel<F, 2, X, Y, false, kStep41>
          <<<dim3(y_tiles, blocks), kSmallThreads, 0, stream>>>(
              g, u, xt, yt, m, n, k, limit, nullptr, nullptr);
    }
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template<typename F, typename X, typename Y>
int dense_launch(const DenseArgs& a, hipStream_t stream) {
  const auto* xt = static_cast<const X*>(a.x);
  auto* yt = static_cast<Y*>(a.out);
  auto* y2 = static_cast<Y*>(a.out2);
  auto* y3 = static_cast<Y*>(a.out3);
  if (a.n <= 64 &&
      std::getenv("HY4_NO_F16_SMALL") == nullptr &&
      !f16_file_exists("/tmp/hy4-no-f16-small")) {
    if constexpr (std::is_same_v<F, Q8> &&
                  (std::is_same_v<X, _Float16> || std::is_same_v<X, float>)) {
      if (a.groups == 1 && a.n <= 48u && stream == nullptr &&
          std::getenv("HY4_NO_F16_SMALL3_SK2") == nullptr &&
          !f16_file_exists("/tmp/hy4-no-f16-small3-sk2")) {
        const uint32_t blocks =
            (a.m + kSmallRows - 1) / kSmallRows +
            (a.m2 ? (a.m2 + kSmallRows - 1) / kSmallRows : 0u) +
            (a.m3 ? (a.m3 + kSmallRows - 1) / kSmallRows : 0u);
        const bool is_legacy_sk2 =
            std::is_same_v<X, _Float16> && std::is_same_v<Y, float> &&
            a.n >= 33u && a.gate == nullptr &&
            ((a.k >= 4096u && blocks <= 64u) || (a.k >= 3072u && blocks <= 28u));
        const bool step15_wide_sk2 =
            step15_mm_enabled() && (a.n == 8u || a.n >= 16u);
        const uint32_t max_sk2_blocks =
            step15_wide_sk2
                ? 128u
                : ((a.m2 != 0u && a.k == 1536u &&
                    std::getenv("HY4_NO_STEP14") == nullptr &&
                    !f16_file_exists("/tmp/hy4-no-step14"))
                       ? 80u
                       : 64u);
        const uint32_t min_sk2_k = step15_wide_sk2 ? 1024u : 1536u;
        const bool is_step9_sk2 =
            step9_sk2_enabled() && blocks <= max_sk2_blocks &&
            a.k >= min_sk2_k && !(a.m2 != 0u && a.gate != nullptr);
        if (blocks > 0u && (is_legacy_sk2 || is_step9_sk2)) {
          Small3Sk2Scratch& s = small3_sk2_scratch();
          if (s.part != nullptr && s.counters != nullptr) {
            if (a.n <= 16u) {
              launch_small_sk2<1, X, Y>(a, xt, yt, y2, y3, blocks, s.part,
                                        s.counters, stream);
            } else if (a.n <= 32u) {
              launch_small_sk2<2, X, Y>(a, xt, yt, y2, y3, blocks, s.part,
                                        s.counters, stream);
            } else {
              launch_small_sk2<3, X, Y>(a, xt, yt, y2, y3, blocks, s.part,
                                        s.counters, stream);
            }
            return hipGetLastError() == hipSuccess ? 0 : 1;
          }
        }
      }
    }
    if (a.n <= 16) {
      launch_small<F, 1, X, Y>(a, 1u, stream);
      return hipGetLastError() == hipSuccess ? 0 : 1;
    }
    const bool multi_group_small_ok =
        a.groups == 1 ||
        (std::getenv("HY4_NO_STEP10") == nullptr &&
         !f16_file_exists("/tmp/hy4-no-step10") &&
         !f16_file_exists("/tmp/hy4-no-step10-wvb"));
    if (multi_group_small_ok) {
      if (a.n <= 32) {
        launch_small<F, 2, X, Y>(a, 1u, stream);
        return hipGetLastError() == hipSuccess ? 0 : 1;
      }
      if (a.n <= 48 &&
          std::getenv("HY4_NO_F16_SMALL3") == nullptr &&
          !f16_file_exists("/tmp/hy4-no-f16-small3")) {
        launch_small3<F, X, Y>(a, stream);
        return hipGetLastError() == hipSuccess ? 0 : 1;
      }
      launch_small<F, 2, X, Y>(a, (a.n + 31u) / 32u, stream);
      return hipGetLastError() == hipSuccess ? 0 : 1;
    }
  }
  const uint32_t blocks =
      (a.m + kRows - 1) / kRows +
      (a.m2 ? (a.m2 + kRows - 1) / kRows : 0u) +
      (a.m3 ? (a.m3 + kRows - 1) / kRows : 0u);
  const uint32_t full = a.n / kTile;
  const auto launch_big = [&]<bool kStep41>() {
    if (full) {
      const uint64_t row_bytes = (uint64_t)a.k / 256 * F::kBlockBytes;
      const DenseChunks c = dense_chunks(
          kRows * row_bytes, (uint64_t)kTile * a.k * sizeof(X), blocks, full);
      dense_f16_kernel<F, true, X, Y, kStep41>
          <<<dim3(blocks * full * a.groups), kThreads, 0, stream>>>(
              a.w, xt, yt, a.m, a.n, a.k, a.groups, 0, a.w2, y2, a.m2, a.w3,
              y3, a.m3, blocks, full, std::min(c.rows, blocks),
              std::min(c.tiles, full), a.gate, a.gate_mode);
    }
    if (a.n % kTile)
      dense_f16_kernel<F, false, X, Y, kStep41>
          <<<dim3(blocks * a.groups), kThreads, 0, stream>>>(
              a.w, xt, yt, a.m, a.n, a.k, a.groups, full, a.w2, y2, a.m2, a.w3,
              y3, a.m3, blocks, 1, blocks, 1, a.gate, a.gate_mode);
  };
  if (step41_f16_swizzle_enabled())
    launch_big.template operator()<true>();
  else
    launch_big.template operator()<false>();
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template<typename F>
int dense_io(const DenseArgs& a, uint32_t io, hipStream_t stream) {
  switch (io) {
    case 0:
      return dense_launch<F, float, float>(a, stream);
    case HY4_F16_X_HALF:
      return dense_launch<F, _Float16, float>(a, stream);
    case HY4_F16_OUT_HALF:
      return dense_launch<F, float, _Float16>(a, stream);
    default:
      return dense_launch<F, _Float16, _Float16>(a, stream);
  }
}

int dense_run(int type, const DenseArgs& a, uint32_t io, hipStream_t stream) {
  if (a.m == 0 || a.m % 16 != 0 || a.m2 % 16 != 0 || a.m3 % 16 != 0 ||
      a.k % 256 != 0 || a.n == 0 || a.groups == 0 ||
      ((a.m2 || a.m3) && a.groups != 1) ||
      (a.m3 && (a.m % kSmallRows != 0u || a.m2 % kSmallRows != 0u)) ||
      (a.m3 && a.n > 64u && !step31_dense_triple_enabled()) ||
      (io & ~(HY4_F16_X_HALF | HY4_F16_OUT_HALF)))
    return 1;
  switch (type) {
    case HY4_TYPE_Q8_0:
      return dense_io<Q8>(a, io, stream);
    case HY4_TYPE_Q4_K:
      return dense_io<Q4K>(a, io, stream);
    case HY4_TYPE_Q6_K:
      return dense_io<Q6K>(a, io, stream);
    default:
      std::fprintf(stderr, "[hy4_f16_routed] unsupported type %d\n", type);
      return 1;
  }
}

/* ---- Routed experts: a workgroup takes one 128-slot tile of one expert. ----
 *
 * `rows` holds the slots grouped by expert (expert e owns rows[bounds[e] ..
 * bounds[e + 1])), and each tile entry (expert | index << 16) names 128 of
 * them (16-slot tiles past the bucket are skipped, so a wide tile pads no
 * more than a narrow one, and with four tiles the compiler hoists every
 * fragment load and spills). Slot s reads x row s / x_div. Without a pair the
 * 16 waves take 256 weight rows and store y[s, r] (FP32). With a pair, waves
 * 0-7 take 128 gate rows and waves 8-15 the same up rows; the up waves pass
 * their sums through LDS and the gate waves store y[s, r] = route_w[s]
 * silu(min(g, limit)) clamp(u, +-limit) as FP16 (no clamp for limit <= 0). */
constexpr int kSlots = 128;

__device__ __forceinline__ float swiglu_weighted(
    float g, float u, float limit, float rw) {
  if (limit > 0.0f) {
    g = __builtin_fminf(g, limit);
    u = __builtin_fminf(__builtin_fmaxf(u, -limit), limit);
  }
  return g / (1.0f + __builtin_amdgcn_exp2f(0x1.715476p+0f * -g)) * u * rw;
}

template<typename F, typename X, bool kPair, bool kCoalesced = false,
         bool kOutHalf = false, bool kStep41 = false>
__global__ __launch_bounds__(kThreads) void routed_f16_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const X* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  /* The activation stages (2 x 128 x kActPitch halves) and, after the K loop,
   * half the up sums (8 waves x 4 tiles x 8 x 32 floats) share one buffer. */
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActBytes = 2 * kSlots * kActPitch * 2,
                kUpBytes = 8 * 4 * 8 * 32 * 4;
  constexpr int kEpiBytes =
      kPair ? kUpBytes
            : ((kCoalesced && kOutHalf)
                   ? 64 * (256 + 8) * 2
                   : (kCoalesced ? 16 * (256 + 8) * 4 : 0));
  constexpr int kSmemBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) uint8_t smem[kSmemBytes];
  __shared__ int32_t slot_of[kSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kSlots;
  const int count = min(kSlots, bounds[expert + 1] - begin);
  const int live = __builtin_amdgcn_readfirstlane((count + 15) / 16);
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  __syncthreads();

  const int mat = kPair ? wave / 8 : 0;
  const uint32_t row0 =
      kPair ? blockIdx.x * 128 + (wave % 8) * 16 : blockIdx.x * 256 + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + (uint64_t)expert * expert_bytes + row * row_bytes;

  using L = KLoop<F, 8, X, kThreads, false, kStep41>;
  const uint32_t st = tid % kSlots, sh = tid / kSlots;
  const int32_t s_slot = slot_of[st];
  const X* xs = s_slot >= 0
                    ? x + (uint64_t)(s_slot / (int)x_div) * k + L::kPer * sh
                    : nullptr;

  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    acc[t] = float8{};
  L::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);

  if constexpr (kCoalesced) {
    const uint32_t block_col0 = kPair ? blockIdx.x * 128u : blockIdx.x * 256u;
    if (block_col0 >= m)
      return;
    if constexpr (kPair) {
      constexpr int kPairPitch = 128 + 8;
      static_assert(64 * kPairPitch * 2 <= kSmemBytes);
      float* up = reinterpret_cast<float*>(smem);
      _Float16* out_stage = reinterpret_cast<_Float16*>(smem);
      const uint32_t valid_cols = min(128u, m - block_col0);
      const uint32_t col = ((uint32_t)tid & 15u) * 8u;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (4 * half >= live)
          break;
        __syncthreads();
        if (mat) {
#pragma unroll
          for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e)
              up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane] =
                  acc[4 * half + t][e];
        }
        __syncthreads();
        _Float16 sw[4][8];
        if (!mat && row0 < m) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (4 * half + t < live) {
              const int32_t slot = slot_of[(4 * half + t) * 16 + lane % 16];
              const float rw = (slot >= 0 && route_w) ? route_w[slot] : 1.0f;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                const float g = finite_or_zero(acc[4 * half + t][e]);
                const float u = finite_or_zero(
                    up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane]);
                sw[t][e] =
                    static_cast<_Float16>(swiglu_weighted(g, u, limit, rw));
              }
            }
          }
        }
        __syncthreads();
        if (!mat && row0 < m) {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            if (4 * half + t < live) {
              const int s_local = t * 16 + lane % 16;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                out_stage[s_local * kPairPitch + (wave % 8) * 16 + 2 * e + h] =
                    sw[t][e];
              }
            }
          }
        }
        __syncthreads();
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const uint32_t s_local =
              ((uint32_t)tid >> 4) + (uint32_t)pass * 32u;
          const uint32_t g_idx = (uint32_t)half * 64u + s_local;
          const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
          if (slot >= 0 && col < valid_cols) {
            *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                      (uint64_t)slot * m + block_col0 + col) =
                *reinterpret_cast<const half8*>(out_stage +
                                                s_local * kPairPitch + col);
          }
        }
      }
    } else if constexpr (kOutHalf) {
      constexpr int kStagePitch = 256 + 8;
      static_assert(64 * kStagePitch * 2 <= kSmemBytes);
      _Float16* stage_h = reinterpret_cast<_Float16*>(smem);
      const uint32_t valid_cols = min(256u, m - block_col0);
      const uint32_t col = ((uint32_t)tid & 31u) * 8u;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (4 * half >= live)
          break;
        lds_barrier();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (4 * half + t < live) {
            const int s_local = t * 16 + (lane & 15);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              stage_h[s_local * kStagePitch + wave * 16 + 2 * e + h] =
                  static_cast<_Float16>(finite_or_zero(acc[4 * half + t][e]));
            }
          }
        }
        lds_barrier();
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
          const uint32_t s_out = ((uint32_t)tid >> 5) + (uint32_t)pass * 16u;
          const uint32_t g_idx = (uint32_t)half * 64u + s_out;
          const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
          if (slot >= 0 && col < valid_cols) {
            *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                      (uint64_t)slot * m + block_col0 + col) =
                *reinterpret_cast<const half8*>(stage_h + s_out * kStagePitch +
                                                col);
          }
        }
      }
    } else {
      constexpr int kStagePitch = 256 + 8;
      static_assert(16 * kStagePitch * 4 <= kSmemBytes);
      float* stage = reinterpret_cast<float*>(smem);
      const uint32_t valid_cols = min(256u, m - block_col0);
      const uint32_t s_local = (uint32_t)tid >> 5;
      const uint32_t col = ((uint32_t)tid & 31u) * 8u;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if (t >= live)
          break;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
              finite_or_zero(acc[t][e]);
        }
        __syncthreads();
        const uint32_t g_idx = (uint32_t)t * 16u + s_local;
        const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
        if (slot >= 0 && col < valid_cols) {
          const float* sp = stage + s_local * kStagePitch + col;
          const float4 lo = *reinterpret_cast<const float4*>(sp);
          const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
          float* dst =
              static_cast<float*>(y) + (uint64_t)slot * m + block_col0 + col;
          *reinterpret_cast<float4*>(dst) = lo;
          *reinterpret_cast<float4*>(dst + 4) = hi;
        }
      }
    }
    return;
  }

  if constexpr (kPair) {
    float* up = reinterpret_cast<float*>(smem);
    /* Tiles 0-3, then 4-7: each round's up sums fill the buffer. */
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      __syncthreads();  // the activation stages or the previous round are read
      if (mat) {
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane] =
                acc[4 * half + t][e];
      }
      __syncthreads();
      if (mat || row0 >= m)
        continue;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (4 * half + t >= live)
          continue;
        const int32_t slot = slot_of[(4 * half + t) * 16 + lane % 16];
        if (slot < 0)
          continue;
        const float rw = route_w ? route_w[slot] : 1.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float g = finite_or_zero(acc[4 * half + t][e]);
          const float u =
              finite_or_zero(up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane]);
          static_cast<_Float16*>(y)[(uint64_t)slot * m + row0 + 2 * e + h] =
              static_cast<_Float16>(swiglu_weighted(g, u, limit, rw));
        }
      }
    }
  } else {
    if (row0 >= m)
      return;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t >= live)
        continue;
      const int32_t slot = slot_of[t * 16 + lane % 16];
      if (slot < 0)
        continue;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        static_cast<float*>(y)[(uint64_t)slot * m + row0 + 2 * e + h] =
            finite_or_zero(acc[t][e]);
    }
  }
}

/* High-occupancy small-bucket routed MoE kernel: 16 slots per tile with 4
 * waves (32 rows/WG paired gate+up, 64 rows/WG single), matching T <= 64
 * buckets of 1-16 slots with ~4-8x more workgroups and higher occupancy. */
constexpr int kSmallSlots = 16;

template<typename F, typename X, bool kPair, bool kStep41 = false>
__global__ __launch_bounds__(kSmallThreads) void routed_f16_small_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const X* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActBytes = 2 * kSmallSlots * kActPitch * 2;
  constexpr int kUpBytes = 2 * 8 * 32 * 4;
  __shared__ __attribute__((aligned(16))) uint8_t
      smem[kPair ? (kActBytes > kUpBytes ? kActBytes : kUpBytes) : kActBytes];
  __shared__ int32_t slot_of[kSmallSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kSmallSlots;
  const int count = min(kSmallSlots, bounds[expert + 1] - begin);
  if (count <= 0)
    return;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kSmallSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  __syncthreads();

  const int mat = kPair ? wave / 2 : 0;
  const uint32_t row0 =
      kPair ? blockIdx.x * 32 + (wave % 2) * 16 : blockIdx.x * 64 + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + (uint64_t)expert * expert_bytes + row * row_bytes;

  using L = KLoop<F, 1, X, kSmallThreads, false, kStep41>;
  const uint32_t st = tid % kSmallSlots, sh = tid / kSmallSlots;
  const int32_t s_slot = slot_of[st];
  const X* xs = s_slot >= 0
                    ? x + (uint64_t)(s_slot / (int)x_div) * k + L::kPer * sh
                    : nullptr;

  float8 acc[1];
  acc[0] = float8{};
  int live = 1;
  asm volatile("" : "+s"(live));
  L::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);

  if constexpr (kPair) {
    float* up = reinterpret_cast<float*>(smem);
    __syncthreads();
    if (mat) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        up[((wave % 2) * 8 + e) * 32 + lane] = acc[0][e];
    }
    __syncthreads();
    if (mat || row0 >= m)
      return;
    const int32_t slot = slot_of[lane % 16];
    if (slot < 0)
      return;
    const float rw = route_w ? route_w[slot] : 1.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float g = finite_or_zero(acc[0][e]);
      const float u = finite_or_zero(up[((wave % 2) * 8 + e) * 32 + lane]);
      static_cast<_Float16*>(y)[(uint64_t)slot * m + row0 + 2 * e + h] =
          static_cast<_Float16>(swiglu_weighted(g, u, limit, rw));
    }
  } else {
    if (row0 >= m)
      return;
    const int32_t slot = slot_of[lane % 16];
    if (slot < 0)
      return;
#pragma unroll
    for (int e = 0; e < 8; ++e)
      static_cast<float*>(y)[(uint64_t)slot * m + row0 + 2 * e + h] =
          finite_or_zero(acc[0][e]);
  }
}

/* High-occupancy 64-slot coalesced routed MoE kernel for full-chunk prefill:
 * 18.7 KiB LDS + __launch_bounds__(512, 2) guarantees 2 WGs/WGP = 32 waves/WGP
 * (100% WGP wave occupancy vs 50% for 128-slot) and halves bucket tail waste
 * while consecutive tiles of the same expert stay hot in the 32 MiB MALL. */
constexpr int kSlots64 = 64;

template<typename F, bool kPair, bool kOutHalf, bool kStep41 = false>
__global__ __launch_bounds__(kThreads) void routed_f16_64_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kActBytes = 2 * kSlots64 * kActPitch * 2;  // 16,384 B
  constexpr int kUpBytes = 8 * 2 * 8 * 32 * 4;            // 16,384 B
  constexpr int kEpiBytes = kPair ? kUpBytes : 16 * (256 + 8) * 4;
  constexpr int kSmemBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  static_assert(kUpBytes <= kSmemBytes);
  __shared__ __attribute__((aligned(16))) uint8_t smem[kSmemBytes];
  __shared__ int32_t slot_of[kSlots64];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kSlots64;
  const int count = min(kSlots64, bounds[expert + 1] - begin);
  if (count <= 0)
    return;
  int live = __builtin_amdgcn_readfirstlane((count + 15) / 16);
  asm volatile("" : "+s"(live));
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kSlots64)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  __syncthreads();

  const int mat = kPair ? wave / 8 : 0;
  const uint32_t block_col0 = kPair ? blockIdx.x * 128u : blockIdx.x * 256u;
  const uint32_t row0 =
      kPair ? block_col0 + (wave % 8) * 16u : block_col0 + wave * 16u;
  const uint32_t row = min(row0 + lane % 16, m - 1u);
  const uint64_t row_bytes = (uint64_t)k / 256u * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + (uint64_t)expert * expert_bytes + row * row_bytes;

  // Step 28 Track 4: load one weight superblock at a time (kLazyWeight=true)
  // so 4-tile WMMA accumulators + F::Lane stay under 256 VGPRs (VSP=0 on
  // Q4K/Q6K, 1.40x-1.81x faster and bit-exact vs double-buffered next).
  using L = KLoop<F, 4, _Float16, kThreads, true, kStep41>;
  const uint32_t st = tid % kSlots64, sh = tid / kSlots64;
  const int32_t s_slot = slot_of[st];
  const _Float16* xs = s_slot >= 0
                           ? x + (uint64_t)(s_slot / (int)x_div) * k +
                                 L::kPer * sh
                           : nullptr;

  float8 acc[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
    acc[t] = float8{};
  L::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);

  if (block_col0 >= m)
    return;
  if constexpr (kPair) {
    constexpr int kPairPitch = 128 + 8;
    static_assert(32 * kPairPitch * 2 <= kSmemBytes);
    float* up = reinterpret_cast<float*>(smem);
    _Float16* out_stage = reinterpret_cast<_Float16*>(smem);
    const uint32_t valid_cols = min(128u, m - block_col0);
    const uint32_t s_out = (uint32_t)tid >> 4;
    const uint32_t col = ((uint32_t)tid & 15u) * 8u;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (2 * half >= live)
        break;
      __syncthreads();
      if (mat) {
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            up[(((wave % 8) * 2 + t) * 8 + e) * 32 + lane] =
                acc[2 * half + t][e];
      }
      __syncthreads();
      _Float16 sw[2][8];
      if (!mat && row0 < m) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if (2 * half + t < live) {
            const int32_t slot = slot_of[(2 * half + t) * 16 + lane % 16];
            const float rw = (slot >= 0 && route_w) ? route_w[slot] : 1.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float g = finite_or_zero(acc[2 * half + t][e]);
              const float u =
                  finite_or_zero(up[(((wave % 8) * 2 + t) * 8 + e) * 32 + lane]);
              sw[t][e] =
                  static_cast<_Float16>(swiglu_weighted(g, u, limit, rw));
            }
          }
        }
      }
      __syncthreads();
      if (!mat && row0 < m) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          if (2 * half + t < live) {
            const int s_local = t * 16 + lane % 16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              out_stage[s_local * kPairPitch + (wave % 8) * 16 + 2 * e + h] =
                  sw[t][e];
            }
          }
        }
      }
      __syncthreads();
      const uint32_t g_idx = (uint32_t)half * 32u + s_out;
      const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
      if (slot >= 0 && col < valid_cols) {
        *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                  (uint64_t)slot * m + block_col0 + col) =
            *reinterpret_cast<const half8*>(out_stage + s_out * kPairPitch +
                                            col);
      }
    }
  } else {
    constexpr int kStagePitch = 256 + 8;
    static_assert(16 * kStagePitch * 4 <= kSmemBytes);
    float* stage = reinterpret_cast<float*>(smem);
    const uint32_t valid_cols = min(256u, m - block_col0);
    const uint32_t s_local = (uint32_t)tid >> 5;
    const uint32_t col = ((uint32_t)tid & 31u) * 8u;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t >= live)
        break;
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
            finite_or_zero(acc[t][e]);
      }
      __syncthreads();
      const uint32_t g_idx = (uint32_t)t * 16u + s_local;
      const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
      if (slot >= 0 && col < valid_cols) {
        const float* sp = stage + s_local * kStagePitch + col;
        const float4 lo = *reinterpret_cast<const float4*>(sp);
        const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
        if constexpr (kOutHalf) {
          *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                    (uint64_t)slot * m + block_col0 + col) =
              half8{(_Float16)lo.x, (_Float16)lo.y, (_Float16)lo.z,
                    (_Float16)lo.w, (_Float16)hi.x, (_Float16)hi.y,
                    (_Float16)hi.z, (_Float16)hi.w};
        } else {
          float* dst =
              static_cast<float*>(y) + (uint64_t)slot * m + block_col0 + col;
          *reinterpret_cast<float4*>(dst) = lo;
          *reinterpret_cast<float4*>(dst + 4) = hi;
        }
      }
    }
  }
}

/* 512-thread (16 waves, 0 spills) 160-slot coalesced routed MoE kernel for
 * prefill: covers up to 160 slots/expert in a single tile (-28% fewer expert
 * tiles than 128-slot on skewed T=4096 routing) with compile-time unrolled
 * 2-round GU and 10-subtile DN LDS-coalesced epilogues and superblock weight
 * prefetch on both Q4_K and Q6_K. */
constexpr int kSlotsWide1024 = 160;
constexpr int kSubTiles1024 = kSlotsWide1024 / 16;

template<int R>
__device__ __forceinline__ void store_gu_5sub_512(
    int live, int count, int tid, int mat, uint32_t wave_col, int lane, int h,
    uint32_t row0, uint32_t block_col0, uint32_t valid_cols, uint32_t m,
    uint8_t* smem, const int32_t* slot_of, const float* route_w, float limit,
    const float8 (&a)[5], void* y) {
  if (5 * R >= live)
    return;
  constexpr int kPairPitch = 128 + 8;
  float* up = reinterpret_cast<float*>(smem);
  _Float16* out_stage = reinterpret_cast<_Float16*>(smem);
  lds_barrier();
  if (mat) {
#pragma unroll
    for (int t = 0; t < 5; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        up[((wave_col * 5u + (uint32_t)t) * 8u + (uint32_t)e) * 32u +
           (uint32_t)lane] = a[t][e];
  }
  lds_barrier();
  _Float16 sw[5][8];
  if (!mat && row0 < m) {
#pragma unroll
    for (int t = 0; t < 5; ++t) {
      if (5 * R + t < live) {
        const int32_t slot = slot_of[(5 * R + t) * 16 + (lane & 15)];
        const float rw = (slot >= 0 && route_w) ? route_w[slot] : 1.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float gv = finite_or_zero(a[t][e]);
          const float uv = finite_or_zero(
              up[((wave_col * 5u + (uint32_t)t) * 8u + (uint32_t)e) * 32u +
                 (uint32_t)lane]);
          sw[t][e] = static_cast<_Float16>(swiglu_weighted(gv, uv, limit, rw));
        }
      }
    }
  }
  lds_barrier();
  if (!mat && row0 < m) {
#pragma unroll
    for (int t = 0; t < 5; ++t) {
      if (5 * R + t < live) {
        const int s_local = t * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          out_stage[s_local * kPairPitch + wave_col * 16u + 2 * e + h] =
              sw[t][e];
      }
    }
  }
  lds_barrier();
  const uint32_t col = ((uint32_t)tid & 15u) * 8u;
#pragma unroll
  for (int p = 0; p < 3; ++p) {
    const uint32_t s_out = ((uint32_t)tid >> 4) + (uint32_t)p * 32u;
    if (s_out < 80u) {
      const uint32_t g_idx = (uint32_t)R * 80u + s_out;
      const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
      if (slot >= 0 && col < valid_cols) {
        *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                  (uint64_t)slot * m + block_col0 + col) =
            *reinterpret_cast<const half8*>(out_stage + s_out * kPairPitch +
                                            col);
      }
    }
  }
}

template<int T, bool kOutHalf>
__device__ __forceinline__ void store_dn_tile_512(
    int live, int count, int tid, int wave, int lane, int h,
    uint32_t block_col0, uint32_t valid_cols, uint32_t m, float* stage,
    const int32_t* slot_of, const float8& acc_t, void* y) {
  if (T >= live)
    return;
  constexpr int kStagePitch = 256 + 8;
  lds_barrier();
#pragma unroll
  for (int e = 0; e < 8; ++e)
    stage[(lane & 15) * kStagePitch + wave * 16 + 2 * e + h] =
        finite_or_zero(acc_t[e]);
  lds_barrier();
  const uint32_t s_local = (uint32_t)tid >> 5;
  const uint32_t col = ((uint32_t)tid & 31u) * 8u;
  const uint32_t g_idx = (uint32_t)T * 16u + s_local;
  const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
  if (slot >= 0 && col < valid_cols) {
    const float* sp = stage + s_local * kStagePitch + col;
    const float4 lo = *reinterpret_cast<const float4*>(sp);
    const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
    if constexpr (kOutHalf) {
      *reinterpret_cast<half8*>(static_cast<_Float16*>(y) + (uint64_t)slot * m +
                                block_col0 + col) =
          half8{(_Float16)lo.x, (_Float16)lo.y, (_Float16)lo.z, (_Float16)lo.w,
                (_Float16)hi.x, (_Float16)hi.y, (_Float16)hi.z, (_Float16)hi.w};
    } else {
      float* dst =
          static_cast<float*>(y) + (uint64_t)slot * m + block_col0 + col;
      *reinterpret_cast<float4*>(dst) = lo;
      *reinterpret_cast<float4*>(dst + 4) = hi;
    }
  }
}

template<int R>
__device__ __forceinline__ void store_dn_5sub_half_512(
    int live, int count, int tid, int wave, int lane, int h,
    uint32_t block_col0, uint32_t valid_cols, uint32_t m, uint8_t* smem,
    const int32_t* slot_of, const float8 (&a)[5], void* y) {
  if (5 * R >= live)
    return;
  constexpr int kStagePitch = 256 + 8;
  _Float16* stage = reinterpret_cast<_Float16*>(smem);
  lds_barrier();
#pragma unroll
  for (int t = 0; t < 5; ++t) {
    if (5 * R + t < live) {
      const int s_local = t * 16 + (lane & 15);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stage[s_local * kStagePitch + wave * 16 + 2 * e + h] =
            static_cast<_Float16>(finite_or_zero(a[t][e]));
    }
  }
  lds_barrier();
  const uint32_t col = ((uint32_t)tid & 31u) * 8u;
#pragma unroll
  for (int p = 0; p < 5; ++p) {
    const uint32_t s_out = ((uint32_t)tid >> 5) + (uint32_t)p * 16u;
    const uint32_t g_idx = (uint32_t)R * 80u + s_out;
    const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
    if (slot >= 0 && col < valid_cols) {
      *reinterpret_cast<half8*>(static_cast<_Float16*>(y) + (uint64_t)slot * m +
                                block_col0 + col) =
          *reinterpret_cast<const half8*>(stage + s_out * kStagePitch + col);
    }
  }
}

template<typename F, bool kPair, bool kOutHalf, bool kStep41 = false>
__device__ __forceinline__ void routed_f16_160_512_impl(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kStageElems = kSlotsWide1024 * kActPitch;
  constexpr int kActBytes = 2 * kStageElems * 2;
  constexpr int kEpiBytes = (!kPair && kOutHalf)
                                ? 80 * (256 + 8) * 2
                                : 16 * (256 + 8) * 4;
  constexpr int kSmemBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  static_assert((kPair ? 80 * (128 + 8) * 2
                       : (kOutHalf ? 80 * (256 + 8) * 2
                                   : 16 * (256 + 8) * 4)) <= kSmemBytes);
  __shared__ __attribute__((aligned(16))) uint8_t smem[kSmemBytes];
  __shared__ int32_t slot_of[kSlotsWide1024];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kSlotsWide1024;
  const int count = min(kSlotsWide1024, bounds[expert + 1] - begin);
  if (count <= 0)
    return;
  int live = __builtin_amdgcn_readfirstlane((count + 15) / 16);
  asm volatile("" : "+s"(live));
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kSlotsWide1024)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  lds_barrier();

  const int mat = kPair ? (wave >> 3) : 0;
  const uint32_t wave_col = kPair ? (uint32_t)(wave & 7) : (uint32_t)wave;
  const uint32_t block_col0 = kPair ? blockIdx.x * 128u : blockIdx.x * 256u;
  const uint32_t row0 = block_col0 + wave_col * 16u;
  const uint32_t row = min(row0 + (uint32_t)(lane & 15), m - 1u);
  const uint64_t row_bytes = (uint64_t)k / 256u * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + (uint64_t)expert * expert_bytes + row * row_bytes;

  constexpr uint32_t kStageVecs = (uint32_t)(kSlotsWide1024 * 8);  // 1280
  uint32_t x_off[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const uint32_t idx = (uint32_t)tid + 512u * (uint32_t)c;
    const int32_t s_slot = idx < kStageVecs ? slot_of[idx >> 3] : -1;
    x_off[c] = s_slot >= 0
                   ? (uint32_t)(s_slot / (int)x_div) * k + (idx & 7u) * 8u
                   : 0xffffffffu;
  }

  _Float16* act = reinterpret_cast<_Float16*>(smem);
  constexpr int kAhead = F::kWide ? 1 : 2;
  u32x4 ring[kAhead][3];
  const auto fetch = [&](u32x4 (&slot)[3], uint32_t k0) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      slot[c] = (c < 2 || tid < 256) && x_off[c] != 0xffffffffu
                    ? *reinterpret_cast<const u32x4*>(x + (uint64_t)x_off[c] +
                                                      k0)
                    : u32x4{0u, 0u, 0u, 0u};
    }
  };
  const auto store = [&](const u32x4 (&slot)[3], int g) {
    _Float16* base = act + (g & 1) * kStageElems;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      if (x_off[c] != 0xffffffffu) {
        const uint32_t idx = (uint32_t)tid + 512u * (uint32_t)c;
        *reinterpret_cast<u32x4*>(
            base + act_at<kStep41>(idx >> 3, (idx & 7u) * 8u)) = slot[c];
      }
    }
  };

  float8 acc[kSubTiles1024];
#pragma unroll
  for (int t = 0; t < kSubTiles1024; ++t)
    acc[t] = float8{};

  const uint32_t blocks = k / 256u;
  struct EmptyLane {};
  std::conditional_t<!FH::kHalfBlock && !F::kWide, typename FH::Lane, EmptyLane>
      next{};
  if constexpr (!FH::kHalfBlock && !F::kWide) {
    next = FH::load(wr, h);
  }
#pragma unroll
  for (int a = 0; a < kAhead; ++a)
    if ((uint32_t)(a * kStageK) < k)
      fetch(ring[a], (uint32_t)(a * kStageK));
  int g = 0;
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename FH::Lane q{};
    if constexpr (FH::kHalfBlock) {
    } else if constexpr (!F::kWide) {
      q = next;
      if (sb + 1u < blocks)
        next = FH::load(wr + (uint64_t)(sb + 1u) * F::kBlockBytes, h);
    } else {
      q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes + 4 * 34, h);
      }
      const uint32_t k0 = sb * 256u + (uint32_t)stage * kStageK;
      store(ring[stage % kAhead], g);
      lds_barrier();
      if (k0 + (uint32_t)(kAhead * kStageK) < k)
        fetch(ring[stage % kAhead], k0 + (uint32_t)(kAhead * kStageK));
      const _Float16* cur = act + (g & 1) * kStageElems;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + (lane & 15)) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i)
                v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
#pragma unroll
          for (int t = 0; t < kSubTiles1024; ++t)
            if (t < live)
              acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                  acc[t]);
        }
      }
      ++g;
    }
  }

  if (block_col0 >= m)
    return;

  if constexpr (kPair) {
    const uint32_t valid_cols = min(128u, m - block_col0);
    const float8 r0[5] = {acc[0], acc[1], acc[2], acc[3], acc[4]};
    const float8 r1[5] = {acc[5], acc[6], acc[7], acc[8], acc[9]};
    store_gu_5sub_512<0>(live, count, tid, mat, wave_col, lane, h, row0,
                         block_col0, valid_cols, m, smem, slot_of, route_w,
                         limit, r0, y);
    store_gu_5sub_512<1>(live, count, tid, mat, wave_col, lane, h, row0,
                         block_col0, valid_cols, m, smem, slot_of, route_w,
                         limit, r1, y);
  } else if constexpr (kOutHalf) {
    const uint32_t valid_cols = min(256u, m - block_col0);
    const float8 r0[5] = {acc[0], acc[1], acc[2], acc[3], acc[4]};
    const float8 r1[5] = {acc[5], acc[6], acc[7], acc[8], acc[9]};
    store_dn_5sub_half_512<0>(live, count, tid, wave, lane, h, block_col0,
                              valid_cols, m, smem, slot_of, r0, y);
    store_dn_5sub_half_512<1>(live, count, tid, wave, lane, h, block_col0,
                              valid_cols, m, smem, slot_of, r1, y);
  } else {
    const uint32_t valid_cols = min(256u, m - block_col0);
    float* stage = reinterpret_cast<float*>(smem);
    store_dn_tile_512<0, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[0], y);
    store_dn_tile_512<1, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[1], y);
    store_dn_tile_512<2, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[2], y);
    store_dn_tile_512<3, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[3], y);
    store_dn_tile_512<4, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[4], y);
    store_dn_tile_512<5, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[5], y);
    store_dn_tile_512<6, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[6], y);
    store_dn_tile_512<7, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[7], y);
    store_dn_tile_512<8, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[8], y);
    store_dn_tile_512<9, false>(live, count, tid, wave, lane, h, block_col0,
                                valid_cols, m, stage, slot_of, acc[9], y);
  }
}

template<typename F, bool kPair, bool kOutHalf, bool kStep41 = false>
__global__ __launch_bounds__(kThreads, 1) void routed_f16_160_512_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  routed_f16_160_512_impl<F, kPair, kOutHalf, kStep41>(
      w0, w1, expert_bytes, x, x_div, rows, bounds, tiles, route_w, limit, y, m,
      k);
}

template<typename F, bool kStep41 = false>
__global__ __launch_bounds__(kThreads, 2) void routed_f16_160_dn_2wg_kernel(
    const uint8_t* __restrict__ w0, uint64_t expert_bytes,
    const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, void* __restrict__ y, uint32_t m,
    uint32_t k) {
  routed_f16_160_512_impl<F, false, true, kStep41>(
      w0, nullptr, expert_bytes, x, x_div, rows, bounds, tiles, nullptr, 0.0f,
      y, m, k);
}

/* Wide-bucket routed MoE kernel for full-chunk prefill (T >= 2048, where mean
 * slots/expert = 128): 192 slots per tile (12 subtiles of 16, 54 KiB LDS) keeps
 * 99.9%+ of experts in a single tile instead of splitting >128-slot buckets
 * across two tiles, while staging both paired SwiGLU and down outputs through
 * LDS into 16-byte coalesced vector writes (with optional FP16 down output). */
constexpr int kWideSlots = 192;

template<typename F, bool kPair, bool kOutHalf, bool kStep41 = false>
__global__ __launch_bounds__(kThreads) void routed_f16_wide_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kStageElems = kWideSlots * kActPitch;
  constexpr int kActBytes = 2 * kStageElems * 2;
  constexpr int kEpiBytes = kPair ? (32768 + 64 * (128 + 8) * 2)
                                  : 16 * (256 + 8) * 4;
  constexpr int kSmemBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) uint8_t smem[kSmemBytes];
  __shared__ int32_t slot_of[kWideSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kWideSlots;
  const int count = min(kWideSlots, bounds[expert + 1] - begin);
  if (count <= 0)
    return;
  int live = __builtin_amdgcn_readfirstlane((count + 15) / 16);
  asm volatile("" : "+s"(live));
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kWideSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  __syncthreads();

  const int mat = kPair ? wave / 8 : 0;
  const uint32_t block_col0 = kPair ? blockIdx.x * 128u : blockIdx.x * 256u;
  const uint32_t row0 =
      kPair ? block_col0 + (wave % 8) * 16u : block_col0 + wave * 16u;
  const uint32_t row = min(row0 + lane % 16, m - 1u);
  const uint64_t row_bytes = (uint64_t)k / 256u * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + (uint64_t)expert * expert_bytes + row * row_bytes;

  const _Float16* xp[3];
  uint32_t a_off[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const uint32_t idx = (uint32_t)tid + 512u * (uint32_t)c;
    const uint32_t st = idx >> 3;
    const uint32_t col8 = (idx & 7u) * 8u;
    const int32_t s_slot = slot_of[st];
    xp[c] = s_slot >= 0
                ? x + (uint64_t)(s_slot / (int)x_div) * k + col8
                : nullptr;
    a_off[c] = act_at<kStep41>(st, col8);
  }

  _Float16* act = reinterpret_cast<_Float16*>(smem);
  u32x4 ring[3];
  const auto fetch = [&](uint32_t k0) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      ring[c] = xp[c] ? *reinterpret_cast<const u32x4*>(xp[c] + k0)
                      : u32x4{0u, 0u, 0u, 0u};
    }
  };
  const auto store = [&](int g) {
    _Float16* base = act + (g & 1) * kStageElems;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      if (xp[c])
        *reinterpret_cast<u32x4*>(base + a_off[c]) = ring[c];
    }
  };

  float8 acc[12];
#pragma unroll
  for (int t = 0; t < 12; ++t)
    acc[t] = float8{};

  const uint32_t blocks = k / 256u;
  struct EmptyLane {};
  std::conditional_t<!FH::kHalfBlock && !F::kWide, typename FH::Lane, EmptyLane>
      next{};
  if constexpr (!FH::kHalfBlock && !F::kWide) {
    next = FH::load(wr, h);
  }
  fetch(0u);
  int g = 0;
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename FH::Lane q{};
    if constexpr (FH::kHalfBlock) {
    } else if constexpr (!F::kWide) {
      q = next;
      if (sb + 1u < blocks)
        next = FH::load(wr + (uint64_t)(sb + 1u) * F::kBlockBytes, h);
    } else {
      q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + (uint64_t)sb * F::kBlockBytes + 4 * 34, h);
      }
      const uint32_t k0 = sb * 256u + (uint32_t)stage * kStageK;
      store(g);
      lds_barrier();
      if (k0 + kStageK < k)
        fetch(k0 + kStageK);
      const _Float16* cur = act + (g & 1) * kStageElems;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i)
            words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + lane % 16) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i)
                v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
#pragma unroll
          for (int t = 0; t < 12; ++t)
            if (t < live)
              acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                  acc[t]);
        }
      }
      ++g;
    }
  }

  if (block_col0 >= m)
    return;

  if constexpr (kPair) {
    constexpr int kPairPitch = 128 + 8;
    static_assert(32768 + 64 * kPairPitch * 2 <= kSmemBytes);
    float* up = reinterpret_cast<float*>(smem);
    _Float16* out_stage = reinterpret_cast<_Float16*>(smem + 32768);
    const uint32_t valid_cols = min(128u, m - block_col0);
    const uint32_t col = ((uint32_t)tid & 15u) * 8u;
#pragma unroll
    for (int round = 0; round < 3; ++round) {
      if (round * 4 >= live)
        break;
      __syncthreads();
      if (mat) {
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane] =
                acc[4 * round + t][e];
      }
      __syncthreads();
      if (!mat && row0 < m) {
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          if (4 * round + t >= live)
            continue;
          const int s_local = t * 16 + lane % 16;
          const int32_t slot = slot_of[round * 64 + s_local];
          if (slot < 0)
            continue;
          const float rw = route_w ? route_w[slot] : 1.0f;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float gv = finite_or_zero(acc[4 * round + t][e]);
            const float uv =
                finite_or_zero(up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane]);
            out_stage[s_local * kPairPitch + (wave % 8) * 16 + 2 * e + h] =
                static_cast<_Float16>(swiglu_weighted(gv, uv, limit, rw));
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const uint32_t s_local = ((uint32_t)tid >> 4) + (uint32_t)pass * 32u;
        const uint32_t g_idx = (uint32_t)round * 64u + s_local;
        const int32_t slot = g_idx < (uint32_t)count ? slot_of[g_idx] : -1;
        if (slot >= 0 && col < valid_cols) {
          *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                    (uint64_t)slot * m + block_col0 + col) =
              *reinterpret_cast<const half8*>(out_stage + s_local * kPairPitch +
                                              col);
        }
      }
    }
  } else {
    constexpr int kStagePitch = 256 + 8;
    static_assert(16 * kStagePitch * 4 <= kSmemBytes);
    float* stage = reinterpret_cast<float*>(smem);
    const uint32_t valid_cols = min(256u, m - block_col0);
    const uint32_t s_local = (uint32_t)tid >> 5;
    const uint32_t col = ((uint32_t)tid & 31u) * 8u;
    // Step 28 Track 4: guard with uniform `if (t < live)` instead of `break` so
    // LLVM unrolls `t = 0..11` with constant acc[t] indices (eliminates 416 B
    // private scratch / 410 scratch instructions per thread).
#pragma unroll
    for (int t = 0; t < 12; ++t) {
      if (t < live) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
              finite_or_zero(acc[t][e]);
        }
        __syncthreads();
        const int32_t slot = slot_of[t * 16 + s_local];
        if (slot >= 0 && col < valid_cols) {
          const float* sp = stage + s_local * kStagePitch + col;
          const float4 lo = *reinterpret_cast<const float4*>(sp);
          const float4 hi = *reinterpret_cast<const float4*>(sp + 4);
          if constexpr (kOutHalf) {
            *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                      (uint64_t)slot * m + block_col0 + col) =
                half8{(_Float16)lo.x, (_Float16)lo.y, (_Float16)lo.z,
                      (_Float16)lo.w, (_Float16)hi.x, (_Float16)hi.y,
                      (_Float16)hi.z, (_Float16)hi.w};
          } else {
            float* dst =
                static_cast<float*>(y) + (uint64_t)slot * m + block_col0 + col;
            *reinterpret_cast<float4*>(dst) = lo;
            *reinterpret_cast<float4*>(dst + 4) = hi;
          }
        }
      }
    }
  }
}

template<typename F>
int routed_wide_launch(const void* w, const void* w_up, uint64_t expert_bytes,
                       const void* x, uint32_t x_div, const int32_t* rows,
                       const int32_t* bounds, const int32_t* tiles,
                       uint32_t n_tiles, const float* route_w, float limit,
                       void* y, uint32_t m, uint32_t k, int out_half,
                       hipStream_t stream) {
  const auto* a = static_cast<const uint8_t*>(w);
  const auto* b = static_cast<const uint8_t*>(w_up);
  const auto* xh = static_cast<const _Float16*>(x);
  const auto launch = [&]<bool kStep41>() {
    if (w_up) {
      routed_f16_wide_kernel<F, true, true, kStep41>
          <<<dim3((m + 127u) / 128u, n_tiles), kThreads, 0, stream>>>(
              a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
              limit, y, m, k);
    } else if (out_half) {
      routed_f16_wide_kernel<F, false, true, kStep41>
          <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
              a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles, nullptr,
              0.0f, y, m, k);
    } else {
      routed_f16_wide_kernel<F, false, false, kStep41>
          <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
              a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles, nullptr,
              0.0f, y, m, k);
    }
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    std::fprintf(stderr, "[hy4_f16_routed_wide] hip error: %s\n",
                 hipGetErrorString(err));
  }
  return err == hipSuccess ? 0 : 1;
}

template<typename F, bool kSmall>
int routed_launch(const void* w, const void* w_up, uint64_t expert_bytes,
                  const void* x, uint32_t x_div, const int32_t* rows,
                  const int32_t* bounds, const int32_t* tiles, uint32_t n_tiles,
                  const float* route_w, float limit, void* y, uint32_t m,
                  uint32_t k, hipStream_t stream) {
  const auto* a = static_cast<const uint8_t*>(w);
  const auto* b = static_cast<const uint8_t*>(w_up);
  const auto* xh = static_cast<const _Float16*>(x);
  const auto launch = [&]<bool kStep41>() {
    if constexpr (kSmall) {
      if (w_up)
        routed_f16_small_kernel<F, _Float16, true, kStep41>
            <<<dim3((m + 31) / 32, n_tiles), kSmallThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      else
        routed_f16_small_kernel<F, _Float16, false, kStep41>
            <<<dim3((m + 63) / 64, n_tiles), kSmallThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
    } else {
      if (w_up)
        routed_f16_kernel<F, _Float16, true, false, false, kStep41>
            <<<dim3((m + 127) / 128, n_tiles), kThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      else
        routed_f16_kernel<F, _Float16, false, false, false, kStep41>
            <<<dim3((m + 255) / 256, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
    }
  };
  if (step41_f16_swizzle_enabled())
    launch.template operator()<true>();
  else
    launch.template operator()<false>();
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    std::fprintf(stderr, "[hy4_f16_routed] hip error: %s\n",
                 hipGetErrorString(err));
  }
  return err == hipSuccess ? 0 : 1;
}

template<bool kSmall>
int routed_run(int type, const void* w, const void* w_up,
               uint64_t expert_bytes, const void* x, uint32_t x_div,
               const int32_t* rows, const int32_t* bounds, const int32_t* tiles,
               uint32_t n_tiles, const float* route_w, float limit, void* y,
               uint32_t m, uint32_t k, hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || m % 16 != 0 || n_tiles == 0 || x_div == 0 ||
      w == nullptr || x == nullptr || rows == nullptr || bounds == nullptr ||
      tiles == nullptr || y == nullptr) {
    std::fprintf(stderr,
                 "[hy4_f16_routed] bad args type=%d m=%u k=%u tiles=%u "
                 "x_div=%u w=%p x=%p rows=%p bounds=%p tilesp=%p y=%p\n",
                 type, m, k, n_tiles, x_div, w, x, rows, bounds, tiles, y);
    return 1;
  }
  switch (type) {
    case HY4_TYPE_Q8_0:
      return routed_launch<Q8, kSmall>(w, w_up, expert_bytes, x, x_div, rows,
                                       bounds, tiles, n_tiles, route_w, limit,
                                       y, m, k, stream);
    case HY4_TYPE_Q4_K:
      return routed_launch<Q4K, kSmall>(w, w_up, expert_bytes, x, x_div, rows,
                                        bounds, tiles, n_tiles, route_w, limit,
                                        y, m, k, stream);
    case HY4_TYPE_Q6_K:
      return routed_launch<Q6K, kSmall>(w, w_up, expert_bytes, x, x_div, rows,
                                        bounds, tiles, n_tiles, route_w, limit,
                                        y, m, k, stream);
    default:
      std::fprintf(stderr, "[hy4_f16_routed] unsupported type %d\n", type);
      return 1;
  }
}

// Build the routed tile map on the GPU directly from ExpertCounts so
// prefill/verify passes do not stall on host readback and tile upload.
__global__ void f16_routed_tiles_gpu_kernel(const uint32_t* __restrict__ counts,
                                            uint32_t n_experts,
                                            uint32_t tile_slots,
                                            int32_t* __restrict__ tiles,
                                            uint32_t max_tiles) {
  constexpr uint32_t kBlock = 256;
  __shared__ uint32_t s_scan[kBlock];
  __shared__ uint32_t s_carry;
  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < max_tiles; i += kBlock) {
    tiles[i] = -1;
  }
  if (tid == 0) s_carry = 0;
  __syncthreads();
  for (uint32_t base = 0; base < n_experts; base += kBlock) {
    const uint32_t e = base + tid;
    const uint32_t c = e < n_experts ? counts[e] : 0;
    const uint32_t nt = c > 0 ? (c + tile_slots - 1) / tile_slots : 0;
    s_scan[tid] = nt;
    __syncthreads();
    for (uint32_t s = 1; s < kBlock; s <<= 1) {
      const uint32_t add = tid >= s ? s_scan[tid - s] : 0;
      __syncthreads();
      if (tid >= s) s_scan[tid] += add;
      __syncthreads();
    }
    const uint32_t off = s_carry + (tid > 0 ? s_scan[tid - 1] : 0);
    if (tid == kBlock - 1) s_carry += s_scan[tid];
    __syncthreads();
    if (e < n_experts) {
      for (uint32_t j = 0; j < nt; ++j) {
        if (off + j < max_tiles) {
          tiles[off + j] = static_cast<int32_t>(e | (j << 16));
        }
      }
    }
  }
}

/* Fused single-launch MoE routing plan + FP16 activation narrowing for T <= 64
 * (slots <= 2048, n_experts = 512): Block 0 computes counts, 16-row padded
 * bounds, tile map, and slot scatter in LDS; Blocks 1..N narrow x_f32 ->
 * x_f16 in parallel. */
__global__ __launch_bounds__(512) void moe_prep_and_narrow_f16_kernel(
    const int32_t* __restrict__ ids, uint32_t slots, uint32_t tile_slots,
    int32_t* __restrict__ pad_bounds, int32_t* __restrict__ rows_slot,
    int32_t* __restrict__ tiles, uint32_t max_tiles,
    const float* __restrict__ x_f32, _Float16* __restrict__ x_f16,
    uint32_t x_vecs) {
  if (blockIdx.x >= 1u) {
    const uint32_t stride = (gridDim.x - 1u) * 512u;
    for (uint32_t v = (blockIdx.x - 1u) * 512u + threadIdx.x; v < x_vecs;
         v += stride) {
      const float* src = x_f32 + static_cast<uint64_t>(v) * 8u;
      const float4 a = *reinterpret_cast<const float4*>(src);
      const float4 b = *reinterpret_cast<const float4*>(src + 4u);
      *reinterpret_cast<half8*>(x_f16 + static_cast<uint64_t>(v) * 8u) =
          half8{static_cast<_Float16>(a.x), static_cast<_Float16>(a.y),
                static_cast<_Float16>(a.z), static_cast<_Float16>(a.w),
                static_cast<_Float16>(b.x), static_cast<_Float16>(b.y),
                static_cast<_Float16>(b.z), static_cast<_Float16>(b.w)};
    }
    return;
  }

  __shared__ uint32_t s_counts[512];
  __shared__ uint32_t s_cursors[512];
  __shared__ int32_t s_bounds[513];
  __shared__ uint32_t s_scan_pad[512];
  __shared__ uint32_t s_scan_nt[512];
  const uint32_t tid = threadIdx.x;
  s_counts[tid] = 0u;
  s_cursors[tid] = 0u;
  __syncthreads();

  for (uint32_t s = tid; s < slots; s += 512u) {
    const int32_t id = ids[s];
    if (id >= 0 && static_cast<uint32_t>(id) < 512u) {
      atomicAdd(&s_counts[id], 1u);
    }
  }
  __syncthreads();

  const uint32_t c = s_counts[tid];
  const uint32_t padded = (c + 15u) & ~15u;
  const uint32_t nt = c > 0u ? (c + tile_slots - 1u) / tile_slots : 0u;
  s_scan_pad[tid] = padded;
  s_scan_nt[tid] = nt;
  __syncthreads();

  for (uint32_t step = 1u; step < 512u; step <<= 1u) {
    const uint32_t add_p = tid >= step ? s_scan_pad[tid - step] : 0u;
    const uint32_t add_t = tid >= step ? s_scan_nt[tid - step] : 0u;
    __syncthreads();
    if (tid >= step) {
      s_scan_pad[tid] += add_p;
      s_scan_nt[tid] += add_t;
    }
    __syncthreads();
  }

  const int32_t b0 = tid > 0u ? static_cast<int32_t>(s_scan_pad[tid - 1u]) : 0;
  s_bounds[tid] = b0;
  pad_bounds[tid] = b0;
  if (tid == 511u) {
    const int32_t b_end = static_cast<int32_t>(s_scan_pad[511u]);
    s_bounds[512u] = b_end;
    pad_bounds[512u] = b_end;
  }

  const uint32_t toff = tid > 0u ? s_scan_nt[tid - 1u] : 0u;
  const uint32_t total_tiles = s_scan_nt[511u];
  for (uint32_t j = 0u; j < nt; ++j) {
    if (toff + j < max_tiles) {
      tiles[toff + j] = static_cast<int32_t>(tid | (j << 16));
    }
  }
  for (uint32_t i = total_tiles + tid; i < max_tiles; i += 512u) {
    tiles[i] = -1;
  }
  __syncthreads();

  const int32_t b1 = s_bounds[tid + 1u];
  for (int32_t r = b0 + static_cast<int32_t>(c); r < b1; ++r) {
    rows_slot[r] = -1;
  }
  for (uint32_t s = tid; s < slots; s += 512u) {
    const int32_t id = ids[s];
    if (id >= 0 && static_cast<uint32_t>(id) < 512u) {
      const uint32_t off = atomicAdd(&s_cursors[id], 1u);
      rows_slot[s_bounds[id] + static_cast<int32_t>(off)] =
          static_cast<int32_t>(s);
    }
  }
}

/* High-occupancy 2-WG/WGP coalesced small-bucket routed MoE kernel for
 * T=2..64 (16-slot or 32-slot buckets): <= 17 KiB LDS allows 2 WGs/WGP
 * (32 waves/WGP) while coalesced epilogues eliminate per-element scattered
 * writes and optionally emit FP16 down outputs for hy4_moe_weighted_sum_f16. */
template<typename F, int kSubTiles, bool kPair, bool kOutHalf,
         bool kStep41 = false>
__global__ __launch_bounds__(kThreads, kSubTiles == 1 ? 4 : 2) void routed_f16_small512_kernel(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    uint64_t expert_bytes, const _Float16* __restrict__ x, uint32_t x_div,
    const int32_t* __restrict__ rows, const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tiles, const float* __restrict__ route_w,
    float limit, void* __restrict__ y, uint32_t m, uint32_t k) {
  using FH = std::conditional_t<kStep41 && std::is_same_v<F, Q8>, Q8Half, F>;
  static_assert(kSubTiles == 1 || kSubTiles == 2);
  constexpr int kTileSlots = 16 * kSubTiles;
  constexpr int kActPitch = kStep41 ? kStageK : kPitch;
  constexpr int kStageElems = kTileSlots * kActPitch;
  constexpr int kActBytes = 2 * kStageElems * 2;
  constexpr int kUpBytes = 8 * kSubTiles * 8 * 32 * 4;
  constexpr int kPairPitch = 128 + 8;
  constexpr int kDnPitch = 256 + 8;
  constexpr int kDnStageBytes = 16 * kDnPitch * (kOutHalf ? 2 : 4);
  constexpr int kSmemBytes =
      kPair ? (kUpBytes > kActBytes ? kUpBytes : kActBytes)
            : (kDnStageBytes > kActBytes ? kDnStageBytes : kActBytes);
  static_assert(!kPair || (kTileSlots * kPairPitch * 2 <= kSmemBytes));
  static_assert(kPair || (kDnStageBytes <= kSmemBytes));

  __shared__ __attribute__((aligned(16))) uint8_t smem[kSmemBytes];
  __shared__ int32_t slot_of[kTileSlots];

  const int tile = tiles[blockIdx.y];
  if (tile < 0) return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kTileSlots;
  const int count = min(kTileSlots, bounds[expert + 1] - begin);
  if (count <= 0) return;
  int live = __builtin_amdgcn_readfirstlane((count + 15) / 16);
  asm volatile("" : "+s"(live));

  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kTileSlots) {
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  }
  __syncthreads();

  const int mat = kPair ? wave / 8 : 0;
  const uint32_t block_col0 = kPair ? blockIdx.x * 128u : blockIdx.x * 256u;
  const uint32_t row0 =
      kPair ? block_col0 + (wave % 8) * 16u : block_col0 + wave * 16u;
  const uint32_t row = min(row0 + lane % 16, m - 1u);
  const uint64_t row_bytes = static_cast<uint64_t>(k) / 256u * F::kBlockBytes;
  const uint8_t* wr =
      (mat ? w1 : w0) + static_cast<uint64_t>(expert) * expert_bytes +
      row * row_bytes;

  constexpr int kLoadThreads = kTileSlots * 8;
  const uint32_t st = static_cast<uint32_t>(tid) >> 3;
  const uint32_t col8 = (static_cast<uint32_t>(tid) & 7u) * 8u;
  const int32_t s_slot = (tid < kLoadThreads) ? slot_of[st] : -1;
  const _Float16* xp =
      s_slot >= 0
          ? x + static_cast<uint64_t>(s_slot / static_cast<int>(x_div)) * k +
                col8
          : nullptr;
  const uint32_t a_off = act_at<kStep41>(st, col8);

  _Float16* act = reinterpret_cast<_Float16*>(smem);
  constexpr int kAhead = F::kWide ? 1 : 2;
  u32x4 x_ring[kAhead]{};
  const auto fetch = [&](u32x4& reg, uint32_t k0) {
    reg = xp ? *reinterpret_cast<const u32x4*>(xp + k0) : u32x4{0u, 0u, 0u, 0u};
  };
  const auto store = [&](const u32x4& reg, int g) {
    if (xp) {
      *reinterpret_cast<u32x4*>(act + (g & 1) * kStageElems + a_off) = reg;
    }
  };

  float8 acc[kSubTiles];
#pragma unroll
  for (int t = 0; t < kSubTiles; ++t) acc[t] = float8{};

  const uint32_t blocks = k / 256u;
  constexpr bool kPrefetchW = !F::kWide || (kSubTiles == 1);
  struct EmptyLane {};
  std::conditional_t<!FH::kHalfBlock && kPrefetchW, typename FH::Lane,
                     EmptyLane>
      next{};
  if constexpr (!FH::kHalfBlock && kPrefetchW) {
    next = FH::load(wr, h);
  }
#pragma unroll
  for (int a = 0; a < kAhead; ++a) {
    if (static_cast<uint32_t>(a) * kStageK < k) {
      fetch(x_ring[a], static_cast<uint32_t>(a) * kStageK);
    }
  }
  int g = 0;
  for (uint32_t sb = 0; sb < blocks; ++sb) {
    typename FH::Lane q{};
    if constexpr (FH::kHalfBlock) {
    } else if constexpr (kPrefetchW) {
      q = next;
      if (sb + 1u < blocks) {
        next = FH::load(wr + static_cast<uint64_t>(sb + 1u) * F::kBlockBytes, h);
      }
    } else {
      q = FH::load(wr + static_cast<uint64_t>(sb) * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stage = 0; stage < 4; ++stage) {
      if constexpr (FH::kHalfBlock) {
        if (stage == 0)
          q = FH::load(wr + static_cast<uint64_t>(sb) * F::kBlockBytes, h);
        else if (stage == 2)
          q = FH::load(wr + static_cast<uint64_t>(sb) * F::kBlockBytes + 4 * 34,
                       h);
      }
      const uint32_t k0 = sb * 256u + static_cast<uint32_t>(stage) * kStageK;
      store(x_ring[stage % kAhead], g);
      lds_barrier();
      if (k0 + static_cast<uint32_t>(kAhead) * kStageK < k) {
        fetch(x_ring[stage % kAhead],
              k0 + static_cast<uint32_t>(kAhead) * kStageK);
      }
      const _Float16* cur = act + (g & 1) * kStageElems;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stage * 2 + jj;
        const uint32_t affine = FH::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          FH::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          const auto frag = [&](int t) {
            if constexpr (kStep41) {
              const uint32_t a_row =
                  static_cast<uint32_t>(t * 16 + (lane & 15));
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row, static_cast<uint32_t>(kk + 8 * h)));
              const uint4 oth = *reinterpret_cast<const uint4*>(
                  cur + act_at<true>(a_row,
                                     static_cast<uint32_t>(kk + 8 * (1 - h))));
              const uint32_t v[8] = {own.x, own.y, own.z, own.w,
                                     oth.x, oth.y, oth.z, oth.w};
              return __builtin_bit_cast(half16, v);
            } else {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + (lane & 15)) * kPitch + kk + 8 * h);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            }
          };
#pragma unroll
          for (int t = 0; t < kSubTiles; ++t) {
            if (t < live) {
              acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                  acc[t]);
            }
          }
        }
      }
      ++g;
    }
  }

  if (block_col0 >= m) return;

  if constexpr (kPair) {
    float* up = reinterpret_cast<float*>(smem);
    _Float16* out_stage = reinterpret_cast<_Float16*>(smem);
    const uint32_t valid_cols = min(128u, m - block_col0);
    __syncthreads();
    if (mat) {
#pragma unroll
      for (int t = 0; t < kSubTiles; ++t) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          up[(((wave % 8) * kSubTiles + t) * 8 + e) * 32 + lane] = acc[t][e];
        }
      }
    }
    __syncthreads();
    _Float16 sw[kSubTiles][8];
    if (!mat && row0 < m) {
#pragma unroll
      for (int t = 0; t < kSubTiles; ++t) {
        if (t < live) {
          const int32_t slot = slot_of[t * 16 + (lane & 15)];
          const float rw = (slot >= 0 && route_w) ? route_w[slot] : 1.0f;
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float gv = finite_or_zero(acc[t][e]);
            const float uv = finite_or_zero(
                up[(((wave % 8) * kSubTiles + t) * 8 + e) * 32 + lane]);
            sw[t][e] = static_cast<_Float16>(swiglu_weighted(gv, uv, limit, rw));
          }
        }
      }
    }
    __syncthreads();
    if (!mat && row0 < m) {
#pragma unroll
      for (int t = 0; t < kSubTiles; ++t) {
        if (t < live) {
          const int s_local = t * 16 + (lane & 15);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            out_stage[s_local * kPairPitch + (wave % 8) * 16 + 2 * e + h] =
                sw[t][e];
          }
        }
      }
    }
    __syncthreads();
    if (tid < kTileSlots * 16) {
      const uint32_t s_out = static_cast<uint32_t>(tid) >> 4;
      const uint32_t col = (static_cast<uint32_t>(tid) & 15u) * 8u;
      const int32_t slot =
          s_out < static_cast<uint32_t>(count) ? slot_of[s_out] : -1;
      if (slot >= 0 && col < valid_cols) {
        *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                  static_cast<uint64_t>(slot) * m + block_col0 +
                                  col) =
            *reinterpret_cast<const half8*>(out_stage + s_out * kPairPitch +
                                            col);
      }
    }
  } else {
    const uint32_t valid_cols = min(256u, m - block_col0);
    const uint32_t s_local = static_cast<uint32_t>(tid) >> 5;
    const uint32_t col = (static_cast<uint32_t>(tid) & 31u) * 8u;
    if constexpr (kOutHalf) {
      _Float16* stage_h = reinterpret_cast<_Float16*>(smem);
#pragma unroll
      for (int t = 0; t < kSubTiles; ++t) {
        if (t >= live) break;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          stage_h[(lane % 16) * kDnPitch + wave * 16 + 2 * e + h] =
              static_cast<_Float16>(finite_or_zero(acc[t][e]));
        }
        __syncthreads();
        const uint32_t g_idx = static_cast<uint32_t>(t) * 16u + s_local;
        const int32_t slot =
            g_idx < static_cast<uint32_t>(count) ? slot_of[g_idx] : -1;
        if (slot >= 0 && col < valid_cols) {
          *reinterpret_cast<half8*>(static_cast<_Float16*>(y) +
                                    static_cast<uint64_t>(slot) * m +
                                    block_col0 + col) =
              *reinterpret_cast<const half8*>(stage_h + s_local * kDnPitch +
                                              col);
        }
      }
    } else {
      float* stage = reinterpret_cast<float*>(smem);
#pragma unroll
      for (int t = 0; t < kSubTiles; ++t) {
        if (t >= live) break;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          stage[(lane % 16) * kDnPitch + wave * 16 + 2 * e + h] =
              finite_or_zero(acc[t][e]);
        }
        __syncthreads();
        const uint32_t g_idx = static_cast<uint32_t>(t) * 16u + s_local;
        const int32_t slot =
            g_idx < static_cast<uint32_t>(count) ? slot_of[g_idx] : -1;
        if (slot >= 0 && col < valid_cols) {
          const float* sp = stage + s_local * kDnPitch + col;
          float* dst = static_cast<float*>(y) +
                       static_cast<uint64_t>(slot) * m + block_col0 + col;
          *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(sp);
          *reinterpret_cast<float4*>(dst + 4) =
              *reinterpret_cast<const float4*>(sp + 4);
        }
      }
    }
  }
}

struct HeadArgmaxScratch {
  static constexpr uint32_t kMaxBlocks = 4096u;  // up to 131072 rows / 32
  // Step 27: 96 rows of verify capacity (12 sessions x 8 rows). The head
  // kernels themselves stay compiled for at most kHeadChunkTokens rows, so the
  // wider capacity costs scratch (1 MiB more) but no VGPR and no LDS.
  static constexpr uint32_t kMaxTokens = 96u;
  // Rows one head launch may cover; hy4_head_argmax runs the head in chunks of
  // this size and reduces over the whole token range afterwards.
  static constexpr uint32_t kHeadChunkTokens = 64u;
  static constexpr size_t kValsBytes =
      static_cast<size_t>(kMaxBlocks) * kMaxTokens * sizeof(float);
  static constexpr size_t kIdxsBytes =
      static_cast<size_t>(kMaxBlocks) * kMaxTokens * sizeof(int32_t);
  float* vals = nullptr;
  int32_t* idxs = nullptr;
};

static HeadArgmaxScratch g_head_argmax_scratch;
static std::atomic<bool> g_head_argmax_ready{false};

HeadArgmaxScratch& head_argmax_scratch() {
  static std::once_flag once;
  std::call_once(once, []() {
    if (hipMalloc(&g_head_argmax_scratch.vals,
                  HeadArgmaxScratch::kValsBytes) != hipSuccess ||
        hipMalloc(&g_head_argmax_scratch.idxs,
                  HeadArgmaxScratch::kIdxsBytes) != hipSuccess) {
      if (g_head_argmax_scratch.vals) (void)hipFree(g_head_argmax_scratch.vals);
      if (g_head_argmax_scratch.idxs) (void)hipFree(g_head_argmax_scratch.idxs);
      g_head_argmax_scratch.vals = nullptr;
      g_head_argmax_scratch.idxs = nullptr;
    }
    g_head_argmax_ready.store(
        g_head_argmax_scratch.vals != nullptr &&
            g_head_argmax_scratch.idxs != nullptr,
        std::memory_order_release);
  });
  return g_head_argmax_scratch;
}

inline HeadArgmaxScratch* acquire_head_argmax_scratch(hipStream_t stream) {
  if (stream != nullptr) {
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap) == hipSuccess &&
        cap != hipStreamCaptureStatusNone) {
      // Must already be pre-warmed before stream capture begins; never
      // hipMalloc mid-capture.
      if (!g_head_argmax_ready.load(std::memory_order_acquire)) {
        return nullptr;
      }
      return &g_head_argmax_scratch;
    }
  }
  HeadArgmaxScratch& s = head_argmax_scratch();
  if (s.vals == nullptr || s.idxs == nullptr) return nullptr;
  return &s;
}

/* 64-value BF16 stage (128 bytes per row per stage): each half-wave loads four
 * 16-byte vectors (8 bf16 values each) per stage and converts exact normal
 * bf16 -> fp32 -> fp16 into registers, keeping VGPR footprint small (~32 VGPRs
 * with prefetch) while preserving 10-bit mantissa precision on x. */
struct Bf16Stage {
  u32x4 v[4];
  static __device__ __forceinline__ Bf16Stage load(const uint8_t* wr,
                                                   uint32_t stage_idx, int h) {
    const uint8_t* p = wr + static_cast<uint64_t>(stage_idx) * 128ull + 16 * h;
    Bf16Stage s;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      s.v[u] = *reinterpret_cast<const u32x4*>(p + 32 * u);
    }
    return s;
  }
  static __device__ __forceinline__ void decode8(const Bf16Stage& s, int u,
                                                 uint32_t* out) {
    const u32x4 raw = s.v[u];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f0 = __builtin_bit_cast(float, raw[i] << 16);
      const float f1 = __builtin_bit_cast(float, raw[i] & 0xffff0000u);
      out[i] = __builtin_bit_cast(uint32_t,
                                  half2_t{static_cast<_Float16>(f0),
                                          static_cast<_Float16>(f1)});
    }
  }
};

struct F16Stage {
  u32x4 v[4];
  static __device__ __forceinline__ F16Stage load(const uint8_t* wr,
                                                  uint32_t stage_idx, int h) {
    const uint8_t* p = wr + static_cast<uint64_t>(stage_idx) * 128ull + 16 * h;
    F16Stage s;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      s.v[u] = *reinterpret_cast<const u32x4*>(p + 32 * u);
    }
    return s;
  }
  static __device__ __forceinline__ void decode8(const F16Stage& s, int u,
                                                 uint32_t* out) {
    const u32x4 raw = s.v[u];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      out[i] = raw[i];
    }
  }
};

template<int kTiles, typename Stage = Bf16Stage>
__global__ __launch_bounds__(kSmallThreads) void head_argmax_bf16_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16 * kTiles;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * k * 2ull;
  const uint32_t rows16 = (n + 15u) / 16u;
  int live = __builtin_amdgcn_readfirstlane(
      static_cast<int>(rows16 < kTiles ? rows16 : kTiles));
  asm volatile("" : "+s"(live));

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const float* xp[kTiles];
#pragma unroll
  for (int c = 0; c < kTiles; ++c) {
    xp[c] = x + static_cast<uint64_t>(min(16u * c + r0, n - 1u)) * k + 8u * sh;
  }
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  u32x4 x_next[2 * kTiles];
  const auto fetch_x = [&](uint32_t k0) {
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      const u32x4* src = reinterpret_cast<const u32x4*>(xp[c] + k0);
      x_next[2 * c] = src[0];
      x_next[2 * c + 1] = src[1];
    }
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      const float4 a = __builtin_bit_cast(float4, x_next[2 * c]);
      const float4 b = __builtin_bit_cast(float4, x_next[2 * c + 1]);
      *reinterpret_cast<half8*>(as + c * 16 * kPitch) = half8{
          (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
          (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
    }
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  const uint32_t n_stages = k / kStageK;
  Stage w_next = Stage::load(wr, 0u, h);
  fetch_x(0u);
  for (uint32_t s = 0; s < n_stages; ++s) {
    const Stage ws = w_next;
    store_x(static_cast<int>(s));
    lds_barrier();
    if (s + 1u < n_stages) {
      w_next = Stage::load(wr, s + 1u, h);
      fetch_x((s + 1u) * kStageK);
    }
    const _Float16* cur = act + (s & 1u) * kTok * kPitch;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint32_t words[8];
      Stage::decode8(ws, u, words);
#pragma unroll
      for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
      const half16 b = __builtin_bit_cast(half16, words);
      const int kk = u * 16;
#pragma unroll
      for (int t = 0; t < kTiles; ++t) {
        if (t < live) {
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

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
          finite_or_zero(acc[t][e]);
    }
    __syncthreads();
    const uint32_t token = t * 16u + s_token;
    float best_v = -__builtin_inff();
    int32_t best_i = 0;
    if (token < n) {
      const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t col_local = s_col + i;
        if (col_local < valid) {
          const float v = row_s[i];
          if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(block * kSmallRows + col_local);
          }
        }
      }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane32 ^ off) << 2, __builtin_bit_cast(int, best_v)));
      const int32_t oi =
          __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, best_i);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (sub == 0u && token < n) {
      const uint64_t at = static_cast<uint64_t>(token) * blocks + block;
      block_vals[at] = best_v;
      block_idxs[at] = best_i;
    }
  }
}

template<typename F, int kTiles>
__global__ __launch_bounds__(kSmallThreads) void head_argmax_quant_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16 * kTiles;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint64_t row_bytes = static_cast<uint64_t>(k / 256u) * F::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * row_bytes;
  const uint32_t rows16 = (n + 15u) / 16u;
  int live = __builtin_amdgcn_readfirstlane(
      static_cast<int>(rows16 < kTiles ? rows16 : kTiles));
  asm volatile("" : "+s"(live));

  // For kTiles == 4 with wide Q8 weights, load only the current 32-value
  // sub-block (5 VGPRs vs 36 VGPRs for a full Q8Lane) and drop x_next[] so the
  // kernel compiles strictly zero-spill (PRIV=0, VSP=0).
  constexpr bool kStreamQ8 = kTiles == 4 && std::is_same_v<F, Q8>;
  constexpr bool kLazyWeight =
      kTiles == 4 && sizeof(typename F::Lane) > 80;
  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  const float* xp[kLazyWeight ? 1 : kTiles];
  if constexpr (!kLazyWeight) {
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      xp[c] =
          x + static_cast<uint64_t>(min(16u * c + r0, n - 1u)) * k + 8u * sh;
    }
  }

  u32x4 x_next[kLazyWeight ? 1 : 2 * kTiles];
  const auto fetch_x = [&](uint32_t k0) {
    if constexpr (!kLazyWeight) {
#pragma unroll
      for (int c = 0; c < kTiles; ++c) {
        const u32x4* src = reinterpret_cast<const u32x4*>(xp[c] + k0);
        x_next[2 * c] = src[0];
        x_next[2 * c + 1] = src[1];
      }
    }
  };
  const auto store_x = [&](int g, uint32_t k0) {
    _Float16* as = (g & 1) ? as1 : as0;
#pragma unroll
    for (int c = 0; c < kTiles; ++c) {
      float4 a, b;
      if constexpr (kLazyWeight) {
        const float* src_f =
            x + static_cast<uint64_t>(min(16u * c + r0, n - 1u)) * k + k0 +
            8u * sh;
        a = *reinterpret_cast<const float4*>(src_f);
        b = *reinterpret_cast<const float4*>(src_f + 4u);
      } else {
        a = __builtin_bit_cast(float4, x_next[2 * c]);
        b = __builtin_bit_cast(float4, x_next[2 * c + 1]);
      }
      *reinterpret_cast<half8*>(as + c * 16 * kPitch) = half8{
          (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
          (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
    }
  };

  float8 acc[kTiles];
#pragma unroll
  for (int t = 0; t < kTiles; ++t) acc[t] = float8{};

  const uint32_t sblocks = k / 256u;
  [[maybe_unused]] typename F::Lane next;
  if constexpr (!kLazyWeight) next = F::load(wr, h);
  fetch_x(0u);
  int g = 0;
  for (uint32_t sb = 0; sb < sblocks; ++sb) {
    [[maybe_unused]] typename F::Lane q;
    if constexpr (!kStreamQ8) {
      if constexpr (kLazyWeight) {
        q = F::load(wr + static_cast<uint64_t>(sb) * F::kBlockBytes, h);
      } else {
        q = next;
        if (sb + 1u < sblocks)
          next =
              F::load(wr + static_cast<uint64_t>(sb + 1u) * F::kBlockBytes, h);
      }
    }
    const uint8_t* const wr_sb =
        wr + static_cast<uint64_t>(sb) * F::kBlockBytes;
#pragma unroll
    for (int stg = 0; stg < 4; ++stg) {
      const uint32_t k0 = sb * 256u + stg * kStageK;
      store_x(g, k0);
      lds_barrier();
      if (k0 + kStageK < k) fetch_x(k0 + kStageK);
      const _Float16* cur = act + (g & 1) * kTok * kPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stg * 2 + jj;
        if constexpr (kStreamQ8) {
          const uint8_t* const bp = wr_sb + 34u * j;
          const uint32_t d16 = *reinterpret_cast<const uint16_t*>(bp);
          const half2_t scale =
              __builtin_bit_cast(half2_t, d16 | (d16 << 16));
          const half2_t magic = {static_cast<_Float16>(-1152.0f),
                                 static_cast<_Float16>(-1152.0f)};
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const uint2 qs =
                *reinterpret_cast<const uint2*>(bp + 2u + 16u * e + 8u * h);
            const uint32_t b0 = qs.x ^ 0x80808080u;
            const uint32_t b1 = qs.y ^ 0x80808080u;
            uint32_t p[4];
            magic8(b0, b1, p);
            uint32_t words[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              words[i] = __builtin_bit_cast(
                  uint32_t,
                  (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
            const half16 b = __builtin_bit_cast(half16, words);
            const int kk = jj * 32 + e * 16;
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
              if (t < live) {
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
        } else {
          const uint32_t affine = F::affine(q, j);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            uint32_t words[8];
            F::decode8(q, j, e, affine, words);
#pragma unroll
            for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
            const half16 b = __builtin_bit_cast(half16, words);
            const int kk = jj * 32 + e * 16;
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
              if (t < live) {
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
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
#pragma unroll
  for (int t = 0; t < kTiles; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
          finite_or_zero(acc[t][e]);
    }
    __syncthreads();
    const uint32_t token = t * 16u + s_token;
    float best_v = -__builtin_inff();
    int32_t best_i = 0;
    if (token < n) {
      const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t col_local = s_col + i;
        if (col_local < valid) {
          const float v = row_s[i];
          if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(block * kSmallRows + col_local);
          }
        }
      }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane32 ^ off) << 2, __builtin_bit_cast(int, best_v)));
      const int32_t oi =
          __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, best_i);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (sub == 0u && token < n) {
      const uint64_t at = static_cast<uint64_t>(token) * blocks_m + block;
      block_vals[at] = best_v;
      block_idxs[at] = best_i;
    }
  }
}

__global__ __launch_bounds__(256) void head_argmax_reduce_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs, uint32_t blocks, uint32_t tokens,
    int32_t* __restrict__ out_idx, float* __restrict__ tp_buf, uint32_t rank) {
  const uint32_t tok = blockIdx.x;
  if (tok >= tokens) return;
  const uint32_t tid = threadIdx.x;
  const float* vals = block_vals + static_cast<uint64_t>(tok) * blocks;
  const int32_t* idxs = block_idxs + static_cast<uint64_t>(tok) * blocks;
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];

  float best_v = -__builtin_inff();
  int32_t best_i = 0;
  for (uint32_t b = tid; b < blocks; b += 256u) {
    const float v = vals[b];
    const int32_t idx = idxs[b];
    if (v > best_v || (v == best_v && idx < best_i)) {
      best_v = v;
      best_i = idx;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      const float vr = s_val[tid + s];
      const float vl = s_val[tid];
      const int32_t ir = s_idx[tid + s];
      const int32_t il = s_idx[tid];
      if (vr > vl || (vr == vl && ir < il)) {
        s_val[tid] = vr;
        s_idx[tid] = ir;
      }
    }
    __syncthreads();
  }
  if (tp_buf != nullptr) {
    if (tid == 0u) {
      const float bv = s_val[0];
      const float bi = static_cast<float>(s_idx[0]);
      tp_buf[tok] = (rank == 0u) ? bv : 0.0f;
      tp_buf[tokens + tok] = (rank == 0u) ? bi : 0.0f;
      tp_buf[2u * tokens + tok] = (rank == 1u) ? bv : 0.0f;
      tp_buf[3u * tokens + tok] = (rank == 1u) ? bi : 0.0f;
    }
  } else if (tid == 0u && out_idx != nullptr) {
    out_idx[tok] = s_idx[0];
  }
}

__device__ __forceinline__ bool top2_better(float av, int32_t ai, float bv,
                                            int32_t bi) {
  if (bi < 0) return ai >= 0;
  if (ai < 0) return false;
  return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void merge_top2_cand(float& v1, int32_t& i1,
                                                float& v2, int32_t& i2,
                                                float cv, int32_t ci) {
  if (ci < 0 || ci == i1) return;
  if (top2_better(cv, ci, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = cv;
    i1 = ci;
  } else if (ci != i2 && top2_better(cv, ci, v2, i2)) {
    v2 = cv;
    i2 = ci;
  }
}

/* Step 30: Top-4 sibling of top2_better/merge_top2_cand. Same strict
 * deterministic order (higher value wins, equal value prefers the smaller
 * valid index, invalid ci < 0 ignored, an index never appears twice), so the
 * first two slots of a Top-4 merge are exactly the Top-2 result. Tiny inline
 * insertion sort: no loops, no LDS, ~2 extra VGPRs over the Top-2 merge. */
__device__ __forceinline__ bool top4_better(float av, int32_t ai, float bv,
                                            int32_t bi) {
  if (bi < 0) return ai >= 0;
  if (ai < 0) return false;
  return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void merge_top4_cand(float& v0, int32_t& i0,
                                                float& v1, int32_t& i1,
                                                float& v2, int32_t& i2,
                                                float& v3, int32_t& i3,
                                                float cv, int32_t ci) {
  if (ci < 0 || ci == i0 || ci == i1 || ci == i2 || ci == i3) return;
  if (top4_better(cv, ci, v0, i0)) {
    const float tv = v0; const int32_t ti = i0;
    v0 = cv; i0 = ci; cv = tv; ci = ti;
  }
  if (top4_better(cv, ci, v1, i1)) {
    const float tv = v1; const int32_t ti = i1;
    v1 = cv; i1 = ci; cv = tv; ci = ti;
  }
  if (top4_better(cv, ci, v2, i2)) {
    const float tv = v2; const int32_t ti = i2;
    v2 = cv; i2 = ci; cv = tv; ci = ti;
  }
  if (top4_better(cv, ci, v3, i3)) {
    v3 = cv; i3 = ci;
  }
}

/* Coalesced Q4_K GEMV head argmax/top2 for 1..6 tokens (DFly2 single/tree/batch):
 * 8 consecutive lanes decode one 144-byte Q4_K super-block in registers (32
 * vocab rows per 256-thread WG) with zero K-loop LDS barriers, then waves 0..n-1
 * reduce all 32 vocab rows per token in 5 ds_bpermute steps. */
constexpr uint32_t kHeadGemvThreads = 256u;
constexpr uint32_t kHeadGemvRows = 32u;

__device__ __forceinline__ void q4k_sub_scale_min(const u32x4& head, int j,
                                                  float& sc_out,
                                                  float& mn_out) {
  uint32_t sc, mn;
  if (j < 4) {
    sc = scale_byte(head, j) & 63u;
    mn = scale_byte(head, j + 4) & 63u;
  } else {
    sc = (scale_byte(head, j + 4) & 0xfu) |
         ((scale_byte(head, j - 4) >> 6u) << 4u);
    mn = (scale_byte(head, j + 4) >> 4u) |
         ((scale_byte(head, j) >> 6u) << 4u);
  }
  sc_out = static_cast<float>(sc);
  mn_out = static_cast<float>(mn);
}

template<int kCols, bool kTop2>
__global__ __launch_bounds__(kHeadGemvThreads) void head_q4k_gemv_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  __shared__ float s_logits[kCols][kHeadGemvRows];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int t = lane & 7, row_in_w = lane >> 3;
  const uint32_t row_local = static_cast<uint32_t>(wave * 4 + row_in_w);
  const uint32_t block = blockIdx.x;
  const uint32_t row = block * kHeadGemvRows + row_local;
  const uint32_t sblocks = k / 256u;

  float acc[kCols] = {};
  if (row < m) {
    const uint8_t* base = w + static_cast<uint64_t>(row) * sblocks * 144ull;
    const int p = t >> 1, h = t & 1;
    const uint32_t x_off0 = static_cast<uint32_t>(64 * p + 16 * h);
    u32x4 next_hdr = *reinterpret_cast<const u32x4*>(base);
    u32x4 next_qs = *reinterpret_cast<const u32x4*>(base + 16u + 16u * t);
    for (uint32_t sb = 0u; sb < sblocks; ++sb) {
      const u32x4 hdr = next_hdr;
      const u32x4 qw = next_qs;
      if (sb + 1u < sblocks) {
        const uint8_t* nb = base + static_cast<uint64_t>(sb + 1u) * 144ull;
        next_hdr = *reinterpret_cast<const u32x4*>(nb);
        next_qs = *reinterpret_cast<const u32x4*>(nb + 16u + 16u * t);
      }
      const float d = static_cast<float>(
          __builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr.x & 0xffffu)));
      const float dmin = static_cast<float>(
          __builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr.x >> 16u)));
      float sc0, mn0, sc1, mn1;
      q4k_sub_scale_min(hdr, 2 * p, sc0, mn0);
      q4k_sub_scale_min(hdr, 2 * p + 1, sc1, mn1);
      const float s0 = d * sc0, b0 = -(dmin * mn0);
      const float s1 = d * sc1, b1 = -(dmin * mn1);
      const uint32_t x_base0 = sb * 256u + x_off0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = qw[i] & 0x0f0f0f0fu;
        const float w0 = __builtin_fmaf(s0, static_cast<float>(v & 0xffu), b0);
        const float w1 =
            __builtin_fmaf(s0, static_cast<float>((v >> 8u) & 0xffu), b0);
        const float w2 =
            __builtin_fmaf(s0, static_cast<float>((v >> 16u) & 0xffu), b0);
        const float w3 =
            __builtin_fmaf(s0, static_cast<float>((v >> 24u) & 0xffu), b0);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (kCols == 1 || c < static_cast<int>(n)) {
            const float4 fx = *reinterpret_cast<const float4*>(
                x + static_cast<uint64_t>(c) * k + x_base0 + 4u * i);
            acc[c] = __builtin_fmaf(w0, fx.x, acc[c]);
            acc[c] = __builtin_fmaf(w1, fx.y, acc[c]);
            acc[c] = __builtin_fmaf(w2, fx.z, acc[c]);
            acc[c] = __builtin_fmaf(w3, fx.w, acc[c]);
          }
        }
      }
      const uint32_t x_base1 = x_base0 + 32u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = (qw[i] >> 4u) & 0x0f0f0f0fu;
        const float w0 = __builtin_fmaf(s1, static_cast<float>(v & 0xffu), b1);
        const float w1 =
            __builtin_fmaf(s1, static_cast<float>((v >> 8u) & 0xffu), b1);
        const float w2 =
            __builtin_fmaf(s1, static_cast<float>((v >> 16u) & 0xffu), b1);
        const float w3 =
            __builtin_fmaf(s1, static_cast<float>((v >> 24u) & 0xffu), b1);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (kCols == 1 || c < static_cast<int>(n)) {
            const float4 fx = *reinterpret_cast<const float4*>(
                x + static_cast<uint64_t>(c) * k + x_base1 + 4u * i);
            acc[c] = __builtin_fmaf(w0, fx.x, acc[c]);
            acc[c] = __builtin_fmaf(w1, fx.y, acc[c]);
            acc[c] = __builtin_fmaf(w2, fx.z, acc[c]);
            acc[c] = __builtin_fmaf(w3, fx.w, acc[c]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      acc[c] += __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ off) << 2, __builtin_bit_cast(int, acc[c])));
    }
    if (t == 0) {
      s_logits[c][row_local] =
          (row < m) ? finite_or_zero(acc[c]) : -__builtin_inff();
    }
  }
  __syncthreads();

  if (static_cast<uint32_t>(wave) >= n) return;
  const uint32_t valid = min(kHeadGemvRows, m - block * kHeadGemvRows);
  const bool lane_ok = static_cast<uint32_t>(lane) < valid;
  for (int c = wave; c < kCols; c += 8) {
    if (static_cast<uint32_t>(c) >= n) continue;
    if constexpr (kTop2) {
      float v1 = lane_ok ? s_logits[c][lane] : -__builtin_inff();
      float v2 = -__builtin_inff();
      int32_t i1 =
          lane_ok ? static_cast<int32_t>(block * kHeadGemvRows + lane) : -1;
      int32_t i2 = -1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov1 = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ off) << 2, __builtin_bit_cast(int, v1)));
        const int32_t oi1 = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, i1);
        const float ov2 = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ off) << 2, __builtin_bit_cast(int, v2)));
        const int32_t oi2 = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, i2);
        merge_top2_cand(v1, i1, v2, i2, ov1, oi1);
        merge_top2_cand(v1, i1, v2, i2, ov2, oi2);
      }
      if (lane == 0) {
        const uint64_t at1 =
            static_cast<uint64_t>(2u * c) * blocks_m + block;
        const uint64_t at2 =
            static_cast<uint64_t>(2u * c + 1u) * blocks_m + block;
        block_vals[at1] = v1;
        block_idxs[at1] = i1;
        block_vals[at2] = v2;
        block_idxs[at2] = i2;
      }
    } else {
      float bv = lane_ok ? s_logits[c][lane] : -__builtin_inff();
      int32_t bi =
          lane_ok ? static_cast<int32_t>(block * kHeadGemvRows + lane) : 0;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ off) << 2, __builtin_bit_cast(int, bv)));
        const int32_t oi = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, bi);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        const uint64_t at = static_cast<uint64_t>(c) * blocks_m + block;
        block_vals[at] = bv;
        block_idxs[at] = bi;
      }
    }
  }
}

template<bool kTop2>
int launch_head_q4k_gemv(const uint8_t* w, const float* x, uint32_t m,
                         uint32_t n, uint32_t k, uint32_t blocks, float* vals,
                         int32_t* idxs, hipStream_t stream) {
  if (n == 1u) {
    head_q4k_gemv_kernel<1, kTop2>
        <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks, vals,
                                                  idxs);
  } else if (n == 2u) {
    head_q4k_gemv_kernel<2, kTop2>
        <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks, vals,
                                                  idxs);
  } else if (n <= 4u) {
    head_q4k_gemv_kernel<4, kTop2>
        <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks, vals,
                                                  idxs);
  } else if (n <= 6u) {
    head_q4k_gemv_kernel<6, kTop2>
        <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks, vals,
                                                  idxs);
  } else if constexpr (!kTop2) {
    if (n <= 8u) {
      head_q4k_gemv_kernel<8, false>
          <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks,
                                                    vals, idxs);
    } else if (n <= 12u) {
      head_q4k_gemv_kernel<12, false>
          <<<blocks, kHeadGemvThreads, 0, stream>>>(w, x, m, n, k, blocks,
                                                    vals, idxs);
    } else {
      return 1;
    }
  } else {
    return 1;
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

/* Step 31 Track 3A: dedicated Q8_0 head GEMV for 1..8 tokens. Same 32-row,
 * 8-wave geometry as head_q4k_gemv_kernel: each lane t = 0..7 owns the t-th
 * 34-byte Q8_0 block of every 256-column superblock and dots its 32 signed
 * bytes against the matching float4 activation slice. The block scale is
 * applied once per block (after the 32-element sum), and the 8 lanes reduce
 * into s_logits[col][row_local] before 8 waves reduce 32 rows per token with
 * the same smallest-index tie-break as head_q4k_gemv_kernel. */
template<int kCols>
__global__ __launch_bounds__(kHeadGemvThreads) void head_q8_gemv_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  __shared__ float s_logits[kCols][kHeadGemvRows];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int t = lane & 7, row_in_w = lane >> 3;
  const uint32_t row_local = static_cast<uint32_t>(wave * 4 + row_in_w);
  const uint32_t block = blockIdx.x;
  const uint32_t row = block * kHeadGemvRows + row_local;
  const uint32_t sblocks = k / 256u;

  float acc[kCols] = {};
  if (row < m) {
    const uint8_t* base =
        w + static_cast<uint64_t>(row) * sblocks * 272ull;
    const uint8_t* blk = base + static_cast<uint64_t>(t) * 34ull;
    for (uint32_t sb = 0u; sb < sblocks; ++sb) {
      const uint8_t* bp = blk + static_cast<uint64_t>(sb) * 272ull;
      const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(bp);
      const float d =
          static_cast<float>(__builtin_bit_cast(_Float16, d_bits));
      const uint2 p0 = *reinterpret_cast<const uint2*>(bp + 2u);
      const uint2 p1 = *reinterpret_cast<const uint2*>(bp + 10u);
      const uint2 p2 = *reinterpret_cast<const uint2*>(bp + 18u);
      const uint2 p3 = *reinterpret_cast<const uint2*>(bp + 26u);
      const uint32_t qw[8] = {p0.x, p0.y, p1.x, p1.y,
                              p2.x, p2.y, p3.x, p3.y};
      const uint32_t x_base =
          sb * 256u + static_cast<uint32_t>(t) * 32u;
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (kCols == 1 || c < static_cast<int>(n)) {
          const float* xr = x + static_cast<uint64_t>(c) * k + x_base;
          float sum = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float4 fx = *reinterpret_cast<const float4*>(xr + 4 * i);
            const uint32_t v = qw[i];
            const float w0 =
                static_cast<float>(static_cast<int8_t>(v & 0xffu));
            const float w1 =
                static_cast<float>(static_cast<int8_t>((v >> 8u) & 0xffu));
            const float w2 =
                static_cast<float>(static_cast<int8_t>((v >> 16u) & 0xffu));
            const float w3 =
                static_cast<float>(static_cast<int8_t>((v >> 24u) & 0xffu));
            sum = __builtin_fmaf(w0, fx.x, sum);
            sum = __builtin_fmaf(w1, fx.y, sum);
            sum = __builtin_fmaf(w2, fx.z, sum);
            sum = __builtin_fmaf(w3, fx.w, sum);
          }
          acc[c] = __builtin_fmaf(d, sum, acc[c]);
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      acc[c] += __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ off) << 2, __builtin_bit_cast(int, acc[c])));
    }
    if (t == 0) {
      s_logits[c][row_local] =
          (row < m) ? finite_or_zero(acc[c]) : -__builtin_inff();
    }
  }
  __syncthreads();

  if (static_cast<uint32_t>(wave) >= n || wave >= kCols) return;
  const uint32_t col = static_cast<uint32_t>(wave);
  const uint32_t valid = min(kHeadGemvRows, m - block * kHeadGemvRows);
  const bool lane_ok = static_cast<uint32_t>(lane) < valid;
  float bv = lane_ok ? s_logits[col][lane] : -__builtin_inff();
  int32_t bi =
      lane_ok ? static_cast<int32_t>(block * kHeadGemvRows + lane) : 0;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(
                   (lane ^ off) << 2, __builtin_bit_cast(int, bv)));
    const int32_t oi = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, bi);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    const uint64_t at = static_cast<uint64_t>(col) * blocks_m + block;
    block_vals[at] = bv;
    block_idxs[at] = bi;
  }
}

int launch_head_q8_gemv(const uint8_t* w, const float* x, uint32_t m,
                        uint32_t n, uint32_t k, uint32_t blocks, float* vals,
                        int32_t* idxs, hipStream_t stream) {
  if (n == 1u) {
    head_q8_gemv_kernel<1><<<blocks, kHeadGemvThreads, 0, stream>>>(
        w, x, m, n, k, blocks, vals, idxs);
  } else if (n == 2u) {
    head_q8_gemv_kernel<2><<<blocks, kHeadGemvThreads, 0, stream>>>(
        w, x, m, n, k, blocks, vals, idxs);
  } else if (n <= 4u) {
    head_q8_gemv_kernel<4><<<blocks, kHeadGemvThreads, 0, stream>>>(
        w, x, m, n, k, blocks, vals, idxs);
  } else if (n <= 6u) {
    head_q8_gemv_kernel<6><<<blocks, kHeadGemvThreads, 0, stream>>>(
        w, x, m, n, k, blocks, vals, idxs);
  } else if (n <= 8u) {
    head_q8_gemv_kernel<8><<<blocks, kHeadGemvThreads, 0, stream>>>(
        w, x, m, n, k, blocks, vals, idxs);
  } else {
    return 1;
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

/* Step 30: fused Top-4 draft-head Q4_K GEMV, tokens = 1..6. The weight decode
 * and `s_logits[kCols][32]` accumulation are identical to head_q4k_gemv_kernel
 * (so the logits are bit-identical to the Top-2 path); only the final wave-0..n
 * reduction differs: instead of merging butterfly Top-2 candidates it runs four
 * masked 5-step ds_bpermute argmax passes over the 32 staged logits. Each pass
 * takes the max (tie-break: smaller index) and retires the winning lane, so the
 * four passes yield an exact descending Top-4 with no duplicate index, no extra
 * LDS, one `taken` predicate and ~2 extra VGPRs (zero spill) over kTop2. */
template<int kCols>
__global__ __launch_bounds__(kHeadGemvThreads) void head_top4_q4k_gemv_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  __shared__ float s_logits[kCols][kHeadGemvRows];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int t = lane & 7, row_in_w = lane >> 3;
  const uint32_t row_local = static_cast<uint32_t>(wave * 4 + row_in_w);
  const uint32_t block = blockIdx.x;
  const uint32_t row = block * kHeadGemvRows + row_local;
  const uint32_t sblocks = k / 256u;

  float acc[kCols] = {};
  if (row < m) {
    const uint8_t* base = w + static_cast<uint64_t>(row) * sblocks * 144ull;
    const int p = t >> 1, h = t & 1;
    const uint32_t x_off0 = static_cast<uint32_t>(64 * p + 16 * h);
    u32x4 next_hdr = *reinterpret_cast<const u32x4*>(base);
    u32x4 next_qs = *reinterpret_cast<const u32x4*>(base + 16u + 16u * t);
    for (uint32_t sb = 0u; sb < sblocks; ++sb) {
      const u32x4 hdr = next_hdr;
      const u32x4 qw = next_qs;
      if (sb + 1u < sblocks) {
        const uint8_t* nb = base + static_cast<uint64_t>(sb + 1u) * 144ull;
        next_hdr = *reinterpret_cast<const u32x4*>(nb);
        next_qs = *reinterpret_cast<const u32x4*>(nb + 16u + 16u * t);
      }
      const float d = static_cast<float>(
          __builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr.x & 0xffffu)));
      const float dmin = static_cast<float>(
          __builtin_bit_cast(_Float16, static_cast<uint16_t>(hdr.x >> 16u)));
      float sc0, mn0, sc1, mn1;
      q4k_sub_scale_min(hdr, 2 * p, sc0, mn0);
      q4k_sub_scale_min(hdr, 2 * p + 1, sc1, mn1);
      const float s0 = d * sc0, b0 = -(dmin * mn0);
      const float s1 = d * sc1, b1 = -(dmin * mn1);
      const uint32_t x_base0 = sb * 256u + x_off0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = qw[i] & 0x0f0f0f0fu;
        const float w0 = __builtin_fmaf(s0, static_cast<float>(v & 0xffu), b0);
        const float w1 =
            __builtin_fmaf(s0, static_cast<float>((v >> 8u) & 0xffu), b0);
        const float w2 =
            __builtin_fmaf(s0, static_cast<float>((v >> 16u) & 0xffu), b0);
        const float w3 =
            __builtin_fmaf(s0, static_cast<float>((v >> 24u) & 0xffu), b0);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (kCols == 1 || c < static_cast<int>(n)) {
            const float4 fx = *reinterpret_cast<const float4*>(
                x + static_cast<uint64_t>(c) * k + x_base0 + 4u * i);
            acc[c] = __builtin_fmaf(w0, fx.x, acc[c]);
            acc[c] = __builtin_fmaf(w1, fx.y, acc[c]);
            acc[c] = __builtin_fmaf(w2, fx.z, acc[c]);
            acc[c] = __builtin_fmaf(w3, fx.w, acc[c]);
          }
        }
      }
      const uint32_t x_base1 = x_base0 + 32u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t v = (qw[i] >> 4u) & 0x0f0f0f0fu;
        const float w0 = __builtin_fmaf(s1, static_cast<float>(v & 0xffu), b1);
        const float w1 =
            __builtin_fmaf(s1, static_cast<float>((v >> 8u) & 0xffu), b1);
        const float w2 =
            __builtin_fmaf(s1, static_cast<float>((v >> 16u) & 0xffu), b1);
        const float w3 =
            __builtin_fmaf(s1, static_cast<float>((v >> 24u) & 0xffu), b1);
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
          if (kCols == 1 || c < static_cast<int>(n)) {
            const float4 fx = *reinterpret_cast<const float4*>(
                x + static_cast<uint64_t>(c) * k + x_base1 + 4u * i);
            acc[c] = __builtin_fmaf(w0, fx.x, acc[c]);
            acc[c] = __builtin_fmaf(w1, fx.y, acc[c]);
            acc[c] = __builtin_fmaf(w2, fx.z, acc[c]);
            acc[c] = __builtin_fmaf(w3, fx.w, acc[c]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      acc[c] += __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ off) << 2, __builtin_bit_cast(int, acc[c])));
    }
    if (t == 0) {
      s_logits[c][row_local] =
          (row < m) ? finite_or_zero(acc[c]) : -__builtin_inff();
    }
  }
  __syncthreads();

  if (static_cast<uint32_t>(wave) >= n || wave >= kCols) return;
  const uint32_t col = static_cast<uint32_t>(wave);
  const uint32_t valid = min(kHeadGemvRows, m - block * kHeadGemvRows);
  const int32_t block_base = static_cast<int32_t>(block * kHeadGemvRows);
  const bool lane_ok = static_cast<uint32_t>(lane) < valid;
  bool taken = false;
#pragma unroll
  for (uint32_t s = 0u; s < 4u; ++s) {
    const bool live_lane = lane_ok && !taken;
    float bv = live_lane ? s_logits[col][lane] : -__builtin_inff();
    int32_t bi = live_lane ? block_base + lane : -1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ off) << 2, __builtin_bit_cast(int, bv)));
      const int32_t oi = __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, bi);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      const uint64_t at =
          static_cast<uint64_t>(4u * col + s) * blocks_m + block;
      block_vals[at] = bv;
      block_idxs[at] = bi;
    }
    if (bi == block_base + lane) taken = true;
  }
}

template<int kCols>
int launch_head_top4_q4k_gemv_impl(const uint8_t* w, const float* x, uint32_t m,
                                   uint32_t n, uint32_t k, uint32_t blocks,
                                   float* vals, int32_t* idxs,
                                   hipStream_t stream) {
  head_top4_q4k_gemv_kernel<kCols><<<blocks, kHeadGemvThreads, 0, stream>>>(
      w, x, m, n, k, blocks, vals, idxs);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int launch_head_top4_q4k_gemv(const uint8_t* w, const float* x, uint32_t m,
                              uint32_t n, uint32_t k, uint32_t blocks,
                              float* vals, int32_t* idxs,
                              hipStream_t stream) {
  if (n == 1u) return launch_head_top4_q4k_gemv_impl<1>(w, x, m, n, k, blocks,
                                                       vals, idxs, stream);
  if (n == 2u) return launch_head_top4_q4k_gemv_impl<2>(w, x, m, n, k, blocks,
                                                       vals, idxs, stream);
  if (n <= 4u) return launch_head_top4_q4k_gemv_impl<4>(w, x, m, n, k, blocks,
                                                       vals, idxs, stream);
  if (n <= 6u) return launch_head_top4_q4k_gemv_impl<6>(w, x, m, n, k, blocks,
                                                       vals, idxs, stream);
  return 1;
}

template<typename F>
int launch_head_argmax_quant(const uint8_t* w, const float* x, uint32_t m,
                             uint32_t n, uint32_t k, uint32_t blocks,
                             float* vals, int32_t* idxs, hipStream_t stream) {
  if (n <= 16u) {
    head_argmax_quant_wmma_kernel<F, 1>
        <<<blocks, kSmallThreads, 0, stream>>>(w, x, m, n, k, blocks, vals, idxs);
  } else if (n <= 32u) {
    head_argmax_quant_wmma_kernel<F, 2>
        <<<blocks, kSmallThreads, 0, stream>>>(w, x, m, n, k, blocks, vals, idxs);
  } else if (n <= 48u) {
    head_argmax_quant_wmma_kernel<F, 3>
        <<<blocks, kSmallThreads, 0, stream>>>(w, x, m, n, k, blocks, vals, idxs);
  } else {
    if constexpr (std::is_same_v<F, Q8>) {
      if (n <= 64u && step31_head_t4_enabled()) {
        head_argmax_quant_wmma_kernel<F, 4>
            <<<blocks, kSmallThreads, 0, stream>>>(w, x, m, n, k, blocks, vals,
                                                   idxs);
        return hipGetLastError() == hipSuccess ? 0 : 1;
      }
    }
    head_argmax_quant_wmma_kernel<F, 2>
        <<<blocks, kSmallThreads, 0, stream>>>(w, x, m, 32u, k, blocks, vals,
                                               idxs);
    if (hipGetLastError() != hipSuccess) return 1;
    const uint32_t rem = n - 32u;
    const float* x2 = x + 32ULL * k;
    float* vals2 = vals + 32ULL * blocks;
    int32_t* idxs2 = idxs + 32ULL * blocks;
    if (rem <= 16u) {
      head_argmax_quant_wmma_kernel<F, 1><<<blocks, kSmallThreads, 0, stream>>>(
          w, x2, m, rem, k, blocks, vals2, idxs2);
    } else {
      head_argmax_quant_wmma_kernel<F, 2><<<blocks, kSmallThreads, 0, stream>>>(
          w, x2, m, rem, k, blocks, vals2, idxs2);
    }
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template<int kSubTiles>
int routed_coalesced_small_dispatch(
    int type, const void* w, const void* w_up, uint64_t expert_bytes,
    const void* x, uint32_t x_div, const int32_t* rows, const int32_t* bounds,
    const int32_t* tiles, uint32_t n_tiles, const float* route_w, float limit,
    void* y, uint32_t m, uint32_t k, int out_half, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (k % 256u != 0u || m == 0u || m % 16u != 0u || n_tiles == 0u ||
      x_div == 0u || w == nullptr || x == nullptr || rows == nullptr ||
      bounds == nullptr || tiles == nullptr || y == nullptr) {
    return 1;
  }
  const auto launch_s = [&]<typename F>() -> int {
    const auto* a = static_cast<const uint8_t*>(w);
    const auto* b = static_cast<const uint8_t*>(w_up);
    const auto* xh = static_cast<const _Float16*>(x);
    const auto launch_sw = [&]<bool kStep41>() {
      if (w_up != nullptr) {
        routed_f16_small512_kernel<F, kSubTiles, true, true, kStep41>
            <<<dim3((m + 127u) / 128u, n_tiles), kThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      } else if (out_half != 0) {
        routed_f16_small512_kernel<F, kSubTiles, false, true, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      } else {
        routed_f16_small512_kernel<F, kSubTiles, false, false, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      }
    };
    if (step41_f16_swizzle_enabled())
      launch_sw.template operator()<true>();
    else
      launch_sw.template operator()<false>();
    return hipGetLastError() == hipSuccess ? 0 : 1;
  };
  switch (type) {
    case HY4_TYPE_Q8_0:
      return launch_s.template operator()<Q8>();
    case HY4_TYPE_Q4_K:
      return launch_s.template operator()<Q4K>();
    case HY4_TYPE_Q6_K:
      return launch_s.template operator()<Q6K>();
    default:
      return 1;
  }
}

/* ---- Step 41B: 2-bit dithered sketch screened Q8_0 output head ---- */

constexpr uint32_t kHeadSketchMagic = 0x4834534bu;
constexpr uint32_t kHeadSketchVersion = 2u;
constexpr uint32_t kHeadSketchMaxTokens = 16u;
constexpr uint32_t kHeadRescoreBlocks = 64u;

struct HeadSketchHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t type;
  uint32_t rows;
  uint32_t cols;
  uint32_t padded_rows;
  uint32_t num_groups;
  uint32_t num_units;
  uint32_t codes_off;
  uint32_t scales_off;
  uint32_t row_bias_off;
  uint32_t row_abs_off;
  uint32_t row_sigma_off;
  uint32_t reserved[3];
};
static_assert(sizeof(HeadSketchHeader) == 64u, "HeadSketchHeader 64 bytes");

inline uint32_t head_align16(uint64_t x) {
  return static_cast<uint32_t>((x + 15ull) & ~15ull);
}

struct HeadSketchLayout {
  uint32_t padded_rows;
  uint32_t num_groups;
  uint32_t num_units;
  uint32_t codes_off;
  uint32_t scales_off;
  uint32_t row_bias_off;
  uint32_t row_abs_off;
  uint32_t row_sigma_off;
  uint64_t total_bytes;
};

inline HeadSketchLayout head_sketch_layout(uint32_t rows, uint32_t cols) {
  HeadSketchLayout l{};
  l.padded_rows = ((rows + 31u) / 32u) * 32u;
  l.num_groups = l.padded_rows / 32u;
  l.num_units = cols / 64u;
  const uint64_t codes_bytes =
      static_cast<uint64_t>(l.num_groups) * l.num_units * 4ull * 32ull * 4ull;
  const uint64_t scales_bytes =
      static_cast<uint64_t>(l.num_groups) * l.num_units * 32ull * 4ull;
  const uint64_t row_bytes = static_cast<uint64_t>(l.padded_rows) * 4ull;
  l.codes_off = 64u;
  l.scales_off = head_align16(l.codes_off + codes_bytes);
  l.row_bias_off = head_align16(l.scales_off + scales_bytes);
  l.row_abs_off = head_align16(l.row_bias_off + row_bytes);
  l.row_sigma_off = head_align16(l.row_abs_off + row_bytes);
  l.total_bytes = head_align16(l.row_sigma_off + row_bytes);
  return l;
}

struct HeadScreenScratchLayout {
  uint32_t num_groups;
  uint32_t num_units;
  uint32_t qx_words_off;
  uint32_t x_dot_off;
  uint32_t x_sq_off;
  uint32_t group_ub_off;
  uint32_t group_dot_off;
  uint32_t group_nom_off;
  uint32_t rescore_list_off;
  uint32_t rescore_count_off;
  uint32_t nom_val_off;
  uint32_t nom_idx_off;
  uint32_t rescore_part_val_off;
  uint32_t rescore_part_idx_off;
  uint64_t total_bytes;
};

inline HeadScreenScratchLayout head_screen_scratch_layout(uint32_t rows,
                                                          uint32_t cols) {
  HeadScreenScratchLayout l{};
  const uint32_t padded_rows = ((rows + 31u) / 32u) * 32u;
  l.num_groups = padded_rows / 32u;
  l.num_units = cols / 64u;
  const uint64_t tok = kHeadSketchMaxTokens;
  const uint64_t qx_bytes = tok * l.num_units * 16ull * 4ull;
  const uint64_t xdot_bytes = tok * l.num_units * 16ull;
  const uint64_t xsq_bytes = tok * l.num_units * 8ull;
  const uint64_t tok4_bytes = tok * 4ull;
  const uint64_t grp_bytes = tok * l.num_groups * 4ull;
  uint64_t off = 0ull;
  l.qx_words_off = head_align16(off);
  off = l.qx_words_off + qx_bytes;
  l.x_dot_off = head_align16(off);
  off = l.x_dot_off + xdot_bytes;
  l.x_sq_off = head_align16(off);
  off = l.x_sq_off + xsq_bytes;
  l.group_ub_off = head_align16(off);
  off = l.group_ub_off + grp_bytes;
  l.group_dot_off = head_align16(off);
  off = l.group_dot_off + grp_bytes;
  l.group_nom_off = head_align16(off);
  off = l.group_nom_off + grp_bytes;
  l.rescore_list_off = head_align16(off);
  off = l.rescore_list_off + grp_bytes;
  l.rescore_count_off = head_align16(off);
  off = l.rescore_count_off + tok4_bytes;
  l.nom_val_off = head_align16(off);
  off = l.nom_val_off + tok4_bytes;
  l.nom_idx_off = head_align16(off);
  off = l.nom_idx_off + tok4_bytes;
  const uint64_t part_bytes = tok * kHeadRescoreBlocks * 4ull;
  l.rescore_part_val_off = head_align16(off);
  off = l.rescore_part_val_off + part_bytes;
  l.rescore_part_idx_off = head_align16(off);
  off = l.rescore_part_idx_off + part_bytes;
  l.total_bytes = head_align16(off);
  return l;
}

__device__ __forceinline__ _Float16 head_half_floor(float x) {
  _Float16 h = static_cast<_Float16>(x);
  if (static_cast<float>(h) > x) {
    uint16_t bits = __builtin_bit_cast(uint16_t, h);
    if (bits & 0x8000u) {
      if (bits != 0xffffu) bits += 1u;
    } else {
      bits = bits == 0u ? 0x8001u : bits - 1u;
    }
    h = __builtin_bit_cast(_Float16, bits);
  }
  return h;
}

__device__ __forceinline__ _Float16 head_half_ceil(float x) {
  _Float16 h = static_cast<_Float16>(x);
  if (static_cast<float>(h) < x) {
    uint16_t bits = __builtin_bit_cast(uint16_t, h);
    if (bits & 0x8000u) {
      bits = bits == 0x8000u ? 0x8001u : bits - 1u;
    } else {
      bits += 1u;
    }
    h = __builtin_bit_cast(_Float16, bits);
  }
  return h;
}

__device__ __forceinline__ uint32_t head_col_dither_bits(uint32_t column) {
  uint32_t h = (column + 1u) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h;
}

__device__ __forceinline__ float head_weight_dither(uint32_t column) {
  return (static_cast<float>(head_col_dither_bits(column) >> 16) + 0.5f) *
         0x1p-16f;
}

__device__ __forceinline__ float head_input_dither(uint32_t column) {
  return (static_cast<float>(head_col_dither_bits(column) & 0xFFFFu) + 0.5f) *
         0x1p-16f;
}

__device__ __forceinline__ void head_q8_decode_block(const uint8_t* bp,
                                                     float* out) {
  const float d = static_cast<float>(
      __builtin_bit_cast(_Float16, *reinterpret_cast<const uint16_t*>(bp)));
  const uint2 p0 = *reinterpret_cast<const uint2*>(bp + 2u);
  const uint2 p1 = *reinterpret_cast<const uint2*>(bp + 10u);
  const uint2 p2 = *reinterpret_cast<const uint2*>(bp + 18u);
  const uint2 p3 = *reinterpret_cast<const uint2*>(bp + 26u);
  const uint32_t qw[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t v = qw[i];
    out[4 * i + 0] =
        d * static_cast<float>(static_cast<int8_t>(v & 0xffu));
    out[4 * i + 1] =
        d * static_cast<float>(static_cast<int8_t>((v >> 8u) & 0xffu));
    out[4 * i + 2] =
        d * static_cast<float>(static_cast<int8_t>((v >> 16u) & 0xffu));
    out[4 * i + 3] =
        d * static_cast<float>(static_cast<int8_t>((v >> 24u) & 0xffu));
  }
}

__global__ __launch_bounds__(256) void head_sketch_build_kernel(
    const uint8_t* __restrict__ w, uint32_t rows, uint32_t cols,
    uint32_t padded_rows, uint32_t num_groups, uint32_t num_units,
    uint32_t codes_off, uint32_t scales_off, uint32_t row_bias_off,
    uint32_t row_abs_off, uint32_t row_sigma_off, uint8_t* __restrict__ sketch,
    uint32_t* __restrict__ codes, uint32_t* __restrict__ scales,
    float* __restrict__ row_bias, float* __restrict__ row_abs,
    float* __restrict__ row_sigma) {
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5, lane = tid & 31;
  const uint32_t g = blockIdx.x;
  if (g == 0u && tid == 0u) {
    HeadSketchHeader* hdr = reinterpret_cast<HeadSketchHeader*>(sketch);
    hdr->magic = kHeadSketchMagic;
    hdr->version = kHeadSketchVersion;
    hdr->type = HY4_TYPE_Q8_0;
    hdr->rows = rows;
    hdr->cols = cols;
    hdr->padded_rows = padded_rows;
    hdr->num_groups = num_groups;
    hdr->num_units = num_units;
    hdr->codes_off = codes_off;
    hdr->scales_off = scales_off;
    hdr->row_bias_off = row_bias_off;
    hdr->row_abs_off = row_abs_off;
    hdr->row_sigma_off = row_sigma_off;
    hdr->reserved[0] = 0u;
    hdr->reserved[1] = 0u;
    hdr->reserved[2] = 0u;
  }
  const uint32_t row = g * 32u + lane;
  const bool valid = row < rows;
  const uint64_t row_bytes = static_cast<uint64_t>(cols / 32u) * 34ull;
  const uint8_t* row_ptr =
      valid ? w + static_cast<uint64_t>(row) * row_bytes : nullptr;
  float bias_acc = 0.0f, abs_acc = 0.0f, sig_acc = 0.0f;
  for (uint32_t u = wave; u < num_units; u += 8u) {
    uint32_t words[4] = {0u, 0u, 0u, 0u};
    uint32_t scale_word = 0u;
    if (valid) {
      const uint8_t* bp =
          row_ptr + static_cast<uint64_t>(2u * u) * 34ull;
      _Float16 s_h[2] = {static_cast<_Float16>(0.0f),
                         static_cast<_Float16>(0.0f)};
      for (int blk = 0; blk < 2; ++blk) {
        float wv[32];
        head_q8_decode_block(bp + 34u * static_cast<uint32_t>(blk), wv);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i)
          amax = __builtin_fmaxf(amax, __builtin_fabsf(wv[i]));
        _Float16 sh = head_half_ceil(amax);
        if (amax > 0.0f && static_cast<float>(sh) <= amax) {
          uint16_t bits = __builtin_bit_cast(uint16_t, sh);
          bits += 1u;
          sh = __builtin_bit_cast(_Float16, bits);
        }
        s_h[blk] = sh;
        const float s = static_cast<float>(sh);
        const float inv_s = s > 0.0f ? (1.0f / s) : 0.0f;
        if (s > 0.0f) {
#pragma unroll
          for (int i = 0; i < 32; ++i) {
            const uint32_t c = static_cast<uint32_t>(blk * 32 + i);
            const uint32_t col = u * 64u + c;
            const float at = 1.5f * (wv[i] * inv_s + 1.0f) +
                             head_weight_dither(col);
            int qi = static_cast<int>(__builtin_floorf(at));
            if (qi < 0) qi = 0;
            if (qi > 3) qi = 3;
            const uint32_t qtr = c >> 4;
            const uint32_t rr = c & 15u;
            const uint32_t kk = rr >> 2;
            const uint32_t jj = rr & 3u;
            words[kk] |= (static_cast<uint32_t>(qi) & 3u)
                         << (2u * qtr + 8u * jj);
          }
        }
        bias_acc += s;
        sig_acc = __builtin_fmaxf(sig_acc, s);
        abs_acc = __builtin_fmaxf(abs_acc, amax);
      }
      scale_word = __builtin_bit_cast(uint32_t, half2_t{s_h[0], s_h[1]});
    }
    scales[(static_cast<uint64_t>(g) * num_units + u) * 32ull + lane] =
        scale_word;
    uint32_t* cbase = codes +
                      ((static_cast<uint64_t>(g) * num_units + u) * 4ull) *
                          32ull;
#pragma unroll
    for (int p = 0; p < 4; ++p) cbase[p * 32 + lane] = words[p];
  }
  __shared__ float s_bias[8][33];
  __shared__ float s_abs[8][33];
  __shared__ float s_sig[8][33];
  s_bias[wave][lane] = bias_acc;
  s_abs[wave][lane] = abs_acc;
  s_sig[wave][lane] = sig_acc;
  __syncthreads();
  if (wave == 0u) {
    float b = 0.0f, a = 0.0f, s = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      b += s_bias[ww][lane];
      a = __builtin_fmaxf(a, s_abs[ww][lane]);
      s = __builtin_fmaxf(s, s_sig[ww][lane]);
    }
    row_bias[row] = b;
    row_abs[row] = a;
    row_sigma[row] = s;
  }
}

__global__ __launch_bounds__(256) void head_screen_prepare_kernel(
    const float* __restrict__ x, uint32_t cols, uint32_t num_units,
    uint32_t* __restrict__ qx_words, float4* __restrict__ x_dot,
    float2* __restrict__ x_sq, uint32_t* __restrict__ out_rescored_blocks) {
  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (tok == 0u && tid == 0u && out_rescored_blocks != nullptr)
    *out_rescored_blocks = 0u;
  const float* x_tok = x + static_cast<uint64_t>(tok) * cols;
  for (uint32_t u = tid; u < num_units; u += 256u) {
    const float* xu = x_tok + static_cast<uint64_t>(u) * 64ull;
    uint32_t words[16];
    float dot_sc[2];
    float dot_dith[2];
    float sq_out[2];
    for (int blk = 0; blk < 2; ++blk) {
      const float* xb = xu + blk * 32;
      float top = 0.0f;
      double sq = 0.0;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const float xv = xb[i];
        top = __builtin_fmaxf(top, __builtin_fabsf(xv));
        sq += static_cast<double>(xv) * static_cast<double>(xv);
      }
      const bool fin =
          __builtin_isfinite(top) && __builtin_isfinite(static_cast<float>(sq));
      const float d = (fin && top > 0.0f) ? (top / 127.0f) : 1.0f;
      const float inv_d = 1.0f / d;
      double dithered = 0.0;
      for (int w = 0; w < 8; ++w) {
        uint32_t word = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int i = w * 4 + j;
          const uint32_t col =
              u * 64u + static_cast<uint32_t>(blk * 32 + i);
          int qi = 0;
          if (fin) {
            qi = static_cast<int>(
                __builtin_floorf(xb[i] * inv_d + head_input_dither(col)));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
          }
          dithered += static_cast<double>(qi) *
                      (1.0 + static_cast<double>(head_weight_dither(col)));
          word |= (static_cast<uint32_t>(static_cast<int8_t>(qi)) & 0xffu)
                  << (8 * j);
        }
        words[blk * 8 + w] = word;
      }
      dot_sc[blk] = (fin && top > 0.0f) ? (d / 1.5f) : 0.0f;
      dot_dith[blk] = static_cast<float>(-dithered);
      sq_out[blk] = fin ? static_cast<float>(
                              sq + 384.0 * static_cast<double>(d) *
                                       static_cast<double>(d))
                        : __builtin_inff();
    }
    uint32_t* dst =
        qx_words + (static_cast<uint64_t>(tok) * num_units + u) * 16ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint4 v = {words[4 * j], words[4 * j + 1], words[4 * j + 2],
                       words[4 * j + 3]};
      *reinterpret_cast<uint4*>(dst + 4 * j) = v;
    }
    const uint64_t meta_at = static_cast<uint64_t>(tok) * num_units + u;
    x_dot[meta_at] = float4{dot_sc[0], dot_dith[0], dot_sc[1], dot_dith[1]};
    x_sq[meta_at] = float2{sq_out[0], sq_out[1]};
  }
}

template<int kTok>
__global__ __launch_bounds__(256) void head_sketch_screen_kernel(
    const uint32_t* __restrict__ codes, const uint32_t* __restrict__ scales,
    const uint32_t* __restrict__ qx_words, const float4* __restrict__ x_dot,
    const float2* __restrict__ x_sq, uint32_t rows, uint32_t num_units,
    uint32_t num_groups, uint32_t tok0, uint32_t chunk,
    float* __restrict__ group_ub, float* __restrict__ group_dot,
    int32_t* __restrict__ group_nom) {
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5, lane = tid & 31;
  const uint32_t g = blockIdx.x;
  __shared__ uint32_t s_qx[kTok * 8 * 16];
  __shared__ float4 s_xdot[kTok * 8];
  __shared__ float2 s_xsq[kTok * 8];
  __shared__ float s_dot[kTok * 8][33];
  __shared__ float s_var[kTok * 8][33];
  // Accumulate per-(token, wave, lane) partials directly in shared memory so
  // the kTok=8 specialization keeps VGPRs low and spills nothing.
#pragma unroll
  for (int t = 0; t < kTok; ++t) {
    s_dot[t * 8 + static_cast<int>(wave)][lane] = 0.0f;
    s_var[t * 8 + static_cast<int>(wave)][lane] = 0.0f;
  }
  for (uint32_t u0 = 0u; u0 < num_units; u0 += 8u) {
    constexpr int kWords = kTok * 128;
    for (int idx = tid; idx < kWords; idx += 256) {
      const int t = idx / 128;
      const int rem = idx % 128;
      const int wv = rem / 16;
      const int wi = rem % 16;
      const uint32_t u = u0 + static_cast<uint32_t>(wv);
      uint32_t val = 0u;
      if (static_cast<uint32_t>(t) < chunk && u < num_units) {
        val = qx_words[((static_cast<uint64_t>(tok0 + t) * num_units + u) *
                        16ull) +
                       static_cast<uint64_t>(wi)];
      }
      s_qx[idx] = val;
    }
    for (int idx = tid; idx < kTok * 8; idx += 256) {
      const int t = idx / 8;
      const int wv = idx % 8;
      const uint32_t u = u0 + static_cast<uint32_t>(wv);
      float4 xd = {0.0f, 0.0f, 0.0f, 0.0f};
      float2 xq = {0.0f, 0.0f};
      if (static_cast<uint32_t>(t) < chunk && u < num_units) {
        const uint64_t at =
            static_cast<uint64_t>(tok0 + t) * num_units + u;
        xd = x_dot[at];
        xq = x_sq[at];
      }
      s_xdot[idx] = xd;
      s_xsq[idx] = xq;
    }
    __syncthreads();
    const uint32_t u = u0 + wave;
    if (u < num_units) {
      const uint32_t sc_word =
          scales[(static_cast<uint64_t>(g) * num_units + u) * 32ull + lane];
      const half2_t h2 = __builtin_bit_cast(half2_t, sc_word);
      const float s0 = static_cast<float>(h2.x);
      const float s1 = static_cast<float>(h2.y);
      const float s00 = s0 * s0;
      const float s11 = s1 * s1;
      uint32_t cw[4];
#pragma unroll
      for (int p = 0; p < 4; ++p)
        cw[p] = codes[((static_cast<uint64_t>(g) * num_units + u) * 4ull +
                       static_cast<uint64_t>(p)) *
                          32ull +
                      lane];
#pragma unroll 1
      for (int t = 0; t < kTok; ++t) {
        if (static_cast<uint32_t>(t) < chunk) {
          const int slot = t * 8 + static_cast<int>(wave);
          int sum0 = 0, sum1 = 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
              const uint32_t packed = (cw[k] >> (2 * b)) & 0x03030303u;
              const uint32_t qxw = s_qx[slot * 16 + (4 * b + k)];
              sum0 = __builtin_amdgcn_sudot4(false, static_cast<int>(packed),
                                             true, static_cast<int>(qxw),
                                             sum0, false);
            }
#pragma unroll
            for (int b = 2; b < 4; ++b) {
              const uint32_t packed = (cw[k] >> (2 * b)) & 0x03030303u;
              const uint32_t qxw = s_qx[slot * 16 + (4 * b + k)];
              sum1 = __builtin_amdgcn_sudot4(false, static_cast<int>(packed),
                                             true, static_cast<int>(qxw),
                                             sum1, false);
            }
          }
          const float4 xd = s_xdot[slot];
          const float2 xq = s_xsq[slot];
          float d_acc = s_dot[slot][lane];
          d_acc = __builtin_fmaf(s0 * xd.x, static_cast<float>(sum0) + xd.y,
                                 d_acc);
          d_acc = __builtin_fmaf(s1 * xd.z, static_cast<float>(sum1) + xd.w,
                                 d_acc);
          s_dot[slot][lane] = d_acc;
          float v_acc = s_var[slot][lane];
          v_acc = __builtin_fmaf(s00, xq.x, v_acc);
          v_acc = __builtin_fmaf(s11, xq.y, v_acc);
          s_var[slot][lane] = v_acc;
        }
      }
    }
    __syncthreads();
  }
  __syncthreads();
  if (wave == 0u) {
    constexpr float kSlack = 8.3256f * 0.1924501f + 4e-3f;
    constexpr float kMargin = 2e-5f;
    const uint32_t row = g * 32u + lane;
    const bool valid_row = row < rows;
#pragma unroll
    for (int t = 0; t < kTok; ++t) {
      if (static_cast<uint32_t>(t) >= chunk) continue;
      float dot = 0.0f, vr = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        dot += s_dot[t * 8 + w][lane];
        vr += s_var[t * 8 + w][lane];
      }
      float ub = -__builtin_inff();
      float ndot = -__builtin_inff();
      if (valid_row) {
        const float err = kSlack * __builtin_sqrtf(vr);
        const bool ok = __builtin_isfinite(dot) && __builtin_isfinite(err);
        ub = ok ? (dot + err + kMargin * (__builtin_fabsf(dot) + err))
                : __builtin_inff();
        ndot = __builtin_isfinite(dot) ? dot : -__builtin_inff();
      }
      float max_ub = ub;
      float bv = ndot;
      int32_t bi = valid_row ? static_cast<int32_t>(row) : 0x7fffffff;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float oub = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ static_cast<uint32_t>(off)) << 2,
                       __builtin_bit_cast(int, max_ub)));
        max_ub = __builtin_fmaxf(max_ub, oub);
        const float ov = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ static_cast<uint32_t>(off)) << 2,
                       __builtin_bit_cast(int, bv)));
        const int32_t oi = __builtin_amdgcn_ds_bpermute(
            (lane ^ static_cast<uint32_t>(off)) << 2, bi);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0u) {
        const uint64_t at =
            static_cast<uint64_t>(tok0 + t) * num_groups + g;
        group_ub[at] = max_ub;
        group_dot[at] = bv;
        group_nom[at] = bi;
      }
    }
  }
}

__device__ __forceinline__ float head_exact_q8_dot(const uint8_t* wrow,
                                                   const float* x,
                                                   uint32_t cols) {
  float acc = 0.0f;
  const uint32_t nblocks = cols / 32u;
  for (uint32_t b = 0u; b < nblocks; ++b) {
    const uint8_t* bp = wrow + static_cast<uint64_t>(b) * 34ull;
    const float d = static_cast<float>(
        __builtin_bit_cast(_Float16, *reinterpret_cast<const uint16_t*>(bp)));
    const uint2 p0 = *reinterpret_cast<const uint2*>(bp + 2u);
    const uint2 p1 = *reinterpret_cast<const uint2*>(bp + 10u);
    const uint2 p2 = *reinterpret_cast<const uint2*>(bp + 18u);
    const uint2 p3 = *reinterpret_cast<const uint2*>(bp + 26u);
    const uint32_t qw[8] = {p0.x, p0.y, p1.x, p1.y, p2.x, p2.y, p3.x, p3.y};
    const float* xp = x + static_cast<uint64_t>(b) * 32ull;
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 fx = *reinterpret_cast<const float4*>(xp + 4 * i);
      const uint32_t v = qw[i];
      const float w0 =
          static_cast<float>(static_cast<int8_t>(v & 0xffu));
      const float w1 =
          static_cast<float>(static_cast<int8_t>((v >> 8u) & 0xffu));
      const float w2 =
          static_cast<float>(static_cast<int8_t>((v >> 16u) & 0xffu));
      const float w3 =
          static_cast<float>(static_cast<int8_t>((v >> 24u) & 0xffu));
      sum = __builtin_fmaf(w0, fx.x, sum);
      sum = __builtin_fmaf(w1, fx.y, sum);
      sum = __builtin_fmaf(w2, fx.z, sum);
      sum = __builtin_fmaf(w3, fx.w, sum);
    }
    acc = __builtin_fmaf(d, sum, acc);
  }
  return finite_or_zero(acc);
}

__global__ __launch_bounds__(256) void head_sketch_nominee_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x,
    uint32_t rows, uint32_t cols, uint32_t num_groups, uint64_t row_bytes,
    const float* __restrict__ group_ub, const float* __restrict__ group_dot,
    const int32_t* __restrict__ group_nom, float* __restrict__ nom_val,
    int32_t* __restrict__ nom_idx, int32_t* __restrict__ rescore_list,
    uint32_t* __restrict__ rescore_count,
    uint32_t* __restrict__ out_rescored_blocks, uint32_t tok0) {
  (void)rows;
  const uint32_t t = blockIdx.x;
  const uint32_t gt = tok0 + t;
  const uint32_t tid = threadIdx.x;
  const float* gub = group_ub + static_cast<uint64_t>(gt) * num_groups;
  const float* gdot = group_dot + static_cast<uint64_t>(gt) * num_groups;
  const int32_t* gnom = group_nom + static_cast<uint64_t>(gt) * num_groups;
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  __shared__ int32_t s_sel[4];
  __shared__ float s_nom_val[4];
  __shared__ int32_t s_nom_idx[4];
  __shared__ uint32_t s_count;
  if (tid < 4u) s_sel[tid] = -1;
  __syncthreads();
  const uint32_t nsel = num_groups < 4u ? num_groups : 4u;
  for (uint32_t pass = 0u; pass < nsel; ++pass) {
    float bv = -__builtin_inff();
    int32_t bi = -1;
    for (uint32_t g = tid; g < num_groups; g += 256u) {
      bool skip = false;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int32_t sp = s_sel[p];
        if (sp >= 0 && static_cast<uint32_t>(sp) == g) skip = true;
      }
      if (skip) continue;
      const float v = gdot[g];
      if (v > bv || (v == bv && (bi < 0 || static_cast<int32_t>(g) < bi))) {
        bv = v;
        bi = static_cast<int32_t>(g);
      }
    }
    s_val[tid] = bv;
    s_idx[tid] = bi;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
      if (tid < s) {
        const float vr = s_val[tid + s], vl = s_val[tid];
        const int32_t ir = s_idx[tid + s], il = s_idx[tid];
        if (vr > vl ||
            (vr == vl && ir >= 0 && (il < 0 || ir < il))) {
          s_val[tid] = vr;
          s_idx[tid] = ir;
        }
      }
      __syncthreads();
    }
    if (tid == 0u) s_sel[pass] = s_idx[0];
    __syncthreads();
  }
  if (tid < nsel) {
    const int32_t g = s_sel[tid];
    const int32_t nr = gnom[g];
    const float* x_tok = x + static_cast<uint64_t>(gt) * cols;
    s_nom_val[tid] =
        head_exact_q8_dot(w + static_cast<uint64_t>(nr) * row_bytes, x_tok,
                          cols);
    s_nom_idx[tid] = nr;
  }
  __syncthreads();
  if (tid == 0u) {
    float bv = -__builtin_inff();
    int32_t bi = 0x7fffffff;
    for (uint32_t i = 0u; i < nsel; ++i) {
      const float v = s_nom_val[i];
      const int32_t idx = s_nom_idx[i];
      if (v > bv || (v == bv && idx < bi)) {
        bv = v;
        bi = idx;
      }
    }
    nom_val[gt] = bv;
    nom_idx[gt] = bi;
    s_val[0] = bv;
    s_count = 0u;
  }
  __syncthreads();
  const float thresh = s_val[0];
  for (uint32_t g = tid; g < num_groups; g += 256u) {
    bool top = false;
#pragma unroll
    for (int p = 0; p < 4; ++p)
      if (s_sel[p] >= 0 && static_cast<uint32_t>(s_sel[p]) == g) top = true;
    if (!(gub[g] < thresh) || top) {
      const uint32_t pos = atomicAdd(&s_count, 1u);
      rescore_list[static_cast<uint64_t>(gt) * num_groups + pos] =
          static_cast<int32_t>(g);
    }
  }
  __syncthreads();
  if (tid == 0u) {
    rescore_count[gt] = s_count;
    if (out_rescored_blocks != nullptr)
      atomicAdd(out_rescored_blocks, s_count);
  }
}

__global__ __launch_bounds__(256) void head_sketch_rescore_blocks_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t rows,
    uint32_t cols, uint32_t num_groups, uint64_t row_bytes,
    const int32_t* __restrict__ rescore_list,
    const uint32_t* __restrict__ rescore_count,
    float* __restrict__ part_val, int32_t* __restrict__ part_idx,
    uint32_t tok0) {
  const uint32_t bx = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t gt = tok0 + t;
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5, lane = tid & 31;
  const uint32_t sub = lane & 7u, row_in_w = lane >> 3;
  const uint32_t row_local = wave * 4u + row_in_w;
  const float* x_tok = x + static_cast<uint64_t>(gt) * cols;
  const uint32_t count = rescore_count[gt];
  const int32_t* list = rescore_list + static_cast<uint64_t>(gt) * num_groups;
  const uint32_t nblocks = cols / 32u;
  __shared__ float s_row_val[32];
  float bv = -__builtin_inff();
  int32_t bi = 0x7fffffff;
  for (uint32_t i = bx; i < count; i += kHeadRescoreBlocks) {
    const uint32_t g = static_cast<uint32_t>(list[i]);
    const uint32_t row = g * 32u + row_local;
    float acc = 0.0f;
    if (row < rows) {
      const uint8_t* wrow = w + static_cast<uint64_t>(row) * row_bytes;
      for (uint32_t b = sub; b < nblocks; b += 8u) {
        const uint8_t* bp = wrow + static_cast<uint64_t>(b) * 34ull;
        const float d = static_cast<float>(__builtin_bit_cast(
            _Float16, *reinterpret_cast<const uint16_t*>(bp)));
        const uint2 p0 = *reinterpret_cast<const uint2*>(bp + 2u);
        const uint2 p1 = *reinterpret_cast<const uint2*>(bp + 10u);
        const uint2 p2 = *reinterpret_cast<const uint2*>(bp + 18u);
        const uint2 p3 = *reinterpret_cast<const uint2*>(bp + 26u);
        const uint32_t qw[8] = {p0.x, p0.y, p1.x, p1.y,
                                p2.x, p2.y, p3.x, p3.y};
        const float* xp = x_tok + static_cast<uint64_t>(b) * 32ull;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float4 fx = *reinterpret_cast<const float4*>(xp + 4 * j);
          const uint32_t v = qw[j];
          const float w0 =
              static_cast<float>(static_cast<int8_t>(v & 0xffu));
          const float w1 =
              static_cast<float>(static_cast<int8_t>((v >> 8u) & 0xffu));
          const float w2 =
              static_cast<float>(static_cast<int8_t>((v >> 16u) & 0xffu));
          const float w3 =
              static_cast<float>(static_cast<int8_t>((v >> 24u) & 0xffu));
          sum = __builtin_fmaf(w0, fx.x, sum);
          sum = __builtin_fmaf(w1, fx.y, sum);
          sum = __builtin_fmaf(w2, fx.z, sum);
          sum = __builtin_fmaf(w3, fx.w, sum);
        }
        acc = __builtin_fmaf(d, sum, acc);
      }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ static_cast<uint32_t>(off)) << 2,
                     __builtin_bit_cast(int, acc)));
      acc += ov;
    }
    if (sub == 0u) {
      s_row_val[row_local] =
          (row < rows) ? finite_or_zero(acc) : -__builtin_inff();
    }
    __syncthreads();
    if (wave == 0u) {
      const float rv = s_row_val[lane];
      const uint32_t r = g * 32u + lane;
      if (r < rows &&
          (rv > bv || (rv == bv && static_cast<int32_t>(r) < bi))) {
        bv = rv;
        bi = static_cast<int32_t>(r);
      }
    }
    __syncthreads();
  }
  if (wave == 0u) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane ^ static_cast<uint32_t>(off)) << 2,
                     __builtin_bit_cast(int, bv)));
      const int32_t oi = __builtin_amdgcn_ds_bpermute(
          (lane ^ static_cast<uint32_t>(off)) << 2, bi);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (tid == 0u) {
      const uint64_t at =
          static_cast<uint64_t>(gt) * kHeadRescoreBlocks + bx;
      part_val[at] = bv;
      part_idx[at] = bi;
    }
  }
}

__global__ __launch_bounds__(64) void head_sketch_rescore_merge_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    const float* __restrict__ nom_val, const int32_t* __restrict__ nom_idx,
    int32_t* __restrict__ out_idx, float* __restrict__ tp_buf, uint32_t rank,
    uint32_t total_tokens, uint32_t tok0) {
  const uint32_t t = blockIdx.x;
  const uint32_t gt = tok0 + t;
  const uint32_t tid = threadIdx.x;
  __shared__ float s_val[kHeadRescoreBlocks];
  __shared__ int32_t s_idx[kHeadRescoreBlocks];
  const uint64_t base = static_cast<uint64_t>(gt) * kHeadRescoreBlocks;
  s_val[tid] = part_val[base + tid];
  s_idx[tid] = part_idx[base + tid];
  __syncthreads();
  for (uint32_t s = kHeadRescoreBlocks / 2u; s > 0u; s >>= 1u) {
    if (tid < s) {
      const float vr = s_val[tid + s], vl = s_val[tid];
      const int32_t ir = s_idx[tid + s], il = s_idx[tid];
      if (vr > vl || (vr == vl && ir < il)) {
        s_val[tid] = vr;
        s_idx[tid] = ir;
      }
    }
    __syncthreads();
  }
  if (tid == 0u) {
    float best_v = s_val[0];
    int32_t best_i = s_idx[0];
    const float nv = nom_val[gt];
    const int32_t ni = nom_idx[gt];
    if (nv > best_v || (nv == best_v && ni < best_i)) {
      best_v = nv;
      best_i = ni;
    }
    if (tp_buf != nullptr) {
      tp_buf[0u * total_tokens + gt] = (rank == 0u) ? best_v : 0.0f;
      tp_buf[1u * total_tokens + gt] =
          (rank == 0u) ? static_cast<float>(best_i) : 0.0f;
      tp_buf[2u * total_tokens + gt] = (rank == 1u) ? best_v : 0.0f;
      tp_buf[3u * total_tokens + gt] =
          (rank == 1u) ? static_cast<float>(best_i) : 0.0f;
    } else if (out_idx != nullptr) {
      out_idx[gt] = best_i;
    }
  }
}

}  // namespace

extern "C" {

int hy4_f16_dense(int type, const void* w, const void* x, void* out, uint32_t m,
                  uint32_t n, uint32_t k, uint32_t groups, uint32_t io,
                  hipStream_t stream) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0},
                   io, stream);
}

int hy4_f16_dense_gated(int type, const void* w, const void* x, void* out,
                        uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                        uint32_t io, const float* gate, hipStream_t stream) {
  if (m % 16 != 0)
    return 1;
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0, gate, 1},
                   io, stream);
}

int hy4_f16_dense_attn_gate(int type, const void* w, const void* x, void* out,
                            uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                            uint32_t io, const float* proj,
                            hipStream_t stream) {
  if (m % 16 != 0)
    return 1;
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0, proj, 2},
                   io, stream);
}

int hy4_f16_dense_pair(int type, const void* w1, void* out1, uint32_t m1,
                       const void* w2, void* out2, uint32_t m2, const void* x,
                       uint32_t n, uint32_t k, uint32_t io,
                       hipStream_t stream) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w1), x, out1, m1, n, k, 1,
                    static_cast<const uint8_t*>(w2), out2, m2},
                   io, stream);
}

int hy4_f16_dense_triple(int type, const void* w1, void* out1, uint32_t m1,
                         const void* w2, void* out2, uint32_t m2,
                         const void* w3, void* out3, uint32_t m3,
                         const void* x, uint32_t n, uint32_t k, uint32_t io,
                         hipStream_t stream) {
  if (w2 == nullptr || m2 == 0u || w3 == nullptr || m3 == 0u) return 1;
  return dense_run(type,
                   {static_cast<const uint8_t*>(w1), x, out1, m1, n, k, 1,
                    static_cast<const uint8_t*>(w2), out2, m2, nullptr, 0,
                    static_cast<const uint8_t*>(w3), out3, m3},
                   io, stream);
}

int hy4_f16_dense_add(int type, const void* w, const void* x, void* out,
                      uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                      uint32_t io, const float* add, hipStream_t stream) {
  if (m % 16 != 0)
    return 1;
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0, add, 3},
                   io, stream);
}

int hy4_f16_dense_swiglu(int type, const void* gate_w, const void* up_w,
                         const void* x, void* out, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t io, float limit, void* stream) {
  if (gate_w == nullptr || up_w == nullptr || x == nullptr || out == nullptr ||
      m == 0 || m % 32 != 0 || k == 0 || k % 256 != 0 || n == 0 || n > 128u ||
      (io & ~(HY4_F16_X_HALF | HY4_F16_OUT_HALF)) != 0 ||
      std::getenv("HY4_NO_F16_SMALL") != nullptr ||
      f16_file_exists("/tmp/hy4-no-f16-small")) {
    return 1;
  }
  hipStream_t hs = static_cast<hipStream_t>(stream);
  auto run_io = [&](auto f_tag) {
    using F = decltype(f_tag);
    switch (io) {
      case 0:
        return dense_swiglu_launch<F, float, float>(gate_w, up_w, x, out, m, n,
                                                    k, limit, hs);
      case HY4_F16_X_HALF:
        return dense_swiglu_launch<F, _Float16, float>(gate_w, up_w, x, out, m,
                                                       n, k, limit, hs);
      case HY4_F16_OUT_HALF:
        return dense_swiglu_launch<F, float, _Float16>(gate_w, up_w, x, out, m,
                                                       n, k, limit, hs);
      default:
        return dense_swiglu_launch<F, _Float16, _Float16>(gate_w, up_w, x, out,
                                                          m, n, k, limit, hs);
    }
  };
  switch (type) {
    case HY4_TYPE_Q8_0:
      return run_io(Q8{});
    case HY4_TYPE_Q4_K:
      return run_io(Q4K{});
    case HY4_TYPE_Q6_K:
      return run_io(Q6K{});
    default:
      return 1;
  }
}

int hy4_f16_routed(int type, const void* w, const void* w_up,
                   uint64_t expert_bytes, const void* x, uint32_t x_div,
                   const int32_t* rows, const int32_t* bounds,
                   const int32_t* tiles, uint32_t n_tiles, const float* route_w,
                   float limit, void* y, uint32_t m, uint32_t k,
                   hipStream_t stream) {
  return routed_run<false>(type, w, w_up, expert_bytes, x, x_div, rows, bounds,
                           tiles, n_tiles, route_w, limit, y, m, k, stream);
}

int hy4_f16_routed_small(int type, const void* w, const void* w_up,
                         uint64_t expert_bytes, const void* x, uint32_t x_div,
                         const int32_t* rows, const int32_t* bounds,
                         const int32_t* tiles, uint32_t n_tiles,
                         const float* route_w, float limit, void* y, uint32_t m,
                         uint32_t k, hipStream_t stream) {
  return routed_run<true>(type, w, w_up, expert_bytes, x, x_div, rows, bounds,
                          tiles, n_tiles, route_w, limit, y, m, k, stream);
}

int hy4_f16_routed_wide(int type, const void* w, const void* w_up,
                        uint64_t expert_bytes, const void* x, uint32_t x_div,
                        const int32_t* rows, const int32_t* bounds,
                        const int32_t* tiles, uint32_t n_tiles,
                        const float* route_w, float limit, void* y, uint32_t m,
                        uint32_t k, int out_half, hipStream_t stream) {
  if (k % 256u != 0u || m == 0u || m % 16u != 0u || n_tiles == 0u ||
      x_div == 0u || w == nullptr || x == nullptr || rows == nullptr ||
      bounds == nullptr || tiles == nullptr || y == nullptr) {
    return 1;
  }
  switch (type) {
    case HY4_TYPE_Q8_0:
      return routed_wide_launch<Q8>(w, w_up, expert_bytes, x, x_div, rows,
                                    bounds, tiles, n_tiles, route_w, limit, y,
                                    m, k, out_half, stream);
    case HY4_TYPE_Q4_K:
      return routed_wide_launch<Q4K>(w, w_up, expert_bytes, x, x_div, rows,
                                     bounds, tiles, n_tiles, route_w, limit, y,
                                     m, k, out_half, stream);
    case HY4_TYPE_Q6_K:
      return routed_wide_launch<Q6K>(w, w_up, expert_bytes, x, x_div, rows,
                                     bounds, tiles, n_tiles, route_w, limit, y,
                                     m, k, out_half, stream);
    default:
      return 1;
  }
}

int hy4_f16_routed_coalesced(int type, const void* w, const void* w_up,
                             uint64_t expert_bytes, const void* x,
                             uint32_t x_div, const int32_t* rows,
                             const int32_t* bounds, const int32_t* tiles,
                             uint32_t n_tiles, const float* route_w,
                             float limit, void* y, uint32_t m, uint32_t k,
                             int out_half, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (k % 256u != 0u || m == 0u || m % 16u != 0u || n_tiles == 0u ||
      x_div == 0u || w == nullptr || x == nullptr || rows == nullptr ||
      bounds == nullptr || tiles == nullptr || y == nullptr) {
    return 1;
  }
  const auto launch_c = [&]<typename F>() -> int {
    const auto* a = static_cast<const uint8_t*>(w);
    const auto* b = static_cast<const uint8_t*>(w_up);
    const auto* xh = static_cast<const _Float16*>(x);
    const auto launch_sw = [&]<bool kStep41>() {
      if (w_up != nullptr) {
        routed_f16_kernel<F, _Float16, true, true, true, kStep41>
            <<<dim3((m + 127u) / 128u, n_tiles), kThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      } else if (out_half != 0) {
        routed_f16_kernel<F, _Float16, false, true, true, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      } else {
        routed_f16_kernel<F, _Float16, false, true, false, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      }
    };
    if (step41_f16_swizzle_enabled())
      launch_sw.template operator()<true>();
    else
      launch_sw.template operator()<false>();
    return hipGetLastError() == hipSuccess ? 0 : 1;
  };
  switch (type) {
    case HY4_TYPE_Q8_0:
      return launch_c.template operator()<Q8>();
    case HY4_TYPE_Q4_K:
      return launch_c.template operator()<Q4K>();
    case HY4_TYPE_Q6_K:
      return launch_c.template operator()<Q6K>();
    default:
      return 1;
  }
}

int hy4_f16_routed_coalesced_64(int type, const void* w, const void* w_up,
                                uint64_t expert_bytes, const void* x,
                                uint32_t x_div, const int32_t* rows,
                                const int32_t* bounds, const int32_t* tiles,
                                uint32_t n_tiles, const float* route_w,
                                float limit, void* y, uint32_t m, uint32_t k,
                                int out_half, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (k % 256u != 0u || m == 0u || m % 16u != 0u || n_tiles == 0u ||
      x_div == 0u || w == nullptr || x == nullptr || rows == nullptr ||
      bounds == nullptr || tiles == nullptr || y == nullptr) {
    return 1;
  }
  const auto launch_c64 = [&]<typename F>() -> int {
    const auto* a = static_cast<const uint8_t*>(w);
    const auto* b = static_cast<const uint8_t*>(w_up);
    const auto* xh = static_cast<const _Float16*>(x);
    const auto launch_sw = [&]<bool kStep41>() {
      if (w_up != nullptr) {
        routed_f16_64_kernel<F, true, true, kStep41>
            <<<dim3((m + 127u) / 128u, n_tiles), kThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      } else if (out_half != 0) {
        routed_f16_64_kernel<F, false, true, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      } else {
        routed_f16_64_kernel<F, false, false, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      }
    };
    if (step41_f16_swizzle_enabled())
      launch_sw.template operator()<true>();
    else
      launch_sw.template operator()<false>();
    return hipGetLastError() == hipSuccess ? 0 : 1;
  };
  switch (type) {
    case HY4_TYPE_Q8_0:
      return launch_c64.template operator()<Q8>();
    case HY4_TYPE_Q4_K:
      return launch_c64.template operator()<Q4K>();
    case HY4_TYPE_Q6_K:
      return launch_c64.template operator()<Q6K>();
    default:
      return 1;
  }
}

int hy4_f16_routed_coalesced_wide1024(int type, const void* w, const void* w_up,
                                      uint64_t expert_bytes, const void* x,
                                      uint32_t x_div, const int32_t* rows,
                                      const int32_t* bounds,
                                      const int32_t* tiles, uint32_t n_tiles,
                                      const float* route_w, float limit,
                                      void* y, uint32_t m, uint32_t k,
                                      int out_half, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (k % 256u != 0u || m == 0u || m % 16u != 0u || n_tiles == 0u ||
      x_div == 0u || w == nullptr || x == nullptr || rows == nullptr ||
      bounds == nullptr || tiles == nullptr || y == nullptr) {
    return 1;
  }
  const auto launch_w1024 = [&]<typename F>() -> int {
    const auto* a = static_cast<const uint8_t*>(w);
    const auto* b = static_cast<const uint8_t*>(w_up);
    const auto* xh = static_cast<const _Float16*>(x);
    const auto launch_sw = [&]<bool kStep41>() {
      if (w_up != nullptr) {
        routed_f16_160_512_kernel<F, true, true, kStep41>
            <<<dim3((m + 127u) / 128u, n_tiles), kThreads, 0, stream>>>(
                a, b, expert_bytes, xh, x_div, rows, bounds, tiles, route_w,
                limit, y, m, k);
      } else if (out_half != 0) {
        if (F::kWide && !f16_file_exists("/tmp/hy4-no-q6k-2wg")) {
          routed_f16_160_dn_2wg_kernel<F, kStep41>
              <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                  a, expert_bytes, xh, x_div, rows, bounds, tiles, y, m, k);
        } else {
          routed_f16_160_512_kernel<F, false, true, kStep41>
              <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                  a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                  nullptr, 0.0f, y, m, k);
        }
      } else {
        routed_f16_160_512_kernel<F, false, false, kStep41>
            <<<dim3((m + 255u) / 256u, n_tiles), kThreads, 0, stream>>>(
                a, nullptr, expert_bytes, xh, x_div, rows, bounds, tiles,
                nullptr, 0.0f, y, m, k);
      }
    };
    if (step41_f16_swizzle_enabled())
      launch_sw.template operator()<true>();
    else
      launch_sw.template operator()<false>();
    return hipGetLastError() == hipSuccess ? 0 : 1;
  };
  switch (type) {
    case HY4_TYPE_Q8_0:
      return launch_w1024.template operator()<Q8>();
    case HY4_TYPE_Q4_K:
      return launch_w1024.template operator()<Q4K>();
    case HY4_TYPE_Q6_K:
      return launch_w1024.template operator()<Q6K>();
    default:
      return 1;
  }
}

int hy4_moe_prep_and_narrow_f16(const int32_t* ids, uint32_t slots,
                                uint32_t n_experts, uint32_t tile_slots,
                                int32_t* pad_bounds, int32_t* rows_slot,
                                int32_t* tiles, uint32_t max_tiles,
                                const float* x_f32, void* x_f16,
                                uint32_t x_elems, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (ids == nullptr || pad_bounds == nullptr || rows_slot == nullptr ||
      tiles == nullptr || slots == 0u || slots > 2048u || n_experts != 512u ||
      tile_slots == 0u || max_tiles == 0u ||
      (x_elems != 0u &&
       (x_f32 == nullptr || x_f16 == nullptr || (x_elems % 8u) != 0u))) {
    return 1;
  }
  const uint32_t narrow_blocks =
      x_elems > 0u ? std::min<uint32_t>(64u, (x_elems + 4095u) / 4096u) : 0u;
  moe_prep_and_narrow_f16_kernel<<<dim3(1u + narrow_blocks), 512, 0, stream>>>(
      ids, slots, tile_slots, pad_bounds, rows_slot, tiles, max_tiles, x_f32,
      static_cast<_Float16*>(x_f16), x_elems / 8u);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_f16_routed_coalesced_16(int type, const void* w, const void* w_up,
                                uint64_t expert_bytes, const void* x,
                                uint32_t x_div, const int32_t* rows,
                                const int32_t* bounds, const int32_t* tiles,
                                uint32_t n_tiles, const float* route_w,
                                float limit, void* y, uint32_t m, uint32_t k,
                                int out_half, void* stream_ptr) {
  return routed_coalesced_small_dispatch<1>(
      type, w, w_up, expert_bytes, x, x_div, rows, bounds, tiles, n_tiles,
      route_w, limit, y, m, k, out_half, stream_ptr);
}

int hy4_f16_routed_coalesced_32(int type, const void* w, const void* w_up,
                                uint64_t expert_bytes, const void* x,
                                uint32_t x_div, const int32_t* rows,
                                const int32_t* bounds, const int32_t* tiles,
                                uint32_t n_tiles, const float* route_w,
                                float limit, void* y, uint32_t m, uint32_t k,
                                int out_half, void* stream_ptr) {
  return routed_coalesced_small_dispatch<2>(
      type, w, w_up, expert_bytes, x, x_div, rows, bounds, tiles, n_tiles,
      route_w, limit, y, m, k, out_half, stream_ptr);
}

uint32_t hy4_f16_routed_plan(const int32_t* ids, uint32_t slots,
                             uint32_t n_experts, int32_t* rows, int32_t* bounds,
                             int32_t* tiles) {
  for (uint32_t e = 0; e <= n_experts; ++e)
    bounds[e] = 0;
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      ++bounds[ids[s] + 1];
  for (uint32_t e = 0; e < n_experts; ++e)
    bounds[e + 1] += bounds[e];
  uint32_t n_tiles = 0;
  for (uint32_t e = 0; e < n_experts; ++e)
    for (int32_t t = 0; t * kSlots < bounds[e + 1] - bounds[e]; ++t)
      tiles[n_tiles++] = (int32_t)(e | (uint32_t)t << 16);
  /* Fill each bucket in slot order, using the next bucket's start as a cursor.
   */
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      rows[bounds[ids[s]]++] = (int32_t)s;
  for (uint32_t e = n_experts; e > 0; --e)
    bounds[e] = bounds[e - 1];
  bounds[0] = 0;
  return n_tiles;
}

int hy4_f16_routed_tiles_gpu_sized(const uint32_t* counts, uint32_t n_experts,
                                   uint32_t tile_slots, int32_t* tiles,
                                   uint32_t max_tiles, hipStream_t stream) {
  if (counts == nullptr || tiles == nullptr || n_experts == 0 ||
      tile_slots == 0 || max_tiles == 0) {
    return 1;
  }
  f16_routed_tiles_gpu_kernel<<<1, 256, 0, stream>>>(counts, n_experts,
                                                     tile_slots, tiles,
                                                     max_tiles);
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    std::fprintf(stderr, "[hy4_f16_routed_tiles_gpu] hip error: %s\n",
                 hipGetErrorString(err));
  }
  return err == hipSuccess ? 0 : 1;
}

int hy4_f16_routed_tiles_gpu(const uint32_t* counts, uint32_t n_experts,
                             int32_t* tiles, uint32_t max_tiles,
                             hipStream_t stream) {
  return hy4_f16_routed_tiles_gpu_sized(counts, n_experts, kSlots, tiles,
                                        max_tiles, stream);
}

int hy4_head_argmax(int type, const void* w, const float* x, uint32_t rows,
                    uint32_t tokens, uint32_t cols, int32_t* out_idx,
                    float* tp_buf, uint32_t rank, void* stream_ptr) {
  if (w == nullptr || x == nullptr || rows == 0u || tokens == 0u ||
      tokens > HeadArgmaxScratch::kMaxTokens || cols == 0u || rank > 1u ||
      (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const bool use_q8_gemv =
      type == HY4_TYPE_Q8_0 && tokens <= 8u && step31_head_q8_gemv_enabled();
  const bool use_q4k_gemv =
      type == HY4_TYPE_Q4_K &&
      tokens <= (step31_head_q4k_wide_enabled() ? 12u : 6u) &&
      std::getenv("HY4_NO_STEP14") == nullptr &&
      !f16_file_exists("/tmp/hy4-no-step14") &&
      !f16_file_exists("/tmp/hy4-no-step14-head");
  const uint32_t row_tile =
      (use_q4k_gemv || use_q8_gemv) ? kHeadGemvRows : kSmallRows;
  const uint32_t blocks = (rows + row_tile - 1u) / row_tile;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks) {
    return 1;
  }
  if (type == HY4_TYPE_BF16 || type == HY4_TYPE_F16) {
    if (cols % kStageK != 0u) return 1;
  } else if (type == HY4_TYPE_Q8_0 || type == HY4_TYPE_Q4_K ||
             type == HY4_TYPE_Q6_K) {
    if (cols % 256u != 0u) return 1;
  } else {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  // Callers passing a non-null stream must serialize use of the shared static
  // HeadArgmaxScratch (e.g. a stream implicitly ordered with default stream 0
  // for hipGraph capture/replay) and pre-warm it once before capturing.
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) {
    return 1;
  }
  HeadArgmaxScratch& s = *sp;
  const auto* wb = static_cast<const uint8_t*>(w);
  // Step 27: zero-spill expansion of the verify capacity. Every head kernel is
  // compiled for at most kHeadChunkTokens rows, so a wider pass runs the very
  // same kernels on consecutive chunks, each chunk at the same `blocks`
  // stride into the scratch (`[tok][block]`), and one trailing reduce reads
  // the whole token range. VGPR, LDS and scratch offsets per launch are
  // therefore identical to the 64-row build.
  // Step 31: quantized heads above 64 tokens use 48-row chunks so 65..96
  // tokens take two balanced passes (48 + rem <= 48) instead of 64 + 32 + rem.
  const bool quant_head =
      type == HY4_TYPE_Q8_0 || type == HY4_TYPE_Q4_K || type == HY4_TYPE_Q6_K;
  const uint32_t chunk_step =
      (quant_head && step31_head_enabled() && tokens > 64u)
          ? 48u
          : HeadArgmaxScratch::kHeadChunkTokens;
  int rc = 0;
  for (uint32_t off = 0u; off < tokens; off += chunk_step) {
    const uint32_t chunk = (tokens - off) < chunk_step ? (tokens - off)
                                                        : chunk_step;
    const float* x_chunk = x + static_cast<size_t>(off) * cols;
    float* vals_chunk = s.vals + static_cast<size_t>(off) * blocks;
    int32_t* idxs_chunk = s.idxs + static_cast<size_t>(off) * blocks;
    if (type == HY4_TYPE_BF16) {
      if (chunk <= 16u) {
        head_argmax_bf16_wmma_kernel<1>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else if (chunk <= 32u) {
        head_argmax_bf16_wmma_kernel<2>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else if (chunk <= 48u) {
        head_argmax_bf16_wmma_kernel<3>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else {
        head_argmax_bf16_wmma_kernel<4>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      }
      rc = hipGetLastError() == hipSuccess ? 0 : 1;
    } else if (type == HY4_TYPE_F16) {
      if (chunk <= 16u) {
        head_argmax_bf16_wmma_kernel<1, F16Stage>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else if (chunk <= 32u) {
        head_argmax_bf16_wmma_kernel<2, F16Stage>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else if (chunk <= 48u) {
        head_argmax_bf16_wmma_kernel<3, F16Stage>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      } else {
        head_argmax_bf16_wmma_kernel<4, F16Stage>
            <<<blocks, kSmallThreads, 0, stream>>>(wb, x_chunk, rows, chunk,
                                                   cols, blocks, vals_chunk,
                                                   idxs_chunk);
      }
      rc = hipGetLastError() == hipSuccess ? 0 : 1;
    } else if (type == HY4_TYPE_Q8_0) {
      rc = use_q8_gemv
               ? launch_head_q8_gemv(wb, x_chunk, rows, chunk, cols, blocks,
                                     vals_chunk, idxs_chunk, stream)
               : launch_head_argmax_quant<Q8>(wb, x_chunk, rows, chunk, cols,
                                               blocks, vals_chunk, idxs_chunk,
                                               stream);
    } else if (type == HY4_TYPE_Q4_K) {
      // `use_q4k_gemv` needs tokens <= 12, so it never fires on a later chunk.
      rc = use_q4k_gemv
               ? launch_head_q4k_gemv<false>(wb, x_chunk, rows, chunk, cols,
                                             blocks, vals_chunk, idxs_chunk,
                                             stream)
               : launch_head_argmax_quant<Q4K>(wb, x_chunk, rows, chunk, cols,
                                               blocks, vals_chunk, idxs_chunk,
                                               stream);
    } else {
      rc = launch_head_argmax_quant<Q6K>(wb, x_chunk, rows, chunk, cols, blocks,
                                         vals_chunk, idxs_chunk, stream);
    }
    if (rc != 0) break;
  }
  if (rc != 0) return rc;
  head_argmax_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx, tp_buf, rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

std::size_t hy4_head_sketch_bytes(int type, std::uint32_t rows,
                                  std::uint32_t cols) {
  if (type != HY4_TYPE_Q8_0 || rows == 0u || cols < 64u ||
      (cols % 64u) != 0u) {
    return 0u;
  }
  return static_cast<std::size_t>(head_sketch_layout(rows, cols).total_bytes);
}

int hy4_head_sketch_build(int type, const void* w, std::uint32_t rows,
                          std::uint32_t cols, void* sketch,
                          void* stream_ptr) {
  if (!step41_head_screen_enabled()) return 1;
  if (type != HY4_TYPE_Q8_0 || w == nullptr || sketch == nullptr ||
      rows == 0u || cols < 64u || (cols % 64u) != 0u) {
    return 1;
  }
  const HeadSketchLayout l = head_sketch_layout(rows, cols);
  auto* base = static_cast<uint8_t*>(sketch);
  auto* codes = reinterpret_cast<uint32_t*>(base + l.codes_off);
  auto* scales = reinterpret_cast<uint32_t*>(base + l.scales_off);
  auto* row_bias = reinterpret_cast<float*>(base + l.row_bias_off);
  auto* row_abs = reinterpret_cast<float*>(base + l.row_abs_off);
  auto* row_sigma = reinterpret_cast<float*>(base + l.row_sigma_off);
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  head_sketch_build_kernel<<<l.num_groups, 256, 0, stream>>>(
      static_cast<const uint8_t*>(w), rows, cols, l.padded_rows, l.num_groups,
      l.num_units, l.codes_off, l.scales_off, l.row_bias_off, l.row_abs_off,
      l.row_sigma_off, base, codes, scales, row_bias, row_abs, row_sigma);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

std::size_t hy4_head_screen_scratch_bytes(std::uint32_t rows,
                                          std::uint32_t cols) {
  if (rows == 0u || cols < 64u || (cols % 64u) != 0u) return 0u;
  return static_cast<std::size_t>(
      head_screen_scratch_layout(rows, cols).total_bytes);
}

int hy4_head_argmax_screened(
    int type, const void* w, const void* sketch, void* scratch,
    std::size_t scratch_bytes, const float* x, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t cols, std::int32_t* out_idx,
    float* tp_buf, std::uint32_t rank, void* stream_ptr,
    std::uint32_t* out_rescored_blocks) {
  if (!step41_head_screen_enabled()) return 1;
  if (type != HY4_TYPE_Q8_0 || w == nullptr || sketch == nullptr ||
      scratch == nullptr || x == nullptr || rows == 0u || tokens == 0u ||
      tokens > kHeadSketchMaxTokens || cols < 64u || (cols % 64u) != 0u ||
      rank > 1u || (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const HeadScreenScratchLayout sl =
      head_screen_scratch_layout(rows, cols);
  if (scratch_bytes < sl.total_bytes) return 1;
  const HeadSketchLayout kl = head_sketch_layout(rows, cols);
  const auto* kbase = static_cast<const uint8_t*>(sketch);
  const auto* codes =
      reinterpret_cast<const uint32_t*>(kbase + kl.codes_off);
  const auto* scales =
      reinterpret_cast<const uint32_t*>(kbase + kl.scales_off);
  auto* sb = static_cast<uint8_t*>(scratch);
  auto* qx_words = reinterpret_cast<uint32_t*>(sb + sl.qx_words_off);
  auto* x_dot = reinterpret_cast<float4*>(sb + sl.x_dot_off);
  auto* x_sq = reinterpret_cast<float2*>(sb + sl.x_sq_off);
  auto* group_ub = reinterpret_cast<float*>(sb + sl.group_ub_off);
  auto* group_dot = reinterpret_cast<float*>(sb + sl.group_dot_off);
  auto* group_nom = reinterpret_cast<int32_t*>(sb + sl.group_nom_off);
  auto* rescore_list = reinterpret_cast<int32_t*>(sb + sl.rescore_list_off);
  auto* rescore_count =
      reinterpret_cast<uint32_t*>(sb + sl.rescore_count_off);
  auto* nom_val = reinterpret_cast<float*>(sb + sl.nom_val_off);
  auto* nom_idx = reinterpret_cast<int32_t*>(sb + sl.nom_idx_off);
  auto* part_val = reinterpret_cast<float*>(sb + sl.rescore_part_val_off);
  auto* part_idx = reinterpret_cast<int32_t*>(sb + sl.rescore_part_idx_off);
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const uint32_t num_units = cols / 64u;
  const uint32_t num_groups = sl.num_groups;
  const uint64_t row_bytes = static_cast<uint64_t>(cols / 32u) * 34ull;
  const auto* wb = static_cast<const uint8_t*>(w);
  head_screen_prepare_kernel<<<tokens, 256, 0, stream>>>(
      x, cols, num_units, qx_words, x_dot, x_sq, out_rescored_blocks);
  if (hipGetLastError() != hipSuccess) return 1;
  for (uint32_t off = 0u; off < tokens; off += 8u) {
    const uint32_t chunk = (tokens - off) < 8u ? (tokens - off) : 8u;
    const auto launch_screen = [&]<int kTok>() {
      head_sketch_screen_kernel<kTok><<<num_groups, 256, 0, stream>>>(
          codes, scales, qx_words, x_dot, x_sq, rows, num_units, num_groups,
          off, chunk, group_ub, group_dot, group_nom);
    };
    if (chunk <= 1u)
      launch_screen.template operator()<1>();
    else if (chunk <= 2u)
      launch_screen.template operator()<2>();
    else if (chunk <= 4u)
      launch_screen.template operator()<4>();
    else
      launch_screen.template operator()<8>();
    head_sketch_nominee_kernel<<<chunk, 256, 0, stream>>>(
        wb, x, rows, cols, num_groups, row_bytes, group_ub, group_dot,
        group_nom, nom_val, nom_idx, rescore_list, rescore_count,
        out_rescored_blocks, off);
    head_sketch_rescore_blocks_kernel<<<dim3(kHeadRescoreBlocks, chunk), 256,
                                       0, stream>>>(
        wb, x, rows, cols, num_groups, row_bytes, rescore_list, rescore_count,
        part_val, part_idx, off);
    head_sketch_rescore_merge_kernel<<<chunk, 64, 0, stream>>>(
        part_val, part_idx, nom_val, nom_idx, out_idx, tp_buf, rank, tokens,
        off);
    if (hipGetLastError() != hipSuccess) return 1;
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

}  // extern "C"

namespace {

template <typename Stage = Bf16Stage>
__global__ __launch_bounds__(kSmallThreads) void head_top2_bf16_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * k * 2ull;

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const float* xp =
      x + static_cast<uint64_t>(min(r0, n - 1u)) * k + 8u * sh;
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  u32x4 x_next[2];
  const auto fetch_x = [&](uint32_t k0) {
    const u32x4* src = reinterpret_cast<const u32x4*>(xp + k0);
    x_next[0] = src[0];
    x_next[1] = src[1];
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
    const float4 a = __builtin_bit_cast(float4, x_next[0]);
    const float4 b = __builtin_bit_cast(float4, x_next[1]);
    *reinterpret_cast<half8*>(as) = half8{
        (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
        (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  };

  float8 acc = float8{};
  const uint32_t n_stages = k / kStageK;
  Stage w_next = Stage::load(wr, 0u, h);
  fetch_x(0u);
  for (uint32_t s = 0; s < n_stages; ++s) {
    const Stage ws = w_next;
    store_x(static_cast<int>(s));
    lds_barrier();
    if (s + 1u < n_stages) {
      w_next = Stage::load(wr, s + 1u, h);
      fetch_x((s + 1u) * kStageK);
    }
    const _Float16* cur = act + (s & 1u) * kTok * kPitch;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint32_t words[8];
      Stage::decode8(ws, u, words);
#pragma unroll
      for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
      const half16 b = __builtin_bit_cast(half16, words);
      const int kk = u * 16;
      const uint4 own = *reinterpret_cast<const uint4*>(
          cur + (lane % 16) * kPitch + kk + 8 * h);
      uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          b, __builtin_bit_cast(half16, v), acc);
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
        finite_or_zero(acc[e]);
  }
  __syncthreads();

  const uint32_t token = s_token;
  float v1 = -__builtin_inff();
  float v2 = -__builtin_inff();
  int32_t i1 = -1;
  int32_t i2 = -1;
  if (token < n) {
    const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t col_local = s_col + i;
      if (col_local < valid) {
        merge_top2_cand(v1, i1, v2, i2, row_s[i],
                        static_cast<int32_t>(block * kSmallRows + col_local));
      }
    }
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    const float ov1 = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(
                   (lane32 ^ off) << 2, __builtin_bit_cast(int, v1)));
    const int32_t oi1 = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, i1);
    const float ov2 = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(
                   (lane32 ^ off) << 2, __builtin_bit_cast(int, v2)));
    const int32_t oi2 = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, i2);
    merge_top2_cand(v1, i1, v2, i2, ov1, oi1);
    merge_top2_cand(v1, i1, v2, i2, ov2, oi2);
  }
  if (sub == 0u && token < n) {
    const uint64_t at1 = static_cast<uint64_t>(2u * token) * blocks + block;
    const uint64_t at2 =
        static_cast<uint64_t>(2u * token + 1u) * blocks + block;
    block_vals[at1] = v1;
    block_idxs[at1] = i1;
    block_vals[at2] = v2;
    block_idxs[at2] = i2;
  }
}

template <typename F>
__global__ __launch_bounds__(kSmallThreads) void head_top2_quant_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint64_t row_bytes = static_cast<uint64_t>(k / 256u) * F::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * row_bytes;
  int live = __builtin_amdgcn_readfirstlane(n > 0u ? 1 : 0);
  asm volatile("" : "+s"(live));

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const float* xp =
      x + static_cast<uint64_t>(min(r0, n - 1u)) * k + 8u * sh;
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  u32x4 x_next[2];
  const auto fetch_x = [&](uint32_t k0) {
    const u32x4* src = reinterpret_cast<const u32x4*>(xp + k0);
    x_next[0] = src[0];
    x_next[1] = src[1];
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
    const float4 a = __builtin_bit_cast(float4, x_next[0]);
    const float4 b = __builtin_bit_cast(float4, x_next[1]);
    *reinterpret_cast<half8*>(as) = half8{
        (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
        (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  };

  float8 acc = float8{};
  const uint32_t sblocks = k / 256u;
  typename F::Lane next = F::load(wr, h);
  fetch_x(0u);
  int g = 0;
  for (uint32_t sb = 0; sb < sblocks; ++sb) {
    const typename F::Lane q = next;
    if (sb + 1u < sblocks) {
      next = F::load(wr + static_cast<uint64_t>(sb + 1u) * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stg = 0; stg < 4; ++stg) {
      const uint32_t k0 = sb * 256u + stg * kStageK;
      store_x(g);
      lds_barrier();
      if (k0 + kStageK < k) fetch_x(k0 + kStageK);
      const _Float16* cur = act + (g & 1) * kTok * kPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stg * 2 + jj;
        const uint32_t affine = F::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          F::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          if (live > 0) {
            const uint4 own = *reinterpret_cast<const uint4*>(
                cur + (lane % 16) * kPitch + kk + 8 * h);
            uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                b, __builtin_bit_cast(half16, v), acc);
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
        finite_or_zero(acc[e]);
  }
  __syncthreads();

  const uint32_t token = s_token;
  float v1 = -__builtin_inff();
  float v2 = -__builtin_inff();
  int32_t i1 = -1;
  int32_t i2 = -1;
  if (token < n) {
    const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t col_local = s_col + i;
      if (col_local < valid) {
        merge_top2_cand(v1, i1, v2, i2, row_s[i],
                        static_cast<int32_t>(block * kSmallRows + col_local));
      }
    }
  }
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    const float ov1 = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(
                   (lane32 ^ off) << 2, __builtin_bit_cast(int, v1)));
    const int32_t oi1 = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, i1);
    const float ov2 = __builtin_bit_cast(
        float, __builtin_amdgcn_ds_bpermute(
                   (lane32 ^ off) << 2, __builtin_bit_cast(int, v2)));
    const int32_t oi2 = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, i2);
    merge_top2_cand(v1, i1, v2, i2, ov1, oi1);
    merge_top2_cand(v1, i1, v2, i2, ov2, oi2);
  }
  if (sub == 0u && token < n) {
    const uint64_t at1 =
        static_cast<uint64_t>(2u * token) * blocks_m + block;
    const uint64_t at2 =
        static_cast<uint64_t>(2u * token + 1u) * blocks_m + block;
    block_vals[at1] = v1;
    block_idxs[at1] = i1;
    block_vals[at2] = v2;
    block_idxs[at2] = i2;
  }
}

__global__ __launch_bounds__(256) void head_top2_reduce_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs, uint32_t blocks, uint32_t tokens,
    int32_t* __restrict__ out_idx1, float* __restrict__ out_val1,
    int32_t* __restrict__ out_idx2, float* __restrict__ out_val2,
    float* __restrict__ tp_buf, uint32_t rank) {
  const uint32_t tok = blockIdx.x;
  if (tok >= tokens) return;
  const uint32_t tid = threadIdx.x;
  const float* vals1 = block_vals + static_cast<uint64_t>(2u * tok) * blocks;
  const int32_t* idxs1 = block_idxs + static_cast<uint64_t>(2u * tok) * blocks;
  const float* vals2 =
      block_vals + static_cast<uint64_t>(2u * tok + 1u) * blocks;
  const int32_t* idxs2 =
      block_idxs + static_cast<uint64_t>(2u * tok + 1u) * blocks;
  __shared__ float s_v1[256], s_v2[256];
  __shared__ int32_t s_i1[256], s_i2[256];

  float v1 = -__builtin_inff();
  float v2 = -__builtin_inff();
  int32_t i1 = -1;
  int32_t i2 = -1;
  for (uint32_t b = tid; b < blocks; b += 256u) {
    merge_top2_cand(v1, i1, v2, i2, vals1[b], idxs1[b]);
    merge_top2_cand(v1, i1, v2, i2, vals2[b], idxs2[b]);
  }
  s_v1[tid] = v1;
  s_i1[tid] = i1;
  s_v2[tid] = v2;
  s_i2[tid] = i2;
  __syncthreads();
  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      merge_top2_cand(v1, i1, v2, i2, s_v1[tid + s], s_i1[tid + s]);
      merge_top2_cand(v1, i1, v2, i2, s_v2[tid + s], s_i2[tid + s]);
      s_v1[tid] = v1;
      s_i1[tid] = i1;
      s_v2[tid] = v2;
      s_i2[tid] = i2;
    }
    __syncthreads();
  }
  if (tid == 0u) {
    if (tp_buf != nullptr) {
      const float bv1 = s_v1[0];
      const float bi1 = static_cast<float>(s_i1[0]);
      const float bv2 = s_v2[0];
      const float bi2 = static_cast<float>(s_i2[0]);
      tp_buf[0u * tokens + tok] = (rank == 0u) ? bv1 : 0.0f;
      tp_buf[1u * tokens + tok] = (rank == 0u) ? bi1 : 0.0f;
      tp_buf[2u * tokens + tok] = (rank == 0u) ? bv2 : 0.0f;
      tp_buf[3u * tokens + tok] = (rank == 0u) ? bi2 : 0.0f;
      tp_buf[4u * tokens + tok] = (rank == 1u) ? bv1 : 0.0f;
      tp_buf[5u * tokens + tok] = (rank == 1u) ? bi1 : 0.0f;
      tp_buf[6u * tokens + tok] = (rank == 1u) ? bv2 : 0.0f;
      tp_buf[7u * tokens + tok] = (rank == 1u) ? bi2 : 0.0f;
    } else {
      if (out_idx1 != nullptr) out_idx1[tok] = s_i1[0];
      if (out_val1 != nullptr) out_val1[tok] = s_v1[0];
      if (out_idx2 != nullptr) out_idx2[tok] = s_i2[0];
      if (out_val2 != nullptr) out_val2[tok] = s_v2[0];
    }
  }
}

/* Step 30: fused Top-4 draft-head WMMA fallbacks (tokens <= 6). Body identical
 * to head_top2_bf16_wmma_kernel / head_top2_quant_wmma_kernel, so the head
 * logits are bit-identical to the Top-2 kernels; only the tail differs: each of
 * the eight 8-value column slices keeps one `taken` bitmask and the 8-lane
 * butterfly runs four masked argmax passes instead of merging Top-2 pairs. That
 * yields the exact descending Top-4 (tie-break: smaller index, never a repeated
 * index) with one predicate and ~2 extra VGPRs over the Top-2 tail, and no
 * extra LDS. Keeps F16/BF16 heads (HY4_DRAFT_Q8=0) and Q8_0/Q6_K heads working
 * on hy4_head_top4. */
template<typename Stage>
__global__ __launch_bounds__(kSmallThreads) void head_top4_bf16_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * k * 2ull;

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const float* xp =
      x + static_cast<uint64_t>(min(r0, n - 1u)) * k + 8u * sh;
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  u32x4 x_next[2];
  const auto fetch_x = [&](uint32_t k0) {
    const u32x4* src = reinterpret_cast<const u32x4*>(xp + k0);
    x_next[0] = src[0];
    x_next[1] = src[1];
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
    const float4 a = __builtin_bit_cast(float4, x_next[0]);
    const float4 b = __builtin_bit_cast(float4, x_next[1]);
    *reinterpret_cast<half8*>(as) = half8{
        (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
        (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  };

  float8 acc = float8{};
  const uint32_t n_stages = k / kStageK;
  Stage w_next = Stage::load(wr, 0u, h);
  fetch_x(0u);
  for (uint32_t s = 0; s < n_stages; ++s) {
    const Stage ws = w_next;
    store_x(static_cast<int>(s));
    lds_barrier();
    if (s + 1u < n_stages) {
      w_next = Stage::load(wr, s + 1u, h);
      fetch_x((s + 1u) * kStageK);
    }
    const _Float16* cur = act + (s & 1u) * kTok * kPitch;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      uint32_t words[8];
      Stage::decode8(ws, u, words);
#pragma unroll
      for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
      const half16 b = __builtin_bit_cast(half16, words);
      const int kk = u * 16;
      const uint4 own = *reinterpret_cast<const uint4*>(
          cur + (lane % 16) * kPitch + kk + 8 * h);
      uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          b, __builtin_bit_cast(half16, v), acc);
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
        finite_or_zero(acc[e]);
  }
  __syncthreads();

  const uint32_t token = s_token;
  uint32_t taken = 0u;
#pragma unroll
  for (uint32_t s = 0u; s < 4u; ++s) {
    float bv = -__builtin_inff();
    int32_t bi = -1;
    if (token < n) {
      const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t col_local = s_col + i;
        if (col_local < valid && (taken & (1u << i)) == 0u) {
          const float v = row_s[i];
          if (v > bv) {
            bv = v;
            bi = static_cast<int32_t>(block * kSmallRows + col_local);
          }
        }
      }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane32 ^ off) << 2, __builtin_bit_cast(int, bv)));
      const int32_t oi = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, bi);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (sub == 0u && token < n) {
      const uint64_t at =
          static_cast<uint64_t>(4u * token + s) * blocks + block;
      block_vals[at] = bv;
      block_idxs[at] = bi;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (bi == static_cast<int32_t>(block * kSmallRows + s_col) + i) {
        taken |= (1u << i);
      }
    }
  }
}

/* Step 30: Q8_0 / Q4_K / Q6_K Top-4 fallback (used for Q8_0 and Q6_K heads and
 * for Q4_K when the fast GEMV path is disabled). */
template<typename F>
__global__ __launch_bounds__(kSmallThreads) void head_top4_quant_wmma_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ x, uint32_t m,
    uint32_t n, uint32_t k, uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs) {
  constexpr int kTok = 16;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint32_t block = blockIdx.x;
  const uint64_t row_bytes = static_cast<uint64_t>(k / 256u) * F::kBlockBytes;
  const uint32_t row0 = block * kSmallRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + static_cast<uint64_t>(row) * row_bytes;
  int live = __builtin_amdgcn_readfirstlane(n > 0u ? 1 : 0);
  asm volatile("" : "+s"(live));

  const uint32_t sh = tid & 7u, r0 = tid >> 3;
  const float* xp =
      x + static_cast<uint64_t>(min(r0, n - 1u)) * k + 8u * sh;
  _Float16* as0 = act + r0 * kPitch + 8u * sh;
  _Float16* as1 = act + kTok * kPitch + r0 * kPitch + 8u * sh;

  u32x4 x_next[2];
  const auto fetch_x = [&](uint32_t k0) {
    const u32x4* src = reinterpret_cast<const u32x4*>(xp + k0);
    x_next[0] = src[0];
    x_next[1] = src[1];
  };
  const auto store_x = [&](int g) {
    _Float16* as = (g & 1) ? as1 : as0;
    const float4 a = __builtin_bit_cast(float4, x_next[0]);
    const float4 b = __builtin_bit_cast(float4, x_next[1]);
    *reinterpret_cast<half8*>(as) = half8{
        (_Float16)a.x, (_Float16)a.y, (_Float16)a.z, (_Float16)a.w,
        (_Float16)b.x, (_Float16)b.y, (_Float16)b.z, (_Float16)b.w};
  };

  float8 acc = float8{};
  const uint32_t sblocks = k / 256u;
  typename F::Lane next = F::load(wr, h);
  fetch_x(0u);
  int g = 0;
  for (uint32_t sb = 0; sb < sblocks; ++sb) {
    const typename F::Lane q = next;
    if (sb + 1u < sblocks) {
      next = F::load(wr + static_cast<uint64_t>(sb + 1u) * F::kBlockBytes, h);
    }
#pragma unroll
    for (int stg = 0; stg < 4; ++stg) {
      const uint32_t k0 = sb * 256u + stg * kStageK;
      store_x(g);
      lds_barrier();
      if (k0 + kStageK < k) fetch_x(k0 + kStageK);
      const _Float16* cur = act + (g & 1) * kTok * kPitch;
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const int j = stg * 2 + jj;
        const uint32_t affine = F::affine(q, j);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          uint32_t words[8];
          F::decode8(q, j, e, affine, words);
#pragma unroll
          for (int i = 0; i < 4; ++i) words[4 + i] = other_half(words[i]);
          const half16 b = __builtin_bit_cast(half16, words);
          const int kk = jj * 32 + e * 16;
          if (live > 0) {
            const uint4 own = *reinterpret_cast<const uint4*>(
                cur + (lane % 16) * kPitch + kk + 8 * h);
            uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) v[4 + i] = other_half(v[i]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                b, __builtin_bit_cast(half16, v), acc);
          }
        }
      }
      ++g;
    }
  }

  float* stage = reinterpret_cast<float*>(act);
  constexpr int kStagePitch = kSmallRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kSmallRows, m - block * kSmallRows);
  const uint32_t s_token = tid / 8, sub = tid % 8, s_col = sub * 8;
  const int lane32 = tid & 31;
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] =
        finite_or_zero(acc[e]);
  }
  __syncthreads();

  const uint32_t token = s_token;
  uint32_t taken = 0u;
#pragma unroll
  for (uint32_t s = 0u; s < 4u; ++s) {
    float bv = -__builtin_inff();
    int32_t bi = -1;
    if (token < n) {
      const float* row_s = stage + s_token * kStagePitch + s_col;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t col_local = s_col + i;
        if (col_local < valid && (taken & (1u << i)) == 0u) {
          const float v = row_s[i];
          if (v > bv) {
            bv = v;
            bi = static_cast<int32_t>(block * kSmallRows + col_local);
          }
        }
      }
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __builtin_bit_cast(
          float, __builtin_amdgcn_ds_bpermute(
                     (lane32 ^ off) << 2, __builtin_bit_cast(int, bv)));
      const int32_t oi = __builtin_amdgcn_ds_bpermute((lane32 ^ off) << 2, bi);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (sub == 0u && token < n) {
      const uint64_t at =
          static_cast<uint64_t>(4u * token + s) * blocks_m + block;
      block_vals[at] = bv;
      block_idxs[at] = bi;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (bi == static_cast<int32_t>(block * kSmallRows + s_col) + i) {
        taken |= (1u << i);
      }
    }
  }
}

__global__ __launch_bounds__(256, 1) void head_top4_reduce_kernel(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs, uint32_t blocks, uint32_t tokens,
    int32_t* __restrict__ out_idx, float* __restrict__ out_val,
    float* __restrict__ tp_buf, uint32_t rank) {
  const uint32_t tok = blockIdx.x;
  if (tok >= tokens) return;
  const uint32_t tid = threadIdx.x;
  const uint64_t slot0 = static_cast<uint64_t>(4u * tok) * blocks;
  const float* vals = block_vals + slot0;
  const int32_t* idxs = block_idxs + slot0;
  __shared__ float s_v[4][256];
  __shared__ int32_t s_i[4][256];

  float v0 = -__builtin_inff();
  float v1 = -__builtin_inff();
  float v2 = -__builtin_inff();
  float v3 = -__builtin_inff();
  int32_t i0 = -1;
  int32_t i1 = -1;
  int32_t i2 = -1;
  int32_t i3 = -1;
  for (uint32_t b = tid; b < blocks; b += 256u) {
    merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, vals[b], idxs[b]);
    merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, vals[blocks + b],
                    idxs[blocks + b]);
    merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, vals[2u * blocks + b],
                    idxs[2u * blocks + b]);
    merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, vals[3u * blocks + b],
                    idxs[3u * blocks + b]);
  }
  s_v[0][tid] = v0;
  s_i[0][tid] = i0;
  s_v[1][tid] = v1;
  s_i[1][tid] = i1;
  s_v[2][tid] = v2;
  s_i[2][tid] = i2;
  s_v[3][tid] = v3;
  s_i[3][tid] = i3;
  __syncthreads();
#pragma unroll 1
  for (uint32_t s = 128u; s > 0u; s >>= 1u) {
    if (tid < s) {
      merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, s_v[0][tid + s],
                      s_i[0][tid + s]);
      merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, s_v[1][tid + s],
                      s_i[1][tid + s]);
      merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, s_v[2][tid + s],
                      s_i[2][tid + s]);
      merge_top4_cand(v0, i0, v1, i1, v2, i2, v3, i3, s_v[3][tid + s],
                      s_i[3][tid + s]);
      s_v[0][tid] = v0;
      s_i[0][tid] = i0;
      s_v[1][tid] = v1;
      s_i[1][tid] = i1;
      s_v[2][tid] = v2;
      s_i[2][tid] = i2;
      s_v[3][tid] = v3;
      s_i[3][tid] = i3;
    }
    __syncthreads();
  }
  if (tid != 0u) return;
  /* Slot convention matches head_top2_reduce_kernel: an empty rank writes 0.0f
   * into the other rank's half, and an empty Top-4 slot keeps value -inf with
   * index -1.0f (head_top2_reduce_kernel writes the same raw pair). */
  if (tp_buf != nullptr) {
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
      const float bv = s_v[s][0];
      const float bi = static_cast<float>(s_i[s][0]);
      tp_buf[(2u * s + 0u) * tokens + tok] = (rank == 0u) ? bv : 0.0f;
      tp_buf[(2u * s + 1u) * tokens + tok] = (rank == 0u) ? bi : 0.0f;
      tp_buf[(8u + 2u * s + 0u) * tokens + tok] = (rank == 1u) ? bv : 0.0f;
      tp_buf[(8u + 2u * s + 1u) * tokens + tok] = (rank == 1u) ? bi : 0.0f;
    }
  } else {
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
      if (out_idx != nullptr) out_idx[s * tokens + tok] = s_i[s][0];
      if (out_val != nullptr) out_val[s * tokens + tok] = s_v[s][0];
    }
  }
}

}  // namespace

extern "C" {

int hy4_head_top2(int type, const void* w, const float* x, uint32_t rows,
                  uint32_t tokens, uint32_t cols, int32_t* out_idx1,
                  float* out_val1, int32_t* out_idx2, float* out_val2,
                  float* tp_buf, uint32_t rank, void* stream_ptr) {
  if (w == nullptr || x == nullptr || rows == 0u || tokens == 0u ||
      tokens > 16u || cols == 0u || rank > 1u ||
      (out_idx1 == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const bool use_q4k_gemv =
      type == HY4_TYPE_Q4_K && tokens <= 6u &&
      std::getenv("HY4_NO_STEP14") == nullptr &&
      !f16_file_exists("/tmp/hy4-no-step14") &&
      !f16_file_exists("/tmp/hy4-no-step14-head");
  const uint32_t row_tile = use_q4k_gemv ? kHeadGemvRows : kSmallRows;
  const uint32_t blocks = (rows + row_tile - 1u) / row_tile;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks) {
    return 1;
  }
  if (type == HY4_TYPE_BF16 || type == HY4_TYPE_F16) {
    if (cols % kStageK != 0u) return 1;
  } else if (type == HY4_TYPE_Q8_0 || type == HY4_TYPE_Q4_K ||
             type == HY4_TYPE_Q6_K) {
    if (cols % 256u != 0u) return 1;
  } else {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  // Callers passing a non-null stream must serialize use of the shared static
  // HeadArgmaxScratch (e.g. a stream implicitly ordered with default stream 0
  // for hipGraph capture/replay) and pre-warm it once before capturing.
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) {
    return 1;
  }
  HeadArgmaxScratch& s = *sp;
  const auto* wb = static_cast<const uint8_t*>(w);
  if (type == HY4_TYPE_BF16) {
    head_top2_bf16_wmma_kernel<Bf16Stage><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_F16) {
    head_top2_bf16_wmma_kernel<F16Stage><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_Q8_0) {
    head_top2_quant_wmma_kernel<Q8><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_Q4_K) {
    if (use_q4k_gemv) {
      if (launch_head_q4k_gemv<true>(wb, x, rows, tokens, cols, blocks, s.vals,
                                     s.idxs, stream) != 0) {
        return 1;
      }
    } else {
      head_top2_quant_wmma_kernel<Q4K><<<blocks, kSmallThreads, 0, stream>>>(
          wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
    }
  } else {
    head_top2_quant_wmma_kernel<Q6K><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  }
  if (hipGetLastError() != hipSuccess) return 1;
  head_top2_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx1, out_val1, out_idx2, out_val2,
      tp_buf, rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_head_top4(int type, const void* w, const float* x, uint32_t rows,
                  uint32_t tokens, uint32_t cols, int32_t* out_idx,
                  float* out_val, float* tp_buf, uint32_t rank,
                  void* stream_ptr) {
  if (w == nullptr || x == nullptr || rows == 0u || tokens == 0u ||
      tokens > 6u || cols == 0u || rank > 1u ||
      (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const bool use_q4k_gemv =
      type == HY4_TYPE_Q4_K && tokens <= 6u &&
      std::getenv("HY4_NO_STEP14") == nullptr &&
      !f16_file_exists("/tmp/hy4-no-step14") &&
      !f16_file_exists("/tmp/hy4-no-step14-head");
  const uint32_t row_tile = use_q4k_gemv ? kHeadGemvRows : kSmallRows;
  const uint32_t blocks = (rows + row_tile - 1u) / row_tile;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks) {
    return 1;
  }
  if (type == HY4_TYPE_BF16 || type == HY4_TYPE_F16) {
    if (cols % kStageK != 0u) return 1;
  } else if (type == HY4_TYPE_Q8_0 || type == HY4_TYPE_Q4_K ||
             type == HY4_TYPE_Q6_K) {
    if (cols % 256u != 0u) return 1;
  } else {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  // Callers passing a non-null stream must serialize use of the shared static
  // HeadArgmaxScratch (e.g. a stream implicitly ordered with default stream 0
  // for hipGraph capture/replay) and pre-warm it once before capturing.
  // Scratch reuse: 4 slots per token <= 24 <= HeadArgmaxScratch::kMaxTokens.
  if (4u * tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) {
    return 1;
  }
  HeadArgmaxScratch& s = *sp;
  const auto* wb = static_cast<const uint8_t*>(w);
  if (type == HY4_TYPE_BF16) {
    head_top4_bf16_wmma_kernel<Bf16Stage><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_F16) {
    head_top4_bf16_wmma_kernel<F16Stage><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_Q8_0) {
    head_top4_quant_wmma_kernel<Q8><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  } else if (type == HY4_TYPE_Q4_K) {
    if (use_q4k_gemv) {
      if (launch_head_top4_q4k_gemv(wb, x, rows, tokens, cols, blocks, s.vals,
                                    s.idxs, stream) != 0) {
        return 1;
      }
    } else {
      head_top4_quant_wmma_kernel<Q4K><<<blocks, kSmallThreads, 0, stream>>>(
          wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
    }
  } else {
    head_top4_quant_wmma_kernel<Q6K><<<blocks, kSmallThreads, 0, stream>>>(
        wb, x, rows, tokens, cols, blocks, s.vals, s.idxs);
  }
  if (hipGetLastError() != hipSuccess) return 1;
  head_top4_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx, out_val, tp_buf, rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif

}  // extern "C"

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

namespace {

constexpr uint32_t kLcThreads = 256u;  // 8 Wave32 waves
constexpr uint32_t kLcRows = 64u;      // vocab rows per WG

__device__ __forceinline__ bool lc_better(float av, int32_t ai, float bv,
                                          int32_t bi) {
  if (bi < 0) return ai >= 0;
  if (ai < 0) return false;
  return av > bv || (av == bv && ai < bi);
}

template<int kCols, int kTopK, bool kIsQ8>
__global__ __launch_bounds__(kLcThreads) void dfly21_lc_stage1_kernel(
    const uint8_t* __restrict__ w, const float* __restrict__ lc_low,
    const float* __restrict__ base_logits, Hy4Dfly21BaseMap base_map,
    int has_map, uint32_t uniform_base_row, uint32_t m, uint32_t n,
    uint32_t blocks_m, float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    const uint32_t* __restrict__ dev_base_rows = nullptr) {
  __shared__ float s_lc[kCols][128];
  __shared__ float s_logits[kCols][kLcRows];

  const int tid = static_cast<int>(threadIdx.x);
  for (uint32_t idx = static_cast<uint32_t>(tid); idx < n * 128u;
       idx += kLcThreads) {
    s_lc[idx >> 7][idx & 127u] = lc_low[idx];
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int t = lane & 3;
  const int row_in_w = lane >> 2;
  const uint32_t row_local = static_cast<uint32_t>(wave * 8 + row_in_w);
  const uint32_t block = blockIdx.x;
  const uint32_t row = block * kLcRows + row_local;

  float acc[kCols] = {};
  if (row < m) {
    if constexpr (kIsQ8) {
      const uint8_t* bp = w + static_cast<uint64_t>(row) * 136ull +
                          static_cast<uint64_t>(t) * 34ull;
      const float d = static_cast<float>(__builtin_bit_cast(
          _Float16, *reinterpret_cast<const uint16_t*>(bp)));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint2 p = *reinterpret_cast<const uint2*>(
            bp + 2u + 8u * static_cast<uint32_t>(u));
        const uint32_t qw[2] = {p.x, p.y};
#pragma unroll
        for (int wj = 0; wj < 2; ++wj) {
          const uint32_t v = qw[wj];
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float wv = static_cast<float>(
                static_cast<int8_t>((v >> (8 * b)) & 0xffu));
            const uint32_t rk = static_cast<uint32_t>(t) * 32u +
                                static_cast<uint32_t>(u) * 8u +
                                static_cast<uint32_t>(wj) * 4u +
                                static_cast<uint32_t>(b);
#pragma unroll
            for (int c = 0; c < kCols; ++c) {
              if (kCols == 1 || c < static_cast<int>(n)) {
                acc[c] = __builtin_fmaf(wv, s_lc[c][rk], acc[c]);
              }
            }
          }
        }
      }
#pragma unroll
      for (int c = 0; c < kCols; ++c) {
        if (kCols == 1 || c < static_cast<int>(n)) acc[c] = d * acc[c];
      }
    } else {
      const uint8_t* bp = w + static_cast<uint64_t>(row) * 256ull +
                          static_cast<uint64_t>(t) * 64ull;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const u32x4 raw = *reinterpret_cast<const u32x4*>(
            bp + 16u * static_cast<uint32_t>(u));
        const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float w0 = __builtin_bit_cast(float, rw[i] << 16);
          const float w1 = __builtin_bit_cast(float, rw[i] & 0xffff0000u);
          const uint32_t rk0 = static_cast<uint32_t>(t) * 32u +
                               static_cast<uint32_t>(u) * 8u +
                               static_cast<uint32_t>(i) * 2u;
          const uint32_t rk1 = rk0 + 1u;
#pragma unroll
          for (int c = 0; c < kCols; ++c) {
            if (kCols == 1 || c < static_cast<int>(n)) {
              acc[c] = __builtin_fmaf(w0, s_lc[c][rk0], acc[c]);
              acc[c] = __builtin_fmaf(w1, s_lc[c][rk1], acc[c]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols == 1 || c < static_cast<int>(n)) {
#pragma unroll
      for (int off = 2; off > 0; off >>= 1) {
        acc[c] += __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ off) << 2, __builtin_bit_cast(int, acc[c])));
      }
    }
  }

  if (t == 0) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      if (row < m && static_cast<uint32_t>(c) < n) {
        const uint32_t brow =
            dev_base_rows != nullptr
                ? dev_base_rows[c]
                : (has_map ? base_map.row[c] : uniform_base_row);
        s_logits[c][row_local] = finite_or_zero(
            acc[c] + base_logits[static_cast<uint64_t>(brow) * m + row]);
      } else {
        s_logits[c][row_local] = -__builtin_inff();
      }
    }
  }
  __syncthreads();

  const uint32_t valid = min(kLcRows, m - block * kLcRows);
  const int32_t idx0 =
      static_cast<int32_t>(block * kLcRows + static_cast<uint32_t>(lane));
  const int32_t idx1 = idx0 + 32;
  const bool ok0 = static_cast<uint32_t>(lane) < valid;
  const bool ok1 = static_cast<uint32_t>(lane + 32) < valid;

  for (int c = wave; c < kCols; c += 8) {
    if (static_cast<uint32_t>(c) >= n) continue;
    if constexpr (kTopK == 1) {
      float bv = ok0 ? s_logits[c][lane] : -__builtin_inff();
      int32_t bi = ok0 ? idx0 : -1;
      if (ok1) {
        const float v1 = s_logits[c][lane + 32];
        if (lc_better(v1, idx1, bv, bi)) {
          bv = v1;
          bi = idx1;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __builtin_bit_cast(
            float, __builtin_amdgcn_ds_bpermute(
                       (lane ^ off) << 2, __builtin_bit_cast(int, bv)));
        const int32_t oi =
            __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, bi);
        if (lc_better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) {
        const uint64_t at =
            static_cast<uint64_t>(static_cast<uint32_t>(c)) * blocks_m + block;
        block_vals[at] = bv;
        block_idxs[at] = (bi < 0) ? 0 : bi;
      }
    } else {
      bool taken0 = false;
      bool taken1 = false;
#pragma unroll
      for (int s = 0; s < kTopK; ++s) {
        float bv = -__builtin_inff();
        int32_t bi = -1;
        if (ok0 && !taken0) {
          bv = s_logits[c][lane];
          bi = idx0;
        }
        if (ok1 && !taken1) {
          const float v1 = s_logits[c][lane + 32];
          if (lc_better(v1, idx1, bv, bi)) {
            bv = v1;
            bi = idx1;
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __builtin_bit_cast(
              float, __builtin_amdgcn_ds_bpermute(
                         (lane ^ off) << 2, __builtin_bit_cast(int, bv)));
          const int32_t oi =
              __builtin_amdgcn_ds_bpermute((lane ^ off) << 2, bi);
          if (lc_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == 0) {
          const uint64_t at =
              static_cast<uint64_t>(static_cast<uint32_t>(kTopK) *
                                        static_cast<uint32_t>(c) +
                                    static_cast<uint32_t>(s)) *
                  blocks_m +
              block;
          block_vals[at] = bv;
          block_idxs[at] = bi;
        }
        if (ok0 && bi == idx0) taken0 = true;
        if (ok1 && bi == idx1) taken1 = true;
      }
    }
  }
}

template<int kCols, int kTopK>
void launch_dfly21_lc_stage1_type(
    bool is_q8, const uint8_t* wb, const float* lc_low,
    const float* base_logits, Hy4Dfly21BaseMap bm, int has_map,
    uint32_t uniform_base_row, uint32_t rows, uint32_t tokens,
    uint32_t blocks, float* vals, int32_t* idxs, hipStream_t stream,
    const uint32_t* dev_base_rows = nullptr) {
  if (is_q8) {
    dfly21_lc_stage1_kernel<kCols, kTopK, true>
        <<<blocks, kLcThreads, 0, stream>>>(wb, lc_low, base_logits, bm,
                                            has_map, uniform_base_row, rows,
                                            tokens, blocks, vals, idxs,
                                            dev_base_rows);
  } else {
    dfly21_lc_stage1_kernel<kCols, kTopK, false>
        <<<blocks, kLcThreads, 0, stream>>>(wb, lc_low, base_logits, bm,
                                            has_map, uniform_base_row, rows,
                                            tokens, blocks, vals, idxs,
                                            dev_base_rows);
  }
}

template<int kTopK>
int launch_dfly21_lc_stage1(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, Hy4Dfly21BaseMap bm, int has_map,
    uint32_t uniform_base_row, uint32_t rows, uint32_t tokens,
    uint32_t blocks, float* vals, int32_t* idxs, hipStream_t stream,
    const uint32_t* dev_base_rows = nullptr) {
  const bool is_q8 = type == HY4_TYPE_Q8_0;
  const auto* wb = static_cast<const uint8_t*>(out_proj);
  if constexpr (kTopK == 4) {
    if (tokens <= 1u) {
      launch_dfly21_lc_stage1_type<1, 4>(is_q8, wb, lc_low, base_logits, bm,
                                         has_map, uniform_base_row, rows,
                                         tokens, blocks, vals, idxs, stream,
                                         dev_base_rows);
    } else if (tokens <= 2u) {
      launch_dfly21_lc_stage1_type<2, 4>(is_q8, wb, lc_low, base_logits, bm,
                                         has_map, uniform_base_row, rows,
                                         tokens, blocks, vals, idxs, stream,
                                         dev_base_rows);
    } else if (tokens <= 4u) {
      launch_dfly21_lc_stage1_type<4, 4>(is_q8, wb, lc_low, base_logits, bm,
                                         has_map, uniform_base_row, rows,
                                         tokens, blocks, vals, idxs, stream,
                                         dev_base_rows);
    } else {
      launch_dfly21_lc_stage1_type<6, 4>(is_q8, wb, lc_low, base_logits, bm,
                                         has_map, uniform_base_row, rows,
                                         tokens, blocks, vals, idxs, stream,
                                         dev_base_rows);
    }
  } else {
    if (tokens <= 1u) {
      launch_dfly21_lc_stage1_type<1, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else if (tokens <= 2u) {
      launch_dfly21_lc_stage1_type<2, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else if (tokens <= 4u) {
      launch_dfly21_lc_stage1_type<4, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else if (tokens <= 6u) {
      launch_dfly21_lc_stage1_type<6, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else if (tokens <= 8u) {
      launch_dfly21_lc_stage1_type<8, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else if (tokens <= 12u) {
      launch_dfly21_lc_stage1_type<12, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    } else {
      launch_dfly21_lc_stage1_type<16, kTopK>(
          is_q8, wb, lc_low, base_logits, bm, has_map, uniform_base_row,
          rows, tokens, blocks, vals, idxs, stream, dev_base_rows);
    }
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

}  // namespace

extern "C" {

int hy4_dfly21_lc_argmax(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t rank_cols, std::int32_t* out_idx,
    float* tp_buf, std::uint32_t tp_rank, void* stream_ptr) {
  if (out_proj == nullptr || lc_low == nullptr || base_logits == nullptr ||
      rows == 0u || rank_cols != 128u || tp_rank > 1u ||
      (type != HY4_TYPE_BF16 && type != HY4_TYPE_Q8_0) || tokens == 0u ||
      tokens > 16u || (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const uint32_t blocks = (rows + kLcRows - 1u) / kLcRows;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks ||
      tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) return 1;
  HeadArgmaxScratch& s = *sp;
  Hy4Dfly21BaseMap bm{};
  const int has_map = base_map != nullptr ? 1 : 0;
  if (base_map != nullptr) bm = *base_map;
  const int rc = launch_dfly21_lc_stage1<1>(
      type, out_proj, lc_low, base_logits, bm, has_map, uniform_base_row,
      rows, tokens, blocks, s.vals, s.idxs, stream, nullptr);
  if (rc != 0) return 1;
  head_argmax_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx, tp_buf, tp_rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_dfly21_lc_top2(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t rank_cols, std::int32_t* out_idx1,
    float* out_val1, std::int32_t* out_idx2, float* out_val2, float* tp_buf,
    std::uint32_t tp_rank, void* stream_ptr) {
  if (out_proj == nullptr || lc_low == nullptr || base_logits == nullptr ||
      rows == 0u || rank_cols != 128u || tp_rank > 1u ||
      (type != HY4_TYPE_BF16 && type != HY4_TYPE_Q8_0) || tokens == 0u ||
      tokens > 16u || (out_idx1 == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const uint32_t blocks = (rows + kLcRows - 1u) / kLcRows;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks ||
      2u * tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) return 1;
  HeadArgmaxScratch& s = *sp;
  Hy4Dfly21BaseMap bm{};
  const int has_map = base_map != nullptr ? 1 : 0;
  if (base_map != nullptr) bm = *base_map;
  const int rc = launch_dfly21_lc_stage1<2>(
      type, out_proj, lc_low, base_logits, bm, has_map, uniform_base_row,
      rows, tokens, blocks, s.vals, s.idxs, stream, nullptr);
  if (rc != 0) return 1;
  head_top2_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx1, out_val1, out_idx2, out_val2,
      tp_buf, tp_rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_dfly21_lc_top4(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t rank_cols, std::int32_t* out_idx,
    float* out_val, float* tp_buf, std::uint32_t tp_rank,
    void* stream_ptr) {
  if (out_proj == nullptr || lc_low == nullptr || base_logits == nullptr ||
      rows == 0u || rank_cols != 128u || tp_rank > 1u ||
      (type != HY4_TYPE_BF16 && type != HY4_TYPE_Q8_0) || tokens == 0u ||
      tokens > 6u || (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const uint32_t blocks = (rows + kLcRows - 1u) / kLcRows;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks ||
      4u * tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) return 1;
  HeadArgmaxScratch& s = *sp;
  Hy4Dfly21BaseMap bm{};
  const int has_map = base_map != nullptr ? 1 : 0;
  if (base_map != nullptr) bm = *base_map;
  const int rc = launch_dfly21_lc_stage1<4>(
      type, out_proj, lc_low, base_logits, bm, has_map, uniform_base_row,
      rows, tokens, blocks, s.vals, s.idxs, stream, nullptr);
  if (rc != 0) return 1;
  head_top4_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx, out_val, tp_buf, tp_rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_dfly21_lc_argmax_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx, float* tp_buf, std::uint32_t tp_rank,
    void* stream_ptr) {
  if (dev_base_rows == nullptr || out_proj == nullptr || lc_low == nullptr ||
      base_logits == nullptr || rows == 0u || rank_cols != 128u ||
      tp_rank > 1u || (type != HY4_TYPE_BF16 && type != HY4_TYPE_Q8_0) ||
      tokens == 0u || tokens > 16u ||
      (out_idx == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const uint32_t blocks = (rows + kLcRows - 1u) / kLcRows;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks ||
      tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) return 1;
  HeadArgmaxScratch& s = *sp;
  Hy4Dfly21BaseMap bm{};
  const int rc = launch_dfly21_lc_stage1<1>(
      type, out_proj, lc_low, base_logits, bm, 0, 0u, rows, tokens, blocks,
      s.vals, s.idxs, stream, dev_base_rows);
  if (rc != 0) return 1;
  head_argmax_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx, tp_buf, tp_rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_dfly21_lc_top2_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx1, float* out_val1, std::int32_t* out_idx2,
    float* out_val2, float* tp_buf, std::uint32_t tp_rank,
    void* stream_ptr) {
  if (dev_base_rows == nullptr || out_proj == nullptr || lc_low == nullptr ||
      base_logits == nullptr || rows == 0u || rank_cols != 128u ||
      tp_rank > 1u || (type != HY4_TYPE_BF16 && type != HY4_TYPE_Q8_0) ||
      tokens == 0u || tokens > 16u ||
      (out_idx1 == nullptr && tp_buf == nullptr)) {
    return 1;
  }
  const uint32_t blocks = (rows + kLcRows - 1u) / kLcRows;
  if (blocks == 0u || blocks > HeadArgmaxScratch::kMaxBlocks ||
      2u * tokens > HeadArgmaxScratch::kMaxTokens) {
    return 1;
  }
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  HeadArgmaxScratch* sp = acquire_head_argmax_scratch(stream);
  if (sp == nullptr) return 1;
  HeadArgmaxScratch& s = *sp;
  Hy4Dfly21BaseMap bm{};
  const int rc = launch_dfly21_lc_stage1<2>(
      type, out_proj, lc_low, base_logits, bm, 0, 0u, rows, tokens, blocks,
      s.vals, s.idxs, stream, dev_base_rows);
  if (rc != 0) return 1;
  head_top2_reduce_kernel<<<tokens, 256, 0, stream>>>(
      s.vals, s.idxs, blocks, tokens, out_idx1, out_val1, out_idx2, out_val2,
      tp_buf, tp_rank);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

}  // extern "C"

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
