// Batched per-head projection for the absorbed MLA steps of a prompt pass
// (query absorption and the value projection):
//
//   out[(t,h)][c] = sum_k a[(t,h)][k] * w[h][c][k]   for every head h
//
// One workgroup of 16 waves takes 128 tokens x 256 outputs of one head, K in
// stages of 32, each wave owning 32x64 of the tile with eight 16x16 WMMA
// accumulators; the next stage's loads are in flight while this stage's
// products run. The products take the same time as attn_gemm_batched_big_
// kernel's whatever the tile or the wave count (tried 8 waves x 4
// accumulators, 32 x 4 and 16 x 8): both are bound by the head-interleaved
// rows they read and write, at a fraction of the streaming bandwidth. What
// this kernel adds is the F16 output, which halves those bytes and spares
// the caller its conversion pass: the engine uses it for query absorption
// only, whose consumer reads F16.
//
// Fragment conventions (lane L feeds row/col L%16 with 16 contiguous k, and
// C element i is row 2i + L/16, column L%16) are the ones validated in
// src/families/qwen/kernels/attention_wmma.hip.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), apply_to = function)
#endif

// After the attribute push so that the shared ISA helpers inline into these
// kernels under no-real-true16 as well.
#include "src/models/hy4_flash/kernels/rocm/hy4_rdna_isa.hip.hpp"

namespace {

using v16h = hy4_isa::wmma_f16_frag;
using v8f = hy4_isa::f32_vec8;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return hy4_isa::wmma_f16(a, b, c);
}

__device__ __forceinline__ void ProjLdsBarrier() { hy4_isa::lds_barrier(); }

/* A row's 16 halves in K order, with the LDS 16-byte segments swizzled between
 * the two lane halves. gfx11 lanes hold all 16, so both segments are read;
 * gfx12 lanes hold only their own half's eight, which is segment
 * `(threadIdx.x >> 4) & 1` of the value order. */
__device__ __forceinline__ v16h ProjLoadSwizzled(const short* p) {
  const unsigned row = threadIdx.x & 15u;
  const unsigned shift = (row ^ (row >> 2u)) & 1u;
#if HY4_IS_GFX12
  const unsigned own = shift ^ ((threadIdx.x >> 4) & 1u);
  return __builtin_bit_cast(v16h, reinterpret_cast<const uint4*>(p)[own]);
#else
  union {
    v16h f;
    uint4 q[2];
  } bits;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1u];
  return bits.f;
#endif
}

__device__ __forceinline__ void ProjStoreSwizzled(short* p, uint4 lo, uint4 hi,
                                                  unsigned row) {
  const unsigned r16 = row & 15u;
  const unsigned shift = (r16 ^ (r16 >> 2u)) & 1u;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1u] = hi;
}

bool NoStep7Proj256() {
  if (const char* v = std::getenv("HY4_NO_STEP7")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (const char* v = std::getenv("HY4_NO_PROJ_256")) {
    if (std::strcmp(v, "0") != 0) return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step7", "r")) {
    std::fclose(f);
    return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-proj-256", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool NoAbsorb512() {
  if (std::FILE* f = std::fopen("/tmp/hy4-no-absorb-512", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

// A 16-half row (gfx12: this lane half's eight of it); every base here is
// 16-byte aligned.
__device__ __forceinline__ v16h LoadFrag(const __half* p, unsigned half_id) {
  return hy4_isa::load_wmma_f16(p, half_id);
}

constexpr int kBM = 128;   // tokens per workgroup
constexpr int kBN = 256;   // outputs per workgroup
constexpr int kBK = 32;    // contraction per stage
constexpr int kPad = 8;    // keeps every LDS row 16-byte aligned
constexpr int kLd = kBK + kPad;
constexpr int kWaves = 16;
constexpr int kThreads = kWaves * 32;
constexpr int kRowGroups = 4;  // 32 rows each
constexpr int kColGroups = 4;  // 64 columns each
static_assert(kRowGroups * kColGroups == kWaves);

// A stage in registers: 16-byte vectors (eight halves of one row) per
// thread. A's 512 segments use every thread once, B's 1024 twice.
constexpr int kSegPerRow = kBK / 8;          // 4
constexpr int kASegments = kBM * kSegPerRow;  // 512
constexpr int kBStage = kBN * kSegPerRow / kThreads;  // 2
static_assert(kASegments == kThreads);

// Eight F32 values as eight F16 halves, round to nearest even.
__device__ __forceinline__ uint4 Halves(const float* p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  const __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                        __floats2half2_rn(b.x, b.y),
                        __floats2half2_rn(b.z, b.w)};
  uint4 v;
  __builtin_memcpy(&v, h, sizeof(h));
  return v;
}

// Up to eight F32 values, the rest zero: the end of a K stage that `kdim`
// does not fill.
__device__ __forceinline__ uint4 HalvesTail(const float* p, int live) {
  float tail[8] = {};
  for (int e = 0; e < live; ++e) tail[e] = p[e];
  __half2 h[4];
  for (int i = 0; i < 4; ++i) {
    h[i] = __floats2half2_rn(tail[2 * i], tail[2 * i + 1]);
  }
  uint4 v;
  __builtin_memcpy(&v, h, sizeof(h));
  return v;
}

__device__ __forceinline__ uint4 Zeros() {
  return make_uint4(0u, 0u, 0u, 0u);
}

template <typename Y>
__global__ __launch_bounds__(kThreads, 1) void proj_batched_gemm_kernel(
    const float* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, Y* __restrict__ C,
    int ldc, int strideC, int rows, int cols, int kdim, int head_first,
    const float* __restrict__ q_pe_base = nullptr, int lda_pe = 0,
    int stride_pe = 0, std::uint32_t rot = 0, std::uint32_t rope_pos0 = 0,
    float rope_theta = 10000.0f) {
  __shared__ alignas(16) __half smem[kBM * kLd + kBN * kLd];
  __half* const As = smem;
  __half* const Bs = smem + kBM * kLd;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kBM;
  // Blocks are issued along x first. With the head there (`head_first`), the
  // blocks that run together are the heads of the same tokens, and the rows
  // they read (a token's heads are interleaved at `lda`) stay in cache for
  // all of them; issued column first, then token, each head re-read them
  // from memory in turn.
  const int head = head_first ? blockIdx.x : blockIdx.z;
  const int col0 = (head_first ? blockIdx.z : blockIdx.x) * kBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  A += static_cast<std::size_t>(head) * strideA;
  B += static_cast<std::size_t>(head) * strideB;
  C += static_cast<std::size_t>(head) * strideC;
  const int rg = warp / kColGroups;         // 0..3: 32 rows each
  const int cg = warp - rg * kColGroups;    // 0..3: 64 columns each
  // Two 16-row tiles of A against four 16-column tiles of B.
  v8f acc[2][4]{};

  // Rows and columns past the matrix, and K past `kdim`, stage zeros.
  const auto fetch_a = [&](uint4& stage, int k0) {
    const int gr = row0 + tid / kSegPerRow;
    const int gk = k0 + (tid % kSegPerRow) * 8;
    stage = Zeros();
    if (gr < rows && gk < kdim) {
      const float* src = A + static_cast<std::size_t>(gr) * lda + gk;
      stage = gk + 8 <= kdim ? Halves(src) : HalvesTail(src, kdim - gk);
    }
  };
  const auto fetch_b = [&](uint4& stage, int k0, int segment) {
    const int idx = tid + segment * kThreads;
    const int gc = col0 + idx / kSegPerRow;
    const int gk = k0 + (idx % kSegPerRow) * 8;
    stage = Zeros();
    if (gc < cols && gk < kdim) {
      const __half* src = B + static_cast<std::size_t>(gc) * ldb + gk;
      if (gk + 8 <= kdim) {
        // One 16-byte load: a copy of a run-time length would be a byte loop.
        stage = *reinterpret_cast<const uint4*>(src);
      } else {
        __builtin_memcpy(&stage, src,
                         static_cast<std::size_t>(kdim - gk) * sizeof(__half));
      }
    }
  };
  const auto commit = [&](const uint4& a, const uint4 (&b)[kBStage]) {
    *reinterpret_cast<uint4*>(
        &As[(tid / kSegPerRow) * kLd + (tid % kSegPerRow) * 8]) = a;
#pragma unroll
    for (int n = 0; n < kBStage; ++n) {
      const int idx = tid + n * kThreads;
      *reinterpret_cast<uint4*>(
          &Bs[(idx / kSegPerRow) * kLd + (idx % kSegPerRow) * 8]) = b[n];
    }
  };

  uint4 reg_a = Zeros();
  uint4 reg_b[kBStage];
  fetch_a(reg_a, 0);
#pragma unroll
  for (int n = 0; n < kBStage; ++n) fetch_b(reg_b[n], 0, n);
  commit(reg_a, reg_b);
  __syncthreads();
  for (int k0 = 0; k0 < kdim; k0 += kBK) {
    const int next = k0 + kBK;
    if (next < kdim) {
      // In flight while this stage's products run.
      fetch_a(reg_a, next);
#pragma unroll
      for (int n = 0; n < kBStage; ++n) fetch_b(reg_b[n], next, n);
    }
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const v16h a0 = LoadFrag(&As[(rg * 32 + sub) * kLd + ks], half_id);
      const v16h a1 = LoadFrag(&As[(rg * 32 + 16 + sub) * kLd + ks], half_id);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v16h b =
            LoadFrag(&Bs[(cg * 64 + j * 16 + sub) * kLd + ks], half_id);
        acc[0][j] = Wmma(a0, b, acc[0][j]);
        acc[1][j] = Wmma(a1, b, acc[1][j]);
      }
    }
    // One LDS buffer: every wave has read this stage before the next lands.
    __syncthreads();
    if (next < kdim) {
      commit(reg_a, reg_b);
      __syncthreads();
    }
  }

  const int valid_cols = cols - col0 < kBN ? cols - col0 : kBN;
  if (valid_cols > 0) {
    if constexpr (std::is_same_v<Y, __half>) {
      constexpr int kStagePitch = kBN + 8;  // 264 halves
      const int sr = tid >> 4;              // 0..31
      const int sc = (tid & 15) * 16;       // 0..240
      const bool aligned = ((ldc & 7) == 0) && ((col0 & 7) == 0);
#pragma unroll
      for (int rp = 0; rp < kRowGroups; ++rp) {
        if (row0 + rp * 32 >= rows) break;
        if (rp > 0) __syncthreads();
        if (rg == rp) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int lc = cg * 64 + j * 16 + sub;
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                float val = acc[i][j][e];
                asm volatile("" : "+v"(val));
                smem[(i * 16 + hy4_isa::wmma_row(half_id, e)) * kStagePitch +
                     lc] =
                    __float2half_rn(val);
              }
            }
          }
        }
        __syncthreads();
        const int orow = row0 + rp * 32 + sr;
        if (orow < rows && sc < valid_cols) {
          __half* dst = C + static_cast<std::size_t>(orow) * ldc + col0 + sc;
          const __half* sp = smem + sr * kStagePitch + sc;
          if (aligned && sc + 16 <= valid_cols) {
            reinterpret_cast<uint4*>(dst)[0] =
                reinterpret_cast<const uint4*>(sp)[0];
            reinterpret_cast<uint4*>(dst)[1] =
                reinterpret_cast<const uint4*>(sp)[1];
          } else if (aligned && sc + 8 <= valid_cols) {
            reinterpret_cast<uint4*>(dst)[0] =
                reinterpret_cast<const uint4*>(sp)[0];
            for (int c = 8; c < 16 && sc + c < valid_cols; ++c) {
              dst[c] = sp[c];
            }
          } else {
            for (int c = 0; c < 16 && sc + c < valid_cols; ++c) {
              dst[c] = sp[c];
            }
          }
        }
      }
      if (q_pe_base != nullptr && col0 == 0 && rot == 64u) {
        const float* pe_head =
            q_pe_base + static_cast<std::size_t>(head) * stride_pe;
        const int pe_sub_row = tid >> 3;         // 0..63
        const int pe_col = (tid & 7) * 8;        // 0..56
        float inv_freq[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          inv_freq[k] = powf(rope_theta,
                             -2.0f * static_cast<float>((pe_col >> 1) + k) /
                                 64.0f);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
          const int orow = row0 + pass * 64 + pe_sub_row;
          if (orow < rows) {
            const float* src =
                pe_head + static_cast<std::size_t>(orow) * lda_pe + pe_col;
            const float4 p0 = *reinterpret_cast<const float4*>(src);
            const float4 p1 = *reinterpret_cast<const float4*>(src + 4);
            float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
            const float pos_f =
                static_cast<float>(rope_pos0 + static_cast<std::uint32_t>(orow));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float th = pos_f * inv_freq[k];
              const float cs = cosf(th);
              const float sn = sinf(th);
              const float x0 = v[2 * k];
              const float x1 = v[2 * k + 1];
              float y0 = x0 * cs - x1 * sn;
              float y1 = x0 * sn + x1 * cs;
              asm volatile("" : "+v"(y0), "+v"(y1));
              v[2 * k] = y0;
              v[2 * k + 1] = y1;
            }
            const __half2 h[4] = {__floats2half2_rn(v[0], v[1]),
                                  __floats2half2_rn(v[2], v[3]),
                                  __floats2half2_rn(v[4], v[5]),
                                  __floats2half2_rn(v[6], v[7])};
            __half* dst =
                C + static_cast<std::size_t>(orow) * ldc + cols + pe_col;
            if (((ldc & 7) == 0) && ((cols & 7) == 0)) {
              *reinterpret_cast<uint4*>(dst) =
                  *reinterpret_cast<const uint4*>(h);
            } else {
              __builtin_memcpy(dst, h, sizeof(h));
            }
          }
        }
      }
    } else {
      constexpr int kStagePitchF = kBN + 4;  // 260 floats
      float* const stage_f = reinterpret_cast<float*>(smem);
      const int sr = tid >> 5;               // 0..15
      const int sc = (tid & 31) * 8;         // 0..248
      const bool aligned = ((ldc & 3) == 0) && ((col0 & 3) == 0);
#pragma unroll
      for (int rp = 0; rp < 2 * kRowGroups; ++rp) {
        if (row0 + rp * 16 >= rows) break;
        if (rp > 0) __syncthreads();
        if (rg == (rp >> 1)) {
          const int i = rp & 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int lc = cg * 64 + j * 16 + sub;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              stage_f[hy4_isa::wmma_row(half_id, e) * kStagePitchF + lc] =
                  acc[i][j][e];
            }
          }
        }
        __syncthreads();
        const int orow = row0 + rp * 16 + sr;
        if (orow < rows && sc < valid_cols) {
          float* dst = C + static_cast<std::size_t>(orow) * ldc + col0 + sc;
          const float* sp = stage_f + sr * kStagePitchF + sc;
          if (aligned && sc + 8 <= valid_cols) {
            reinterpret_cast<float4*>(dst)[0] =
                reinterpret_cast<const float4*>(sp)[0];
            reinterpret_cast<float4*>(dst)[1] =
                reinterpret_cast<const float4*>(sp)[1];
          } else {
            for (int c = 0; c < 8 && sc + c < valid_cols; ++c) {
              dst[c] = sp[c];
            }
          }
        }
      }
    }
  }
}

// 256x256 swizzled 1024-thread (32-wave = 100% WGP occupancy) batched per-head
// projection kernel with BK=4 (64 contraction elements per LDS stage) and
// c_tile-inner / head-outer x-grid ordering so multi-tile outputs (absorb_q's
// 2x256=512 kv_width) share A rows in MALL/L2.
template <bool kAHalf, bool kFusedRope, bool kComplete = false>
__global__ __launch_bounds__(1024, 1) void proj_batched_256x256_grid_kernel(
    const void* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, __half* __restrict__ C,
    int ldc, int strideC, int rows, int cols, int kdim, int col_tiles,
    const float* __restrict__ q_pe_base = nullptr, int lda_pe = 0,
    int stride_pe = 0, std::uint32_t rope_pos0 = 0,
    float rope_theta = 10000.0f) {
  union SharedStorage {
    struct {
      short s_a[4][16][16][16];
      short s_b[4][16][16][16];
    } ab;
    std::uint16_t out_stage[64][264];
  };
  __shared__ SharedStorage smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int hi = lane >> 4;
  const int wr = wave >> 2;  // 0..7: 32 cols each (2 x 16)
  const int wt = wave & 3;   // 0..3: 64 tokens each (4 x 16)

  const int c_tile = static_cast<int>(blockIdx.x) % col_tiles;
  const int head = static_cast<int>(blockIdx.x) / col_tiles;
  const int row0 = static_cast<int>(blockIdx.y) * 256;
  const int col0 = c_tile * 256;

  const int r_local = tid >> 2;  // 0..255
  const int ks_local = tid & 3;  // 0..3
  const int ksteps = kdim >> 4;

  const std::size_t a_head_off = static_cast<std::size_t>(head) * strideA;
  const __half* B_head = B + static_cast<std::size_t>(head) * strideB;
  __half* C_head = C + static_cast<std::size_t>(head) * strideC;

  v8f acc[2][4] = {};
  uint4 ra[2], rb[2];

  const auto fetch = [&](int ks0) {
    const int gk = (ks0 + ks_local) * 16;
    const int gr = row0 + r_local;
    if (kComplete || gr < rows) {
      if constexpr (kAHalf) {
        const __half* src = static_cast<const __half*>(A) + a_head_off +
                            static_cast<std::size_t>(gr) * lda + gk;
        ra[0] = reinterpret_cast<const uint4*>(src)[0];
        ra[1] = reinterpret_cast<const uint4*>(src)[1];
      } else {
        const float* src = static_cast<const float*>(A) + a_head_off +
                           static_cast<std::size_t>(gr) * lda + gk;
        ra[0] = Halves(src);
        ra[1] = Halves(src + 8);
      }
    } else {
      ra[0] = Zeros();
      ra[1] = Zeros();
    }
    const int gc = col0 + r_local;
    if (kComplete || gc < cols) {
      const __half* src = B_head + static_cast<std::size_t>(gc) * ldb + gk;
      rb[0] = reinterpret_cast<const uint4*>(src)[0];
      rb[1] = reinterpret_cast<const uint4*>(src)[1];
    } else {
      rb[0] = Zeros();
      rb[1] = Zeros();
    }
  };

  const auto commit = [&]() {
    const int placed = r_local ^ ks_local;
    ProjStoreSwizzled(&smem.ab.s_a[ks_local][placed >> 4][placed & 15][0],
                      ra[0], ra[1], static_cast<unsigned>(r_local));
    ProjStoreSwizzled(&smem.ab.s_b[ks_local][placed >> 4][placed & 15][0],
                      rb[0], rb[1], static_cast<unsigned>(r_local));
  };

  fetch(0);
  for (int ks0 = 0; ks0 < ksteps; ks0 += 4) {
    commit();
    ProjLdsBarrier();
    if (ks0 + 4 < ksteps) fetch(ks0 + 4);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      v16h b_frag[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        b_frag[i] = ProjLoadSwizzled(&smem.ab.s_b[ks][(wr * 2) + i][sl ^ ks][0]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v16h a_frag =
            ProjLoadSwizzled(&smem.ab.s_a[ks][(wt * 4) + j][sl ^ ks][0]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          acc[i][j] = Wmma(a_frag, b_frag[i], acc[i][j]);
        }
      }
    }
    ProjLdsBarrier();
  }

  const int st_row = tid >> 4;         // 0..63
  const int st_col = (tid & 15) * 16;  // 0..240
  const bool aligned = ((ldc & 7) == 0) && ((col0 & 7) == 0);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    if (!kComplete && row0 + p * 64 >= rows) break;
    ProjLdsBarrier();
    if (wt == p) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int c = (wr * 2 + i) * 16 + sl;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            float val = acc[i][j][l];
            asm volatile("" : "+v"(val));
            smem.out_stage[j * 16 + hy4_isa::wmma_row(hi, l)][c] =
                __half_as_ushort(__float2half_rn(val));
          }
        }
      }
    }
    ProjLdsBarrier();
    const int gr = row0 + p * 64 + st_row;
    const int gc = col0 + st_col;
    if constexpr (kComplete) {
      auto* dst = reinterpret_cast<uint4*>(
          C_head + static_cast<std::size_t>(gr) * ldc + gc);
      const auto* sp =
          reinterpret_cast<const uint4*>(&smem.out_stage[st_row][st_col]);
      dst[0] = sp[0];
      dst[1] = sp[1];
    } else if (gr < rows && gc < cols) {
      auto* dst = reinterpret_cast<std::uint16_t*>(
          C_head + static_cast<std::size_t>(gr) * ldc + gc);
      const std::uint16_t* sp = &smem.out_stage[st_row][st_col];
      if (aligned && gc + 16 <= cols) {
        reinterpret_cast<uint4*>(dst)[0] = reinterpret_cast<const uint4*>(sp)[0];
        reinterpret_cast<uint4*>(dst)[1] = reinterpret_cast<const uint4*>(sp)[1];
      } else {
        for (int c = 0; c < 16 && gc + c < cols; ++c) dst[c] = sp[c];
      }
    }
  }

  if constexpr (kFusedRope) {
    if (col0 == 0 && q_pe_base != nullptr) {
      const int pe_tok = tid >> 2;          // 0..255
      const int pe_col = (tid & 3) * 16;    // 0, 16, 32, 48
      const int orow = row0 + pe_tok;
      if (kComplete || orow < rows) {
        const float* src = q_pe_base +
                           static_cast<std::size_t>(head) * stride_pe +
                           static_cast<std::size_t>(orow) * lda_pe + pe_col;
        const float pos_f =
            static_cast<float>(rope_pos0 + static_cast<std::uint32_t>(orow));
        __half h_out[16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int p = (pe_col >> 1) + k;
          const float inv_f =
              powf(rope_theta, -2.0f * static_cast<float>(p) / 64.0f);
          const float th = pos_f * inv_f;
          const float cs = cosf(th);
          const float sn = sinf(th);
          const float x0 = src[2 * k];
          const float x1 = src[2 * k + 1];
          float y0 = x0 * cs - x1 * sn;
          float y1 = x0 * sn + x1 * cs;
          asm volatile("" : "+v"(y0), "+v"(y1));
          h_out[2 * k] = __float2half_rn(y0);
          h_out[2 * k + 1] = __float2half_rn(y1);
        }
        __half* dst_pe =
            C_head + static_cast<std::size_t>(orow) * ldc + cols + pe_col;
        if (kComplete || (((ldc & 7) == 0) && ((cols & 7) == 0))) {
          reinterpret_cast<uint4*>(dst_pe)[0] =
              reinterpret_cast<const uint4*>(h_out)[0];
          reinterpret_cast<uint4*>(dst_pe)[1] =
              reinterpret_cast<const uint4*>(h_out)[1];
        } else {
          __builtin_memcpy(dst_pe, h_out, sizeof(h_out));
        }
      }
    }
  }
}

// 128x512 single-pass query absorption + fused RoPE kernel (1024 threads):
// computes all 512 kv_width cols + 64 RoPE cols of one head in a single
// workgroup, reading the [tokens, heads, 256] FP32 b_q_ tensor only once
// instead of twice and using wave-private LDS transpose (0 epilogue barriers).
template <bool kComplete>
__global__ __launch_bounds__(1024, 1) void absorb_q_128x512_kernel(
    const float* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, __half* __restrict__ C,
    int ldc, int strideC, int rows, std::uint32_t rope_pos0,
    float rope_theta) {
  union Shared40K {
    struct {
      short s_a[2][8][16][16];
      short s_b[2][32][16][16];
    } ab;
    std::uint16_t wave_tr[32][16][20];
  };
  __shared__ Shared40K smem;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;   // 0..31
  const int lane = tid & 31;
  const int sl = lane & 15;
  const int hi = lane >> 4;
  const int wr = wave >> 2;    // 0..7: 64 cols each (4 x 16)
  const int wt = wave & 3;     // 0..3: 32 rows each (2 x 16)

  const int head = static_cast<int>(blockIdx.x);
  const int row0 = static_cast<int>(blockIdx.y) * 128;

  const float* A_head = A + static_cast<std::size_t>(head) * strideA;
  const __half* B_head = B + static_cast<std::size_t>(head) * strideB;
  __half* C_head = C + static_cast<std::size_t>(head) * strideC;

  const int a_r = tid >> 2;         // 0..127 (for tid < 512)
  const int a_ks = (tid >> 1) & 1;  // 0..1
  const int a_half = tid & 1;       // 0..1
  const int b_c = tid >> 1;         // 0..511
  const int b_ks = tid & 1;         // 0..1

  v8f acc[4][2] = {};
  uint4 ra = Zeros(), rb[2];

  const auto fetch = [&](int ks0) {
    if (tid < 512) {
      const int gr = row0 + a_r;
      const int gk = (ks0 + a_ks) * 16 + a_half * 8;
      if (kComplete || gr < rows) {
        ra = Halves(A_head + static_cast<std::size_t>(gr) * lda + gk);
      } else {
        ra = Zeros();
      }
    }
    const __half* bsrc =
        B_head + static_cast<std::size_t>(b_c) * ldb + (ks0 + b_ks) * 16;
    rb[0] = reinterpret_cast<const uint4*>(bsrc)[0];
    rb[1] = reinterpret_cast<const uint4*>(bsrc)[1];
  };

  const auto commit = [&]() {
    if (tid < 512) {
      const int pa = a_r ^ a_ks;
      const unsigned s_shift = ((a_r & 15u) ^ ((a_r & 15u) >> 2u)) & 1u;
      reinterpret_cast<uint4*>(
          &smem.ab.s_a[a_ks][pa >> 4][pa & 15][0])[s_shift ^ a_half] = ra;
    }
    const int pb = b_c ^ b_ks;
    ProjStoreSwizzled(&smem.ab.s_b[b_ks][pb >> 4][pb & 15][0], rb[0], rb[1],
                      static_cast<unsigned>(b_c));
  };

  fetch(0);
#pragma unroll
  for (int ks0 = 0; ks0 < 12; ks0 += 2) {
    commit();
    ProjLdsBarrier();
    if (ks0 + 2 < 12) fetch(ks0 + 2);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const v16h a0 = ProjLoadSwizzled(&smem.ab.s_a[ks][(wt * 2) + 0][sl ^ ks][0]);
      const v16h a1 = ProjLoadSwizzled(&smem.ab.s_a[ks][(wt * 2) + 1][sl ^ ks][0]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const v16h bf = ProjLoadSwizzled(&smem.ab.s_b[ks][(wr * 4) + i][sl ^ ks][0]);
        acc[i][0] = Wmma(a0, bf, acc[i][0]);
        acc[i][1] = Wmma(a1, bf, acc[i][1]);
      }
    }
    ProjLdsBarrier();
  }

  const int w_tr_r = lane >> 1;
  const int w_tr_c = (lane & 1) * 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int gr_base = row0 + (wt * 2 + j) * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gc_base = (wr * 4 + i) * 16;
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        float val = acc[i][j][l];
        asm volatile("" : "+v"(val));
        smem.wave_tr[wave][hy4_isa::wmma_row(hi, l)][sl] =
            __half_as_ushort(__float2half_rn(val));
      }
      hy4_isa::wait_lds();
      const int gr = gr_base + w_tr_r;
      const int gc = gc_base + w_tr_c;
      if (kComplete || gr < rows) {
        *reinterpret_cast<uint4*>(C_head + static_cast<std::size_t>(gr) * ldc +
                                  gc) =
            *reinterpret_cast<const uint4*>(&smem.wave_tr[wave][w_tr_r][w_tr_c]);
      }
    }
  }

  if (tid < 512) {
    const int pe_tok = tid >> 2;       // 0..127
    const int pe_col = (tid & 3) * 16; // 0, 16, 32, 48
    const int orow = row0 + pe_tok;
    if (kComplete || orow < rows) {
      const float* src =
          A_head + static_cast<std::size_t>(orow) * lda + 192 + pe_col;
      const float pos_f =
          static_cast<float>(rope_pos0 + static_cast<std::uint32_t>(orow));
      __half h_out[16];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int p = (pe_col >> 1) + k;
        const float inv_f =
            powf(rope_theta, -2.0f * static_cast<float>(p) / 64.0f);
        const float th = pos_f * inv_f;
        const float cs = cosf(th);
        const float sn = sinf(th);
        const float x0 = src[2 * k];
        const float x1 = src[2 * k + 1];
        float y0 = x0 * cs - x1 * sn;
        float y1 = x0 * sn + x1 * cs;
        asm volatile("" : "+v"(y0), "+v"(y1));
        h_out[2 * k] = __float2half_rn(y0);
        h_out[2 * k + 1] = __float2half_rn(y1);
      }
      __half* dst_pe =
          C_head + static_cast<std::size_t>(orow) * ldc + 512 + pe_col;
      reinterpret_cast<uint4*>(dst_pe)[0] =
          reinterpret_cast<const uint4*>(h_out)[0];
      reinterpret_cast<uint4*>(dst_pe)[1] =
          reinterpret_cast<const uint4*>(h_out)[1];
    }
  }
}

}  // namespace

// `a` is [tokens][heads][kdim] F32, `w` [heads][cols][kdim] F16 and `out`
// [tokens][heads][out_stride] F32, or F16 with `out_half`.
extern "C" int hy4_proj_batched_gemm(const void* a, const void* w, void* out,
                                     std::uint32_t tokens, std::uint32_t heads,
                                     std::uint32_t cols, std::uint32_t kdim,
                                     std::uint32_t out_stride, int out_half,
                                     hipStream_t stream) {
  if (a == nullptr || w == nullptr || out == nullptr || tokens == 0 ||
      heads == 0 || cols == 0 || kdim == 0 || kdim % 8 != 0 ||
      out_stride < cols) {
    return 0;
  }
  const int lda = static_cast<int>(heads) * static_cast<int>(kdim);
  const int ldb = static_cast<int>(kdim);
  const int stride_b = static_cast<int>(cols) * static_cast<int>(kdim);
  const int ldc = static_cast<int>(heads) * static_cast<int>(out_stride);
  const int stride_c = static_cast<int>(out_stride);
  if (out_half != 0 && !NoStep7Proj256() && tokens >= 128u &&
      kdim % 64u == 0u && cols % 256u == 0u) {
    const std::uint32_t col_tiles = cols / 256u;
    const std::uint32_t token_tiles = (tokens + 255u) / 256u;
    if ((tokens % 256u) == 0u && (ldc & 7) == 0) {
      proj_batched_256x256_grid_kernel<false, false, true>
          <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
              a, lda, static_cast<int>(kdim), static_cast<const __half*>(w),
              ldb, stride_b, static_cast<__half*>(out), ldc, stride_c,
              static_cast<int>(tokens), static_cast<int>(cols),
              static_cast<int>(kdim), static_cast<int>(col_tiles));
    } else {
      proj_batched_256x256_grid_kernel<false, false, false>
          <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
              a, lda, static_cast<int>(kdim), static_cast<const __half*>(w),
              ldb, stride_b, static_cast<__half*>(out), ldc, stride_c,
              static_cast<int>(tokens), static_cast<int>(cols),
              static_cast<int>(kdim), static_cast<int>(col_tiles));
    }
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  // x is the head unless /tmp/hy4-no-regrid asks for the column-first order,
  // so that a token tile's heads are issued together (see the kernel).
  int head_first = 1;
  if (std::FILE* f = std::fopen("/tmp/hy4-no-regrid", "r")) {
    std::fclose(f);
    head_first = 0;
  }
  const std::uint32_t token_tiles = (tokens + kBM - 1) / kBM;
  const std::uint32_t col_tiles = (cols + kBN - 1) / kBN;
  const dim3 grid = head_first ? dim3(heads, token_tiles, col_tiles)
                               : dim3(col_tiles, token_tiles, heads);
  if (out_half != 0) {
    proj_batched_gemm_kernel<__half><<<grid, kThreads, 0, stream>>>(
        static_cast<const float*>(a), lda, static_cast<int>(kdim),
        static_cast<const __half*>(w), ldb, stride_b,
        static_cast<__half*>(out), ldc, stride_c, static_cast<int>(tokens),
        static_cast<int>(cols), static_cast<int>(kdim), head_first);
  } else {
    proj_batched_gemm_kernel<float><<<grid, kThreads, 0, stream>>>(
        static_cast<const float*>(a), lda, static_cast<int>(kdim),
        static_cast<const __half*>(w), ldb, stride_b,
        static_cast<float*>(out), ldc, stride_c, static_cast<int>(tokens),
        static_cast<int>(cols), static_cast<int>(kdim), head_first);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_proj_batched_gemm_in_half(
    const void* a_f16, const void* w_f16, void* out_f16, std::uint32_t tokens,
    std::uint32_t heads, std::uint32_t cols, std::uint32_t kdim,
    std::uint32_t out_stride, hipStream_t stream) {
  if (a_f16 == nullptr || w_f16 == nullptr || out_f16 == nullptr ||
      tokens < 128u || heads == 0u || cols == 0u || cols % 256u != 0u ||
      kdim == 0u || kdim % 64u != 0u || out_stride < cols ||
      NoStep7Proj256()) {
    return 0;
  }
  const int lda = static_cast<int>(heads) * static_cast<int>(kdim);
  const int ldb = static_cast<int>(kdim);
  const int stride_b = static_cast<int>(cols) * static_cast<int>(kdim);
  const int ldc = static_cast<int>(heads) * static_cast<int>(out_stride);
  const int stride_c = static_cast<int>(out_stride);
  const std::uint32_t col_tiles = cols / 256u;
  const std::uint32_t token_tiles = (tokens + 255u) / 256u;
  if ((tokens % 256u) == 0u && (ldc & 7) == 0) {
    proj_batched_256x256_grid_kernel<true, false, true>
        <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
            a_f16, lda, static_cast<int>(kdim),
            static_cast<const __half*>(w_f16), ldb, stride_b,
            static_cast<__half*>(out_f16), ldc, stride_c,
            static_cast<int>(tokens), static_cast<int>(cols),
            static_cast<int>(kdim), static_cast<int>(col_tiles));
  } else {
    proj_batched_256x256_grid_kernel<true, false, false>
        <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
            a_f16, lda, static_cast<int>(kdim),
            static_cast<const __half*>(w_f16), ldb, stride_b,
            static_cast<__half*>(out_f16), ldc, stride_c,
            static_cast<int>(tokens), static_cast<int>(cols),
            static_cast<int>(kdim), static_cast<int>(col_tiles));
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_proj_batched_gemm_packed_rope_f16(
    const float* q_packed, const void* w_f16, void* out_f16,
    std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t nope, std::uint32_t rot, std::uint32_t rope_pos0,
    float rope_theta, hipStream_t stream) {
  if (q_packed == nullptr || w_f16 == nullptr || out_f16 == nullptr ||
      tokens == 0 || heads == 0 || kv_width == 0 || nope == 0 || nope % 8 != 0 ||
      rot != 64u) {
    return 0;
  }
  const std::uint32_t q_head_dim = nope + rot;
  const std::uint32_t out_stride = kv_width + rot;
  const int lda = static_cast<int>(heads * q_head_dim);
  const int stride_a = static_cast<int>(q_head_dim);
  const int ldb = static_cast<int>(nope);
  const int stride_b = static_cast<int>(kv_width * nope);
  const int ldc = static_cast<int>(heads * out_stride);
  const int stride_c = static_cast<int>(out_stride);
  if (!NoStep7Proj256() && tokens >= 128u && (tokens % 128u) == 0u &&
      kv_width == 512u && nope == 192u && rot == 64u && (ldc & 7) == 0 &&
      !NoAbsorb512()) {
    const std::uint32_t token_tiles = tokens / 128u;
    absorb_q_128x512_kernel<true>
        <<<dim3(heads, token_tiles), 1024, 0, stream>>>(
            q_packed, lda, stride_a, static_cast<const __half*>(w_f16), ldb,
            stride_b, static_cast<__half*>(out_f16), ldc, stride_c,
            static_cast<int>(tokens), rope_pos0, rope_theta);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  if (!NoStep7Proj256() && tokens >= 128u && nope % 64u == 0u &&
      kv_width % 256u == 0u) {
    const std::uint32_t col_tiles = kv_width / 256u;
    const std::uint32_t token_tiles = (tokens + 255u) / 256u;
    if ((tokens % 256u) == 0u && (ldc & 7) == 0) {
      proj_batched_256x256_grid_kernel<false, true, true>
          <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
              q_packed, lda, stride_a, static_cast<const __half*>(w_f16), ldb,
              stride_b, static_cast<__half*>(out_f16), ldc, stride_c,
              static_cast<int>(tokens), static_cast<int>(kv_width),
              static_cast<int>(nope), static_cast<int>(col_tiles),
              q_packed + nope, lda, stride_a, rope_pos0, rope_theta);
    } else {
      proj_batched_256x256_grid_kernel<false, true, false>
          <<<dim3(col_tiles * heads, token_tiles), 1024, 0, stream>>>(
              q_packed, lda, stride_a, static_cast<const __half*>(w_f16), ldb,
              stride_b, static_cast<__half*>(out_f16), ldc, stride_c,
              static_cast<int>(tokens), static_cast<int>(kv_width),
              static_cast<int>(nope), static_cast<int>(col_tiles),
              q_packed + nope, lda, stride_a, rope_pos0, rope_theta);
    }
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  int head_first = 1;
  if (std::FILE* f = std::fopen("/tmp/hy4-no-regrid", "r")) {
    std::fclose(f);
    head_first = 0;
  }
  const std::uint32_t token_tiles = (tokens + kBM - 1) / kBM;
  const std::uint32_t col_tiles = (kv_width + kBN - 1) / kBN;
  const dim3 grid = head_first ? dim3(heads, token_tiles, col_tiles)
                               : dim3(col_tiles, token_tiles, heads);
  proj_batched_gemm_kernel<__half><<<grid, kThreads, 0, stream>>>(
      q_packed, lda, stride_a, static_cast<const __half*>(w_f16), ldb, stride_b,
      static_cast<__half*>(out_f16), ldc, stride_c, static_cast<int>(tokens),
      static_cast<int>(kv_width), static_cast<int>(nope), head_first,
      q_packed + nope, lda, stride_a, rot, rope_pos0, rope_theta);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
