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

#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// 16 contiguous halves = 32 bytes; every base here is 16-byte aligned.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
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
    int ldc, int strideC, int rows, int cols, int kdim, int head_first) {
  __shared__ __half As[kBM * kLd];
  __shared__ __half Bs[kBN * kLd];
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
      const v16h a0 = LoadFrag(&As[(rg * 32 + sub) * kLd + ks]);
      const v16h a1 = LoadFrag(&As[(rg * 32 + 16 + sub) * kLd + ks]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v16h b =
            LoadFrag(&Bs[(cg * 64 + j * 16 + sub) * kLd + ks]);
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
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ocol = col0 + cg * 64 + j * 16 + sub;
      if (ocol >= cols) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int orow = row0 + rg * 32 + i * 16 + half_id + 2 * e;
        if (orow < rows) {
          Y* dst = C + static_cast<std::size_t>(orow) * ldc + ocol;
          if constexpr (std::is_same_v<Y, __half>) {
            *dst = __float2half(acc[i][j][e]);
          } else {
            *dst = acc[i][j][e];
          }
        }
      }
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
  // A row is one (token, head) pair, as in C: a token's row starts at
  // token * heads * kdim, and head h's at h * kdim.
  const int lda = static_cast<int>(heads) * static_cast<int>(kdim);
  const int ldb = static_cast<int>(kdim);
  const int stride_b = static_cast<int>(cols) * static_cast<int>(kdim);
  const int ldc = static_cast<int>(heads) * static_cast<int>(out_stride);
  const int stride_c = static_cast<int>(out_stride);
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
