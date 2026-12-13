// WMMA (wave32 f16 16x16x16) prefill attention for MLA.
//
// The scalar MLA kernels compute one thread per (token, head, key) score and
// one thread per (token, value-dim) output, so every score re-reads the whole
// query row and every output re-reads the whole V column. Both passes are
// matrix products:
//
//   scores[(t,h)][j] = scale * q[(t,h)][:] . k[j][:]
//   out[(t,h)][v]    = sum_j probs[(t,h)][j] * v[j][v]
//
// and are mapped to a 64x32 output tile with one 16x16 WMMA per warp. The
// fragment conventions (lane L feeds row/col L%16 with 16 contiguous k, and
// C element i is row 2i + L/16, column L%16) are the ones validated in
// src/families/qwen/kernels/attention_wmma.hip. On gfx12 the operand fragment
// is half8, so lane L feeds only k = 8*(L/16) + 0..7 and C element i is row
// 8*(L/16) + i.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/models/hy4_flash/kernels/rocm/hy4_rdna_isa.hip.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

// hy4_proj_gemm.hip.cpp
extern "C" int hy4_proj_batched_gemm(const void* a, const void* w, void* out,
                                     std::uint32_t tokens, std::uint32_t heads,
                                     std::uint32_t cols, std::uint32_t kdim,
                                     std::uint32_t out_stride, int out_half,
                                     hipStream_t stream);
extern "C" int hy4_proj_batched_gemm_in_half(
    const void* a_f16, const void* w_f16, void* out_f16, std::uint32_t tokens,
    std::uint32_t heads, std::uint32_t cols, std::uint32_t kdim,
    std::uint32_t out_stride, hipStream_t stream);
extern "C" int hy4_proj_batched_gemm_packed_rope_f16(
    const float* q_packed, const void* w_f16, void* out_f16,
    std::uint32_t tokens, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t nope, std::uint32_t rot, std::uint32_t rope_pos0,
    float rope_theta, hipStream_t stream);

namespace {

// Wave32 16x16x16 WMMA input fragment: 16 halves per lane on gfx11, the lane's
// own 8 halves k = 8*half + 0..7 on gfx12.
using v16h = hy4_isa::wmma_f16_frag;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return hy4_isa::wmma_f16(a, b, c);
}

// 16 contiguous halves = 32 bytes; every base here is 16-byte aligned.
__device__ __forceinline__ v16h LoadFrag(const __half* p, int half_id) {
  return hy4_isa::load_wmma_f16(p, static_cast<std::uint32_t>(half_id));
}

constexpr int kBM = 64;   // output rows per block
constexpr int kBN = 32;   // output columns per block
constexpr int kBK = 64;   // contraction per stage
constexpr int kPad = 8;   // keeps every LDS row 16-byte aligned
// Query rows per causal split stage.  The softmax must agree with the GEMM
// split so it can zero exactly the span the value GEMM will read.
constexpr std::uint32_t kQueryBlock = 128;

template <bool kTransposeB>
__global__ __launch_bounds__(256, 2) void attn_gemm_kernel(
    const __half* __restrict__ A, int lda, const __half* __restrict__ B,
    int ldb, float* __restrict__ C, int ldc, int rows, int cols, int kdim,
    float scale, int add) {
  __shared__ __half As[kBM * (kBK + kPad)];
  __shared__ __half Bs[kBN * (kBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kBM;
  const int col0 = blockIdx.x * kBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;

  const int r = warp >> 1;
  const int c = warp & 1;
  v8f acc{};
  for (int k0 = 0; k0 < kdim; k0 += kBK) {
    // ---- stage A: kBM rows x kBK halves (2 uint4 per thread)
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int idx = tid + n * 256;
      const int row = idx >> 3;
      const int seg = idx & 7;
      const int gr = row0 + row;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int gk = k0 + seg * 8;
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(A +
                                              static_cast<std::size_t>(gr) * lda +
                                              gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? A[static_cast<std::size_t>(gr) * lda + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&As[row * (kBK + kPad) + seg * 8]) = v;
    }
    // ---- stage B
    if constexpr (!kTransposeB) {
      const int col = tid >> 3;
      const int seg = tid & 7;
      const int gc = col0 + col;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int gk = k0 + seg * 8;
      if (gc < cols) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(B +
                                              static_cast<std::size_t>(gc) * ldb +
                                              gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? B[static_cast<std::size_t>(gc) * ldb + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&Bs[col * (kBK + kPad) + seg * 8]) = v;
    } else {
      // B is stored [k][col]; WMMA wants col-major fragments, so transpose
      // through LDS. The global read stays coalesced along col.
      {
        const int idx = tid;
        const int j = idx >> 2;
        const int c0 = (idx & 3) * 8;
        const int gc = col0 + c0;
        const int gk = k0 + j;
        __half tmp[8];
        if (gk < kdim && gc + 8 <= cols) {
          const uint4 v = *reinterpret_cast<const uint4*>(
              B + static_cast<std::size_t>(gk) * ldb + gc);
          __builtin_memcpy(tmp, &v, sizeof(tmp));
        } else {
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk < kdim && gc + e < cols)
                         ? B[static_cast<std::size_t>(gk) * ldb + gc + e]
                         : __float2half(0.0F);
          }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
          Bs[(c0 + e) * (kBK + kPad) + j] = tmp[e];
      }
    }
    __syncthreads();
    // ---- 4 WMMA tiles of 16 contraction values each
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const v16h a = LoadFrag(&As[(r * 16 + sub) * (kBK + kPad) + ks], half_id);
      const v16h b = LoadFrag(&Bs[(c * 16 + sub) * (kBK + kPad) + ks], half_id);
      acc = Wmma(a, b, acc);
    }
    __syncthreads();
  }

  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 16 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows && ocol < cols) {
      float* dst = &C[static_cast<std::size_t>(orow) * ldc + ocol];
      *dst = add ? (*dst + acc[i] * scale) : (acc[i] * scale);
    }
  }
}

// One value sweep for both halves of the split F16 probabilities. The old
// path launched two GEMMs, so every block read the same V tile twice. Stage V
// once and keep two F32 accumulators; the final add is the same F32 add the
// second GEMM performed at its epilogue.
__global__ __launch_bounds__(256, 2) void attn_gemm_value_dual_kernel(
    const __half* __restrict__ Ahi, const __half* __restrict__ Alo, int lda,
    const __half* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
    int rows, int cols, int kdim) {
  __shared__ __half Ah[kBM * (kBK + kPad)];
  __shared__ __half Al[kBM * (kBK + kPad)];
  __shared__ __half Bs[kBN * (kBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kBM;
  const int col0 = blockIdx.x * kBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int r = warp >> 1;
  const int c = warp & 1;
  v8f acc_hi{};
  v8f acc_lo{};
  for (int k0 = 0; k0 < kdim; k0 += kBK) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int idx = tid + n * 256;
      const int row = idx >> 3;
      const int seg = idx & 7;
      const int gr = row0 + row;
      const int gk = k0 + seg * 8;
      uint4 vh = make_uint4(0u, 0u, 0u, 0u);
      uint4 vl = make_uint4(0u, 0u, 0u, 0u);
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          vh = *reinterpret_cast<const uint4*>(
              Ahi + static_cast<std::size_t>(gr) * lda + gk);
          vl = *reinterpret_cast<const uint4*>(
              Alo + static_cast<std::size_t>(gr) * lda + gk);
        } else {
          __half th[8];
          __half tl[8];
          for (int e = 0; e < 8; ++e) {
            if (gk + e < kdim) {
              th[e] = Ahi[static_cast<std::size_t>(gr) * lda + gk + e];
              tl[e] = Alo[static_cast<std::size_t>(gr) * lda + gk + e];
            } else {
              th[e] = __float2half(0.0F);
              tl[e] = __float2half(0.0F);
            }
          }
          vh = *reinterpret_cast<const uint4*>(th);
          vl = *reinterpret_cast<const uint4*>(tl);
        }
      }
      *reinterpret_cast<uint4*>(&Ah[row * (kBK + kPad) + seg * 8]) = vh;
      *reinterpret_cast<uint4*>(&Al[row * (kBK + kPad) + seg * 8]) = vl;
    }
    // V is stored [position][kv_dim]; transpose it through LDS for WMMA.
    // Read 16 bytes of one k row per thread and scatter the eight halves, so
    // the global side is one vector load instead of eight scalar ones.
    {
      const int idx = tid;
      const int j = idx >> 2;
      const int c0 = (idx & 3) * 8;
      const int gc = col0 + c0;
      const int gk = k0 + j;
      __half tmp[8];
      if (gk < kdim && gc + 8 <= cols) {
        const uint4 v = *reinterpret_cast<const uint4*>(
            B + static_cast<std::size_t>(gk) * ldb + gc);
        __builtin_memcpy(tmp, &v, sizeof(tmp));
      } else {
        for (int e = 0; e < 8; ++e) {
          tmp[e] = (gk < kdim && gc + e < cols)
                       ? B[static_cast<std::size_t>(gk) * ldb + gc + e]
                       : __float2half(0.0F);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        Bs[(c0 + e) * (kBK + kPad) + j] = tmp[e];
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const v16h ah =
          LoadFrag(&Ah[(r * 16 + sub) * (kBK + kPad) + ks], half_id);
      const v16h al =
          LoadFrag(&Al[(r * 16 + sub) * (kBK + kPad) + ks], half_id);
      const v16h b = LoadFrag(&Bs[(c * 16 + sub) * (kBK + kPad) + ks], half_id);
      acc_hi = Wmma(ah, b, acc_hi);
      acc_lo = Wmma(al, b, acc_lo);
    }
    __syncthreads();
  }
  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 16 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows && ocol < cols) {
      C[static_cast<std::size_t>(orow) * ldc + ocol] =
          acc_hi[i] + acc_lo[i];
    }
  }
}

// Batched form: one grid.z slice per head, with independent strides for the
// per-head slices of A, B and C. Used by the MLA query/value projections,
// whose weights are block-diagonal per head.
template <bool kTransposeB>
__global__ __launch_bounds__(256, 2) void attn_gemm_batched_kernel(
    const __half* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, float* __restrict__ C,
    int ldc, int strideC, int rows, int cols, int kdim, float scale) {
  __shared__ __half As[kBM * (kBK + kPad)];
  __shared__ __half Bs[kBN * (kBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kBM;
  const int col0 = blockIdx.x * kBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  A += static_cast<std::size_t>(blockIdx.z) * strideA;
  B += static_cast<std::size_t>(blockIdx.z) * strideB;
  C += static_cast<std::size_t>(blockIdx.z) * strideC;

  const int r = warp >> 1;
  const int c = warp & 1;
  v8f acc{};
  for (int k0 = 0; k0 < kdim; k0 += kBK) {
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const int idx = tid + n * 256;
      const int row = idx >> 3;
      const int seg = idx & 7;
      const int gr = row0 + row;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int gk = k0 + seg * 8;
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              A + static_cast<std::size_t>(gr) * lda + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? A[static_cast<std::size_t>(gr) * lda + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&As[row * (kBK + kPad) + seg * 8]) = v;
    }
    if constexpr (!kTransposeB) {
      const int col = tid >> 3;
      const int seg = tid & 7;
      const int gc = col0 + col;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int gk = k0 + seg * 8;
      if (gc < cols) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              B + static_cast<std::size_t>(gc) * ldb + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? B[static_cast<std::size_t>(gc) * ldb + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&Bs[col * (kBK + kPad) + seg * 8]) = v;
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int idx = tid + n * 256;
        const int j = idx >> 5;
        const int c2 = idx & 31;
        const int gc = col0 + c2;
        const int gk = k0 + j;
        __half h = __float2half(0.0F);
        if (gc < cols && gk < kdim) {
          h = B[static_cast<std::size_t>(gk) * ldb + gc];
        }
        Bs[c2 * (kBK + kPad) + j] = h;
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
      const v16h a = LoadFrag(&As[(r * 16 + sub) * (kBK + kPad) + ks], half_id);
      const v16h b = LoadFrag(&Bs[(c * 16 + sub) * (kBK + kPad) + ks], half_id);
      acc = Wmma(a, b, acc);
    }
    __syncthreads();
  }
  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 16 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows && ocol < cols) {
      C[static_cast<std::size_t>(orow) * ldc + ocol] = acc[i] * scale;
    }
  }
}

struct Q8Blk {
  __half d;
  std::int8_t qs[32];
};

__global__ void q8_to_f16_kernel(const Q8Blk* __restrict__ w,
                                 __half* __restrict__ out,
                                 std::int64_t nblocks) {
  const std::int64_t b = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
  if (b >= nblocks) return;
  const float d = __half2float(w[b].d);
  const int* q = reinterpret_cast<const int*>(w[b].qs);  // 8 ints = 32 int8
  __half2* o = reinterpret_cast<__half2*>(out + b * 32);  // 16 half2
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int v = q[i];
    const float v0 = static_cast<float>(static_cast<std::int8_t>(v & 0xff));
    const float v1 = static_cast<float>(static_cast<std::int8_t>((v >> 8) & 0xff));
    const float v2 = static_cast<float>(static_cast<std::int8_t>((v >> 16) & 0xff));
    const float v3 = static_cast<float>(static_cast<std::int8_t>((v >> 24) & 0xff));
    o[2 * i] = __floats2half2_rn(d * v0, d * v1);
    o[2 * i + 1] = __floats2half2_rn(d * v2, d * v3);
  }
}

// ---------------------------------------------------------------------------
// Scratch buffers (one engine thread, grow-only).

void* g_q_h = nullptr;
std::size_t g_q_cap = 0;
void* g_q_lo = nullptr;
std::size_t g_q_lo_cap = 0;
void* g_kv_h = nullptr;
std::size_t g_kv_cap = 0;
void* g_p_h = nullptr;
std::size_t g_p_cap = 0;
void* g_p_lo = nullptr;
std::size_t g_p_lo_cap = 0;
void* g_f32_xlo = nullptr;
std::size_t g_f32_xlo_cap = 0;
void* g_f32_wlo = nullptr;
std::size_t g_f32_wlo_cap = 0;

#include <unordered_map>
#include <utility>
std::unordered_map<const void*, std::pair<__half*, std::size_t>> g_wq_cache;

extern "C" void hy4_proj_clear_weight_cache() {
  for (auto& kv : g_wq_cache) {
    if (kv.second.first != nullptr) (void)hipFree(kv.second.first);
  }
  g_wq_cache.clear();
}

int Ensure(void** ptr, std::size_t* cap, std::size_t bytes) {
  if (bytes <= *cap) return 1;
  if (*ptr != nullptr) hipFree(*ptr);
  *ptr = nullptr;
  *cap = 0;
  const hipError_t st = hipMalloc(ptr, bytes);
  if (st != hipSuccess) {
    std::fprintf(stderr, "hy4_attn_wmma: alloc %zu failed: %s\n", bytes,
                 hipGetErrorString(st));
    return 0;
  }
  *cap = bytes;
  return 1;
}

// The quantized projection weights are immutable, so dequantize them to F16
// once per layer instead of once per chunk. Null when the allocation fails.
__half* ProjWeightsF16(const void* w_q8, std::size_t wvals,
                       hipStream_t stream) {
  const auto it = g_wq_cache.find(w_q8);
  if (it != g_wq_cache.end()) {
    if (it->second.second == wvals) return it->second.first;
    if (it->second.first != nullptr) (void)hipFree(it->second.first);
    g_wq_cache.erase(it);
  }
  // Each cached weight gets its own allocation: entries must stay valid for
  // the whole session, so they cannot share a grow-only scratch buffer.
  __half* wh = nullptr;
  if (hipMalloc(reinterpret_cast<void**>(&wh), wvals * sizeof(__half)) !=
      hipSuccess) {
    std::fprintf(stderr, "hy4_attn_proj_gemm: weight cache alloc failed\n");
    return nullptr;
  }
  const std::size_t nblocks = wvals / 32;
  q8_to_f16_kernel<<<static_cast<unsigned>((nblocks + 255) / 256), 256, 0,
                     stream>>>(static_cast<const Q8Blk*>(w_q8), wh,
                               static_cast<std::int64_t>(nblocks));
  g_wq_cache.emplace(w_q8, std::make_pair(wh, wvals));
  return wh;
}

__global__ void f32_to_f16_kernel(const float* __restrict__ in, int ldc,
                                  __half* __restrict__ out, int rows, int cols) {
  const std::int64_t g =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = g * 8;
  if (base >= static_cast<std::int64_t>(rows) * cols) return;
  const int r = static_cast<int>(base / cols);
  const int c = static_cast<int>(base % cols);
  const float4 a = *reinterpret_cast<const float4*>(in + base);
  const float4 b = *reinterpret_cast<const float4*>(in + base + 4);
  __half2 h[4] = {__floats2half2_rn(a.x, a.y), __floats2half2_rn(a.z, a.w),
                  __floats2half2_rn(b.x, b.y), __floats2half2_rn(b.z, b.w)};
  __builtin_memcpy(out + static_cast<std::size_t>(r) * ldc + c, h, sizeof(h));
}

__global__ void f32_to_f16_pair_kernel(const float* __restrict__ in, int ldc,
                                       __half* __restrict__ hi,
                                       __half* __restrict__ lo, int rows,
                                       int cols) {
  const std::int64_t g =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::int64_t base = g * 8;
  if (base >= static_cast<std::int64_t>(rows) * cols) return;
  const int r = static_cast<int>(base / cols);
  const int c = static_cast<int>(base % cols);
  const float4 a = *reinterpret_cast<const float4*>(in + base);
  const float4 b = *reinterpret_cast<const float4*>(in + base + 4);
  const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  __half2 h[4];
  __half2 l[4];
  for (int i = 0; i < 4; ++i) {
    const __half2 hv = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    const float2 hf = __half22float2(hv);
    h[i] = hv;
    l[i] = __floats2half2_rn(v[2 * i] - hf.x, v[2 * i + 1] - hf.y);
  }
  __builtin_memcpy(hi + static_cast<std::size_t>(r) * ldc + c, h, sizeof(h));
  __builtin_memcpy(lo + static_cast<std::size_t>(r) * ldc + c, l, sizeof(l));
}

__global__ void gather_kv_kernel(const __half* __restrict__ cache,
                                 const std::int32_t* __restrict__ cells,
                                 std::uint32_t n, std::uint32_t kv_width,
                                 std::uint32_t ring_capacity,
                                 std::uint32_t cache_start,
                                 __half* __restrict__ out) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * kv_width) return;
  const std::uint32_t j = i / kv_width;
  const std::uint32_t d = i % kv_width;
  std::int64_t row;
  if (cells != nullptr) {
    const std::int32_t c = cells[j];
    if (c < 0) {
      out[i] = __float2half(0.0F);
      return;
    }
    row = c;
  } else {
    row = ring_capacity != 0 ? (cache_start + j) % ring_capacity
                             : cache_start + j;
  }
  out[i] = cache[static_cast<std::uint64_t>(row) * kv_width + d];
}

// Causal (or cell-masked) softmax straight into the half probabilities the
// value GEMM consumes; masked entries become exact zero.  Only the key span
// the matching value GEMM stage will read is touched: that span is one
// window plus one query block on sliding-window layers, and the causal range
// otherwise.
__global__ void softmax_to_half_kernel(float* __restrict__ scores,
                                       const float* __restrict__ sinks,
                                       const std::int32_t* __restrict__ cells,
                                       std::uint32_t heads, std::uint32_t n,
                                       std::uint32_t q_pos0,
                                       std::uint32_t cache_start,
                                       std::uint32_t ring_capacity,
                                       std::uint32_t causal_mask,
                                       std::uint32_t missing_sink,
                                       const std::uint32_t* __restrict__ key_mask,
                                       __half* __restrict__ probs,
                                       __half* __restrict__ probs_lo,
                                       std::uint32_t pl,
                                       std::uint32_t window) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  float* row = scores + (static_cast<std::uint64_t>(t) * heads + h) * n;
  __half* out = probs + (static_cast<std::uint64_t>(t) * heads + h) * pl;
  __half* out_lo = probs_lo + (static_cast<std::uint64_t>(t) * heads + h) * pl;
  __shared__ float red[256];
  const std::uint32_t tid = threadIdx.x;

  // Span written for this query block (must match hy4_attn_prefill_gemm),
  // and the rows of this block that are actually valid for this token.
  std::uint32_t begin = 0;
  std::uint32_t end = n;
  std::uint32_t row_begin = 0;
  std::uint32_t row_end = n;
  if (cells == nullptr && causal_mask != 0) {
    const std::uint32_t q0 = (t / kQueryBlock) * kQueryBlock;
    const std::uint32_t block_last = q_pos0 + q0 + kQueryBlock;
    end = block_last > cache_start ? std::min(n, block_last - cache_start) : 0;
    if (window != 0) {
      const std::uint32_t q_first = q_pos0 + q0;
      const std::uint32_t lower =
          q_first + 1 > window ? q_first + 1 - window : 0;
      begin = lower > cache_start ? lower - cache_start : 0;
    }
    const std::uint32_t this_last = q_pos0 + t + 1;
    row_end = this_last > cache_start ? std::min(n, this_last - cache_start) : 0;
    if (window != 0) {
      const std::uint32_t q_this = q_pos0 + t;
      const std::uint32_t lower =
          q_this + 1 > window ? q_this + 1 - window : 0;
      row_begin = lower > cache_start ? lower - cache_start : 0;
    }
  }
  auto valid = [&](std::uint32_t j) {
    bool ok = true;
    if (cells != nullptr) {
      ok = cells[j] >= 0;
    } else if (causal_mask != 0) {
      ok = j >= row_begin && j < row_end;
    }
    if (ok && key_mask != nullptr) ok = key_mask[t * n + j] != 0U;
    return ok;
  };

  float m = sinks[h];
  for (std::uint32_t j = begin + tid; j < end; j += blockDim.x) {
    if (valid(j)) m = fmaxf(m, row[j]);
  }
  red[tid] = m;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
    __syncthreads();
  }
  m = red[0];
  __syncthreads();
  float d = (tid == 0) ? expf(sinks[h] - m) : 0.0F;
  for (std::uint32_t j = begin + tid; j < end; j += blockDim.x) {
    if (valid(j)) {
      const std::uint32_t mult = key_mask != nullptr ? key_mask[t * n + j] : 1U;
      const float e = expf(row[j] - m) * static_cast<float>(mult);
      row[j] = e;
      d += e;
    } else {
      row[j] = 0.0F;
    }
  }
  red[tid] = d;
  __syncthreads();
  for (std::uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  const float inv = 1.0F / red[0];
  for (std::uint32_t j = begin + tid; j < end; j += blockDim.x) {
    if (valid(j)) {
      const float pv = row[j] * inv;
      const __half hi = __float2half(pv);
      out[j] = hi;
      out_lo[j] = __float2half(pv - __half2float(hi));
    } else {
      out[j] = __float2half(0.0F);
      out_lo[j] = __float2half(0.0F);
    }
  }
  // Zero the tail past the written span; the value GEMM never reads it, but
  // the padded row stride must stay finite.
  for (std::uint32_t j = end + tid; j < pl; j += blockDim.x) {
    out[j] = __float2half(0.0F);
    out_lo[j] = __float2half(0.0F);
  }
}


// Wider output tile: 64x64 instead of 64x32.  The masked indexer pass and the
// sliding-window value sweep are bandwidth-bound at ~21 FLOP/B with the old
// tile; 64x64 raises that to ~32 FLOP/B with the same 256 threads by giving
// every warp two 16x16 column tiles that share one A fragment.
constexpr int kWBN = 64;
constexpr int kWBM = 64;
constexpr int kWBK = 32;

inline bool WideEnabled() {
  // The 64x64 score tile is bit-identical and ~6% faster in isolation; keep
  // an env/file escape hatch for A/B runs.
  if (std::getenv("HY4_NO_ATTN_WIDE") != nullptr) return false;
  if (std::getenv("HY4_ATTN_WIDE") != nullptr) return true;
  if (std::fopen("/tmp/hy4-no-attn-wide", "r") != nullptr) return false;
  return true;
}

template <bool kTransposeB>
__global__ __launch_bounds__(256, 2) void attn_gemm_wide_kernel(
    const __half* __restrict__ A, int lda, const __half* __restrict__ B,
    int ldb, float* __restrict__ C, int ldc, int rows, int cols, int kdim,
    float scale, int add) {
  __shared__ __half As[kWBM * (kWBK + kPad)];
  __shared__ __half Bs[kWBN * (kWBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kWBM;
  const int col0 = blockIdx.x * kWBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int r = warp >> 1;  // 16-row tile within the block
  const int c = warp & 1;   // 32-column half of the block
  v8f acc0{};
  v8f acc1{};
  for (int k0 = 0; k0 < kdim; k0 += kWBK) {
    // ---- stage A: 64 rows x 32 halves (one uint4 per thread)
    {
      const int idx = tid;
      const int row = idx >> 2;
      const int seg = idx & 3;
      const int gr = row0 + row;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              A + static_cast<std::size_t>(gr) * lda + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? A[static_cast<std::size_t>(gr) * lda + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&As[row * (kWBK + kPad) + seg * 8]) = v;
    }
    // ---- stage B
    if constexpr (!kTransposeB) {
      const int idx = tid;
      const int col = idx >> 2;
      const int seg = idx & 3;
      const int gc = col0 + col;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gc < cols) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              B + static_cast<std::size_t>(gc) * ldb + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? B[static_cast<std::size_t>(gc) * ldb + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&Bs[col * (kWBK + kPad) + seg * 8]) = v;
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int idx = tid + n * 256;
        const int j = idx >> 6;
        const int cc = idx & 63;
        const int gc = col0 + cc;
        const int gk = k0 + j;
        __half h = __float2half(0.0F);
        if (gc < cols && gk < kdim) {
          h = B[static_cast<std::size_t>(gk) * ldb + gc];
        }
        Bs[cc * (kWBK + kPad) + j] = h;
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kWBK; ks += 16) {
      const v16h a =
          LoadFrag(&As[(r * 16 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b0 =
          LoadFrag(&Bs[(c * 32 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b1 =
          LoadFrag(&Bs[(c * 32 + 16 + sub) * (kWBK + kPad) + ks], half_id);
      acc0 = Wmma(a, b0, acc0);
      acc1 = Wmma(a, b1, acc1);
    }
    __syncthreads();
  }
  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 32 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows) {
      if (ocol < cols) {
        float* dst = &C[static_cast<std::size_t>(orow) * ldc + ocol];
        *dst = add ? (*dst + acc0[i] * scale) : (acc0[i] * scale);
      }
      if (ocol + 16 < cols) {
        float* dst = &C[static_cast<std::size_t>(orow) * ldc + ocol + 16];
        *dst = add ? (*dst + acc1[i] * scale) : (acc1[i] * scale);
      }
    }
  }
}

__global__ __launch_bounds__(256, 1) void attn_gemm_value_dual_wide_kernel(
    const __half* __restrict__ Ahi, const __half* __restrict__ Alo, int lda,
    const __half* __restrict__ B, int ldb, float* __restrict__ C, int ldc,
    int rows, int cols, int kdim) {
  __shared__ __half Ah[kWBM * (kWBK + kPad)];
  __shared__ __half Al[kWBM * (kWBK + kPad)];
  __shared__ __half Bs[kWBN * (kWBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kWBM;
  const int col0 = blockIdx.x * kWBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  const int r = warp >> 1;
  const int c = warp & 1;
  v8f ah0{};
  v8f ah1{};
  v8f al0{};
  v8f al1{};
  for (int k0 = 0; k0 < kdim; k0 += kWBK) {
    {
      const int idx = tid;
      const int row = idx >> 2;
      const int seg = idx & 3;
      const int gr = row0 + row;
      const int gk = k0 + seg * 8;
      uint4 vh = make_uint4(0u, 0u, 0u, 0u);
      uint4 vl = make_uint4(0u, 0u, 0u, 0u);
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          vh = *reinterpret_cast<const uint4*>(
              Ahi + static_cast<std::size_t>(gr) * lda + gk);
          vl = *reinterpret_cast<const uint4*>(
              Alo + static_cast<std::size_t>(gr) * lda + gk);
        } else {
          __half th[8];
          __half tl[8];
          for (int e = 0; e < 8; ++e) {
            const bool ok = gk + e < kdim;
            th[e] = ok ? Ahi[static_cast<std::size_t>(gr) * lda + gk + e]
                       : __float2half(0.0F);
            tl[e] = ok ? Alo[static_cast<std::size_t>(gr) * lda + gk + e]
                       : __float2half(0.0F);
          }
          vh = *reinterpret_cast<const uint4*>(th);
          vl = *reinterpret_cast<const uint4*>(tl);
        }
      }
      *reinterpret_cast<uint4*>(&Ah[row * (kWBK + kPad) + seg * 8]) = vh;
      *reinterpret_cast<uint4*>(&Al[row * (kWBK + kPad) + seg * 8]) = vl;
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int idx = tid + n * 256;
      const int j = idx >> 6;
      const int cc = idx & 63;
      const int gc = col0 + cc;
      const int gk = k0 + j;
      __half h = __float2half(0.0F);
      if (gc < cols && gk < kdim) {
        h = B[static_cast<std::size_t>(gk) * ldb + gc];
      }
      Bs[cc * (kWBK + kPad) + j] = h;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kWBK; ks += 16) {
      const v16h ah =
          LoadFrag(&Ah[(r * 16 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h al =
          LoadFrag(&Al[(r * 16 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b0 =
          LoadFrag(&Bs[(c * 32 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b1 =
          LoadFrag(&Bs[(c * 32 + 16 + sub) * (kWBK + kPad) + ks], half_id);
      ah0 = Wmma(ah, b0, ah0);
      ah1 = Wmma(ah, b1, ah1);
      al0 = Wmma(al, b0, al0);
      al1 = Wmma(al, b1, al1);
    }
    __syncthreads();
  }
  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 32 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows) {
      if (ocol < cols) {
        float* dst = &C[static_cast<std::size_t>(orow) * ldc + ocol];
        *dst = ah0[i] + al0[i];
      }
      if (ocol + 16 < cols) {
        float* dst = &C[static_cast<std::size_t>(orow) * ldc + ocol + 16];
        *dst = ah1[i] + al1[i];
      }
    }
  }
}

// Wide (64x64) variant of the batched per-head GEMM used by the absorbed MLA
// projections (q absorption and the value projection). Same warp layout as
// attn_gemm_wide_kernel: two 16x16 column tiles per warp sharing one A
// fragment, plus the per-head blockIdx.z offsets.
template <bool kTransposeB>
__global__ __launch_bounds__(256, 2) void attn_gemm_batched_wide_kernel(
    const __half* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, float* __restrict__ C,
    int ldc, int strideC, int rows, int cols, int kdim, float scale) {
  __shared__ __half As[kWBM * (kWBK + kPad)];
  __shared__ __half Bs[kWBN * (kWBK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * kWBM;
  const int col0 = blockIdx.x * kWBN;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  A += static_cast<std::size_t>(blockIdx.z) * strideA;
  B += static_cast<std::size_t>(blockIdx.z) * strideB;
  C += static_cast<std::size_t>(blockIdx.z) * strideC;

  const int r = warp >> 1;
  const int c = warp & 1;
  v8f acc0{};
  v8f acc1{};
  for (int k0 = 0; k0 < kdim; k0 += kWBK) {
    {
      const int idx = tid;
      const int row = idx >> 2;
      const int seg = idx & 3;
      const int gr = row0 + row;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              A + static_cast<std::size_t>(gr) * lda + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? A[static_cast<std::size_t>(gr) * lda + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&As[row * (kWBK + kPad) + seg * 8]) = v;
    }
    if constexpr (!kTransposeB) {
      const int idx = tid;
      const int col = idx >> 2;
      const int seg = idx & 3;
      const int gc = col0 + col;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gc < cols) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              B + static_cast<std::size_t>(gc) * ldb + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? B[static_cast<std::size_t>(gc) * ldb + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&Bs[col * (kWBK + kPad) + seg * 8]) = v;
    } else {
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const int idx = tid + n * 256;
        const int j = idx >> 6;
        const int cc = idx & 63;
        const int gc = col0 + cc;
        const int gk = k0 + j;
        __half h = __float2half(0.0F);
        if (gc < cols && gk < kdim) {
          h = B[static_cast<std::size_t>(gk) * ldb + gc];
        }
        Bs[cc * (kWBK + kPad) + j] = h;
      }
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < kWBK; ks += 16) {
      const v16h a =
          LoadFrag(&As[(r * 16 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b0 =
          LoadFrag(&Bs[(c * 32 + sub) * (kWBK + kPad) + ks], half_id);
      const v16h b1 =
          LoadFrag(&Bs[(c * 32 + 16 + sub) * (kWBK + kPad) + ks], half_id);
      acc0 = Wmma(a, b0, acc0);
      acc1 = Wmma(a, b1, acc1);
    }
    __syncthreads();
  }
  const int orow0 = row0 + r * 16;
  const int ocol = col0 + c * 32 + sub;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int orow = orow0 + hy4_isa::wmma_row(half_id, i);
    if (orow < rows) {
      if (ocol < cols) {
        C[static_cast<std::size_t>(orow) * ldc + ocol] = acc0[i] * scale;
      }
      if (ocol + 16 < cols) {
        C[static_cast<std::size_t>(orow) * ldc + ocol + 16] = acc1[i] * scale;
      }
    }
  }
}


// 128x128 variant of the batched per-head GEMM.  With K = 192 (the absorbed
// MLA projections) the 64x64 tile is bandwidth-bound at ~7 TFLOPS; doubling
// both tile edges raises the arithmetic intensity to ~64 FLOP/B.  Eight
// warps each own a 32x64 quadrant (2x4 WMMA tiles).
__global__ __launch_bounds__(256) void attn_gemm_batched_big_kernel(
    const float* __restrict__ A, int lda, int strideA,
    const __half* __restrict__ B, int ldb, int strideB, float* __restrict__ C,
    int ldc, int strideC, int rows, int cols, int kdim, float scale) {
  constexpr int BK = 32;
  __shared__ __half As[128 * (BK + kPad)];
  __shared__ __half Bs[128 * (BK + kPad)];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int row0 = blockIdx.y * 128;
  const int col0 = blockIdx.x * 128;
  const int sub = lane & 15;
  const int half_id = lane >> 4;
  A += static_cast<std::size_t>(blockIdx.z) * strideA;
  B += static_cast<std::size_t>(blockIdx.z) * strideB;
  C += static_cast<std::size_t>(blockIdx.z) * strideC;
  const int rg = warp >> 1;
  const int cg = warp & 1;
  v8f acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  for (int k0 = 0; k0 < kdim; k0 += BK) {
    for (int gi = tid; gi < 128 * 4; gi += 256) {
      const int row = gi >> 2;
      const int seg = gi & 3;
      const int gr = row0 + row;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < rows) {
        if (gk + 8 <= kdim) {
          // Stage straight from F32: one less full pass over the activation.
          const float4 a =
              *reinterpret_cast<const float4*>(A + static_cast<std::size_t>(gr) * lda + gk);
          const float4 b = *reinterpret_cast<const float4*>(
              A + static_cast<std::size_t>(gr) * lda + gk + 4);
          const __half2 h[4] = {__floats2half2_rn(a.x, a.y),
                                __floats2half2_rn(a.z, a.w),
                                __floats2half2_rn(b.x, b.y),
                                __floats2half2_rn(b.z, b.w)};
          __builtin_memcpy(&v, h, sizeof(h));
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? __float2half(A[static_cast<std::size_t>(gr) * lda + gk + e])
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&As[row * (BK + kPad) + seg * 8]) = v;
    }
    for (int gi = tid; gi < 128 * 4; gi += 256) {
      const int col = gi >> 2;
      const int seg = gi & 3;
      const int gc = col0 + col;
      const int gk = k0 + seg * 8;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gc < cols) {
        if (gk + 8 <= kdim) {
          v = *reinterpret_cast<const uint4*>(
              B + static_cast<std::size_t>(gc) * ldb + gk);
        } else {
          __half tmp[8];
          for (int e = 0; e < 8; ++e) {
            tmp[e] = (gk + e < kdim)
                         ? B[static_cast<std::size_t>(gc) * ldb + gk + e]
                         : __float2half(0.0F);
          }
          v = *reinterpret_cast<const uint4*>(tmp);
        }
      }
      *reinterpret_cast<uint4*>(&Bs[col * (BK + kPad) + seg * 8]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < BK; ks += 16) {
      const v16h a0 =
          LoadFrag(&As[(rg * 32 + sub) * (BK + kPad) + ks], half_id);
      const v16h a1 =
          LoadFrag(&As[(rg * 32 + 16 + sub) * (BK + kPad) + ks], half_id);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        asm volatile("" ::: "memory");
        const v16h b =
            LoadFrag(&Bs[(cg * 64 + j * 16 + sub) * (BK + kPad) + ks], half_id);
        acc[0][j] = Wmma(a0, b, acc[0][j]);
        acc[1][j] = Wmma(a1, b, acc[1][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int orow0 = row0 + rg * 32 + i * 16;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int ocol = col0 + cg * 64 + j * 16 + sub;
      if (ocol >= cols) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int orow = orow0 + hy4_isa::wmma_row(half_id, e);
        if (orow < rows) {
          C[static_cast<std::size_t>(orow) * ldc + ocol] = acc[i][j][e] * scale;
        }
      }
    }
  }
}


}  // namespace

extern "C" int hy4_attn_gemm_scores(const void* a, int lda, const void* b,
                                    int ldb, float* c, int ldc, int rows,
                                    int ncols, int kdim, float scale, int add,
                                    hipStream_t stream) {
  if (a == nullptr || b == nullptr || c == nullptr || rows <= 0 || ncols <= 0 ||
      kdim <= 0) {
    return 0;
  }
  if (WideEnabled()) {
    const dim3 grid((ncols + kWBN - 1) / kWBN, (rows + kWBM - 1) / kWBM, 1);
    attn_gemm_wide_kernel<false><<<grid, 256, 0, stream>>>(
        static_cast<const __half*>(a), lda, static_cast<const __half*>(b), ldb,
        c, ldc, rows, ncols, kdim, scale, add);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const dim3 grid((ncols + kBN - 1) / kBN, (rows + kBM - 1) / kBM, 1);
  attn_gemm_kernel<false><<<grid, 256, 0, stream>>>(
      static_cast<const __half*>(a), lda, static_cast<const __half*>(b), ldb, c,
      ldc, rows, ncols, kdim, scale, add);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_attn_gemm_value(const void* a, int lda, const void* v,
                                   int ldv, float* out, int ldout, int rows,
                                   int ncols, int kdim, hipStream_t stream,
                                   bool add = false) {
  if (a == nullptr || v == nullptr || out == nullptr || rows <= 0 ||
      ncols <= 0 || kdim <= 0) {
    return 0;
  }
  if (WideEnabled()) {
    const dim3 grid((ncols + kWBN - 1) / kWBN, (rows + kWBM - 1) / kWBM, 1);
    attn_gemm_wide_kernel<true><<<grid, 256, 0, stream>>>(
        static_cast<const __half*>(a), lda, static_cast<const __half*>(v), ldv,
        out, ldout, rows, ncols, kdim, 1.0F, add ? 1 : 0);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const dim3 grid((ncols + kBN - 1) / kBN, (rows + kBM - 1) / kBM, 1);
  attn_gemm_kernel<true><<<grid, 256, 0, stream>>>(
      static_cast<const __half*>(a), lda, static_cast<const __half*>(v), ldv,
      out, ldout, rows, ncols, kdim, 1.0F, add ? 1 : 0);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_attn_gemm_value_dual(
    const void* a_hi, const void* a_lo, int lda, const void* v, int ldv,
    float* out, int ldout, int rows, int ncols, int kdim,
    hipStream_t stream) {
  if (a_hi == nullptr || a_lo == nullptr || v == nullptr || out == nullptr ||
      rows <= 0 || ncols <= 0 || kdim <= 0) {
    return 0;
  }
  if (WideEnabled() && std::getenv("HY4_ATTN_WIDE_VALUE") != nullptr) {
    const dim3 grid((ncols + kWBN - 1) / kWBN, (rows + kWBM - 1) / kWBM, 1);
    attn_gemm_value_dual_wide_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __half*>(a_hi), static_cast<const __half*>(a_lo),
        lda, static_cast<const __half*>(v), ldv, out, ldout, rows, ncols,
        kdim);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const dim3 grid((ncols + kBN - 1) / kBN, (rows + kBM - 1) / kBM, 1);
  attn_gemm_value_dual_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const __half*>(a_hi), static_cast<const __half*>(a_lo), lda,
      static_cast<const __half*>(v), ldv, out, ldout, rows, ncols, kdim);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// Small F32 projections (hyper-connection mixes, router) were reading the
// activation row once per output row: rows are tiny but the row is 12k wide.
// Run them as a normal GEMM with a one-off f16 conversion instead.
extern "C" int hy4_attn_gemm_f32(const float* x, const float* w, float* out,
                                 std::uint32_t tokens, std::uint32_t rows,
                                 std::uint32_t cols, bool fast,
                                 hipStream_t stream) {
  if (x == nullptr || w == nullptr || out == nullptr || tokens == 0 ||
      rows == 0 || cols == 0 || cols % 8 != 0) {
    return 0;
  }
  if (!Ensure(&g_q_h, &g_q_cap,
              static_cast<std::size_t>(tokens) * cols * sizeof(__half)) ||
      !Ensure(&g_kv_h, &g_kv_cap,
              static_cast<std::size_t>(rows) * cols * sizeof(__half))) {
    return 0;
  }
  if (fast) {
    // Router-sized shapes: a single f16 pass is enough to rank experts and
    // avoids the three-pass f32 emulation, which dominated prefill here.
    auto* xhf = static_cast<__half*>(g_q_h);
    auto* whf = static_cast<__half*>(g_kv_h);
    f32_to_f16_kernel<<<static_cast<unsigned>((rows * cols / 8 + 255) / 256),
                        256, 0, stream>>>(w, static_cast<int>(cols), whf,
                                          static_cast<int>(rows),
                                          static_cast<int>(cols));
    f32_to_f16_kernel<<<static_cast<unsigned>((tokens * cols / 8 + 255) / 256),
                        256, 0, stream>>>(x, static_cast<int>(cols), xhf,
                                          static_cast<int>(tokens),
                                          static_cast<int>(cols));
    return hy4_attn_gemm_scores(xhf, static_cast<int>(cols), whf,
                                static_cast<int>(cols), out,
                                static_cast<int>(rows), static_cast<int>(tokens),
                                static_cast<int>(rows), static_cast<int>(cols),
                                1.0F, 0, stream);
  }
  if (!Ensure(&g_f32_xlo, &g_f32_xlo_cap,
              static_cast<std::size_t>(tokens) * cols * sizeof(__half)) ||
      !Ensure(&g_f32_wlo, &g_f32_wlo_cap,
              static_cast<std::size_t>(rows) * cols * sizeof(__half))) {
    return 0;
  }
  auto* xh = static_cast<__half*>(g_q_h);
  auto* xl = static_cast<__half*>(g_f32_xlo);
  auto* wh = static_cast<__half*>(g_kv_h);
  auto* wl = static_cast<__half*>(g_f32_wlo);
  f32_to_f16_pair_kernel<<<static_cast<unsigned>((rows * cols / 8 + 255) / 256), 256, 0,
                           stream>>>(w, static_cast<int>(cols), wh, wl,
                                     static_cast<int>(rows),
                                     static_cast<int>(cols));
  f32_to_f16_pair_kernel<<<static_cast<unsigned>((tokens * cols / 8 + 255) / 256), 256,
                           0, stream>>>(
      x, static_cast<int>(cols), xh, xl, static_cast<int>(tokens),
      static_cast<int>(cols));
  // hi*hi + hi*lo + lo*hi keeps the f32 product accuracy the scalar kernel had.
  if (!hy4_attn_gemm_scores(xh, static_cast<int>(cols), wh,
                            static_cast<int>(cols), out,
                            static_cast<int>(rows), static_cast<int>(tokens),
                            static_cast<int>(rows), static_cast<int>(cols),
                            1.0F, 0, stream) ||
      !hy4_attn_gemm_scores(xh, static_cast<int>(cols), wl,
                            static_cast<int>(cols), out,
                            static_cast<int>(rows), static_cast<int>(tokens),
                            static_cast<int>(rows), static_cast<int>(cols),
                            1.0F, 1, stream) ||
      !hy4_attn_gemm_scores(xl, static_cast<int>(cols), wh,
                            static_cast<int>(cols), out,
                            static_cast<int>(rows), static_cast<int>(tokens),
                            static_cast<int>(rows), static_cast<int>(cols),
                            1.0F, 1, stream)) {
    return 0;
  }
  return 1;
}

// Batched attention whose per-token key set is given by a dense byte mask
// (indexer layers past the top-k window). The mask is applied after the
// score GEMM, so scores beyond a token's selected cells never contribute.
extern "C" int hy4_attn_prefill_masked(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n, std::uint32_t q_pos0,
    const std::uint32_t* key_mask, std::uint32_t heads,
    std::uint32_t kv_width, std::uint32_t v_width, float scale, float* scores,
    float* out, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || out == nullptr || scores == nullptr ||
      sinks == nullptr || key_mask == nullptr || n_tokens == 0 || n == 0 ||
      heads == 0 || kv_width < v_width) {
    return 0;
  }
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * heads;
  const std::uint32_t pl = (n + 7) & ~7U;
  if (!Ensure(&g_q_h, &g_q_cap, rows * kv_width * sizeof(__half)) ||
      !Ensure(&g_kv_h, &g_kv_cap,
              static_cast<std::size_t>(n) * kv_width * sizeof(__half)) ||
      !Ensure(&g_p_h, &g_p_cap,
              static_cast<std::size_t>(rows) * pl * sizeof(__half)) ||
      !Ensure(&g_p_lo, &g_p_lo_cap,
              static_cast<std::size_t>(rows) * pl * sizeof(__half))) {
    return 0;
  }
  auto* qh = static_cast<__half*>(g_q_h);
  auto* kvh = static_cast<__half*>(g_kv_h);
  auto* ph = static_cast<__half*>(g_p_h);
  auto* plo = static_cast<__half*>(g_p_lo);
  const __half* cache = static_cast<const __half*>(k_cache);
  f32_to_f16_kernel<<<static_cast<unsigned>((rows * kv_width / 8 + 255) / 256), 256,
                      0, stream>>>(q, static_cast<int>(kv_width), qh,
                                   static_cast<int>(rows),
                                   static_cast<int>(kv_width));
  gather_kv_kernel<<<static_cast<unsigned>((n * kv_width + 255) / 256), 256, 0,
                     stream>>>(cache, nullptr, n, kv_width, 0, 0, kvh);
  // The indexer never selects future cells, so the mask is causal and the
  // score/value products only need each query block's prefix.  This halves
  // the dense masked pass, which dominates prefill from ~4K tokens on.
  auto block_end = [&](std::uint32_t q0, std::uint32_t qt) {
    const std::uint32_t last = q_pos0 + q0 + qt;
    return last < n ? last : n;
  };
  for (std::uint32_t q0 = 0; q0 < n_tokens; q0 += kQueryBlock) {
    const std::uint32_t qt = std::min(kQueryBlock, n_tokens - q0);
    const std::uint32_t end = block_end(q0, qt);
    if (end == 0) continue;
    const std::size_t qrow = static_cast<std::size_t>(q0) * heads;
    if (!hy4_attn_gemm_scores(
            qh + qrow * kv_width, static_cast<int>(kv_width), kvh,
            static_cast<int>(kv_width), scores + qrow * n, static_cast<int>(n),
            static_cast<int>(qt) * heads, static_cast<int>(end),
            static_cast<int>(kv_width), scale, 0, stream)) {
      return 0;
    }
  }
  const dim3 sgrid(n_tokens, heads, 1);
  softmax_to_half_kernel<<<sgrid, 256, 0, stream>>>(
      scores, sinks, nullptr, heads, n, q_pos0, 0, 0, 1, 0, key_mask, ph, plo,
      pl, 0);
  for (std::uint32_t q0 = 0; q0 < n_tokens; q0 += kQueryBlock) {
    const std::uint32_t qt = std::min(kQueryBlock, n_tokens - q0);
    const std::uint32_t end = block_end(q0, qt);
    if (end == 0) continue;
    const std::size_t qrow = static_cast<std::size_t>(q0) * heads;
    if (!hy4_attn_gemm_value_dual(
            ph + qrow * pl, plo + qrow * pl, static_cast<int>(pl), kvh,
            static_cast<int>(kv_width), out + qrow * v_width,
            static_cast<int>(v_width), static_cast<int>(qt) * heads,
            static_cast<int>(v_width), static_cast<int>(end), stream)) {
      return 0;
    }
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_attn_proj_gemm(const float* x, const void* w_q8, float* out,
                                  std::uint32_t n_tokens, std::uint32_t heads,
                                  std::uint32_t cols, std::uint32_t kdim,
                                  std::uint32_t out_stride,
                                  hipStream_t stream) {
  if (x == nullptr || w_q8 == nullptr || out == nullptr || n_tokens == 0 ||
      heads == 0 || cols == 0 || kdim == 0 || kdim % 32 != 0) {
    return 0;
  }
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * heads;
  const std::size_t wvals = static_cast<std::size_t>(heads) * cols * kdim;
  if (!Ensure(&g_q_h, &g_q_cap, rows * kdim * sizeof(__half))) {
    return 0;
  }
  auto* xh = static_cast<__half*>(g_q_h);
  __half* wh = ProjWeightsF16(w_q8, wvals, stream);
  if (wh == nullptr) {
    return 0;
  }
  if (WideEnabled() && cols >= 256 && n_tokens >= 256) {
    const dim3 grid((cols + 127) / 128, (n_tokens + 127) / 128, heads);
    attn_gemm_batched_big_kernel<<<grid, 256, 0, stream>>>(
        x, static_cast<int>(heads * kdim), static_cast<int>(kdim), wh,
        static_cast<int>(kdim), static_cast<int>(cols * kdim), out,
        static_cast<int>(heads * out_stride), static_cast<int>(out_stride),
        static_cast<int>(n_tokens), static_cast<int>(cols),
        static_cast<int>(kdim), 1.0F);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  f32_to_f16_kernel<<<static_cast<unsigned>((rows * kdim / 8 + 255) / 256), 256, 0,
                      stream>>>(x, static_cast<int>(kdim), xh,
                                static_cast<int>(rows), static_cast<int>(kdim));
  if (WideEnabled()) {
    const dim3 grid((cols + kWBN - 1) / kWBN, (n_tokens + kWBM - 1) / kWBM,
                    heads);
    attn_gemm_batched_wide_kernel<false><<<grid, 256, 0, stream>>>(
        xh, static_cast<int>(heads * kdim), static_cast<int>(kdim), wh,
        static_cast<int>(kdim), static_cast<int>(cols * kdim), out,
        static_cast<int>(heads * out_stride), static_cast<int>(out_stride),
        static_cast<int>(n_tokens), static_cast<int>(cols),
        static_cast<int>(kdim), 1.0F);
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const dim3 grid((cols + kBN - 1) / kBN, (n_tokens + kBM - 1) / kBM, heads);
  attn_gemm_batched_kernel<false><<<grid, 256, 0, stream>>>(
      xh, static_cast<int>(heads * kdim), static_cast<int>(kdim), wh,
      static_cast<int>(kdim), static_cast<int>(cols * kdim), out,
      static_cast<int>(heads * out_stride), static_cast<int>(out_stride),
      static_cast<int>(n_tokens), static_cast<int>(cols), static_cast<int>(kdim),
      1.0F);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

// hy4_attn_proj_gemm's products through the tiled batched projection
// (hy4_proj_batched_gemm): the same F16 operands and the same K order, in a
// kernel that issues eight WMMA per pair of fragment loads and stages the
// F32 activations itself. `out` is F32, or F16 with `out_half`.
extern "C" int hy4_attn_proj_gemm_tiled(const float* x, const void* w_q8,
                                        void* out, std::uint32_t n_tokens,
                                        std::uint32_t heads,
                                        std::uint32_t cols,
                                        std::uint32_t kdim,
                                        std::uint32_t out_stride,
                                        int out_half, hipStream_t stream) {
  if (x == nullptr || w_q8 == nullptr || out == nullptr || n_tokens == 0 ||
      heads == 0 || cols == 0 || kdim == 0 || kdim % 32 != 0 ||
      out_stride < cols) {
    return 0;
  }
  __half* wh = ProjWeightsF16(
      w_q8, static_cast<std::size_t>(heads) * cols * kdim, stream);
  if (wh == nullptr) {
    return 0;
  }
  return hy4_proj_batched_gemm(x, wh, out, n_tokens, heads, cols, kdim,
                               out_stride, out_half, stream);
}

extern "C" int hy4_absorb_q_packed_pos0_f16_tiled(
    const float* q_packed, const void* wk_b_q8, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t nope, std::uint32_t kv_width,
    std::uint32_t rot, std::uint32_t rope_pos0, float rope_theta,
    void* out_f16, void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (q_packed == nullptr || wk_b_q8 == nullptr || out_f16 == nullptr ||
      n_tokens < 64u || heads == 0u || nope == 0u || nope % 32u != 0u ||
      kv_width == 0u || rot != 64u) {
    return 0;
  }
  __half* wh = ProjWeightsF16(
      wk_b_q8, static_cast<std::size_t>(heads) * kv_width * nope, stream);
  if (wh == nullptr) {
    return 0;
  }
  return hy4_proj_batched_gemm_packed_rope_f16(
      q_packed, wh, out_f16, n_tokens, heads, kv_width, nope, rot, rope_pos0,
      rope_theta, stream);
}

extern "C" int hy4_apply_wv_f16_in_half(const void* attn_f16,
                                        const void* wv_b_q8,
                                        std::uint32_t n_tokens,
                                        std::uint32_t heads,
                                        std::uint32_t kv_width,
                                        std::uint32_t v_head_dim, void* out_f16,
                                        void* stream_ptr) {
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (attn_f16 == nullptr || wv_b_q8 == nullptr || out_f16 == nullptr ||
      n_tokens < 128u || heads == 0u || kv_width == 0u ||
      kv_width % 64u != 0u || v_head_dim == 0u || v_head_dim % 256u != 0u) {
    return 0;
  }
  __half* wh = ProjWeightsF16(
      wv_b_q8, static_cast<std::size_t>(heads) * v_head_dim * kv_width, stream);
  if (wh == nullptr) {
    return 0;
  }
  return hy4_proj_batched_gemm_in_half(attn_f16, wh, out_f16, n_tokens, heads,
                                       v_head_dim, kv_width, v_head_dim,
                                       stream);
}

extern "C" int hy4_attn_prefill_gemm(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t ring_capacity, std::uint32_t window,
    const std::int32_t* cells, float scale, float* scores,
    const float* /*scalar_q_unused*/, float* out, hipStream_t stream) {
  if (q == nullptr || k_cache == nullptr || out == nullptr ||
      scores == nullptr || sinks == nullptr || n_tokens == 0 || n == 0 ||
      heads == 0 || kv_width < v_width) {
    return 0;
  }
  const std::size_t rows = static_cast<std::size_t>(n_tokens) * heads;
  const std::uint32_t pl = (n + 7) & ~7U;  // padded row stride, 16B aligned
  if (!Ensure(&g_q_h, &g_q_cap, rows * kv_width * sizeof(__half)) ||

      !Ensure(&g_kv_h, &g_kv_cap, static_cast<std::size_t>(n) * kv_width *
                                      sizeof(__half)) ||
      !Ensure(&g_p_h, &g_p_cap,
              static_cast<std::size_t>(rows) * pl * sizeof(__half)) ||
      !Ensure(&g_p_lo, &g_p_lo_cap,
              static_cast<std::size_t>(rows) * pl * sizeof(__half))) {
    return 0;
  }
  auto* qh = static_cast<__half*>(g_q_h);
  (void)g_q_lo;
  auto* kvh = static_cast<__half*>(g_kv_h);
  auto* ph = static_cast<__half*>(g_p_h);
  auto* plo = static_cast<__half*>(g_p_lo);
  const __half* cache = static_cast<const __half*>(k_cache);

  f32_to_f16_kernel<<<static_cast<unsigned>((rows * kv_width / 8 + 255) / 256), 256,
                      0, stream>>>(q, static_cast<int>(kv_width), qh,
                                   static_cast<int>(rows),
                                   static_cast<int>(kv_width));
  gather_kv_kernel<<<static_cast<unsigned>((n * kv_width + 255) / 256), 256, 0,
                     stream>>>(cache, cells, n, kv_width, ring_capacity,
                               cache_start, kvh);
  // A dense causal layer only needs the lower triangle. Compute it in
  // 64-token query blocks, each against keys up to that block's last query.
  // The softmax still walks the full n columns and masks the untouched
  // upper part, so the result is identical to the old full pass while the
  // score and value matrix products do roughly half the work at 512 tokens.
  const bool causal_split =
      cells == nullptr && q_pos0 >= cache_start &&
      std::getenv("HY4_NO_CAUSAL_SPLIT") == nullptr;
  // Key span read for one query block: the causal upper bound and, on
  // sliding-window layers, the window lower bound.  softmax_to_half_kernel
  // writes exactly this span.
  auto block_bounds = [&](std::uint32_t q0, std::uint32_t qt,
                          std::uint32_t* lo, std::uint32_t* end) {
    const std::uint32_t block_last = q_pos0 + q0 + qt;
    *end = block_last > cache_start ? std::min(n, block_last - cache_start) : 0;
    std::uint32_t first = 0;
    if (window != 0) {
      const std::uint32_t q_first = q_pos0 + q0;
      const std::uint32_t lower =
          q_first + 1 > window ? q_first + 1 - window : 0;
      first = lower > cache_start ? lower - cache_start : 0;
    }
    *lo = std::min(first, *end);
  };
  if (causal_split) {
    for (std::uint32_t q0 = 0; q0 < n_tokens; q0 += kQueryBlock) {
      const std::uint32_t qt = std::min(kQueryBlock, n_tokens - q0);
      std::uint32_t lo = 0;
      std::uint32_t end = 0;
      block_bounds(q0, qt, &lo, &end);
      if (end <= lo) continue;
      const std::size_t qrow = static_cast<std::size_t>(q0) * heads;
      if (!hy4_attn_gemm_scores(
              qh + qrow * kv_width, static_cast<int>(kv_width),
              kvh + static_cast<std::size_t>(lo) * kv_width,
              static_cast<int>(kv_width), scores + qrow * n + lo,
              static_cast<int>(n), static_cast<int>(qt) * heads,
              static_cast<int>(end - lo), static_cast<int>(kv_width), scale, 0,
              stream)) {
        return 0;
      }
    }
  } else if (!hy4_attn_gemm_scores(
                 qh, static_cast<int>(kv_width), kvh,
                 static_cast<int>(kv_width), scores, static_cast<int>(n),
                 static_cast<int>(rows), static_cast<int>(n),
                 static_cast<int>(kv_width), scale, 0, stream)) {
    return 0;
  }
  const dim3 sgrid(n_tokens, heads, 1);
  softmax_to_half_kernel<<<sgrid, 256, 0, stream>>>(
      scores, sinks, cells, heads, n, q_pos0, cache_start, ring_capacity,
      cells == nullptr ? 1U : 0U, 0, nullptr, ph, plo, pl, window);
  // Probabilities are split hi+lo so the value product matches the f32
  // reference: a single f16 P costs ~1e-3 relative per layer.
  if (causal_split) {
    for (std::uint32_t q0 = 0; q0 < n_tokens; q0 += kQueryBlock) {
      const std::uint32_t qt = std::min(kQueryBlock, n_tokens - q0);
      std::uint32_t lo = 0;
      std::uint32_t end = 0;
      block_bounds(q0, qt, &lo, &end);
      if (end <= lo) continue;
      const std::size_t qrow = static_cast<std::size_t>(q0) * heads;
      if (!hy4_attn_gemm_value_dual(
              ph + qrow * pl + lo, plo + qrow * pl + lo,
              static_cast<int>(pl),
              kvh + static_cast<std::size_t>(lo) * kv_width,
              static_cast<int>(kv_width), out + qrow * v_width,
              static_cast<int>(v_width), static_cast<int>(qt) * heads,
              static_cast<int>(v_width), static_cast<int>(end - lo), stream)) {
        return 0;
      }
    }
  } else if (!hy4_attn_gemm_value_dual(
                 ph, plo, static_cast<int>(pl), kvh,
                 static_cast<int>(kv_width), out, static_cast<int>(v_width),
                 static_cast<int>(rows), static_cast<int>(v_width),
                 static_cast<int>(n), stream)) {
    return 0;
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
