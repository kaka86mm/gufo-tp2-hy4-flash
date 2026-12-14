#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr std::uint32_t kNpuGroup = 1024u;
constexpr std::uint32_t kNpuKc = 512u;
constexpr std::uint32_t kNpuKb = 64u;
constexpr std::uint32_t kNpuBand = 512u;
constexpr std::uint32_t kNpuCoreRows = 128u;
constexpr std::uint32_t kNpuSubs = kNpuCoreRows / 32u;  // 4
constexpr std::uint32_t kNpuSubBytes = 2304u;
constexpr std::uint32_t kNpuTileBytes = 9216u;

struct __attribute__((packed)) Q8_0Blk {
  std::uint16_t d_bits;
  std::int8_t qs[32];
};
static_assert(sizeof(Q8_0Blk) == 34, "unexpected Q8_0 block size");

// Encodes 8 floats into a 9-byte bfp16ebs8 block matching host_ops.cpp.
__device__ __forceinline__ void EncodeBfp16Block8(const float (&v)[8],
                                                  std::uint8_t* out) {
  int e = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t u = __float_as_uint(v[i]);
    const int ex = static_cast<int>((u >> 23) & 0xffu);
    if (ex > e) e = ex;
  }
  out[0] = static_cast<std::uint8_t>(e);
  if (e < 6) {
#pragma unroll
    for (int i = 1; i <= 8; ++i) {
      out[i] = 0;
    }
    return;
  }
  const float inv = __uint_as_float(static_cast<std::uint32_t>(260 - e) << 23);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float t = rintf(v[i] * inv);
    if (t > 127.0f) t = 127.0f;
    if (t < -128.0f) t = -128.0f;
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(t));
  }
}

__global__ __launch_bounds__(256) void hy4_npu_encode_q8_weights_kernel(
    const Q8_0Blk* __restrict__ w, std::uint8_t* __restrict__ arena_dst,
    std::uint32_t n, std::uint32_t k, std::uint32_t groups,
    std::uint32_t kb_cnt) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lr = t % kb_cnt;
  const std::uint32_t cg = t / kb_cnt;
  const std::uint32_t col = cg / groups;
  const std::uint32_t g = cg % groups;
  const std::uint32_t lc = g * 8u + col;
  const std::uint32_t blocks_per_row = k / 32u;
  const bool all_pad_tile = (lc * 128u >= n) || (lr * kNpuKb >= k);

  __shared__ __align__(16) std::uint8_t tile_lds[kNpuTileBytes];

  if (all_pad_tile) {
    uint4* dst4 = reinterpret_cast<uint4*>(
        arena_dst + static_cast<std::size_t>(t) * kNpuTileBytes);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (std::uint32_t i = tid; i < kNpuTileBytes / 16u; i += 256u) {
      dst4[i] = zero;
    }
    return;
  }

#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    const std::uint32_t gi = static_cast<std::uint32_t>(pass) * 256u + tid;
    const std::uint32_t sb = gi >> 7;
    const std::uint32_t br = (gi >> 4) & 7u;
    const std::uint32_t b = (gi >> 3) & 1u;
    const std::uint32_t cc = gi & 7u;
    const std::uint32_t nn = lc * 128u + sb * 16u + b * 8u + cc;
    const std::uint32_t k0 = lr * kNpuKb + br * 8u;
    std::uint8_t* dst = tile_lds + gi * 9u;
    if (nn >= n || k0 >= k) {
#pragma unroll
      for (int i = 0; i < 9; ++i) dst[i] = 0;
    } else {
      const Q8_0Blk& blk =
          w[static_cast<std::size_t>(nn) * blocks_per_row + (k0 >> 5)];
      const __half d_h = *reinterpret_cast<const __half*>(&blk.d_bits);
      const float scale = __half2float(d_h);
      const std::uint32_t q_off = k0 & 31u;
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const std::uint32_t kk = k0 + static_cast<std::uint32_t>(i);
        v[i] = (kk < k) ? (scale * static_cast<float>(blk.qs[q_off + i]))
                        : 0.0f;
      }
      EncodeBfp16Block8(v, dst);
    }
  }
  __syncthreads();

  uint4* dst4 = reinterpret_cast<uint4*>(
      arena_dst + static_cast<std::size_t>(t) * kNpuTileBytes);
  const uint4* src4 = reinterpret_cast<const uint4*>(tile_lds);
  for (std::uint32_t i = tid; i < kNpuTileBytes / 16u; i += 256u) {
    dst4[i] = src4[i];
  }
}

__global__ __launch_bounds__(256) void hy4_npu_pack_a_f16_kernel(
    const __half* __restrict__ x_f16, std::uint8_t* __restrict__ a_dst,
    std::uint32_t rows, std::uint32_t k, std::uint32_t bands, std::uint32_t kc,
    bool aligned16) {
  const std::uint32_t s_idx = blockIdx.x;
  const std::uint32_t sub = s_idx & 3u;
  const std::uint32_t kb = (s_idx >> 2) & 7u;
  const std::uint32_t rem = s_idx >> 5;
  const std::uint32_t q = rem % kc;
  const std::uint32_t rem2 = rem / kc;
  const std::uint32_t b = rem2 % bands;
  const std::uint32_t r = rem2 / bands;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t rs = tid >> 3;
  const std::uint32_t bk = tid & 7u;

  const std::uint32_t row = b * kNpuBand + r * kNpuCoreRows + sub * 32u + rs;
  const std::uint32_t k0 = q * kNpuKc + kb * kNpuKb + bk * 8u;

  const std::uint32_t rp = rs >> 4;
  const std::uint32_t half = (rs >> 3) & 1u;
  const std::uint32_t rr = rs & 7u;
  const std::uint32_t lds_off = (rp * 16u + bk * 2u + half) * 72u + rr * 9u;

  __shared__ __align__(16) std::uint8_t sub_lds[kNpuSubBytes];
  std::uint8_t* out = sub_lds + lds_off;

  if (row >= rows || k0 >= k) {
#pragma unroll
    for (int i = 0; i < 9; ++i) out[i] = 0;
  } else if (k0 + 8u <= k) {
    const __half* row_ptr = x_f16 + static_cast<std::size_t>(row) * k + k0;
    float v[8];
    if (aligned16) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr);
      const __half* h = reinterpret_cast<const __half*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __half2float(h[i]);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = __half2float(row_ptr[i]);
    }
    EncodeBfp16Block8(v, out);
  } else {
    const __half* row_ptr = x_f16 + static_cast<std::size_t>(row) * k;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const std::uint32_t kk = k0 + static_cast<std::uint32_t>(i);
      v[i] = (kk < k) ? __half2float(row_ptr[kk]) : 0.0f;
    }
    EncodeBfp16Block8(v, out);
  }
  __syncthreads();

  if (tid < kNpuSubBytes / 16u) {
    uint4* dst4 = reinterpret_cast<uint4*>(
        a_dst + static_cast<std::size_t>(s_idx) * kNpuSubBytes);
    const uint4* src4 = reinterpret_cast<const uint4*>(sub_lds);
    dst4[tid] = src4[tid];
  }
}

__global__ __launch_bounds__(256) void hy4_npu_attn_gate_epilogue_f16_kernel(
    const std::uint16_t* __restrict__ c_bf16, const void* __restrict__ attn_proj,
    int proj_is_half, __half* __restrict__ out_gate_f16, std::uint32_t rows,
    std::uint32_t groups, std::uint32_t layer_v_dim) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tid_x = tid & 15u;
  const std::uint32_t tid_y = tid >> 4;
  const std::uint32_t row = blockIdx.y * 16u + tid_y;
  if (row >= rows) return;

  const std::uint32_t n_tile = blockIdx.x;
  const std::uint32_t col_in_tile = tid_x * 8u;
  const std::uint32_t col_idx = n_tile * 128u + col_in_tile;
  if (col_idx >= layer_v_dim) return;

  const std::uint32_t b = row >> 9;
  const std::uint32_t r_in_band = row & 511u;
  const std::uint32_t g = n_tile >> 3;
  const std::uint32_t col = n_tile & 7u;
  const std::size_t c_idx =
      ((((static_cast<std::size_t>(b) * 8u + col) * groups + g) * 512u +
        r_in_band) *
           128u +
       col_in_tile);

  const uint4 raw_c = *reinterpret_cast<const uint4*>(c_bf16 + c_idx);
  const std::uint16_t* bf = reinterpret_cast<const std::uint16_t*>(&raw_c);

  const std::size_t p_idx =
      static_cast<std::size_t>(row) * layer_v_dim + col_idx;
  __half out_h[8];
  if (proj_is_half) {
    const uint4 raw_p = *reinterpret_cast<const uint4*>(
        static_cast<const __half*>(attn_proj) + p_idx);
    const __half* ph = reinterpret_cast<const __half*>(&raw_p);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g_val =
          __uint_as_float(static_cast<std::uint32_t>(bf[i]) << 16);
      const float sig = 1.0f / (1.0f + expf(-g_val));
      out_h[i] = __float2half_rn(__fmul_rn(__half2float(ph[i]), sig));
    }
  } else {
    const float* pf_ptr = static_cast<const float*>(attn_proj) + p_idx;
    const float4 p0 = *reinterpret_cast<const float4*>(pf_ptr);
    const float4 p1 = *reinterpret_cast<const float4*>(pf_ptr + 4);
    const float pv[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float g_val =
          __uint_as_float(static_cast<std::uint32_t>(bf[i]) << 16);
      const float sig = 1.0f / (1.0f + expf(-g_val));
      out_h[i] = __float2half_rn(__fmul_rn(pv[i], sig));
    }
  }
  *reinterpret_cast<uint4*>(out_gate_f16 + p_idx) =
      *reinterpret_cast<const uint4*>(out_h);
}

template <bool kHasBias, bool kAlignedOut>
__global__ __launch_bounds__(256) void hy4_npu_linear_epilogue_f32_kernel(
    const std::uint16_t* __restrict__ c_bf16, const float* __restrict__ bias_f32,
    float* __restrict__ out_f32, std::uint32_t rows, std::uint32_t groups,
    std::uint32_t cols) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tid_x = tid & 15u;
  const std::uint32_t tid_y = tid >> 4;
  const std::uint32_t row = blockIdx.y * 16u + tid_y;
  if (row >= rows) return;

  const std::uint32_t n_tile = blockIdx.x;
  const std::uint32_t col_in_tile = tid_x * 8u;
  const std::uint32_t col_idx = n_tile * 128u + col_in_tile;
  if (col_idx >= cols) return;

  const std::uint32_t b = row >> 9;
  const std::uint32_t r_in_band = row & 511u;
  const std::uint32_t g = n_tile >> 3;
  const std::uint32_t col = n_tile & 7u;
  const std::size_t c_idx =
      ((((static_cast<std::size_t>(b) * 8u + col) * groups + g) * 512u +
        r_in_band) *
           128u +
       col_in_tile);

  const uint4 raw_c = *reinterpret_cast<const uint4*>(c_bf16 + c_idx);
  const std::uint16_t* bf = reinterpret_cast<const std::uint16_t*>(&raw_c);

  float v[8];
  if constexpr (kHasBias) {
    const float4 b0 = *reinterpret_cast<const float4*>(bias_f32 + col_idx);
    const float4 b1 = *reinterpret_cast<const float4*>(bias_f32 + col_idx + 4);
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float val =
          __uint_as_float(static_cast<std::uint32_t>(bf[i]) << 16);
      v[i] = __fadd_rn(val, bv[i]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = __uint_as_float(static_cast<std::uint32_t>(bf[i]) << 16);
    }
  }

  float* dst = out_f32 + static_cast<std::size_t>(row) * cols + col_idx;
  if constexpr (kAlignedOut) {
    *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] = v[i];
  }
}

__device__ __forceinline__ float NpuBf16ToFloat(std::uint16_t v) {
  return __uint_as_float(static_cast<std::uint32_t>(v) << 16);
}

/// bfpgemm `C` arena tile index for 128-column tile `n_tile` of a matrix whose
/// column groups are 1024 wide (8 tiles per group). Mirrors
/// `hy4_npu_linear_epilogue_f32_kernel` exactly.
__device__ __forceinline__ std::size_t NpuCTileIndex(
    std::uint32_t groups, std::uint32_t b, std::uint32_t r_in_band,
    std::uint32_t n_tile, std::uint32_t col_in_tile) {
  const std::uint32_t g = n_tile >> 3;
  const std::uint32_t col = n_tile & 7u;
  const std::size_t tile =
      static_cast<std::size_t>(b) * 8u + static_cast<std::size_t>(col);
  return ((tile * groups + g) * 512u + r_in_band) * 128u + col_in_tile;
}

// Stage-30 Arena-2 epilogues. Both decode the identical bfpgemm output tiling
// as `hy4_npu_linear_epilogue_f32_kernel`, with zero scratch and low VGPR
// pressure (4-wide chunks) so 256-thread blocks never spill.

/// bfpgemm `N = 2 * half_n` output -> FP16 silu(gate) * up, [rows, half_n].
__global__ __launch_bounds__(256) void hy4_npu_swiglu_epilogue_f16_kernel(
    const std::uint16_t* __restrict__ c_bf16, __half* __restrict__ out_mid_f16,
    std::uint32_t rows, std::uint32_t half_n, std::uint32_t groups) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tid_x = tid & 15u;
  const std::uint32_t tid_y = tid >> 4;
  const std::uint32_t row = blockIdx.y * 16u + tid_y;
  if (row >= rows) return;

  const std::uint32_t n_tile = blockIdx.x;
  const std::uint32_t col_in_tile = tid_x * 8u;
  const std::uint32_t col_idx = n_tile * 128u + col_in_tile;
  if (col_idx >= half_n) return;

  const std::uint32_t b = row >> 9;
  const std::uint32_t r_in_band = row & 511u;
  const std::size_t gate_base =
      NpuCTileIndex(groups, b, r_in_band, n_tile, col_in_tile);
  // `half_n` is a multiple of 128, so the 8-column span stays in one tile.
  const std::size_t up_base = NpuCTileIndex(
      groups, b, r_in_band, (half_n + col_idx) / 128u, col_in_tile);

  __half* dst = out_mid_f16 + static_cast<std::size_t>(row) * half_n + col_idx;
#pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    const std::uint32_t off = static_cast<std::uint32_t>(chunk) * 4u;
    const uint2 raw_g =
        *reinterpret_cast<const uint2*>(c_bf16 + gate_base + off);
    const uint2 raw_u =
        *reinterpret_cast<const uint2*>(c_bf16 + up_base + off);
    const std::uint16_t* bg = reinterpret_cast<const std::uint16_t*>(&raw_g);
    const std::uint16_t* bu = reinterpret_cast<const std::uint16_t*>(&raw_u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float g = NpuBf16ToFloat(bg[i]);
      const float u = NpuBf16ToFloat(bu[i]);
      const float silu_g = g / (1.0f + expf(-g));
      dst[off + i] = __float2half(silu_g * u);
    }
  }
}

/// bfpgemm BF16 output -> `out_f32[i] += val` (residual accumulation).
template <bool kAlignedOut>
__global__ __launch_bounds__(256) void hy4_npu_linear_add_epilogue_f32_kernel(
    const std::uint16_t* __restrict__ c_bf16, float* __restrict__ out_f32,
    std::uint32_t rows, std::uint32_t groups, std::uint32_t cols) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t tid_x = tid & 15u;
  const std::uint32_t tid_y = tid >> 4;
  const std::uint32_t row = blockIdx.y * 16u + tid_y;
  if (row >= rows) return;

  const std::uint32_t n_tile = blockIdx.x;
  const std::uint32_t col_in_tile = tid_x * 8u;
  const std::uint32_t col_idx = n_tile * 128u + col_in_tile;
  if (col_idx >= cols) return;

  const std::uint32_t b = row >> 9;
  const std::uint32_t r_in_band = row & 511u;
  const std::size_t c_idx =
      NpuCTileIndex(groups, b, r_in_band, n_tile, col_in_tile);
  const uint4 raw_c = *reinterpret_cast<const uint4*>(c_bf16 + c_idx);
  const std::uint16_t* bf = reinterpret_cast<const std::uint16_t*>(&raw_c);

  float* dst = out_f32 + static_cast<std::size_t>(row) * cols + col_idx;
  if constexpr (kAlignedOut) {
    float4 d0 = *reinterpret_cast<const float4*>(dst);
    float4 d1 = *reinterpret_cast<const float4*>(dst + 4);
    d0.x += NpuBf16ToFloat(bf[0]);
    d0.y += NpuBf16ToFloat(bf[1]);
    d0.z += NpuBf16ToFloat(bf[2]);
    d0.w += NpuBf16ToFloat(bf[3]);
    d1.x += NpuBf16ToFloat(bf[4]);
    d1.y += NpuBf16ToFloat(bf[5]);
    d1.z += NpuBf16ToFloat(bf[6]);
    d1.w += NpuBf16ToFloat(bf[7]);
    *reinterpret_cast<float4*>(dst) = d0;
    *reinterpret_cast<float4*>(dst + 4) = d1;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) dst[i] += NpuBf16ToFloat(bf[i]);
  }
}

__global__ __launch_bounds__(256) void hy4_add_f16_inplace_vec8_kernel(
    __half* __restrict__ dst, const __half* __restrict__ src,
    std::uint32_t vec_count) {
  const std::uint32_t idx0 = blockIdx.x * 256u + threadIdx.x;
  const std::uint32_t stride = gridDim.x * 256u;
  uint4* dst4 = reinterpret_cast<uint4*>(dst);
  const uint4* src4 = reinterpret_cast<const uint4*>(src);
  for (std::uint32_t idx = idx0; idx < vec_count; idx += stride) {
    uint4 d = dst4[idx];
    const uint4 s = src4[idx];
    __half2* dh = reinterpret_cast<__half2*>(&d);
    const __half2* sh = reinterpret_cast<const __half2*>(&s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dh[i] = __hadd2(dh[i], sh[i]);
    }
    dst4[idx] = d;
  }
}

__global__ __launch_bounds__(256) void hy4_add_f16_inplace_scalar_kernel(
    __half* __restrict__ dst, const __half* __restrict__ src,
    std::uint32_t count) {
  const std::uint32_t idx0 = blockIdx.x * 256u + threadIdx.x;
  const std::uint32_t stride = gridDim.x * 256u;
  for (std::uint32_t idx = idx0; idx < count; idx += stride) {
    dst[idx] = __hadd(dst[idx], src[idx]);
  }
}

}  // namespace

extern "C" int hy4_npu_encode_q8_weights(const void* q8_w,
                                         std::uint8_t* arena_dst,
                                         std::uint32_t n, std::uint32_t k,
                                         void* stream_ptr) {
  if (q8_w == nullptr || arena_dst == nullptr || n == 0u || k == 0u ||
      (k % 32u) != 0u) {
    return 0;
  }
  const std::uint32_t groups = (n + kNpuGroup - 1u) / kNpuGroup;
  const std::uint32_t kp = ((k + kNpuKc - 1u) / kNpuKc) * kNpuKc;
  const std::uint32_t kb_cnt = kp / kNpuKb;
  const std::uint32_t n_tiles = 8u * groups * kb_cnt;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  hipLaunchKernelGGL(hy4_npu_encode_q8_weights_kernel, dim3(n_tiles), dim3(256),
                     0, stream, static_cast<const Q8_0Blk*>(q8_w), arena_dst,
                     n, k, groups, kb_cnt);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_npu_pack_a_f16(const void* x_f16, std::uint8_t* a_dst,
                                  std::uint32_t rows, std::uint32_t k,
                                  void* stream_ptr) {
  if (x_f16 == nullptr || a_dst == nullptr || rows == 0u || k == 0u) {
    return 0;
  }
  const std::uint32_t bands = (rows + kNpuBand - 1u) / kNpuBand;
  const std::uint32_t kc = (k + kNpuKc - 1u) / kNpuKc;
  const std::uint32_t total_subtiles = bands * 4u * kc * 8u * kNpuSubs;
  const bool aligned16 =
      ((reinterpret_cast<std::uintptr_t>(x_f16) & 15u) == 0u) &&
      ((k & 7u) == 0u);
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  hipLaunchKernelGGL(hy4_npu_pack_a_f16_kernel, dim3(total_subtiles), dim3(256),
                     0, stream, static_cast<const __half*>(x_f16), a_dst, rows,
                     k, bands, kc, aligned16);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_npu_attn_gate_epilogue_f16(const std::uint16_t* c_bf16,
                                              const void* attn_proj,
                                              int proj_is_half,
                                              void* out_gate_f16,
                                              std::uint32_t rows,
                                              std::uint32_t layer_v_dim,
                                              void* stream_ptr) {
  if (c_bf16 == nullptr || attn_proj == nullptr || out_gate_f16 == nullptr ||
      rows == 0u || layer_v_dim == 0u || (layer_v_dim % 128u) != 0u) {
    return 0;
  }
  const std::uint32_t groups = (layer_v_dim + kNpuGroup - 1u) / kNpuGroup;
  const std::uint32_t n_tiles = layer_v_dim / 128u;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  hipLaunchKernelGGL(hy4_npu_attn_gate_epilogue_f16_kernel,
                     dim3(n_tiles, (rows + 15u) / 16u), dim3(256), 0, stream,
                     c_bf16, attn_proj, proj_is_half,
                     static_cast<__half*>(out_gate_f16), rows, groups,
                     layer_v_dim);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_npu_linear_epilogue_f32(const std::uint16_t* c_bf16,
                                           const float* bias_f32,
                                           float* out_f32, std::uint32_t rows,
                                           std::uint32_t cols,
                                           void* stream_ptr) {
  if (c_bf16 == nullptr || out_f32 == nullptr || rows == 0u || cols == 0u ||
      (cols % 128u) != 0u) {
    return 0;
  }
  const std::uint32_t groups = (cols + kNpuGroup - 1u) / kNpuGroup;
  const std::uint32_t n_tiles = cols / 128u;
  const dim3 grid(n_tiles, (rows + 15u) / 16u);
  const bool aligned = ((reinterpret_cast<std::uintptr_t>(out_f32) & 15u) == 0u);
  const bool has_bias =
      bias_f32 != nullptr &&
      ((reinterpret_cast<std::uintptr_t>(bias_f32) & 15u) == 0u);
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  if (has_bias) {
    if (aligned) {
      hy4_npu_linear_epilogue_f32_kernel<true, true><<<grid, 256, 0, stream>>>(
          c_bf16, bias_f32, out_f32, rows, groups, cols);
    } else {
      hy4_npu_linear_epilogue_f32_kernel<true, false><<<grid, 256, 0, stream>>>(
          c_bf16, bias_f32, out_f32, rows, groups, cols);
    }
  } else {
    if (bias_f32 != nullptr) {
      // Unaligned bias pointer guard: unsupported in fast path.
      return 0;
    }
    if (aligned) {
      hy4_npu_linear_epilogue_f32_kernel<false, true><<<grid, 256, 0, stream>>>(
          c_bf16, nullptr, out_f32, rows, groups, cols);
    } else {
      hy4_npu_linear_epilogue_f32_kernel<false, false>
          <<<grid, 256, 0, stream>>>(c_bf16, nullptr, out_f32, rows, groups,
                                     cols);
    }
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_npu_linear_add_epilogue_f32(const std::uint16_t* c_bf16,
                                                float* out_f32,
                                                std::uint32_t rows,
                                                std::uint32_t n,
                                                hipStream_t stream) {
  if (c_bf16 == nullptr || out_f32 == nullptr || rows == 0u || n == 0u) {
    return 0;
  }
  if ((n % 128u) != 0u) return 0;
  const std::uint32_t groups = (n + kNpuGroup - 1u) / kNpuGroup;
  const std::uint32_t n_tiles = n / 128u;
  const dim3 grid(n_tiles, (rows + 15u) / 16u);
  const bool aligned =
      ((reinterpret_cast<std::uintptr_t>(out_f32) & 15u) == 0u) &&
      ((n & 7u) == 0u);
  if (aligned) {
    hy4_npu_linear_add_epilogue_f32_kernel<true><<<grid, 256, 0, stream>>>(
        c_bf16, out_f32, rows, groups, n);
  } else {
    hy4_npu_linear_add_epilogue_f32_kernel<false><<<grid, 256, 0, stream>>>(
        c_bf16, out_f32, rows, groups, n);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_npu_swiglu_epilogue_f16(const std::uint16_t* c_bf16,
                                            void* out_f16,
                                            std::uint32_t rows,
                                            std::uint32_t half_n,
                                            hipStream_t stream) {
  if (c_bf16 == nullptr || out_f16 == nullptr || rows == 0u || half_n == 0u) {
    return 0;
  }
  if ((half_n % 128u) != 0u) return 0;
  const std::uint32_t n = 2u * half_n;
  const std::uint32_t groups = (n + kNpuGroup - 1u) / kNpuGroup;
  const std::uint32_t n_tiles = half_n / 128u;
  const dim3 grid(n_tiles, (rows + 15u) / 16u);
  hy4_npu_swiglu_epilogue_f16_kernel<<<grid, 256, 0, stream>>>(
      c_bf16, static_cast<__half*>(out_f16), rows, half_n, groups);
  return hipGetLastError() == hipSuccess ? 1 : 0;
}

extern "C" int hy4_add_f16_inplace(void* dst_f16, const void* src_f16,
                                   std::uint32_t count, void* stream_ptr) {
  if (dst_f16 == nullptr || src_f16 == nullptr || count == 0u) return 0;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const bool vec8_ok =
      ((reinterpret_cast<std::uintptr_t>(dst_f16) & 15u) == 0u) &&
      ((reinterpret_cast<std::uintptr_t>(src_f16) & 15u) == 0u) &&
      ((count % 8u) == 0u);
  if (vec8_ok) {
    const std::uint32_t n8 = count / 8u;
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::uint32_t>(1024u, (n8 + 255u) / 256u));
    hy4_add_f16_inplace_vec8_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__half*>(dst_f16), static_cast<const __half*>(src_f16), n8);
  } else {
    const unsigned blocks = static_cast<unsigned>(
        std::min<std::uint32_t>(1024u, (count + 255u) / 256u));
    hy4_add_f16_inplace_scalar_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<__half*>(dst_f16), static_cast<const __half*>(src_f16),
        count);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
