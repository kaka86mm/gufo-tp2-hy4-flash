#if defined(ENGINE_ENABLE_HIP)
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), apply_to = function)
#endif
#include <cstdint>
#include <stdexcept>

#include "src/families/qwen/kernels/prefill_quant_gemm.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_rdna_isa.hip.hpp"
namespace gufo::hip {
namespace {
using half2_vec_t = _Float16 __attribute__((ext_vector_type(2)));
using u32x4_align2_t = std::uint32_t __attribute__((ext_vector_type(4), aligned(2)));

__device__ __forceinline__ void DecodeQ8Magic16(const std::uint32_t (&w)[4],
                                                __half d_half,
                                                uint4& out0, uint4& out1) {
  constexpr std::uint32_t kMagic = 0x64646464u;
  const std::uint32_t b0 = w[0] ^ 0x80808080u;
  const std::uint32_t b1 = w[1] ^ 0x80808080u;
  const std::uint32_t b2 = w[2] ^ 0x80808080u;
  const std::uint32_t b3 = w[3] ^ 0x80808080u;
  const std::uint16_t d_bits = __half_as_ushort(d_half);
  const std::uint32_t d_pair =
      static_cast<std::uint32_t>(d_bits) |
      (static_cast<std::uint32_t>(d_bits) << 16u);
  const half2_vec_t scale = __builtin_bit_cast(half2_vec_t, d_pair);
  const half2_vec_t bias = {static_cast<_Float16>(-1152.0f),
                            static_cast<_Float16>(-1152.0f)};
  std::uint32_t p[8];
  p[0] = __builtin_amdgcn_perm(b0, kMagic, 0x01050004u);
  p[1] = __builtin_amdgcn_perm(b0, kMagic, 0x03070206u);
  p[2] = __builtin_amdgcn_perm(b1, kMagic, 0x01050004u);
  p[3] = __builtin_amdgcn_perm(b1, kMagic, 0x03070206u);
  p[4] = __builtin_amdgcn_perm(b2, kMagic, 0x01050004u);
  p[5] = __builtin_amdgcn_perm(b2, kMagic, 0x03070206u);
  p[6] = __builtin_amdgcn_perm(b3, kMagic, 0x01050004u);
  p[7] = __builtin_amdgcn_perm(b3, kMagic, 0x03070206u);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    p[i] = __builtin_bit_cast(
        std::uint32_t, (__builtin_bit_cast(half2_vec_t, p[i]) + bias) * scale);
  }
  out0 = make_uint4(p[0], p[1], p[2], p[3]);
  out1 = make_uint4(p[4], p[5], p[6], p[7]);
}
__device__ __forceinline__ __half
RoundActivation(float value) {  // Keep the FP32 rounding boundary before the
                                // FP16 conversion. Without this
  // register dependency, combining the producer with conversion changes rare
  // halfway values relative to the standalone FP32 producer. No instruction
  // or scratch memory is emitted by this compiler barrier.
  asm volatile("" : "+v"(value));
  return __float2half_rn(value);
}
// Sixteen halves: the decoded-weight staging vector and (on gfx11) one lane's
// whole WMMA operand.
using v16bf = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = hy4_isa::f32_vec8;
// One lane's WMMA operand: 16 halves on gfx11, its own eight on gfx12.
using WmFrag = hy4_isa::wmma_f16_frag;

__device__ __forceinline__ v8f WmmaHalf(WmFrag a, WmFrag b, v8f c) {
  return hy4_isa::wmma_f16(a, b, c);
}

// Permute 16-byte halves and the LDS row to avoid repeated bank conflicts.
// gfx11 lanes hold all 16 halves of the row, gfx12 lanes only their own half's
// eight, i.e. 16-byte segment (threadIdx.x >> 4) & 1 of the value order.
__device__ __forceinline__ WmFrag LoadSwizzled(const short* p) {
  const unsigned row = threadIdx.x & 15, shift = (row ^ (row >> 2)) & 1;
#if HY4_IS_GFX12
  const unsigned own = shift ^ ((threadIdx.x >> 4) & 1);
  return __builtin_bit_cast(WmFrag, reinterpret_cast<const uint4*>(p)[own]);
#else
  union {
    WmFrag f;
    uint4 q[2];
  } bits;
  bits.q[0] = reinterpret_cast<const uint4*>(p)[shift];
  bits.q[1] = reinterpret_cast<const uint4*>(p)[shift ^ 1];
  return bits.f;
#endif
}
__device__ __forceinline__ void StoreSwizzled(short* p, uint4 lo, uint4 hi,
                                              unsigned row) {
  const unsigned shift = (row ^ (row >> 2)) & 1;
  reinterpret_cast<uint4*>(p)[shift] = lo;
  reinterpret_cast<uint4*>(p)[shift ^ 1] = hi;
}

struct HalfWeights {
  uint4 low, high;
};

struct RawIqWeights {
  unsigned data[4], shift;
  float scale;
};

template<gufo::core::GgmlType Type>
__device__ __forceinline__ RawIqWeights LoadIqRaw(
    const void* row, unsigned sub, const uint2* header = nullptr) {
  static_assert(Type == gufo::core::GgmlType::kIQ4_XS ||
                Type == gufo::core::GgmlType::kIQ4_NL);
  RawIqWeights weights;
  weights.shift = (sub & 1) * 4;
  if constexpr (Type == gufo::core::GgmlType::kIQ4_XS) {
    const auto& block = static_cast<const IQ4XSBlock*>(row)[sub / 16];
    const unsigned sb = (sub / 2) & 7;
    LoadQuantWords16(block.qs + sb * 16, weights.data);
    const unsigned low =
        header ? header->y >> (8 * (sb / 2)) : block.scales_l[sb / 2];
    const unsigned high = header ? header->x >> 16 : block.scales_h;
    const __half d = header ? __ushort_as_half(header->x & 65535) : block.d;
    const int code = static_cast<int>(
                         ((low >> (4 * (sb & 1))) & 15) |
                         (((high >> (2 * sb)) & 3) << 4)) -
                     32;
    weights.scale = __half2float(d) * static_cast<float>(code);
  } else {
    const auto& block = static_cast<const IQ4NLBlock*>(row)[sub / 2];
    LoadQuantWords16(block.qs, weights.data);
    weights.scale = __half2float(block.d);
  }
  return weights;
}

// All 16 IQ4 codebook entries are integers represented exactly in FP16.
// Look up their half bits directly, avoiding signed-byte extraction and
// conversion for each weight. Scaling still uses the original FP32 product.
__device__ __forceinline__ HalfWeights DecodeIqRaw(const RawIqWeights& weights) {
  union {
    v16bf f;
    uint4 u[2];
  } result;
#pragma unroll
  for (unsigned i = 0; i < 4; ++i) {
    const unsigned n = (weights.data[i] >> weights.shift) & 0x0f0f0f0fU;
    const unsigned index = n & 0x07070707U;
    const unsigned select = ((n & 0x08080808U) >> 3) * 255;
    // Low and high bytes of FP16 {-127, -104, -83, -65, -49, -35,
    // -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}, four entries per word.
    const unsigned lo0 =
        __builtin_amdgcn_perm(0x00806020U, 0x103080f0U, index);
    const unsigned lo1 =
        __builtin_amdgcn_perm(0x109050a0U, 0xc0408000U, index);
    const unsigned hi0 =
        __builtin_amdgcn_perm(0xc9cdd0d2U, 0xd4d5d6d7U, index);
    const unsigned hi1 =
        __builtin_amdgcn_perm(0x57555452U, 0x504e4a3cU, index);
    const unsigned lo = (lo0 & ~select) | (lo1 & select);
    const unsigned hi = (hi0 & ~select) | (hi1 & select);
    const unsigned c0 = __builtin_amdgcn_perm(hi, lo, 0x05010400U);
    const unsigned c1 = __builtin_amdgcn_perm(hi, lo, 0x07030602U);
    result.f[4 * i] = static_cast<_Float16>(__fmul_rn(
        weights.scale, __half2float(__ushort_as_half(c0 & 65535))));
    result.f[4 * i + 1] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c0 >> 16))));
    result.f[4 * i + 2] = static_cast<_Float16>(__fmul_rn(
        weights.scale, __half2float(__ushort_as_half(c1 & 65535))));
    result.f[4 * i + 3] = static_cast<_Float16>(
        __fmul_rn(weights.scale, __half2float(__ushort_as_half(c1 >> 16))));
  }
  return {result.u[0], result.u[1]};
}

template<gufo::core::GgmlType Type>
__device__ __forceinline__ HalfWeights LoadIqHalf(const void* row,
                                                  unsigned sub) {
  return DecodeIqRaw(LoadIqRaw<Type>(row, sub));
}

template<gufo::core::GgmlType Type>
struct RawWeights {
  static_assert(Type == gufo::core::GgmlType::kQ4_K ||
                Type == gufo::core::GgmlType::kQ5_K ||
                Type == gufo::core::GgmlType::kQ6_K ||
                Type == gufo::core::GgmlType::kQ8_0);
  std::uint32_t low[4], high[Type == gufo::core::GgmlType::kQ5_K ||
                                     Type == gufo::core::GgmlType::kQ6_K
                                 ? 4
                                 : 1];
  __half d, dmin;
  unsigned sc0, sc1, sc2, sub;
  int signed_scale;
};
template<gufo::core::GgmlType Type>
__device__ __forceinline__ RawWeights<Type> LoadRaw(const void* row,
                                                    unsigned sub,
                                                    const uint4* header = nullptr) {
  using namespace gufo::hip;
  using gufo::core::GgmlType;
  RawWeights<Type> r{};
  r.sub = sub;
  const unsigned sb = (sub / 2) % 8, lane = (sub % 2) * 16;
  if constexpr (Type == GgmlType::kQ8_0) {
    const auto& b = static_cast<const Q8_0Block*>(row)[sub / 2];
    r.d = b.d;
    const u32x4_align2_t qv =
        *reinterpret_cast<const u32x4_align2_t*>(b.qs + lane);
    r.low[0] = qv.x;
    r.low[1] = qv.y;
    r.low[2] = qv.z;
    r.low[3] = qv.w;
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    using Block =
        std::conditional_t<Type == GgmlType::kQ5_K, Q5KBlock, Q4KBlock>;
    const auto& b = static_cast<const Block*>(row)[sub / 16];
    if (header) {
      r.d = __ushort_as_half(header->x & 65535);
      r.dmin = __ushort_as_half(header->x >> 16);
      const unsigned shift = (sb & 3) * 8;
      r.sc0 = (header->y >> shift) & 255;
      r.sc1 = (header->z >> shift) & 255;
      r.sc2 = (header->w >> shift) & 255;
    } else {
      r.d = b.d;
      r.dmin = b.dmin;
      r.sc0 = b.scales[sb & 3];
      r.sc1 = b.scales[(sb & 3) + 4];
      r.sc2 = b.scales[(sb & 3) + 8];
    }
    LoadQuantWords16(b.qs + (sb / 2) * 32 + lane, r.low);
    if constexpr (Type == GgmlType::kQ5_K)
      LoadQuantWords16(b.qh + lane, r.high);
  } else if constexpr (Type == GgmlType::kQ6_K) {
    const auto& b = static_cast<const Q6KBlock*>(row)[sub / 16];
    unsigned half = sb / 4, segment = sb % 4;
    r.d = b.d;
    r.signed_scale = b.scales[half * 8 + segment * 2 + (sub % 2)];
    LoadQuantWords16(b.ql + half * 64 + (segment % 2) * 32 + lane, r.low);
    LoadQuantWords16(b.qh + half * 32 + lane, r.high);
  }
  return r;
}
template<gufo::core::GgmlType Type>
__device__ __forceinline__ gufo::hip::QuantSub16 DecodeRaw(
    const RawWeights<Type>& r) {
  using namespace gufo::hip;
  using gufo::core::GgmlType;
  QuantSub16 q;
  q.offset = 0;
  unsigned sb = (r.sub / 2) % 8;
  if constexpr (Type == GgmlType::kQ8_0) {
    __builtin_memcpy(q.w, r.low, 16);
    q.scale = __half2float(r.d);
  } else if constexpr (Type == GgmlType::kQ4_K || Type == GgmlType::kQ5_K) {
    unsigned mask = 0u - (sb >> 2), lo = r.sc0 & 63,
             up = (r.sc2 & 15) | ((r.sc0 >> 6) << 4), lm = r.sc1 & 63,
             um = (r.sc2 >> 4) | ((r.sc1 >> 6) << 4);
    q.scale = __half2float(r.d) * static_cast<float>(lo ^ ((lo ^ up) & mask));
    q.offset =
        __half2float(r.dmin) * static_cast<float>(lm ^ ((lm ^ um) & mask));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      q.w[i] = (r.low[i] >> (4 * (sb & 1))) & 0x0f0f0f0f;
      if constexpr (Type == GgmlType::kQ5_K)
        q.w[i] |= ((r.high[i] >> sb) & 0x01010101) << 4;
    }
  } else if constexpr (Type == GgmlType::kQ6_K) {
    q.scale = __half2float(r.d) * static_cast<float>(r.signed_scale);
    unsigned seg = sb % 4;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      q.w[i] = SubBytes(((r.low[i] >> (seg >= 2 ? 4 : 0)) & 0x0f0f0f0f) |
                            (((r.high[i] >> (2 * seg)) & 0x03030303) << 4),
                        0x20202020);
  }
  return q;
}

enum class HalfEpilogue {
  kStore,
  kSwiGLU,
  kGateUp,
  kResidual,
  kAttnGateFp16,
  kAttnGateFp16InHalf,
};

__device__ __forceinline__ void LdsBarrier() { hy4_isa::lds_barrier(); }

// Fully scaled FP16 weights and activations; FP32 accumulation in K16 order.
template<int BM, int BN, int WM, int WN, gufo::core::GgmlType Type,
         HalfEpilogue Epilogue, bool Complete = false,
         gufo::core::GgmlType UpType = Type>
__launch_bounds__(WM * WN * 32) __global__
    void HalfPrefillGemmKernel(const void* __restrict__ w,
                               const short* __restrict__ x,
                               float* __restrict__ y, int batch, int m, int k,
                               const float* __restrict__ gate,
                               const void* __restrict__ up = nullptr) {
  constexpr bool Paired = Epilogue == HalfEpilogue::kGateUp;
  constexpr bool Mixed = Paired && Type != UpType;
  constexpr bool UpRaw = UpType == gufo::core::GgmlType::kQ4_K ||
                         UpType == gufo::core::GgmlType::kQ5_K;
  constexpr int BK = 4, WaveSize = 32;
  // A 256-weight Q5 block spans four K64 iterations. Keep its header in
  // registers for the Q5 and Q4/Q5 kernels that benefit from this reuse.
  constexpr bool CacheQ5Header =
      BM == 256 && BN == 256 &&
      (Type == gufo::core::GgmlType::kQ5_K ||
       (Type == gufo::core::GgmlType::kQ4_K &&
        UpType == gufo::core::GgmlType::kQ5_K));
  // These IQ4_XS projections benefit from keeping packed weights until
  // LDS commit and reusing the block header. Q3/IQ4_NL mixed pairs retain
  // immediate decoding.
  constexpr bool CacheIqHeader =
      BM == 256 && BN == 256 &&
      ((Type == gufo::core::GgmlType::kIQ4_XS &&
        (!Mixed || UpType == gufo::core::GgmlType::kQ4_K ||
         UpType == gufo::core::GgmlType::kQ5_K)) ||
       (Type == gufo::core::GgmlType::kQ4_K &&
        UpType == gufo::core::GgmlType::kIQ4_XS));
  // The mixed Q6 gate is qualified with the fetch-stage decoder; deferring
  // its decode changes dot-product rounding in this kernel specialization.
  constexpr int DecodeStage = (Type == gufo::core::GgmlType::kQ4_K ||
                               Type == gufo::core::GgmlType::kQ5_K ||
                               (Type == gufo::core::GgmlType::kQ6_K && !Mixed) ||
                               Type == gufo::core::GgmlType::kQ8_0)
                                  ? 2
                                  : 0;
  constexpr int kThreads = WM * WN * WaveSize;
  constexpr int RS = BM / 16;
  constexpr int TS = BN / 16;
  constexpr int WRS = RS / WM;
  constexpr int WTS = TS / WN;
  constexpr int KS = 16;
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);

  constexpr int PFA = (BM * BK + kThreads - 1) / kThreads;
  constexpr int PFB = (BN * BK + kThreads - 1) / kThreads;

  __shared__ short s_a[BK][RS][16][KS];
  __shared__ short s_b[BK][TS][16][KS];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / WaveSize;
  const int lane = tid % WaveSize;
  const int sl = lane & 15;
  const int wr = wave / WN;
  const int wt = wave % WN;

  unsigned row_tile = blockIdx.y, token_tile = blockIdx.x;
  {
    // Wider row groups improve input reuse for these large projections.
    // Long Q5 reductions and mixed gate/up decoders retain smaller groups.
    unsigned group_shift = 3;
    if constexpr (BM == 256 && BN == 256 && !Mixed) {
      if constexpr (Type == gufo::core::GgmlType::kIQ4_XS ||
                    Type == gufo::core::GgmlType::kQ8_0)
        group_shift = 5;
      else if constexpr (Type == gufo::core::GgmlType::kQ5_K ||
                         Type == gufo::core::GgmlType::kQ4_K)
        group_shift = k <= 8192 ? 5 : 3;
    }
    const unsigned group = 1U << group_shift;
    unsigned first = (blockIdx.y >> group_shift) << group_shift,
             within = (blockIdx.y & (group - 1)) * gridDim.x + blockIdx.x,
             rows = min(group, gridDim.y - first);
    row_tile = first + within % rows;
    token_tile = within / rows;
  }
  const int r_block = row_tile * (Paired ? BM / 2 : BM),
            t_block = token_tile * BN;
  const int ksteps = k / 16;

  v8f acc[WRS][WTS] = {};

  // Hoisted 64-bit row bases, clamped so an out-of-range row reads row m-1 and
  // is masked out at the store instead of branching in the K loop.
  const std::uint8_t* w_row[PFA];
  const std::size_t row_bytes = gufo::hip::QuantRowBytes(Type, k);
  const std::size_t up_row_bytes = gufo::hip::QuantRowBytes(UpType, k);
#pragma unroll
  for (int p = 0; p < PFA; ++p) {
    const int physical_row = ((p * kThreads) + tid) / BK;
    const int r =
        r_block +
        (Paired ? (physical_row / 32) * 16 + physical_row % 16 : physical_row);
    const void* source = Paired && physical_row % 32 >= 16 ? up : w;
    w_row[p] = static_cast<const std::uint8_t*>(source) +
               (static_cast<std::size_t>((Complete || r < m) ? r : (m - 1)) *
                (Mixed && physical_row % 32 >= 16 ? up_row_bytes : row_bytes));
  }
  const short* x_row[PFB];
#pragma unroll
  for (int p = 0; p < PFB; ++p) {
    const int t = t_block + (((p * kThreads) + tid) / BK);
    x_row[p] =
        x +
        (static_cast<std::size_t>((Complete || t < batch) ? t : (batch - 1)) *
         k);
  }

  uint4 ra[PFA][2], rb[PFB][2], headers[PFA];
  uint2 iq_headers[PFA];
  RawIqWeights raw_iq[PFA];
  struct NoRaw {};
  std::conditional_t<DecodeStage == 2, RawWeights<Type>, NoRaw> raw[PFA];
  std::conditional_t<Mixed && UpRaw, RawWeights<UpType>, NoRaw> raw_up[PFA];
  const auto fetch_iq = [&](int p, int kk) {
    if ((kk & 12) == 0)
      __builtin_memcpy(
          &iq_headers[p],
          reinterpret_cast<const IQ4XSBlock*>(w_row[p]) + unsigned(kk) / 16,
          8);
    raw_iq[p] = LoadIqRaw<gufo::core::GgmlType::kIQ4_XS>(
        w_row[p], unsigned(kk), &iq_headers[p]);
  };
  const auto fetch_up = [&](int p, int kk) {
    if constexpr (Mixed) {
      if constexpr (UpRaw) {
        if constexpr (CacheQ5Header &&
                      UpType == gufo::core::GgmlType::kQ5_K) {
          if ((kk & 12) == 0)
            __builtin_memcpy(
                &headers[p],
                reinterpret_cast<const Q5KBlock*>(w_row[p]) + unsigned(kk) / 16,
                16);
          raw_up[p] = LoadRaw<UpType>(w_row[p], kk, &headers[p]);
        } else {
          raw_up[p] = LoadRaw<UpType>(w_row[p], kk);
        }
      } else if constexpr (CacheIqHeader &&
                           UpType == gufo::core::GgmlType::kIQ4_XS) {
        fetch_iq(p, kk);
      } else if constexpr (UpType == gufo::core::GgmlType::kIQ4_XS ||
                           UpType == gufo::core::GgmlType::kIQ4_NL) {
        const auto packed = LoadIqHalf<UpType>(w_row[p], unsigned(kk));
        ra[p][0] = packed.low;
        ra[p][1] = packed.high;
      } else {
        gufo::hip::QuantSub16 q;
        gufo::hip::DecodeQuantSub16<true>(UpType, w_row[p], kk, q);
        union { v16bf f; uint4 u[2]; } packed;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] = static_cast<_Float16>(__fsub_rn(
              __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
        ra[p][0] = packed.u[0];
        ra[p][1] = packed.u[1];
      }
    }
  };
  const auto fetch = [&](int ks0) {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
      if (idx < BM * BK && (Complete || kk < ksteps)) {
        if (Mixed && (idx / BK) % 32 >= 16)
          fetch_up(p, kk);
        else if constexpr (CacheQ5Header &&
                           Type == gufo::core::GgmlType::kQ5_K) {
          if ((ks0 & 15) == 0)
            __builtin_memcpy(
                &headers[p],
                reinterpret_cast<const Q5KBlock*>(w_row[p]) + unsigned(kk) / 16,
                16);
          raw[p] = LoadRaw<Type>(w_row[p], kk, &headers[p]);
        } else if constexpr (DecodeStage == 2)
          raw[p] = LoadRaw<Type>(w_row[p], kk);
        else if constexpr (CacheIqHeader &&
                           Type == gufo::core::GgmlType::kIQ4_XS) {
          fetch_iq(p, kk);
        } else if constexpr (Type == gufo::core::GgmlType::kIQ4_XS ||
                           Type == gufo::core::GgmlType::kIQ4_NL) {
          const auto packed = LoadIqHalf<Type>(w_row[p], unsigned(kk));
          ra[p][0] = packed.low;
          ra[p][1] = packed.high;
        }
        else {
          gufo::hip::QuantSub16 q;
          gufo::hip::DecodeQuantSub16<true>(Type, w_row[p], kk, q);
          union {
            v16bf f;
            uint4 u[2];
          } packed;
#pragma unroll
          for (int j = 0; j < 16; ++j)
            packed.f[j] = static_cast<_Float16>(__fsub_rn(
                __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
          ra[p][0] = packed.u[0];
          ra[p][1] = packed.u[1];
        }
      } else {
        if constexpr (CacheIqHeader)
          raw_iq[p] = {};
        ra[p][0] = make_uint4(0, 0, 0, 0);
        ra[p][1] = make_uint4(0, 0, 0, 0);
        if (Mixed && (idx / BK) % 32 >= 16)
          fetch_up(p, kk);
        else if constexpr (DecodeStage == 2)
          raw[p] = {};
        if constexpr (Mixed && UpRaw)
          raw_up[p] = {};
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, kk = ks0 + idx % BK;
      if (idx < BN * BK && (Complete || kk < ksteps)) {
        const short* src = x_row[p] + static_cast<std::size_t>(kk) * 16;
        rb[p][0] = *reinterpret_cast<const uint4*>(src);
        rb[p][1] = *reinterpret_cast<const uint4*>(src + 8);
      } else {
        rb[p][0] = make_uint4(0, 0, 0, 0);
        rb[p][1] = make_uint4(0, 0, 0, 0);
      }
    }
  };
  const auto commit_up = [&](int p, short* dst, int row) {
    if constexpr (Mixed) {
      if constexpr (UpRaw) {
        gufo::hip::QuantSub16 q = DecodeRaw<UpType>(raw_up[p]);
        union { v16bf f; uint4 u[2]; } packed;
#pragma unroll
        for (int j = 0; j < 16; ++j)
          packed.f[j] = static_cast<_Float16>(__fsub_rn(
              __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
        StoreSwizzled(dst, packed.u[0], packed.u[1], row);
      } else if constexpr (CacheIqHeader &&
                           UpType == gufo::core::GgmlType::kIQ4_XS) {
        const auto packed = DecodeIqRaw(raw_iq[p]);
        StoreSwizzled(dst, packed.low, packed.high, row);
      } else {
        StoreSwizzled(dst, ra[p][0], ra[p][1], row);
      }
    }
  };
  const auto commit = [&]() {
#pragma unroll
    for (int p = 0; p < PFA; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BM * BK) {
        const int placed = (row ^ (ks & 3));
        short* dst = &s_a[ks][placed / 16][placed % 16][0];
        if (Mixed && row % 32 >= 16) {
          commit_up(p, dst, row);
        } else if constexpr (DecodeStage != 0) {
          if constexpr (Type == gufo::core::GgmlType::kQ8_0) {
            uint4 pa0, pa1;
            DecodeQ8Magic16(raw[p].low, raw[p].d, pa0, pa1);
            StoreSwizzled(dst, pa0, pa1, row);
          } else {
            gufo::hip::QuantSub16 q = DecodeRaw<Type>(raw[p]);
            union {
              v16bf f;
              uint4 u[2];
            } packed;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
              if constexpr (Type == gufo::core::GgmlType::kQ6_K)
                packed.f[j] = static_cast<_Float16>(
                    __fmul_rn(q.scale, static_cast<float>(q.q[j])));
              else
                packed.f[j] = static_cast<_Float16>(__fsub_rn(
                    __fmul_rn(q.scale, static_cast<float>(q.q[j])), q.offset));
            }
            StoreSwizzled(dst, packed.u[0], packed.u[1], row);
          }
        } else if constexpr (CacheIqHeader &&
                             Type == gufo::core::GgmlType::kIQ4_XS) {
          const auto packed = DecodeIqRaw(raw_iq[p]);
          StoreSwizzled(dst, packed.low, packed.high, row);
        } else
          StoreSwizzled(dst, ra[p][0], ra[p][1], row);
      }
    }
#pragma unroll
    for (int p = 0; p < PFB; ++p) {
      const int idx = p * kThreads + tid, row = idx / BK, ks = idx % BK;
      if (idx < BN * BK) {
        const int placed = (row ^ (ks & 3));
        short* dst = &s_b[ks][placed / 16][placed % 16][0];
        StoreSwizzled(dst, rb[p][0], rb[p][1], row);
      }
    }
  };
  fetch(0);
  for (int ks0 = 0; ks0 < ksteps; ks0 += BK) {
    commit();
    LdsBarrier();
    if (ks0 + BK < ksteps)
      fetch(ks0 + BK);
#pragma unroll
    for (int ks = 0; ks < BK; ++ks) {
      WmFrag a[WRS];
#pragma unroll
      for (int i = 0; i < WRS; ++i) {
        a[i] = LoadSwizzled(&s_a[ks][(wr * WRS) + i][sl ^ (ks & 3)][0]);
      }
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const WmFrag b =
            LoadSwizzled(&s_b[ks][(wt * WTS) + j][sl ^ (ks & 3)][0]);
#pragma unroll
        for (int i = 0; i < WRS; ++i) {
          if constexpr (Type == gufo::core::GgmlType::kIQ3_S)
            acc[i][j] = WmmaHalf(a[i], b, acc[i][j]);
          else
            acc[i][j] = WmmaHalf(b, a[i], acc[i][j]);
        }
      }
    }
    if constexpr (BM == 256 && BN == 256 &&
                  ((Type == gufo::core::GgmlType::kIQ4_XS &&
                    (!Mixed || UpType != gufo::core::GgmlType::kQ5_K)) ||
                   (Type == gufo::core::GgmlType::kIQ4_NL &&
                    UpType == gufo::core::GgmlType::kIQ4_XS))) {
      // Interleave LDS reads with WMMA after IQ4 decoding. Mixed Q5
      // decoders retain the compiler's default instruction schedule.
      __builtin_amdgcn_iglp_opt(0);
    }
    LdsBarrier();
  }

  // Orient WMMA output as [token][row] for coalesced direct stores. IQ3_S
  // keeps the original orientation and LDS transpose, which is faster for
  // its decoder's register schedule.
  const auto store = [&](std::size_t index, float value) {
    if constexpr (Epilogue == HalfEpilogue::kSwiGLU) {
      const float g = gate[index];
      const float sig = 1.0F / (1.0F + expf(-g));
      reinterpret_cast<__half*>(y)[index] =
          RoundActivation(__fmul_rn(g * sig, value));
    } else if constexpr (Epilogue == HalfEpilogue::kAttnGateFp16) {
      const float sig = 1.0F / (1.0F + expf(-value));
      reinterpret_cast<__half*>(y)[index] =
          RoundActivation(__fmul_rn(gate[index], sig));
    } else if constexpr (Epilogue == HalfEpilogue::kAttnGateFp16InHalf) {
      const float sig = 1.0F / (1.0F + expf(-value));
      const float proj =
          __half2float(reinterpret_cast<const __half*>(gate)[index]);
      reinterpret_cast<__half*>(y)[index] =
          RoundActivation(__fmul_rn(proj, sig));
    } else if constexpr (Epilogue == HalfEpilogue::kResidual) {
      // Add only after the dot product, preserving the FP32 residual link.
      y[index] = __fadd_rn(y[index], value);
    } else
      y[index] = value;
  };
  const int hi = lane / 16;
  if constexpr (Paired) {
    static_assert(WRS % 2 == 0 && Type != gufo::core::GgmlType::kIQ3_S);
    // Adjacent 16-row fragments hold gate and up for the same logical rows.
    // One wave owns both accumulators, so no intermediate store or exchange
    // between waves is needed.
#pragma unroll
    for (int i = 0; i < WRS; i += 2) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + (wr * (WRS / 2) + i / 2) * 16 + sl;
        const int t0 = t_block + (wt * WTS + j) * 16;
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + hy4_isa::wmma_row(hi, l);
          if (Complete || (row < m && token < batch)) {
            const float g = acc[i][j][l], u = acc[i + 1][j][l];
            const float sig = 1.0F / (1.0F + expf(-g));
            reinterpret_cast<__half*>(y)[std::size_t(token) * m + row] =
                RoundActivation(__fmul_rn(g * sig, u));
          }
        }
      }
    }
  } else if constexpr (Type != gufo::core::GgmlType::kIQ3_S) {
#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int row = r_block + ((wr * WRS + i) * 16) + sl;
        const int t0 = t_block + ((wt * WTS + j) * 16);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int token = t0 + hy4_isa::wmma_row(hi, l);
          if (Complete || (row < m && token < batch))
            store(std::size_t(token) * m + row, acc[i][j][l]);
        }
      }
    }
  } else {
    __syncthreads();
    constexpr int Slots =
        (sizeof(s_a) >= sizeof(s_b) ? sizeof(s_a) : sizeof(s_b)) / (256 * 4);
    static_assert(Slots >= WM * WN);
    float* scratch = (sizeof(s_a) >= sizeof(s_b)
                          ? reinterpret_cast<float*>(&s_a[0][0][0][0])
                          : reinterpret_cast<float*>(&s_b[0][0][0][0])) +
                     (wave * 256);

#pragma unroll
    for (int i = 0; i < WRS; ++i) {
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
#pragma unroll
        for (int l = 0; l < 256 / WaveSize; ++l) {
          scratch[(sl * 16) + hy4_isa::wmma_row(hi, l)] = acc[i][j][l];
        }
        __builtin_amdgcn_wave_barrier();
        const int r0 = r_block + (((wr * WRS) + i) * 16);
        const int t0 = t_block + (((wt * WTS) + j) * 16);
        if (t0 + 16 <= batch && r0 + 16 <= m) {
          const std::size_t base =
              (static_cast<std::size_t>(t0) * m) + static_cast<std::size_t>(r0);
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            store(
                base + (static_cast<std::size_t>(flat >> 4) * m) + (flat & 15),
                scratch[flat]);
          }
        } else {
#pragma unroll
          for (int s = 0; s < 256 / WaveSize; ++s) {
            const int flat = (s * WaveSize) + lane;
            const int tok = t0 + (flat >> 4);
            const int r = r0 + (flat & 15);
            if (tok < batch && r < m) {
              store((static_cast<std::size_t>(tok) * m) + r, scratch[flat]);
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

__global__ void HalfNorm(const float* x, const float* residual,
                         const float* weight, float* sum_out, __half* out,
                         std::size_t dim, float eps) {
  const std::size_t row = blockIdx.x, tid = threadIdx.x, base = row * dim;
  float sum_sq = 0;
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    sum_sq += v * v;
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(dim) + eps);
  for (std::size_t i = tid; i < dim; i += 256) {
    const float v =
        residual ? __fadd_rn(x[base + i], residual[base + i]) : x[base + i];
    if (sum_out)
      sum_out[base + i] = v;
    out[base + i] = RoundActivation(__fmul_rn(v * inv, weight[i]));
  }
}
__global__ void HalfNorm5120(const float* __restrict__ x,
                              const float* __restrict__ weight,
                              __half* __restrict__ out, float eps) {
  constexpr unsigned Dim = 5120, Elements = Dim / 256;
  const unsigned row = blockIdx.x, tid = threadIdx.x;
  const std::size_t base = std::size_t(row) * Dim;
  float sum_sq = 0;
#pragma unroll
  for (unsigned j = 0; j < Elements; ++j) {
    const float v = x[base + j * 256 + tid];
    // Explicit FMAs preserve which square rounds first when LLVM unrolls
    // the loop; contracting two ordinary products can swap that boundary.
    sum_sq = __fmaf_rn(v, v, sum_sq);
  }
  __shared__ float sums[256];
  sums[tid] = sum_sq;
  __syncthreads();
  for (unsigned stride = 128; stride; stride /= 2) {
    if (tid < stride)
      sums[tid] += sums[tid + stride];
    __syncthreads();
  }
  const float inv = rsqrtf(sums[0] / static_cast<float>(Dim) + eps);
#pragma unroll
  for (unsigned j = 0; j < Elements; ++j) {
    const unsigned i = j * 256 + tid;
    out[base + i] = RoundActivation(__fmul_rn(x[base + i] * inv, weight[i]));
  }
}

__global__ void HalfCast(const float* x, __half* y, std::size_t n) {
  auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}
__global__ void HalfCast4(const float* __restrict__ x, __half* __restrict__ y,
                          std::size_t n4) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n4)
    return;
  const float4 v = reinterpret_cast<const float4*>(x)[i];
  const __half2 h[2] = {__floats2half2_rn(v.x, v.y),
                        __floats2half2_rn(v.z, v.w)};
  reinterpret_cast<uint2*>(y)[i] = *reinterpret_cast<const uint2*>(h);
}
}  // namespace
void LaunchBatchedRMSNormFp16(const float* x, const float* residual,
                              const float* weight, float* sum_out, void* out,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream) {
  if (dim == 5120 && residual == nullptr && sum_out == nullptr) {
    HalfNorm5120<<<batch, 256, 0, stream>>>(
        x, weight, static_cast<__half*>(out), eps);
    return;
  }
  HalfNorm<<<batch, 256, 0, stream>>>(x, residual, weight, sum_out,
                                      static_cast<__half*>(out), dim, eps);
}
void LaunchFloatToFp16(const float* x, void* y, std::size_t n,
                       hipStream_t stream) {
  if (n >= 4 && (n % 4) == 0 &&
      (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0 &&
      (reinterpret_cast<std::uintptr_t>(y) & 7u) == 0) {
    const std::size_t n4 = n / 4;
    HalfCast4<<<(n4 + 255) / 256, 256, 0, stream>>>(
        x, static_cast<__half*>(y), n4);
    return;
  }
  HalfCast<<<(n + 255) / 256, 256, 0, stream>>>(x, static_cast<__half*>(y), n);
}
template<HalfEpilogue Epilogue>
void DirectGemm(gufo::core::GgmlType type, const void* w, const void* x,
                float* y, std::size_t batch, std::size_t m, std::size_t k,
                const float* gate, hipStream_t stream) {
  const auto launch = [&]<gufo::core::GgmlType Type>() {
    constexpr bool LargeKvTile = Type == gufo::core::GgmlType::kQ4_K ||
                                 Type == gufo::core::GgmlType::kQ5_K ||
                                 Type == gufo::core::GgmlType::kQ6_K ||
                                 Type == gufo::core::GgmlType::kQ8_0;
    const auto large = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, Epilogue, Full>
          <<<dim3((batch + 255) / 256, (m + 255) / 256), 1024, 0, stream>>>(
              w, static_cast<const short*>(x), y, batch, m, k, gate);
    };
    if (Epilogue == HalfEpilogue::kSwiGLU ||
        (batch >= 128 &&
         (Epilogue == HalfEpilogue::kAttnGateFp16 ||
          Epilogue == HalfEpilogue::kAttnGateFp16InHalf || m >= 4096 ||
          (LargeKvTile && m >= 1024 && batch >= 1024)))) {
      if constexpr (Type == gufo::core::GgmlType::kQ4_K ||
                    Type == gufo::core::GgmlType::kQ5_K ||
                    Type == gufo::core::GgmlType::kQ6_K ||
                    Type == gufo::core::GgmlType::kQ8_0) {
        if (m % 256 == 0 && batch % 256 == 0) {
          large.template operator()<true>();
          return;
        }
      }
      large.template operator()<false>();
    } else if constexpr (Epilogue != HalfEpilogue::kSwiGLU) {
      if constexpr (Type == gufo::core::GgmlType::kQ8_0) {
        if (m >= 512 && batch >= 1024) {
          const auto mid128 = [&]<bool Full>() {
            HalfPrefillGemmKernel<128, 128, 4, 4, Type, Epilogue, Full>
                <<<dim3((batch + 127) / 128, (m + 127) / 128), 512, 0,
                   stream>>>(w, static_cast<const short*>(x), y, batch, m, k,
                             gate);
          };
          if (m % 128 == 0 && batch % 128 == 0) {
            mid128.template operator()<true>();
          } else {
            mid128.template operator()<false>();
          }
          return;
        }
      }
      if (m >= 1024 || (m >= 512 && batch >= 1024)) {
        HalfPrefillGemmKernel<64, 128, 2, 4, Type, Epilogue>
            <<<dim3((batch + 127) / 128, (m + 63) / 64), 256, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, gate);
      } else {
        HalfPrefillGemmKernel<32, 64, 2, 2, Type, Epilogue>
            <<<dim3((batch + 63) / 64, (m + 31) / 32), 128, 0, stream>>>(
                w, static_cast<const short*>(x), y, batch, m, k, gate);
      }
    }
  };
  using gufo::core::GgmlType;
  switch (type) {
    case GgmlType::kQ4_K:
      launch.template operator()<GgmlType::kQ4_K>();
      break;
    case GgmlType::kQ5_K:
      launch.template operator()<GgmlType::kQ5_K>();
      break;
    case GgmlType::kQ6_K:
      launch.template operator()<GgmlType::kQ6_K>();
      break;
    case GgmlType::kIQ4_XS:
      launch.template operator()<GgmlType::kIQ4_XS>();
      break;
    case GgmlType::kIQ4_NL:
      launch.template operator()<GgmlType::kIQ4_NL>();
      break;
    case GgmlType::kQ8_0:
      launch.template operator()<GgmlType::kQ8_0>();
      break;
    case GgmlType::kQ3_K:
      launch.template operator()<GgmlType::kQ3_K>();
      break;
    case GgmlType::kIQ3_S:
      launch.template operator()<GgmlType::kIQ3_S>();
      break;
    default:
      throw std::runtime_error("unexpected half prefill weight format");
  }
}
void LaunchBatchedQuantGEMMFp16(gufo::core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t batch,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  DirectGemm<HalfEpilogue::kStore>(type, w, x, y, batch, m, k, nullptr, stream);
}
void LaunchBatchedQuantGEMMSwiGLUFp16(gufo::core::GgmlType type, const void* w,
                                      const void* x, const float* gate, void* y,
                                      std::size_t batch, std::size_t m,
                                      std::size_t k, hipStream_t stream) {
  DirectGemm<HalfEpilogue::kSwiGLU>(type, w, x, static_cast<float*>(y), batch,
                                    m, k, gate, stream);
}

void LaunchBatchedQuantGEMMResidualFp16(gufo::core::GgmlType type,
                                        const void* w, const void* x,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream) {
  DirectGemm<HalfEpilogue::kResidual>(type, w, x, residual, batch, m, k,
                                      nullptr, stream);
}

void LaunchBatchedQuantGEMMAttnGateFp16(gufo::core::GgmlType type, const void* w,
                                        const void* x, const float* attn_proj,
                                        void* output_f16, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream) {
  DirectGemm<HalfEpilogue::kAttnGateFp16>(
      type, w, x, static_cast<float*>(output_f16), batch, m, k, attn_proj,
      stream);
}

void LaunchBatchedQuantGEMMAttnGateFp16InHalf(gufo::core::GgmlType type,
                                              const void* w, const void* x,
                                              const void* attn_proj_f16,
                                              void* output_f16,
                                              std::size_t batch, std::size_t m,
                                              std::size_t k,
                                              hipStream_t stream) {
  DirectGemm<HalfEpilogue::kAttnGateFp16InHalf>(
      type, w, x, static_cast<float*>(output_f16), batch, m, k,
      static_cast<const float*>(attn_proj_f16), stream);
}

bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    gufo::core::GgmlType gate_type, gufo::core::GgmlType up_type,
    const void* gate_weights, const void* up_weights, const void* x, void* y,
    std::size_t batch, std::size_t m, std::size_t k, hipStream_t stream) {
  const auto launch = [&]<gufo::core::GgmlType Type,
                          gufo::core::GgmlType UpType = Type>() {
    const auto tile = [&]<bool Full>() {
      HalfPrefillGemmKernel<256, 256, 8, 4, Type, HalfEpilogue::kGateUp, Full,
                            UpType>
          <<<dim3((batch + 255) / 256, (m + 127) / 128), 1024, 0, stream>>>(
              gate_weights, static_cast<const short*>(x),
              static_cast<float*>(y), batch, m, k, nullptr, up_weights);
    };
    if constexpr ((Type == gufo::core::GgmlType::kQ4_K ||
                   Type == gufo::core::GgmlType::kQ5_K ||
                   Type == gufo::core::GgmlType::kQ6_K ||
                   Type == gufo::core::GgmlType::kQ8_0) &&
                  (UpType == gufo::core::GgmlType::kQ4_K ||
                   UpType == gufo::core::GgmlType::kQ5_K ||
                   UpType == gufo::core::GgmlType::kQ6_K ||
                   UpType == gufo::core::GgmlType::kQ8_0)) {
      if (m % 128 == 0 && batch % 256 == 0) {
        tile.template operator()<true>();
        return;
      }
    }
    tile.template operator()<false>();
  };
  using gufo::core::GgmlType;
  // Mixed pairs keep independent row strides and decoders. Qualify each
  // pairing: a shared input alone does not guarantee a faster kernel.
  if (gate_type != up_type) {
    if (gate_type == GgmlType::kQ4_K && up_type == GgmlType::kQ5_K) {
      launch.template operator()<GgmlType::kQ4_K, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ5_K) {
      launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kQ4_K &&
               up_type == GgmlType::kIQ4_XS) {
      launch.template operator()<GgmlType::kQ4_K, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ4_K) {
      launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ4_K>();
    } else if (gate_type == GgmlType::kQ6_K &&
               up_type == GgmlType::kQ5_K) {
      launch.template operator()<GgmlType::kQ6_K, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kIQ4_XS &&
               up_type == GgmlType::kQ3_K) {
      launch.template operator()<GgmlType::kIQ4_XS, GgmlType::kQ3_K>();
    } else if (gate_type == GgmlType::kQ3_K &&
               up_type == GgmlType::kIQ4_XS) {
      launch.template operator()<GgmlType::kQ3_K, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_NL &&
               up_type == GgmlType::kIQ4_XS) {
      launch.template operator()<GgmlType::kIQ4_NL, GgmlType::kIQ4_XS>();
    } else if (gate_type == GgmlType::kIQ4_NL &&
               up_type == GgmlType::kQ5_K) {
      launch.template operator()<GgmlType::kIQ4_NL, GgmlType::kQ5_K>();
    } else if (gate_type == GgmlType::kQ5_K &&
               up_type == GgmlType::kIQ4_NL) {
      launch.template operator()<GgmlType::kQ5_K, GgmlType::kIQ4_NL>();
    } else {
      return false;
    }
    return true;
  }
  switch (gate_type) {
    case GgmlType::kQ4_K:
      launch.template operator()<GgmlType::kQ4_K>();
      return true;
    case GgmlType::kQ5_K:
      launch.template operator()<GgmlType::kQ5_K>();
      return true;
    case GgmlType::kQ6_K:
      launch.template operator()<GgmlType::kQ6_K>();
      return true;
    case GgmlType::kIQ4_XS:
      launch.template operator()<GgmlType::kIQ4_XS>();
      return true;
    case GgmlType::kQ8_0:
      launch.template operator()<GgmlType::kQ8_0>();
      return true;
    default:
      return false;
  }
}

}  // namespace gufo::hip
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
#endif
