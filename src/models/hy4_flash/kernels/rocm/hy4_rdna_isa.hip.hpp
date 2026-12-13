#pragma once

// RDNA 3 (gfx11 / Strix Halo gfx1151) and RDNA 4 (gfx12 / Radeon AI PRO R9700
// gfx1201) Wave32/Wave64 WMMA & barrier ISA abstraction for Hy4-Flash and
// shared Gufo HIP kernels.
//
// Invariant: on gfx11 (HY4_IS_GFX12 == 0), every helper expands to the exact
// original gfx11 builtin / inline-asm / lane mapping so gfx1151 codegen is
// preserved without regression.
//
// RDNA 4 (gfx12) architectural differences (verified against ROCm 7.2.4 LLVM
// and rocWMMA register_layout_traits):
//   1. Inline barriers:
//        s_waitcnt lgkmcnt(0)  ->  s_wait_dscnt 0x0
//        s_barrier             ->  s_barrier_signal -1 ; s_barrier_wait -1
//   2. Wave32 16x16x16 WMMA A/B input fragments halve per-lane size (no
//      permlanex16 duplication across the two 16-lane halves):
//        lane l (h = l / 16, r = l % 16):
//          A holds A[r, 8*h + 0..7],  B holds B[8*h + 0..7, r]
//        types: half8 (f16), __bf16x8 (bf16), int2 (iu8 w32), int (iu8 w64).
//   3. Wave32 16x16x16 WMMA C/D accumulator (float8 / int8):
//        column = lane % 16 (unchanged)
//        row    = 8 * h + j   (gfx12) vs 2 * j + h (gfx11), j in 0..7.
//   4. Wave64 16x16x16 WMMA C/D accumulator (int4, q = lane / 16 in 0..3):
//        column = lane % 16 (unchanged)
//        row    = 4 * q + j   (gfx12) vs 4 * j + q (gfx11), j in 0..3.

#include <cstdint>

#if defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
#define HY4_IS_GFX12 1
#else
#define HY4_IS_GFX12 0
#endif

namespace hy4_isa {

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

#define HY4_ISA_INLINE __device__ inline __attribute__((always_inline))

using u32_vec4 = std::uint32_t __attribute__((ext_vector_type(4)));
using f16_vec8 = _Float16 __attribute__((ext_vector_type(8)));
using f16_vec16 = _Float16 __attribute__((ext_vector_type(16)));
using f32_vec8 = float __attribute__((ext_vector_type(8)));
using i16_vec16 = short __attribute__((ext_vector_type(16)));
using i32_vec2 = int __attribute__((ext_vector_type(2)));
using i32_vec4 = int __attribute__((ext_vector_type(4)));
using i32_vec8 = int __attribute__((ext_vector_type(8)));

#if HY4_IS_GFX12
using bf16_vec8 = __bf16 __attribute__((ext_vector_type(8)));
using wmma_f16_frag = f16_vec8;
using wmma_bf16_frag = bf16_vec8;
using wmma_i8_frag_w32 = i32_vec2;
using wmma_i8_frag_w64 = int;
#else
using wmma_f16_frag = f16_vec16;
using wmma_bf16_frag = i16_vec16;
using wmma_i8_frag_w32 = i32_vec4;
using wmma_i8_frag_w64 = i32_vec4;
#endif

HY4_ISA_INLINE void wait_lds() {
#if HY4_IS_GFX12
  asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

HY4_ISA_INLINE void s_barrier() {
#if HY4_IS_GFX12
  asm volatile("s_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
  __builtin_amdgcn_s_barrier();
#endif
}

HY4_ISA_INLINE void lds_barrier() {
#if HY4_IS_GFX12
  asm volatile(
      "s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::
          : "memory");
#else
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}

// Wave32 WMMA 16x16x16 accumulator row index (h = lane / 16, j = 0..7).
HY4_ISA_INLINE int wmma_row(int half_id, int elem_idx) {
#if HY4_IS_GFX12
  return 8 * half_id + elem_idx;
#else
  return 2 * elem_idx + half_id;
#endif
}

HY4_ISA_INLINE std::uint32_t wmma_row_u(std::uint32_t half_id,
                                                    std::uint32_t elem_idx) {
#if HY4_IS_GFX12
  return (half_id << 3u) + elem_idx;
#else
  return (elem_idx << 1u) + half_id;
#endif
}

// Wave64 WMMA 16x16x16 accumulator row index (q = lane / 16 in 0..3, j = 0..3).
HY4_ISA_INLINE int wmma_row_w64(int quarter_id, int elem_idx) {
#if HY4_IS_GFX12
  return 4 * quarter_id + elem_idx;
#else
  return 4 * elem_idx + quarter_id;
#endif
}

HY4_ISA_INLINE f32_vec8 wmma_f16(wmma_f16_frag a,
                                 wmma_f16_frag b,
                                 f32_vec8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if HY4_IS_GFX12
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
#else
  (void)a;
  (void)b;
  return c;
#endif
}

HY4_ISA_INLINE f32_vec8 wmma_bf16(wmma_bf16_frag a,
                                  wmma_bf16_frag b,
                                  f32_vec8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if HY4_IS_GFX12
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
#else
  (void)a;
  (void)b;
  return c;
#endif
}

template <bool Clamp = true>
HY4_ISA_INLINE i32_vec8 wmma_i8_w32(wmma_i8_frag_w32 a,
                                    wmma_i8_frag_w32 b,
                                    i32_vec8 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if HY4_IS_GFX12
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c,
                                                          Clamp);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, Clamp);
#endif
#else
  (void)a;
  (void)b;
  return c;
#endif
}

template <bool Clamp = true>
HY4_ISA_INLINE i32_vec4 wmma_i8_w64(wmma_i8_frag_w64 a,
                                    wmma_i8_frag_w64 b,
                                    i32_vec4 c) {
#if defined(__HIP_DEVICE_COMPILE__)
#if HY4_IS_GFX12
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64_gfx12(true, a, true, b, c,
                                                          Clamp);
#else
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w64(true, a, true, b, c, Clamp);
#endif
#else
  (void)a;
  (void)b;
  return c;
#endif
}

// Load 16 contiguous FP16 values (base 16-byte aligned) into a Wave32 WMMA
// fragment. On gfx11, every lane holds all 16 halves; on gfx12, half 0 loads
// halves 0..7 and half 1 loads halves 8..15 (one 16-byte load per lane).
HY4_ISA_INLINE wmma_f16_frag load_wmma_f16(const void* p,
                                                       std::uint32_t half_id) {
  const auto* base = static_cast<const u32_vec4*>(p);
#if HY4_IS_GFX12
  return __builtin_bit_cast(wmma_f16_frag, base[half_id]);
#else
  (void)half_id;
  union {
    wmma_f16_frag f;
    u32_vec4 u[2];
  } cvt;
  cvt.u[0] = base[0];
  cvt.u[1] = base[1];
  return cvt.f;
#endif
}

// Load 16 contiguous BF16 values (base 16-byte aligned) into a Wave32 WMMA
// fragment.
HY4_ISA_INLINE wmma_bf16_frag
load_wmma_bf16(const void* p, std::uint32_t half_id) {
  const auto* base = static_cast<const u32_vec4*>(p);
#if HY4_IS_GFX12
  return __builtin_bit_cast(wmma_bf16_frag, base[half_id]);
#else
  (void)half_id;
  union {
    wmma_bf16_frag f;
    u32_vec4 u[2];
  } cvt;
  cvt.u[0] = base[0];
  cvt.u[1] = base[1];
  return cvt.f;
#endif
}

#undef HY4_ISA_INLINE

#endif  // defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)

}  // namespace hy4_isa
