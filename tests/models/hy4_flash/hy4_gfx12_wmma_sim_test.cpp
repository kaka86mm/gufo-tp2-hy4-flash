// Host-side, GPU-free, lane-exact software simulator of the RDNA 3
// (gfx11 / gfx1151) and RDNA 4 (gfx12 / gfx1201) Wave32 & Wave64 WMMA lane
// layouts that the Hy4-Flash kernels rely on, plus the checks that pin down the
// gfx12 port of every kernel family we ship (f16 GEMM, MLA fused attention,
// vision-encoder BF16 attention, MMVQ INT8 GEMV, W8A8 blocked quant GEMM).
//
// Two facts make this worth running on a Mac with no ROCm at all:
//   * the difference between the two ISA generations is *only* the lane
//     packing of the operands and of the accumulators, so it can be modelled
//     with plain arrays and one exact dot product;
//   * a wrong layout is silent on real hardware -- it produces plausible but
//     wrong numbers -- so the only cheap defense is a model that is checked
//     against an exact reference AND against deliberately wrong layouts
//     (subtests 6 and 7), which must FAIL loudly.
//
// Lane layouts modelled (see kernels/rocm/hy4_rdna_isa.hip.hpp):
//   Wave32 16x16x16, lane l, h = l / 16 (0..1), r = l % 16 (0..15):
//     gfx12  A holds A[r, 8*h + k],  B holds B[8*h + k, r], k = 0..7
//            D row = 8*h + j        (j = 0..7), column = r
//     gfx11  A holds A[r, k],        B holds B[k, r],       k = 0..15
//            (both 16-lane halves of the wave carry the same row, which is
//            why gfx12 needs one half-size, non-duplicated fragment)
//            D row = 2*j + h,       column = r
//   Wave64 16x16x16, lane l, q = l / 16 (0..3), r = l % 16:
//     gfx12  A holds A[r, 4*q + k],  B holds B[4*q + k, r], k = 0..3
//            D row = 4*q + j        (j = 0..3), column = r
//
// Build and run (no GPU, no ROCm, no repo headers needed):
//   clang++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
//     tests/models/hy4_flash/hy4_gfx12_wmma_sim_test.cpp -o /tmp/hy4_gfx12_sim
//   /tmp/hy4_gfx12_sim

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Test bookkeeping
// ---------------------------------------------------------------------------

struct Checker {
  bool ok{true};

  void Expect(bool condition, const char* what) {
    if (condition) return;
    std::printf("    FAILED: %s\n", what);
    ok = false;
  }

  // Reports a measured error against its limit; the numbers are printed so a
  // regression is obvious from the log alone.
  void ExpectLe(const char* what, double got, double limit) {
    const bool pass = got <= limit;
    std::printf("    %-46s %10.3e  (limit %.1e) %s\n", what, got, limit,
                pass ? "ok" : "TOO LARGE");
    if (!pass) ok = false;
  }

  void ExpectGt(const char* what, double got, double limit) {
    const bool pass = got > limit;
    std::printf("    %-46s %10.3e  (must exceed %.1e) %s\n", what, got,
                limit, pass ? "ok" : "NOT DETECTED");
    if (!pass) ok = false;
  }
};

// ---------------------------------------------------------------------------
// IEEE binary16 / bfloat16 helpers (bit exact, no FP16 library needed)
// ---------------------------------------------------------------------------

// Half -> float: exact for every encodable value, including subnormals.
float HalfToFloat(std::uint16_t h) {
  const std::uint16_t sign = static_cast<std::uint16_t>(h & 0x8000u);
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t man = h & 0x3ffu;
  float v = 0.0F;
  if (exp == 0) {
    // Subnormal: man * 2^-24, exact in float (man <= 1023).
    v = static_cast<float>(man) * (1.0F / 16777216.0F);
    return sign != 0 ? -v : v;
  }
  if (exp == 0x1fu) {
    std::uint32_t bits = (sign != 0 ? 0x80000000u : 0u) | 0x7f800000u |
                         (man << 13);
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }
  const std::uint32_t bits =
      (sign != 0 ? 0x80000000u : 0u) | ((exp + 112u) << 23) | (man << 13);
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// Round-to-nearest-even float -> half. The values this test builds are all
// exactly representable, so the rounding path exists only for safety.
std::uint16_t HalfFromFloat(float f) {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  std::uint32_t mag = x & 0x7fffffffu;
  if (mag >= 0x7f800000u) {
    return static_cast<std::uint16_t>(
        sign | (mag > 0x7f800000u ? 0x7e00u : 0x7c00u));
  }
  if (mag == 0) return sign;
  const std::int32_t e = static_cast<std::int32_t>(mag >> 23) - 127;
  if (e > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (e < -14) {
    // Subnormal half: units of 2^-24, round half to even.
    const double scaled = std::ldexp(static_cast<double>(mag | 0x800000u),
                                     e - 23 + 24);
    const double rounded = std::floor(scaled + 0.5);
    const double clamped = rounded > 1023.0 ? 1023.0 : rounded;
    return static_cast<std::uint16_t>(sign |
                                      static_cast<std::uint16_t>(clamped));
  }
  std::uint32_t man = (mag & 0x7fffffu) | 0x800000u;  // 24-bit significand
  std::uint32_t sig = man >> 13;                     // 11 bits
  const std::uint32_t rest = man & 0x1fffu;
  if (rest > 0x1000u || (rest == 0x1000u && (sig & 1u) != 0)) ++sig;
  std::int32_t eh = e;
  if (sig == 2048u) {
    sig = 1024u;
    ++eh;
    if (eh > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
  }
  return static_cast<std::uint16_t>(sign |
                                    (static_cast<std::uint16_t>(eh + 15) << 10) |
                                    static_cast<std::uint16_t>(sig - 1024u));
}

// bf16 bits -> float is a plain shift (bf16 keeps the float's high 16 bits).
float Bf16ToFloat(std::uint16_t b) {
  const std::uint32_t bits = static_cast<std::uint32_t>(b) << 16;
  float v = 0.0F;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// float -> bf16, truncating (the conversion used to build test inputs).
std::uint16_t Bf16TruncFromFloat(float f) {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  return static_cast<std::uint16_t>((x >> 16) & 0xffffu);
}

// float -> bf16, round to nearest even: what v_cvt_pk_bf16_f32 (and therefore
// the kernels' __bf16 casts) actually does.
std::uint16_t Bf16RoundFromFloat(float f) {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t low = x & 0x1ffffu;  // 17 bits: tie bit + dropped bits
  std::uint32_t high = x >> 16;
  if (low > 0x10000u || (low == 0x10000u && (high & 1u) != 0)) ++high;
  return static_cast<std::uint16_t>(high & 0xffffu);
}

// ---------------------------------------------------------------------------
// Test inputs on grids that are exactly representable as half / bf16, so the
// only rounding left in a test is the one under test.
// ---------------------------------------------------------------------------

struct Rng {
  std::uint32_t s{0x9e3779b9u};

  std::uint32_t Next() {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
  }

  // Uniform integer in [-range, range].
  int Signed(int range) {
    const std::uint32_t span = static_cast<std::uint32_t>(2 * range + 1);
    return static_cast<int>(Next() % span) - range;
  }
};

// A half drawn from [-1, 1] with full 11-bit significands. The values are
// exact (they came through the conversion once), but the FP32 and FP64 sums of
// their products genuinely differ, which is what the GEMM gates measure.
std::uint16_t HalfRandom(Rng& rng) {
  const int sixtyfourths = rng.Signed(1 << 20);
  return HalfFromFloat(sixtyfourths / 1048576.0F);
}

// k / 64 for |k| <= 64: a bf16 exactly.
std::uint16_t Bf16Grid(int sixtyfourths) {
  return Bf16TruncFromFloat(sixtyfourths / 64.0F);
}

// ---------------------------------------------------------------------------
// Lane-exact hardware models
// ---------------------------------------------------------------------------

// gfx12 Wave32 FP16 f16 x f16 -> f32, 16x16x16. `c` carries C in and D out in
// the gfx12 accumulator layout: lane l (h = l/16, r = l%16) element j is
// (row 8*h + j, column r).
void SimWmmaF16_Gfx12(const std::uint16_t (&a)[32][8],
                      const std::uint16_t (&b)[32][8], float (&c)[32][8]) {
  float A[16][16] = {};
  float B[16][16] = {};
  float C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 8; ++k) {
      A[r][8 * h + k] = HalfToFloat(a[l][k]);
      B[8 * h + k][r] = HalfToFloat(b[l][k]);
    }
    for (int j = 0; j < 8; ++j) C[8 * h + j][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      float acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[8 * h + j][r];
  }
}

// gfx11 Wave32 FP16. Each lane carries all 16 halves of its row, duplicated
// across the two 16-lane halves of the wave (no permlanex16), and the
// accumulator row is 2*j + h.
void SimWmmaF16_Gfx11(const std::uint16_t (&a)[32][16],
                      const std::uint16_t (&b)[32][16], float (&c)[32][8]) {
  float A[16][16] = {};
  float B[16][16] = {};
  float C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 16; ++k) {
      A[r][k] = HalfToFloat(a[l][k]);
      B[k][r] = HalfToFloat(b[l][k]);
    }
    for (int j = 0; j < 8; ++j) C[2 * j + h][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      float acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[2 * j + h][r];
  }
}

// gfx12 Wave32 BF16 x BF16 -> f32. Identical packing to the f16 form; only
// the element interpretation differs (bf16 -> float is a shift, i.e. exact).
void SimWmmaBf16_Gfx12(const std::uint16_t (&a)[32][8],
                       const std::uint16_t (&b)[32][8], float (&c)[32][8]) {
  float A[16][16] = {};
  float B[16][16] = {};
  float C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 8; ++k) {
      A[r][8 * h + k] = Bf16ToFloat(a[l][k]);
      B[8 * h + k][r] = Bf16ToFloat(b[l][k]);
    }
    for (int j = 0; j < 8; ++j) C[8 * h + j][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      float acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[8 * h + j][r];
  }
}

// gfx11 Wave32 BF16 x BF16 -> f32: the duplicated 16-element lane fragment of
// gfx11 and the 2*j + h accumulator row.
void SimWmmaBf16_Gfx11(const std::uint16_t (&a)[32][16],
                       const std::uint16_t (&b)[32][16], float (&c)[32][8]) {
  float A[16][16] = {};
  float B[16][16] = {};
  float C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 16; ++k) {
      A[r][k] = Bf16ToFloat(a[l][k]);
      B[k][r] = Bf16ToFloat(b[l][k]);
    }
    for (int j = 0; j < 8; ++j) C[2 * j + h][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      float acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[2 * j + h][r];
  }
}

// gfx12 Wave32 signed int8 x int8 -> int32 (iu8, clamp on overflow; every
// value here is far inside the int32 range so the clamp never engages).
void SimWmmaI8_W32_Gfx12(const std::int8_t (&a)[32][8],
                         const std::int8_t (&b)[32][8],
                         std::int32_t (&c)[32][8]) {
  std::int32_t A[16][16] = {};
  std::int32_t B[16][16] = {};
  std::int32_t C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 8; ++k) {
      A[r][8 * h + k] = a[l][k];
      B[8 * h + k][r] = b[l][k];
    }
    for (int j = 0; j < 8; ++j) C[8 * h + j][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      std::int32_t acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[8 * h + j][r];
  }
}

// gfx11 Wave32 signed int8 (16 int8 per lane, duplicated halves, row 2*j + h).
void SimWmmaI8_W32_Gfx11(const std::int8_t (&a)[32][16],
                         const std::int8_t (&b)[32][16],
                         std::int32_t (&c)[32][8]) {
  std::int32_t A[16][16] = {};
  std::int32_t B[16][16] = {};
  std::int32_t C[16][16] = {};
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int k = 0; k < 16; ++k) {
      A[r][k] = a[l][k];
      B[k][r] = b[l][k];
    }
    for (int j = 0; j < 8; ++j) C[2 * j + h][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      std::int32_t acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 32; ++l) {
    const int r = l % 16;
    const int h = l / 16;
    for (int j = 0; j < 8; ++j) c[l][j] = C[2 * j + h][r];
  }
}

// gfx12 Wave64 signed int8 (4 int8 per lane; q = l/16 selects the quarter of
// the 16-wide reduction, r = l%16 the column).
void SimWmmaI8_W64_Gfx12(const std::int8_t (&a)[64][4],
                         const std::int8_t (&b)[64][4],
                         std::int32_t (&c)[64][4]) {
  std::int32_t A[16][16] = {};
  std::int32_t B[16][16] = {};
  std::int32_t C[16][16] = {};
  for (int l = 0; l < 64; ++l) {
    const int r = l % 16;
    const int q = l / 16;
    for (int k = 0; k < 4; ++k) {
      A[r][4 * q + k] = a[l][k];
      B[4 * q + k][r] = b[l][k];
    }
    for (int j = 0; j < 4; ++j) C[4 * q + j][r] = c[l][j];
  }
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      std::int32_t acc = C[m][n];
      for (int k = 0; k < 16; ++k) acc += A[m][k] * B[k][n];
      C[m][n] = acc;
    }
  }
  for (int l = 0; l < 64; ++l) {
    const int r = l % 16;
    const int q = l / 16;
    for (int j = 0; j < 4; ++j) c[l][j] = C[4 * q + j][r];
  }
}

// ---------------------------------------------------------------------------
// ISA-agnostic tile adapters: the callers describe the logical 16x16 tiles and
// the adapter packs the fragments of whichever generation is being modelled,
// then unpacks the accumulators in that generation's row order.
// ---------------------------------------------------------------------------

enum class Isa { kGfx11, kGfx12 };

// Accumulator row of element j of a lane whose 16-lane group index is `group`
// (h for Wave32, q for Wave64).
int WmmaRow32(Isa isa, int group, int j) {
  return isa == Isa::kGfx12 ? 8 * group + j : 2 * j + group;
}

int WmmaRow64(int quarter, int j) { return 4 * quarter + j; }

// One 16x16x16 FP16 WMMA step. `a_at(m, k)` / `b_at(k, n)` return half bits.
template <typename AGet, typename BGet>
void WmmaF16(Isa isa, AGet a_at, BGet b_at, float (&c)[32][8]) {
  if (isa == Isa::kGfx12) {
    std::uint16_t a[32][8] = {};
    std::uint16_t b[32][8] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int k = 0; k < 8; ++k) {
        a[l][k] = a_at(r, 8 * h + k);
        b[l][k] = b_at(8 * h + k, r);
      }
    }
    SimWmmaF16_Gfx12(a, b, c);
  } else {
    std::uint16_t a[32][16] = {};
    std::uint16_t b[32][16] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      for (int k = 0; k < 16; ++k) {
        a[l][k] = a_at(r, k);
        b[l][k] = b_at(k, r);
      }
    }
    SimWmmaF16_Gfx11(a, b, c);
  }
}

// One 16x16x16 BF16 WMMA step (bf16 bits in, f32 accumulate).
template <typename AGet, typename BGet>
void WmmaBf16(Isa isa, AGet a_at, BGet b_at, float (&c)[32][8]) {
  if (isa == Isa::kGfx12) {
    std::uint16_t a[32][8] = {};
    std::uint16_t b[32][8] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int k = 0; k < 8; ++k) {
        a[l][k] = a_at(r, 8 * h + k);
        b[l][k] = b_at(8 * h + k, r);
      }
    }
    SimWmmaBf16_Gfx12(a, b, c);
  } else {
    // gfx11 keeps all 16 bf16 of the row in every lane of both 16-lane halves
    // and reports the accumulator row as 2*j + h.
    std::uint16_t a[32][16] = {};
    std::uint16_t b[32][16] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      for (int k = 0; k < 16; ++k) {
        a[l][k] = a_at(r, k);
        b[l][k] = b_at(k, r);
      }
    }
    SimWmmaBf16_Gfx11(a, b, c);
  }
}

// One 16x16x16 signed-int8 WMMA step, Wave32.
template <typename AGet, typename BGet>
void WmmaI8W32(Isa isa, AGet a_at, BGet b_at, std::int32_t (&c)[32][8]) {
  if (isa == Isa::kGfx12) {
    std::int8_t a[32][8] = {};
    std::int8_t b[32][8] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int k = 0; k < 8; ++k) {
        a[l][k] = a_at(r, 8 * h + k);
        b[l][k] = b_at(8 * h + k, r);
      }
    }
    SimWmmaI8_W32_Gfx12(a, b, c);
  } else {
    std::int8_t a[32][16] = {};
    std::int8_t b[32][16] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      for (int k = 0; k < 16; ++k) {
        a[l][k] = a_at(r, k);
        b[l][k] = b_at(k, r);
      }
    }
    SimWmmaI8_W32_Gfx11(a, b, c);
  }
}

// One 16x16x16 signed-int8 WMMA step, Wave64 gfx12.
template <typename AGet, typename BGet>
void WmmaI8W64(AGet a_at, BGet b_at, std::int32_t (&c)[64][4]) {
  std::int8_t a[64][4] = {};
  std::int8_t b[64][4] = {};
  for (int l = 0; l < 64; ++l) {
    const int r = l % 16;
    const int q = l / 16;
    for (int k = 0; k < 4; ++k) {
      a[l][k] = a_at(r, 4 * q + k);
      b[l][k] = b_at(4 * q + k, r);
    }
  }
  SimWmmaI8_W64_Gfx12(a, b, c);
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

bool BitwiseEqual(const float* a, const float* b, std::size_t count) {
  return std::memcmp(a, b, count * sizeof(float)) == 0;
}

double MaxAbsError(const float* got, const double* want, std::size_t count) {
  double worst = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double d = std::fabs(static_cast<double>(got[i]) - want[i]);
    worst = d > worst ? d : worst;
  }
  return worst;
}

double MaxAbsErrorInt(const std::int32_t* got, const std::int32_t* want,
                      std::size_t count) {
  std::int64_t worst = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const std::int64_t d = static_cast<std::int64_t>(got[i]) - want[i];
    const std::int64_t a = d < 0 ? -d : d;
    worst = a > worst ? a : worst;
  }
  return static_cast<double>(worst);
}

double RelL2(const float* got, const double* want, std::size_t count) {
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < count; ++i) {
    const double d = static_cast<double>(got[i]) - want[i];
    num += d * d;
    den += want[i] * want[i];
  }
  if (den == 0.0) return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
  return std::sqrt(num / den);
}

// ---------------------------------------------------------------------------
// Subtest 1: dense / routed FP16 GEMM (hy4_f16_mm, hy4_absorb_f16,
// hy4_proj_gemm). 32x32x64 against FP64, and bit exact between the gfx11 and
// gfx12 lane models: half8 loading, no permlanex16, no half-1 swap,
// wmma_row(h, j) = 8*h + j epilogue.
// ---------------------------------------------------------------------------

bool TestDenseF16Gemm() {
  constexpr int kM = 32;
  constexpr int kN = 32;
  constexpr int kK = 64;
  Checker chk;
  Rng rng{0x5eed0001u};

  std::uint16_t a[kM][kK] = {};
  std::uint16_t b[kK][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int k = 0; k < kK; ++k) a[m][k] = HalfRandom(rng);
  }
  for (int k = 0; k < kK; ++k) {
    for (int n = 0; n < kN; ++n) b[k][n] = HalfRandom(rng);
  }

  double ref[kM][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        acc += static_cast<double>(HalfToFloat(a[m][k])) *
               static_cast<double>(HalfToFloat(b[k][n]));
      }
      ref[m][n] = acc;
    }
  }

  float out12[kM][kN] = {};
  float out11[kM][kN] = {};

  for (int tm = 0; tm < kM / 16; ++tm) {
    for (int tn = 0; tn < kN / 16; ++tn) {
      float c12[32][8] = {};
      float c11[32][8] = {};
      for (int kt = 0; kt < kK / 16; ++kt) {
        std::uint16_t a12[32][8] = {};
        std::uint16_t b12[32][8] = {};
        std::uint16_t a11[32][16] = {};
        std::uint16_t b11[32][16] = {};
        for (int l = 0; l < 32; ++l) {
          const int r = l % 16;
          const int h = l / 16;
          for (int k = 0; k < 8; ++k) {
            // gfx12: one half-size fragment per lane, half h of the k range.
            a12[l][k] = a[tm * 16 + r][kt * 16 + 8 * h + k];
            b12[l][k] = b[kt * 16 + 8 * h + k][tn * 16 + r];
          }
          for (int k = 0; k < 16; ++k) {
            // gfx11: the same row duplicated in both 16-lane halves.
            a11[l][k] = a[tm * 16 + r][kt * 16 + k];
            b11[l][k] = b[kt * 16 + k][tn * 16 + r];
          }
        }
        SimWmmaF16_Gfx12(a12, b12, c12);
        SimWmmaF16_Gfx11(a11, b11, c11);
      }
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          out12[tm * 16 + 8 * h + j][tn * 16 + r] = c12[l][j];
          out11[tm * 16 + 2 * j + h][tn * 16 + r] = c11[l][j];
        }
      }
    }
  }

  chk.ExpectLe("max |gfx12 - FP64| (32x32x64)",
               MaxAbsError(&out12[0][0], &ref[0][0], kM * kN), 1e-3);
  chk.Expect(BitwiseEqual(&out11[0][0], &out12[0][0], kM * kN),
             "gfx11 model and gfx12 model agree bit for bit");
  std::printf("    gfx12[0][0]=%.9f  FP64=%.9f\n",
              static_cast<double>(out12[0][0]), ref[0][0]);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 2: MLA fused attention (hy4_mla_fused / hy4_mla_q8kv).
// 16 query rows x 64 keys x 64 head dim: Q.K^T over four 16-key tiles, online
// softmax with the alpha_s rescale applied to the lane's two 4-wide halves
// (od[0..3] = rows 8h+0..3, ev[0..3] = rows 8h+4..7), then P.V with the
// halved B fragment packed at k0 = 8*h.
// ---------------------------------------------------------------------------

bool TestMlaFusedAttention() {
  constexpr int kRows = 16;
  constexpr int kKeys = 64;
  constexpr int kDim = 64;
  constexpr float kScale = 1.0F / 8.0F;
  Checker chk;
  Rng rng{0x5eed0002u};

  std::uint16_t q[kRows][kDim] = {};
  std::uint16_t k[kKeys][kDim] = {};
  std::uint16_t v[kKeys][kDim] = {};
  for (int i = 0; i < kRows; ++i) {
    for (int d = 0; d < kDim; ++d) q[i][d] = HalfRandom(rng);
  }
  for (int i = 0; i < kKeys; ++i) {
    for (int d = 0; d < kDim; ++d) {
      k[i][d] = HalfRandom(rng);
      v[i][d] = HalfRandom(rng);
    }
  }

  double ref[kRows][kDim] = {};
  for (int i = 0; i < kRows; ++i) {
    double scores[kKeys] = {};
    double worst = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < kKeys; ++j) {
      double acc = 0.0;
      for (int d = 0; d < kDim; ++d) {
        acc += static_cast<double>(HalfToFloat(q[i][d])) *
               static_cast<double>(HalfToFloat(k[j][d]));
      }
      scores[j] = acc * static_cast<double>(kScale);
      worst = scores[j] > worst ? scores[j] : worst;
    }
    double denom = 0.0;
    for (int j = 0; j < kKeys; ++j) {
      scores[j] = std::exp(scores[j] - worst);
      denom += scores[j];
    }
    for (int c = 0; c < kDim; ++c) {
      double acc = 0.0;
      for (int j = 0; j < kKeys; ++j) {
        acc += scores[j] * static_cast<double>(HalfToFloat(v[j][c]));
      }
      ref[i][c] = acc / denom;
    }
  }

  float out12[kRows][kDim] = {};
  float out11[kRows][kDim] = {};

  const auto run = [&](Isa isa, float (&out)[kRows][kDim]) {
    float rowmax[kRows];
    float denom[kRows];
    float alpha[kRows];
    for (int i = 0; i < kRows; ++i) {
      rowmax[i] = -std::numeric_limits<float>::infinity();
      denom[i] = 0.0F;
      alpha[i] = 0.0F;
    }
    // One output-accumulator register set per 16-column tile of O.
    float acc[kDim / 16][32][8] = {};

    for (int tile = 0; tile < kKeys / 16; ++tile) {
      float s[32][8] = {};
      for (int d0 = 0; d0 < kDim; d0 += 16) {
        WmmaF16(
            isa, [&](int m, int kk) { return q[m][d0 + kk]; },
            [&](int kk, int n) { return k[tile * 16 + n][d0 + kk]; }, s);
      }
      float score[kRows][16] = {};
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          score[WmmaRow32(isa, h, j)][r] = s[l][j] * kScale;
        }
      }
      // Online softmax: one new row maximum per query row, the alpha factor
      // rescaling everything accumulated so far.
      for (int i = 0; i < kRows; ++i) {
        float tile_max = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < 16; ++j) {
          tile_max = score[i][j] > tile_max ? score[i][j] : tile_max;
        }
        const float newmax = std::max(rowmax[i], tile_max);
        const float a =
            tile == 0 ? 0.0F : std::exp(rowmax[i] - newmax);
        float sum = 0.0F;
        for (int j = 0; j < 16; ++j) sum += std::exp(score[i][j] - newmax);
        denom[i] = a * denom[i] + sum;
        alpha[i] = a;
        rowmax[i] = newmax;
      }
      // od[4] / ev[4]: the lane's eight accumulators are two 4-wide halves,
      // each rescaled by alpha_s[8*h + i] as the kernel's epilogue does.
      for (int t = 0; t < kDim / 16; ++t) {
        for (int l = 0; l < 32; ++l) {
          const int h = l / 16;
          for (int i = 0; i < 4; ++i) {
            acc[t][l][i] *= alpha[WmmaRow32(isa, h, i)];
            acc[t][l][4 + i] *= alpha[WmmaRow32(isa, h, 4 + i)];
          }
        }
      }
      // P = exp(S - m) as halves, the A operand of the P.V step.
      std::uint16_t p[kRows][16] = {};
      for (int i = 0; i < kRows; ++i) {
        for (int j = 0; j < 16; ++j) {
          p[i][j] = HalfFromFloat(std::exp(score[i][j] - rowmax[i]));
        }
      }
      for (int c0 = 0; c0 < kDim; c0 += 16) {
        WmmaF16(
            isa, [&](int m, int kk) { return p[m][kk]; },
            [&](int kk, int n) { return v[tile * 16 + kk][c0 + n]; },
            acc[c0 / 16]);
      }
    }
    for (int t = 0; t < kDim / 16; ++t) {
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          const int row = WmmaRow32(isa, h, j);
          out[row][t * 16 + r] = acc[t][l][j] / denom[row];
        }
      }
    }
  };

  run(Isa::kGfx12, out12);
  run(Isa::kGfx11, out11);

  chk.ExpectLe("rel_l2 |gfx12 - FP64 attention|",
               RelL2(&out12[0][0], &ref[0][0], kRows * kDim), 1e-3);
  chk.Expect(BitwiseEqual(&out11[0][0], &out12[0][0], kRows * kDim),
             "gfx11 model and gfx12 model agree bit for bit");
  std::printf("    gfx12[0][0]=%.9f  FP64=%.9f\n",
              static_cast<double>(out12[0][0]), ref[0][0]);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 3: vision-encoder V3/V4 BF16 attention (vision_encoder.hip).
// 16 queries x 32 keys x 64 head dim: BF16 Q.K^T, row max and denominator by
// the width-16 butterfly across lane%16, the epilogue transposing the tile
// through sP[8*h + j][col] into the P.V A-fragment, and a BF16 P.V.
//
// V is built with a strong common mode (a per-column value every key shares)
// plus a key-varying part of about a fifth of it. The common mode only scales
// the bf16 rounding of the probabilities -- which is the kernel's own BF16
// P.V numerics, not a layout error -- so the FP64 gate stays reachable, while
// any error in *which* key row feeds the product still moves the result by the
// varying part, an order of magnitude above the 2e-3 gate.
// ---------------------------------------------------------------------------

// Faithful model of a width-16 __shfl_xor butterfly: each of the 16 lanes ends
// with the reduction of the group. Indices are the lanes' r = lane % 16.
float ButterflyMax16(const float (&v)[16]) {
  float lane[16];
  std::memcpy(lane, v, sizeof(lane));
  for (int stride = 8; stride >= 1; stride >>= 1) {
    float next[16];
    for (int l = 0; l < 16; ++l) {
      next[l] = std::max(lane[l], lane[l ^ stride]);
    }
    std::memcpy(lane, next, sizeof(lane));
  }
  return lane[0];
}

float ButterflySum16(const float (&v)[16]) {
  float lane[16];
  std::memcpy(lane, v, sizeof(lane));
  for (int stride = 8; stride >= 1; stride >>= 1) {
    float next[16];
    for (int l = 0; l < 16; ++l) {
      next[l] = lane[l] + lane[l ^ stride];
    }
    std::memcpy(lane, next, sizeof(lane));
  }
  return lane[0];
}

bool TestVisionBf16Attention() {
  constexpr int kRows = 16;
  constexpr int kKeys = 32;
  constexpr int kDim = 64;
  constexpr float kScale = 1.0F / 8.0F;
  Checker chk;
  Rng rng{0x5eed0003u};

  std::uint16_t q[kRows][kDim] = {};
  std::uint16_t k[kKeys][kDim] = {};
  std::uint16_t v[kKeys][kDim] = {};
  for (int i = 0; i < kRows; ++i) {
    for (int d = 0; d < kDim; ++d) q[i][d] = Bf16Grid(rng.Signed(64));
  }
  int common[kDim] = {};
  for (int d = 0; d < kDim; ++d) {
    const int magnitude = 40 + std::abs(rng.Signed(24));
    common[d] = (d % 2 == 0 ? 1 : -1) * (magnitude > 64 ? 64 : magnitude);
  }
  for (int i = 0; i < kKeys; ++i) {
    for (int d = 0; d < kDim; ++d) {
      k[i][d] = Bf16Grid(rng.Signed(64));
      // 40..64 plus +-16 sixtenths of 1/64 stays inside |k| <= 64, so
      // every value is an exact bf16.
      v[i][d] = Bf16Grid(common[d] + rng.Signed(16));
    }
  }

  double ref[kRows][kDim] = {};
  for (int i = 0; i < kRows; ++i) {
    double scores[kKeys] = {};
    double worst = -std::numeric_limits<double>::infinity();
    for (int j = 0; j < kKeys; ++j) {
      double acc = 0.0;
      for (int d = 0; d < kDim; ++d) {
        acc += static_cast<double>(Bf16ToFloat(q[i][d])) *
               static_cast<double>(Bf16ToFloat(k[j][d]));
      }
      scores[j] = acc * static_cast<double>(kScale);
      worst = scores[j] > worst ? scores[j] : worst;
    }
    double denom = 0.0;
    for (int j = 0; j < kKeys; ++j) {
      scores[j] = std::exp(scores[j] - worst);
      denom += scores[j];
    }
    for (int c = 0; c < kDim; ++c) {
      double acc = 0.0;
      for (int j = 0; j < kKeys; ++j) {
        acc += scores[j] * static_cast<double>(Bf16ToFloat(v[j][c]));
      }
      ref[i][c] = acc / denom;
    }
  }

  float out12[kRows][kDim] = {};
  float out11[kRows][kDim] = {};

  const auto run = [&](Isa isa, float (&out)[kRows][kDim]) {
    float rowmax[kRows];
    float denom[kRows];
    float alpha[kRows];
    for (int i = 0; i < kRows; ++i) {
      rowmax[i] = -std::numeric_limits<float>::infinity();
      denom[i] = 0.0F;
      alpha[i] = 0.0F;
    }
    float acc[kDim / 16][32][8] = {};

    for (int tile = 0; tile < kKeys / 16; ++tile) {
      float s[32][8] = {};
      for (int d0 = 0; d0 < kDim; d0 += 16) {
        WmmaBf16(
            isa, [&](int m, int kk) { return q[m][d0 + kk]; },
            [&](int kk, int n) { return k[tile * 16 + n][d0 + kk]; }, s);
      }
      float score[kRows][16] = {};
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          score[WmmaRow32(isa, h, j)][r] = s[l][j] * kScale;
        }
      }
      // Row max / denominator: the 16 keys of one query row live in the 16
      // lanes with the same group index (lane % 16 covers the keys), so the
      // butterfly runs over lane % 16.
      for (int h = 0; h < 2; ++h) {
        for (int j = 0; j < 8; ++j) {
          const int row = WmmaRow32(isa, h, j);
          float part[16] = {};
          for (int r = 0; r < 16; ++r) part[r] = score[row][r];
          const float tile_max = ButterflyMax16(part);
          const float newmax = std::max(rowmax[row], tile_max);
          const float a =
              tile == 0 ? 0.0F : std::exp(rowmax[row] - newmax);
          for (int r = 0; r < 16; ++r) {
            part[r] = std::exp(score[row][r] - newmax);
          }
          const float sum = ButterflySum16(part);
          denom[row] = a * denom[row] + sum;
          alpha[row] = a;
          rowmax[row] = newmax;
        }
      }
      for (int t = 0; t < kDim / 16; ++t) {
        for (int l = 0; l < 32; ++l) {
          const int h = l / 16;
          for (int i = 0; i < 4; ++i) {
            acc[t][l][i] *= alpha[WmmaRow32(isa, h, i)];
            acc[t][l][4 + i] *= alpha[WmmaRow32(isa, h, 4 + i)];
          }
        }
      }
      // Epilogue: the probabilities leave the accumulator lane-major form and
      // are written to the shared tile at sP[row][col] with the gfx12 row
      // formula, then reloaded as the A fragment of the P.V step.
      std::uint16_t sP[16][16] = {};
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          const int row = WmmaRow32(isa, h, j);
          sP[row][r] = Bf16RoundFromFloat(std::exp(score[row][r] - rowmax[row]));
        }
      }
      for (int c0 = 0; c0 < kDim; c0 += 16) {
        WmmaBf16(
            isa, [&](int m, int kk) { return sP[m][kk]; },
            [&](int kk, int n) { return v[tile * 16 + kk][c0 + n]; },
            acc[c0 / 16]);
      }
    }
    for (int t = 0; t < kDim / 16; ++t) {
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          const int row = WmmaRow32(isa, h, j);
          out[row][t * 16 + r] = acc[t][l][j] / denom[row];
        }
      }
    }
  };

  run(Isa::kGfx12, out12);
  run(Isa::kGfx11, out11);

  chk.ExpectLe("rel_l2 |gfx12 - FP64 bf16 attention|",
               RelL2(&out12[0][0], &ref[0][0], kRows * kDim), 2e-3);
  chk.Expect(BitwiseEqual(&out11[0][0], &out12[0][0], kRows * kDim),
             "gfx11 model and gfx12 model agree bit for bit");
  std::printf("    gfx12[0][0]=%.9f  FP64=%.9f\n",
              static_cast<double>(out12[0][0]), ref[0][0]);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 4: MMVQ INT8 zero-padded Q8_0 GEMV (mmvq.hip.cpp).
// The sixteen outputs of a tile are the accumulator's *rows*, so the weights are
// the A operand and the quantized input the B operand. The gfx12 fragments are
// half size, so a 16-wide reduction runs with only eight live int8 lanes:
// half == 0 holds the eight quantized weights (A) / input values (B), half == 1
// holds zeros -- the zero padding that lets the same 16x16x16 form serve an
// 8-element group. The per-output Q8_0 scale is fetched with shfl from lane
// 8*h + i, and the result is stored at out = sub*16 + 8*h + i.
// ---------------------------------------------------------------------------

bool TestMmvqQ8Gemv() {
  constexpr int kOutputs = 64;  // 4 subtiles of 16 outputs
  constexpr int kLive = 8;      // int8s that actually take part
  Checker chk;
  Rng rng{0x5eed0004u};

  std::int8_t x[kLive] = {};
  for (int i = 0; i < kLive; ++i) x[i] = static_cast<std::int8_t>(rng.Signed(64));
  const float d_x = 0.004F;

  std::int8_t w[kOutputs][kLive] = {};
  float d_w[kOutputs] = {};
  for (int n = 0; n < kOutputs; ++n) {
    for (int i = 0; i < kLive; ++i) {
      w[n][i] = static_cast<std::int8_t>(rng.Signed(64));
    }
    d_w[n] = 0.002F + 0.0001F * static_cast<float>(n % 7);
  }

  float out[kOutputs] = {};
  for (int sub = 0; sub < kOutputs / 16; ++sub) {
    // B: 8*h + k selects the k-th live weight of output row r; half 1 is zero
    // padding, which is exactly the gfx12 halved-fragment convention.
    std::int8_t a[32][8] = {};
    std::int8_t b[32][8] = {};
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int kk = 0; kk < 8; ++kk) {
        // A carries the weights of this tile's outputs (rows), B the input
        // rows (columns, identical for every lane); the k > 7 half is padding.
        a[l][kk] = h == 0 ? w[sub * 16 + r][kk] : 0;
        b[l][kk] = h == 0 ? x[kk] : 0;
      }
    }
    std::int32_t c[32][8] = {};
    SimWmmaI8_W32_Gfx12(a, b, c);

    // The lanes' scale registers hold the output scales (lanes 0..15), and the
    // epilogue fetches the one belonging to row 8*h + i.
    float scale_reg[32] = {};
    for (int l = 0; l < 16; ++l) scale_reg[l] = d_w[sub * 16 + l];
    for (int l = 0; l < 32; ++l) {
      const int h = l / 16;
      for (int i = 0; i < 8; ++i) {
        const float scales_i = scale_reg[8 * h + i];
        out[sub * 16 + 8 * h + i] = static_cast<float>(c[l][i]) * d_x * scales_i;
      }
    }
  }

  std::vector<double> ref(kOutputs);
  for (int n = 0; n < kOutputs; ++n) {
    std::int64_t dot = 0;
    for (int i = 0; i < kLive; ++i) dot += static_cast<std::int64_t>(x[i]) * w[n][i];
    ref[n] = static_cast<double>(dot) * static_cast<double>(d_x) *
             static_cast<double>(d_w[n]);
  }
  chk.ExpectLe("max |gfx12 - reference| (64 outputs)",
               MaxAbsError(out, ref.data(), kOutputs), 1e-5);
  std::printf("    out[0]=%.9f  ref[0]=%.9f\n", static_cast<double>(out[0]),
              ref[0]);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 5: W8A8 blocked quant GEMM, Wave32 and Wave64
// (prefill_quant_gemm.hpp / kernels.hip.cpp). Both waves must reproduce the
// integer reference exactly: an int32 accumulate has no room for drift.
// ---------------------------------------------------------------------------

bool TestW8a8BlockedGemm() {
  Checker chk;
  Rng rng{0x5eed0005u};

  std::int8_t a[16][16] = {};
  std::int8_t b[16][16] = {};
  for (int m = 0; m < 16; ++m) {
    for (int k = 0; k < 16; ++k) a[m][k] = static_cast<std::int8_t>(rng.Signed(100));
  }
  for (int k = 0; k < 16; ++k) {
    for (int n = 0; n < 16; ++n) b[k][n] = static_cast<std::int8_t>(rng.Signed(100));
  }

  std::int32_t ref[16][16] = {};
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 16; ++n) {
      std::int32_t acc = 0;
      for (int k = 0; k < 16; ++k) acc += a[m][k] * b[k][n];
      ref[m][n] = acc;
    }
  }

  std::int32_t out12[16][16] = {};
  std::int32_t out11[16][16] = {};
  {
    std::int32_t c[32][8] = {};
    WmmaI8W32(Isa::kGfx12, [&](int m, int k) { return a[m][k]; },
              [&](int k, int n) { return b[k][n]; }, c);
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int j = 0; j < 8; ++j) out12[WmmaRow32(Isa::kGfx12, h, j)][r] = c[l][j];
    }
  }
  {
    std::int32_t c[32][8] = {};
    WmmaI8W32(Isa::kGfx11, [&](int m, int k) { return a[m][k]; },
              [&](int k, int n) { return b[k][n]; }, c);
    for (int l = 0; l < 32; ++l) {
      const int r = l % 16;
      const int h = l / 16;
      for (int j = 0; j < 8; ++j) out11[WmmaRow32(Isa::kGfx11, h, j)][r] = c[l][j];
    }
  }
  std::int32_t out64[16][16] = {};
  {
    std::int32_t c[64][4] = {};
    WmmaI8W64([&](int m, int k) { return a[m][k]; },
              [&](int k, int n) { return b[k][n]; }, c);
    for (int l = 0; l < 64; ++l) {
      const int r = l % 16;
      const int q = l / 16;
      for (int j = 0; j < 4; ++j) out64[WmmaRow64(q, j)][r] = c[l][j];
    }
  }

  chk.ExpectLe("max |Wave32 gfx12 - int32 reference|",
               MaxAbsErrorInt(&out12[0][0], &ref[0][0], 256), 0.0);
  chk.ExpectLe("max |Wave64 gfx12 - int32 reference|",
               MaxAbsErrorInt(&out64[0][0], &ref[0][0], 256), 0.0);
  chk.ExpectLe("max |Wave32 gfx11 - int32 reference|",
               MaxAbsErrorInt(&out11[0][0], &ref[0][0], 256), 0.0);
  std::printf("    ref[0][0]=%d  wave32=%d  wave64=%d\n", ref[0][0],
              out12[0][0], out64[0][0]);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 6: negative regression -- the gfx11 accumulator row formula (2*j + h)
// read on a gfx12 fragment must be caught. This is the proof that the model
// distinguishes the two layouts instead of just agreeing with itself.
// ---------------------------------------------------------------------------

bool TestNegativeRowFormula() {
  constexpr int kM = 32;
  constexpr int kN = 32;
  constexpr int kK = 64;
  Checker chk;
  Rng rng{0x5eed0006u};

  std::uint16_t a[kM][kK] = {};
  std::uint16_t b[kK][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int k = 0; k < kK; ++k) a[m][k] = HalfRandom(rng);
  }
  for (int k = 0; k < kK; ++k) {
    for (int n = 0; n < kN; ++n) b[k][n] = HalfRandom(rng);
  }

  double ref[kM][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        acc += static_cast<double>(HalfToFloat(a[m][k])) *
               static_cast<double>(HalfToFloat(b[k][n]));
      }
      ref[m][n] = acc;
    }
  }

  // Correct fragments, wrong epilogue: read the accumulator as if this were
  // gfx11 (row = 2*j + h) instead of gfx12 (row = 8*h + j).
  float wrong[kM][kN] = {};
  for (int tm = 0; tm < kM / 16; ++tm) {
    for (int tn = 0; tn < kN / 16; ++tn) {
      float c[32][8] = {};
      for (int kt = 0; kt < kK / 16; ++kt) {
        std::uint16_t a12[32][8] = {};
        std::uint16_t b12[32][8] = {};
        for (int l = 0; l < 32; ++l) {
          const int r = l % 16;
          const int h = l / 16;
          for (int k = 0; k < 8; ++k) {
            a12[l][k] = a[tm * 16 + r][kt * 16 + 8 * h + k];
            b12[l][k] = b[kt * 16 + 8 * h + k][tn * 16 + r];
          }
        }
        SimWmmaF16_Gfx12(a12, b12, c);
      }
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          wrong[tm * 16 + 2 * j + h][tn * 16 + r] = c[l][j];
        }
      }
    }
  }

  const double err = MaxAbsError(&wrong[0][0], &ref[0][0], kM * kN);
  chk.ExpectGt("gfx11 row formula (2*j+h) on gfx12", err, 1.0);
  return chk.ok;
}

// ---------------------------------------------------------------------------
// Subtest 7: negative regression -- feeding the un-split k = 0..7 into the
// second half (h == 1) instead of k = 8..15 must be caught, i.e. the A/B
// half-split of the gfx12 fragment is genuinely required.
// ---------------------------------------------------------------------------

bool TestNegativeHalfSplit() {
  constexpr int kM = 32;
  constexpr int kN = 32;
  constexpr int kK = 64;
  Checker chk;
  Rng rng{0x5eed0007u};

  std::uint16_t a[kM][kK] = {};
  std::uint16_t b[kK][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int k = 0; k < kK; ++k) a[m][k] = HalfRandom(rng);
  }
  for (int k = 0; k < kK; ++k) {
    for (int n = 0; n < kN; ++n) b[k][n] = HalfRandom(rng);
  }

  double ref[kM][kN] = {};
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        acc += static_cast<double>(HalfToFloat(a[m][k])) *
               static_cast<double>(HalfToFloat(b[k][n]));
      }
      ref[m][n] = acc;
    }
  }

  // Wrong fragments: every lane loads halves 0..7 and writes them into both
  // halves of the fragment, which is the classic "forgot to offset by
  // half * 8" porting bug.
  float wrong[kM][kN] = {};
  for (int tm = 0; tm < kM / 16; ++tm) {
    for (int tn = 0; tn < kN / 16; ++tn) {
      float c[32][8] = {};
      for (int kt = 0; kt < kK / 16; ++kt) {
        std::uint16_t a12[32][8] = {};
        std::uint16_t b12[32][8] = {};
        for (int l = 0; l < 32; ++l) {
          const int r = l % 16;
          for (int k = 0; k < 8; ++k) {
            a12[l][k] = a[tm * 16 + r][kt * 16 + k];
            b12[l][k] = b[kt * 16 + k][tn * 16 + r];
          }
        }
        SimWmmaF16_Gfx12(a12, b12, c);
      }
      for (int l = 0; l < 32; ++l) {
        const int r = l % 16;
        const int h = l / 16;
        for (int j = 0; j < 8; ++j) {
          wrong[tm * 16 + 8 * h + j][tn * 16 + r] = c[l][j];
        }
      }
    }
  }

  const double err = MaxAbsError(&wrong[0][0], &ref[0][0], kM * kN);
  chk.ExpectGt("un-split A/B halves (k = 0..7 twice)", err, 1.0);
  return chk.ok;
}

}  // namespace

int main() {
  std::printf("Hy4-Flash gfx12 WMMA lane-exact simulator\n");
  std::printf("  model: Wave32 16x16x16 (f16/bf16/iu8) + Wave64 16x16x16 (iu8)\n");
  std::printf("  gfx11 accumulators: row = 2*j + h / 4*j + q\n");
  std::printf("  gfx12 accumulators: row = 8*h + j / 4*q + j\n\n");

  struct Case {
    const char* name;
    bool (*fn)();
  };
  const Case cases[] = {
      {"dense/routed FP16 GEMM (32x32x64)", TestDenseF16Gemm},
      {"MLA fused attention (16 heads x 64 keys x 64 D)",
       TestMlaFusedAttention},
      {"vision BF16 attention (16 q x 32 keys x 64 D)",
       TestVisionBf16Attention},
      {"MMVQ INT8 zero-padded Q8_0 GEMV", TestMmvqQ8Gemv},
      {"W8A8 blocked quant GEMM (Wave32 + Wave64)", TestW8a8BlockedGemm},
      {"negative: gfx11 row formula on gfx12", TestNegativeRowFormula},
      {"negative: un-split A/B input halves", TestNegativeHalfSplit},
  };

  int failures = 0;
  int index = 0;
  for (const Case& c : cases) {
    ++index;
    std::printf("[%d/%zu] %s\n", index, sizeof(cases) / sizeof(cases[0]),
                c.name);
    const bool ok = c.fn();
    std::printf("    => %s\n\n", ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
  }

  if (failures == 0) {
    std::printf("all %zu subtests PASS\n", sizeof(cases) / sizeof(cases[0]));
    return 0;
  }
  std::printf("%d of %zu subtests FAILED\n", failures,
              sizeof(cases) / sizeof(cases[0]));
  return 1;
}
