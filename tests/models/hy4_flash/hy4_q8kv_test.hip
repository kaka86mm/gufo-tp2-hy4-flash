// Parity and microbenchmark suite for the Q8 KV (672 B/row) MLA kernels.
//
// Every Q8 kernel is checked against the F16 kernel it replaces, on the same
// stored bytes: c_kv parity is judged by cosine similarity and relative L2
// (Q8_0 is lossy), the RoPE keys and the tree compaction are checked
// bit-exactly, and every attention output is checked for NaN. Timings compare
// the Q8 path with the F16 path over the same inputs.
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// The kernel file's Hy4Q8KvRow: hy4_ops.hpp declares the Q8 entry points over
// void* so the layout lives with the kernels, and the test asserts the same
// bytes here.
struct alignas(16) Hy4Q8KvRow {
  std::int8_t qs[512];
  __half scales[16];
  __half kpe[64];
};
static_assert(sizeof(Hy4Q8KvRow) == 672, "Q8 KV row must be 672 bytes");
static_assert(sizeof(Hy4Q8KvRow) == 42 * 16, "row must be 42 uint4");
static_assert(offsetof(Hy4Q8KvRow, scales) == 512, "scales at byte 512");
static_assert(offsetof(Hy4Q8KvRow, kpe) == 544, "kpe at byte 544");

constexpr std::uint32_t kDk = 576;
constexpr std::uint32_t kDv = 512;
constexpr std::uint32_t kRot = 64;
constexpr float kTheta = 10000.0f;
constexpr float kEps = 1e-6f;

void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

struct Rng {
  std::uint32_t s;
  explicit Rng(std::uint32_t seed) : s(seed) {}
  // Uniform in [-1, 1).
  float Next() {
    s = s * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<std::int32_t>(s >> 8) - 8388608) /
           8388608.0f;
  }
  std::uint32_t Below(std::uint32_t n) {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) % n;
  }
};

template <typename T>
struct Dev {
  T* p{nullptr};
  Dev() = default;
  explicit Dev(std::size_t n) {
    Require(hipMalloc(&p, (n == 0 ? 1 : n) * sizeof(T)) == hipSuccess,
            "hipMalloc");
  }
  ~Dev() {
    if (p != nullptr) (void)hipFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  Dev(Dev&& other) noexcept : p(other.p) { other.p = nullptr; }
  Dev& operator=(Dev&& other) noexcept {
    if (this != &other) {
      if (p != nullptr) (void)hipFree(p);
      p = other.p;
      other.p = nullptr;
    }
    return *this;
  }
  void CopyIn(const void* src, std::size_t n) {
    Require(hipMemcpy(p, src, n * sizeof(T), hipMemcpyHostToDevice) ==
                hipSuccess,
            "copy in");
  }
  void CopyOut(void* dst, std::size_t n) const {
    Require(hipMemcpy(dst, p, n * sizeof(T), hipMemcpyDeviceToHost) ==
                hipSuccess,
            "copy out");
  }
  void CopyFrom(const Dev& src, std::size_t n) {
    Require(hipMemcpy(p, src.p, n * sizeof(T), hipMemcpyDeviceToDevice) ==
                hipSuccess,
            "copy dev");
  }
};

struct Parity {
  double cos{1.0};
  double rel_l2{0.0};
  float max_abs{0.0f};
  bool nan{false};
  std::uint64_t count{0};
};

Parity Compare(const float* got, const float* ref, std::size_t n) {
  Parity p;
  double dot = 0.0, ng = 0.0, nr = 0.0, d2 = 0.0;
  p.count = n;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = got[i];
    const double r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) p.nan = true;
    dot += g * r;
    ng += g * g;
    nr += r * r;
    d2 += (g - r) * (g - r);
    const float da = static_cast<float>(std::fabs(g - r));
    if (da > p.max_abs) p.max_abs = da;
  }
  p.cos = (ng > 0.0 && nr > 0.0) ? dot / std::sqrt(ng * nr) : 1.0;
  p.rel_l2 = nr > 0.0 ? std::sqrt(d2 / nr) : 0.0;
  return p;
}

Parity CompareRows(const std::vector<__half>& got, const std::vector<__half>& ref,
                   std::size_t rows, std::size_t row_len, std::size_t offset,
                   std::size_t width) {
  std::vector<float> g(std::size_t(rows) * width);
  std::vector<float> r(g.size());
  for (std::size_t i = 0; i < rows; ++i) {
    for (std::size_t j = 0; j < width; ++j) {
      g[i * width + j] = __half2float(got[i * row_len + offset + j]);
      r[i * width + j] = __half2float(ref[i * row_len + offset + j]);
    }
  }
  return Compare(g.data(), r.data(), g.size());
}

void Report(const char* name, const Parity& p) {
  std::printf("  %-40s cos=%.8f rel_l2=%.3e max_abs=%.3e nan=%d\n", name,
              p.cos, p.rel_l2, static_cast<double>(p.max_abs),
              p.nan ? 1 : 0);
  std::fflush(stdout);
}

void RequireParity(const char* what, const Parity& p, double min_cos,
                   double max_rel_l2) {
  Report(what, p);
  if (p.nan) {
    std::fprintf(stderr, "%s: NaN/Inf in output\n", what);
    throw std::runtime_error(what);
  }
  if (p.cos < min_cos) {
    std::fprintf(stderr, "%s: cos %.8f < %.8f\n", what, p.cos, min_cos);
    throw std::runtime_error(what);
  }
  if (p.rel_l2 > max_rel_l2) {
    std::fprintf(stderr, "%s: rel_l2 %.3e > %.3e\n", what, p.rel_l2,
                 max_rel_l2);
    throw std::runtime_error(what);
  }
}

void RequireNoNan(const float* x, std::size_t n, const char* what) {
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) {
      std::fprintf(stderr, "%s: non-finite at %zu\n", what, i);
      throw std::runtime_error(what);
    }
  }
}

struct Timer {
  hipEvent_t a{nullptr}, b{nullptr};
  Timer() {
    Require(hipEventCreate(&a) == hipSuccess, "event a");
    Require(hipEventCreate(&b) == hipSuccess, "event b");
  }
  ~Timer() {
    (void)hipEventDestroy(a);
    (void)hipEventDestroy(b);
  }
  void Begin() { Require(hipEventRecord(a) == hipSuccess, "record a"); }
  float EndMs() {
    Require(hipEventRecord(b) == hipSuccess, "record b");
    Require(hipEventSynchronize(b) == hipSuccess, "sync b");
    float ms = 0.0f;
    Require(hipEventElapsedTime(&ms, a, b) == hipSuccess, "elapsed");
    return ms;
  }
};

template <typename Fn>
float BenchMs(Fn fn, int iters) {
  fn();
  Require(hipDeviceSynchronize() == hipSuccess, "bench warmup");
  Timer t;
  t.Begin();
  for (int i = 0; i < iters; ++i) fn();
  return t.EndMs() / static_cast<float>(iters);
}

void BenchReport(const char* name, float q8_ms, float f16_ms) {
  std::printf("  %-40s q8=%8.3f ms  f16=%8.3f ms  ratio=%.3f\n", name,
              static_cast<double>(q8_ms), static_cast<double>(f16_ms),
              q8_ms > 0.0f ? static_cast<double>(f16_ms / q8_ms) : 0.0);
  std::fflush(stdout);
}

// ABBA-interleaved A/B timing, keeping the best round per kernel: the GPU is
// shared with the serving process, so a single back-to-back pair would report
// whichever kernel ran while the other tenant was idle.
template <typename FnA, typename FnB>
void BenchPair(const char* name, FnA q8, FnB f16, int iters) {
  float q8_best = 1.0e9f;
  float f16_best = 1.0e9f;
  for (int round = 0; round < 3; ++round) {
    if ((round & 1) == 0) {
      q8_best = std::min(q8_best, BenchMs(q8, iters));
      f16_best = std::min(f16_best, BenchMs(f16, iters));
    } else {
      f16_best = std::min(f16_best, BenchMs(f16, iters));
      q8_best = std::min(q8_best, BenchMs(q8, iters));
    }
  }
  BenchReport(name, q8_best, f16_best);
}

// ---------------------------------------------------------------------------
// KV store: RMSNorm + Q8_0 groups + exact FP16 RoPE
// ---------------------------------------------------------------------------
struct StoreFixture {
  std::uint32_t tokens{0};
  std::uint32_t ring{0};
  std::uint32_t row0{0};
  std::vector<float> kv;
  std::vector<float> norm;
  Dev<float> d_kv;
  Dev<float> d_norm;
  Dev<__half> f16;
  Dev<Hy4Q8KvRow> q8;
  Dev<std::int32_t> sel;

  void Build(std::uint32_t n_tokens, std::uint32_t ring_rows, std::uint32_t r0,
             std::uint32_t seed, bool gaussian) {
    tokens = n_tokens;
    ring = ring_rows;
    row0 = r0;
    Rng rng(seed);
    kv.resize(std::size_t(n_tokens) * kDk);
    norm.resize(kDv);
    for (std::size_t i = 0; i < kv.size(); ++i) {
      if (gaussian) {
        // Sum of four uniforms: a cheap bell-shaped latent.
        kv[i] = 0.25f * (rng.Next() + rng.Next() + rng.Next() + rng.Next());
      } else {
        kv[i] = 0.5f * rng.Next();
      }
    }
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.85f + 0.3f * std::fabs(rng.Next());
    d_kv = Dev<float>(kv.size());
    d_norm = Dev<float>(norm.size());
    d_kv.CopyIn(kv.data(), kv.size());
    d_norm.CopyIn(norm.data(), norm.size());
    // A ring 0 store writes rows row0 .. row0+tokens-1.
    const std::uint32_t rows = ring_rows != 0u ? ring_rows : (r0 + n_tokens);
    f16 = Dev<__half>(std::size_t(rows) * kDk);
    q8 = Dev<Hy4Q8KvRow>(rows);
    sel = Dev<std::int32_t>(n_tokens);
    std::vector<std::int32_t> h_sel(n_tokens);
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      h_sel[t] = static_cast<std::int32_t>(ring_rows != 0u
                                               ? (r0 + t) % ring_rows
                                               : r0 + t);
    }
    sel.CopyIn(h_sel.data(), h_sel.size());
  }

  void StoreBoth() {
    Require(hy4_kv_store_ring_f16(d_kv.p, d_norm.p, f16.p, tokens, kDk, kDv,
                                  kRot, 0u, row0, ring, kTheta, kEps) == 1,
            "f16 store");
    Require(hy4_kv_store_q8kv(d_kv.p, d_norm.p, q8.p, tokens, kDk, kDv, kRot,
                              0u, row0, ring, kTheta, kEps) == 1,
            "q8 store");
    Require(hipDeviceSynchronize() == hipSuccess, "sync store");
  }

  // Dequantise the stored Q8 rows back to packed FP16 key rows.
  std::vector<__half> Gather() const {
    Dev<__half> out(std::size_t(tokens) * kDk);
    // A linear store (ring 0) wrote rows row0..row0+tokens-1, which is the
    // direct order the null selection reads back.
    const std::int32_t* s = ring != 0u ? sel.p : nullptr;
    Require(hy4_dfly_gather_q8kv_to_half(q8.p, s, tokens, kDk,
                                         ring != 0u ? ring : 1u, out.p) == 1,
            "q8 gather");
    std::vector<__half> got(std::size_t(tokens) * kDk);
    out.CopyOut(got.data(), got.size());
    return got;
  }

  std::vector<__half> F16Rows() const {
    // The F16 store wrote the same rows the Q8 store did, so pick them out in
    // the same order the gather returns them.
    const std::uint32_t rows = ring != 0u ? ring : (row0 + tokens);
    std::vector<__half> all(std::size_t(rows) * kDk);
    f16.CopyOut(all.data(), all.size());
    std::vector<__half> out(std::size_t(tokens) * kDk);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::uint32_t src = ring != 0u ? (row0 + t) % ring : (row0 + t);
      std::memcpy(&out[std::size_t(t) * kDk], &all[std::size_t(src) * kDk],
                  kDk * sizeof(__half));
    }
    return out;
  }
};

void CheckStoreParity(const char* name, StoreFixture& fx,
                      double max_rel_l2 = 5e-3) {
  fx.StoreBoth();
  const std::vector<__half> got = fx.Gather();
  const std::vector<__half> ref = fx.F16Rows();
  // c_kv: 512 quantised columns.
  const Parity cv = CompareRows(got, ref, fx.tokens, kDk, 0, kDv);
  RequireParity((std::string(name) + " c_kv").c_str(), cv, 0.9999, max_rel_l2);
  // RoPE keys: 64 exact FP16 columns, bit-for-bit.
  std::vector<float> kg(std::size_t(fx.tokens) * kRot);
  std::vector<float> kr(kg.size());
  for (std::uint32_t t = 0; t < fx.tokens; ++t) {
    for (std::uint32_t d = 0; d < kRot; ++d) {
      kg[std::size_t(t) * kRot + d] =
          __half2float(got[std::size_t(t) * kDk + kDv + d]);
      kr[std::size_t(t) * kRot + d] =
          __half2float(ref[std::size_t(t) * kDk + kDv + d]);
    }
  }
  std::uint32_t diff = 0;
  for (std::size_t i = 0; i < kg.size(); ++i) {
    if (kg[i] != kr[i]) ++diff;
  }
  const Parity kp = Compare(kg.data(), kr.data(), kg.size());
  Report((std::string(name) + " kpe (must be 0)").c_str(), kp);
  if (kp.max_abs != 0.0f || diff != 0u || kp.nan) {
    std::fprintf(stderr, "%s: kpe is not bit-exact (%u differing values)\n",
                 name, diff);
    throw std::runtime_error("kpe bit-exact");
  }
}

void TestStore() {
  std::printf("[store] Q8 KV store vs hy4_kv_store_ring_f16\n");
  {
    // Bounded latent: the Q8_0 group quantiser is the only loss.
    StoreFixture fx;
    fx.Build(6u, 32u, 5u, 12345u, false);
    CheckStoreParity("store ring bounded", fx);
  }
  {
    // Bell-shaped latent: after RMSNorm its per-32-group dynamic range is
    // wider than a flat one, so Q8_0's relative L2 is ~5e-3 here (reported,
    // gated at 1e-2; cosine parity is unchanged).
    StoreFixture fx;
    fx.Build(6u, 0u, 0u, 777u, true);
    CheckStoreParity("store linear bell-shaped", fx, 1e-2);
  }
  {
    StoreFixture fx;
    fx.Build(4u, 0u, 0u, 999u, true);
    fx.StoreBoth();
    const std::vector<__half> ref = fx.F16Rows();
    Dev<__half> out(std::size_t(fx.tokens) * kDk);
    // sel == nullptr reads rows 0..n-1 directly.
    Require(hy4_dfly_gather_q8kv_to_half(fx.q8.p, nullptr, fx.tokens, kDk, 32u,
                                         out.p) == 1,
            "q8 gather direct");
    std::vector<__half> host(std::size_t(fx.tokens) * kDk);
    out.CopyOut(host.data(), host.size());
    const Parity cv = CompareRows(host, ref, fx.tokens, kDk, 0, kDv);
    Report("store gaussian c_kv (informational)", cv);
    const Parity kp = CompareRows(host, ref, fx.tokens, kDk, kDv, kRot);
    Report("store gaussian kpe (must be 0)", kp);
    if (cv.nan || cv.cos < 0.9999 || kp.max_abs != 0.0f) {
      std::fprintf(stderr, "store gaussian: cos %.8f kpe_max %.3e\n", cv.cos,
                   static_cast<double>(kp.max_abs));
      throw std::runtime_error("store gaussian");
    }
  }
}

void TestStoreVariants() {
  std::printf("[store] mrope / pos / multi vs the F16 stores\n");
  constexpr std::uint32_t kTokens = 5u;
  constexpr std::uint32_t kRing = 24u;
  constexpr std::uint32_t kRow0 = 3u;
  Rng rng(2468u);
  std::vector<float> kv(std::size_t(kTokens) * kDk);
  std::vector<float> norm(kDv);
  for (std::size_t i = 0; i < kv.size(); ++i) kv[i] = 0.4f * rng.Next();
  for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
  Dev<float> d_kv(kv.size()), d_norm(norm.size());
  d_kv.CopyIn(kv.data(), kv.size());
  d_norm.CopyIn(norm.data(), norm.size());
  Dev<__half> f16(std::size_t(kRing) * kDk);
  Dev<Hy4Q8KvRow> q8(kRing);
  Dev<__half> out(std::size_t(kTokens) * kDk);
  std::vector<std::int32_t> h_sel(kTokens);
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    h_sel[t] = static_cast<std::int32_t>((kRow0 + t) % kRing);
  }
  Dev<std::int32_t> d_sel(kTokens);
  d_sel.CopyIn(h_sel.data(), h_sel.size());

  auto gather_and_report = [&](const char* name, Parity* out_par,
                               bool* out_kpe_ok) {
    Require(hy4_dfly_gather_q8kv_to_half(q8.p, d_sel.p, kTokens, kDk, kRing,
                                         out.p) == 1,
            "gather");
    std::vector<__half> got(std::size_t(kTokens) * kDk);
    out.CopyOut(got.data(), got.size());
    std::vector<__half> ref(std::size_t(kRing) * kDk);
    f16.CopyOut(ref.data(), ref.size());
    std::vector<__half> packed(std::size_t(kTokens) * kDk);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      std::memcpy(&packed[std::size_t(t) * kDk],
                  &ref[std::size_t(h_sel[t]) * kDk], kDk * sizeof(__half));
    }
    RequireParity(name, CompareRows(got, packed, kTokens, kDk, 0, kDv), 0.9999,
                  5e-3);
    const Parity kp = CompareRows(got, packed, kTokens, kDk, kDv, kRot);
    Report((std::string(name) + " kpe (must be 0)").c_str(), kp);
    *out_par = kp;
    *out_kpe_ok = kp.max_abs == 0.0f && !kp.nan;
  };

  // M-RoPE.
  {
    std::vector<Hy4DeviceImageGrid> h_img(2);
    h_img[0].offset = 2u;
    h_img[0].height = 3u;
    h_img[0].width = 4u;
    h_img[1].offset = 9u;
    h_img[1].height = 2u;
    h_img[1].width = 5u;
    Dev<Hy4DeviceImageGrid> d_img(h_img.size());
    d_img.CopyIn(h_img.data(), h_img.size());
    Hy4DeviceRope rope{};
    rope.images = d_img.p;
    rope.image_count = 2u;
    rope.prefix_len = 12u;
    rope.delta = 3;
    Require(hy4_kv_store_ring_f16_mrope(d_kv.p, d_norm.p, f16.p, kTokens, kDk,
                                        kDv, kRot, 0u, kRow0, kRing, rope,
                                        kTheta, kEps) == 1,
            "f16 mrope");
    Require(hy4_kv_store_q8kv_mrope(d_kv.p, d_norm.p, q8.p, kTokens, kDk, kDv,
                                    kRot, 0u, kRow0, kRing, &rope, kTheta,
                                    kEps) == 1,
            "q8 mrope");
    Require(hipDeviceSynchronize() == hipSuccess, "sync mrope");
    Parity kp;
    bool kpe_ok = false;
    gather_and_report("mrope c_kv", &kp, &kpe_ok);
    Require(kpe_ok, "mrope kpe bit-exact");
  }

  // Per-token positions.
  {
    std::vector<std::uint32_t> h_pos(kTokens);
    std::vector<std::int32_t> h_ipos(kTokens);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      h_pos[t] = 100u + 7u * t;
      h_ipos[t] = static_cast<std::int32_t>(h_pos[t]);
    }
    Dev<std::uint32_t> d_pos(kTokens);
    Dev<std::int32_t> d_ipos(kTokens);
    d_pos.CopyIn(h_pos.data(), h_pos.size());
    d_ipos.CopyIn(h_ipos.data(), h_ipos.size());
    Require(hy4_kv_store_ring_f16_pos(d_kv.p, d_norm.p, d_pos.p, f16.p, kTokens,
                                      kDk, kDv, kRot, kRow0, kRing, kTheta,
                                      kEps) == 1,
            "f16 pos");
    Require(hy4_kv_store_q8kv_pos(d_kv.p, d_norm.p, q8.p, d_ipos.p, kTokens, kDk,
                                  kDv, kRot, kRow0, kRing, kTheta, kEps) == 1,
            "q8 pos");
    Require(hipDeviceSynchronize() == hipSuccess, "sync pos");
    Parity kp;
    bool kpe_ok = false;
    gather_and_report("pos c_kv", &kp, &kpe_ok);
    Require(kpe_ok, "pos kpe bit-exact");
  }

  // Multi-session store: two states, rows handed out per token.
  {
    constexpr std::uint32_t kStates = 2u;
    constexpr std::uint32_t kRows = 8u;
    Dev<__half> f16_a(std::size_t(kRows) * kDk), f16_b(std::size_t(kRows) * kDk);
    Dev<Hy4Q8KvRow> q8_a(kRows), q8_b(kRows);
    std::vector<std::uint32_t> h_state(kTokens);
    std::vector<std::int32_t> h_row(kTokens);
    std::vector<std::uint32_t> h_rpos(kTokens);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      h_state[t] = t % kStates;
      h_row[t] = static_cast<std::int32_t>(t / kStates);
      h_rpos[t] = 50u + 3u * t;
    }
    Dev<std::uint32_t> d_state(kTokens);
    Dev<std::int32_t> d_row(kTokens);
    Dev<std::uint32_t> d_rpos(kTokens);
    d_state.CopyIn(h_state.data(), h_state.size());
    d_row.CopyIn(h_row.data(), h_row.size());
    d_rpos.CopyIn(h_rpos.data(), h_rpos.size());
    std::vector<__half*> h_f16 = {f16_a.p, f16_b.p};
    std::vector<Hy4Q8KvRow*> h_q8 = {q8_a.p, q8_b.p};
    Dev<__half*> d_f16(kStates);
    Dev<Hy4Q8KvRow*> d_q8(kStates);
    d_f16.CopyIn(h_f16.data(), h_f16.size());
    d_q8.CopyIn(h_q8.data(), h_q8.size());
    Require(hy4_kv_store_ring_f16_multi(
                d_kv.p, d_norm.p, reinterpret_cast<void* const*>(d_f16.p),
                d_state.p, d_row.p, d_rpos.p, kTokens, kDk, kDv, kRot, 0u, kTheta,
                kEps) == 1,
            "f16 multi");
    Require(hy4_kv_store_q8kv_multi(
                d_kv.p, d_norm.p, reinterpret_cast<void* const*>(d_q8.p),
                d_state.p, d_row.p, d_rpos.p, kTokens, kDk, kDv, kRot, 0u, kTheta,
                kEps) == 1,
            "q8 multi");
    Require(hipDeviceSynchronize() == hipSuccess, "sync multi");
    // Compare per token through the gather (one row at a time).
    Dev<__half>* f16_dev[2] = {&f16_a, &f16_b};
    Dev<Hy4Q8KvRow>* q8_dev[2] = {&q8_a, &q8_b};
    std::vector<__half> f16_rows[2];
    for (std::uint32_t s = 0; s < kStates; ++s) {
      f16_rows[s].resize(std::size_t(kRows) * kDk);
      f16_dev[s]->CopyOut(f16_rows[s].data(), f16_rows[s].size());
    }
    std::vector<__half> got(std::size_t(kTokens) * kDk);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      Dev<std::int32_t> one(1);
      const std::int32_t row = h_row[t];
      one.CopyIn(&row, 1);
      Dev<__half> one_out(kDk);
      Require(hy4_dfly_gather_q8kv_to_half(q8_dev[h_state[t]]->p, one.p, 1u,
                                           kDk, kRows, one_out.p) == 1,
              "multi gather");
      one_out.CopyOut(&got[std::size_t(t) * kDk], kDk);
    }
    std::vector<__half> packed(std::size_t(kTokens) * kDk);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      std::memcpy(&packed[std::size_t(t) * kDk],
                  &f16_rows[h_state[t]][std::size_t(h_row[t]) * kDk],
                  kDk * sizeof(__half));
    }
    RequireParity("multi c_kv",
                  CompareRows(got, packed, kTokens, kDk, 0, kDv), 0.9999, 5e-3);
    const Parity kp = CompareRows(got, packed, kTokens, kDk, kDv, kRot);
    Report("multi kpe (must be 0)", kp);
    Require(kp.max_abs == 0.0f && !kp.nan, "multi kpe bit-exact");
  }
}

// ---------------------------------------------------------------------------
// Tree KV compaction: byte-exact against the CPU reference
// ---------------------------------------------------------------------------
void TestCompactTree() {
  std::printf("[tree] Q8 KV compaction (bit-exact)\n");
  constexpr std::uint32_t kRows = 16u;
  constexpr std::uint32_t kCount = 4u;
  constexpr std::uint32_t kStart = 2u;
  const std::uint32_t accepted[kCount] = {0u, 2u, 5u, 7u};
  for (int pass = 0; pass < 2; ++pass) {
    const std::uint32_t ring = pass == 0 ? kRows : 0u;
    std::vector<Hy4Q8KvRow> host(kRows);
    std::uint8_t* bytes = reinterpret_cast<std::uint8_t*>(host.data());
    for (std::size_t i = 0; i < kRows * sizeof(Hy4Q8KvRow); ++i) {
      bytes[i] = static_cast<std::uint8_t>((i * 37u + 11u) & 0xffu);
    }
    Dev<Hy4Q8KvRow> dev(kRows);
    dev.CopyIn(host.data(), host.size());
    Hy4TreeKvCompactMeta meta{};
    meta.caches[0] = dev.p;
    meta.ring_cap[0] = ring;
    for (std::uint32_t d = 0; d < kCount; ++d) meta.accepted_nodes[d] = accepted[d];
    Require(hy4_compact_tree_kv_q8kv(&meta, 1u, kStart, kCount) == 1, "compact");
    Require(hipDeviceSynchronize() == hipSuccess, "sync compact");
    std::vector<Hy4Q8KvRow> got(kRows);
    dev.CopyOut(got.data(), got.size());
    std::vector<Hy4Q8KvRow> want = host;
    for (std::uint32_t d = 0; d < kCount; ++d) {
      const std::uint32_t u = accepted[d];
      const std::uint32_t src_row =
          ring != 0u ? (kStart + u) % ring : (kStart + u);
      const std::uint32_t dst_row =
          ring != 0u ? (kStart + d) % ring : (kStart + d);
      std::memcpy(&want[dst_row], &host[src_row], sizeof(Hy4Q8KvRow));
    }
    Require(std::memcmp(got.data(), want.data(),
                        kRows * sizeof(Hy4Q8KvRow)) == 0,
            ring != 0u ? "compact ring bit-exact" : "compact linear bit-exact");
  }
  std::printf("  compact accepted_nodes={0,2,5,7}: bit-exact (ring + linear)\n");
}

// ---------------------------------------------------------------------------
// MLA prefill / decode parity + timing
// ---------------------------------------------------------------------------
struct MlaFixture {
  std::uint32_t n_tokens{0};
  std::uint32_t heads{0};
  std::uint32_t n_raw{0};
  std::uint32_t n_sel{0};
  Dev<__half> q;
  Dev<float> sinks;
  Dev<__half> f16_cache;
  Dev<Hy4Q8KvRow> q8_cache;
  Dev<std::int32_t> sel;
  Dev<float> out_f16_ref;
  Dev<float> out_f16_q8;
  Dev<__half> out_half_ref;
  Dev<__half> out_half_q8;

  void Build(std::uint32_t tokens, std::uint32_t n_heads, std::uint32_t raw,
             std::uint32_t nsel, std::uint32_t seed) {
    n_tokens = tokens;
    heads = n_heads;
    n_raw = raw;
    n_sel = nsel;
    Rng rng(seed);
    std::vector<float> latent(std::size_t(raw) * kDk);
    for (std::size_t i = 0; i < latent.size(); ++i) {
      latent[i] = 0.3f * rng.Next();
    }
    std::vector<float> norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.25f * std::fabs(rng.Next());
    Dev<float> d_latent(latent.size()), d_norm(norm.size());
    d_latent.CopyIn(latent.data(), latent.size());
    d_norm.CopyIn(norm.data(), norm.size());
    f16_cache = Dev<__half>(std::size_t(raw) * kDk);
    q8_cache = Dev<Hy4Q8KvRow>(raw);
    Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, f16_cache.p, raw, kDk,
                                  kDv, kRot, 0u, 0u, raw, kTheta, kEps) == 1,
            "mla f16 store");
    Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, q8_cache.p, raw, kDk, kDv,
                              kRot, 0u, 0u, raw, kTheta, kEps) == 1,
            "mla q8 store");
    std::vector<__half> hq(std::size_t(tokens) * heads * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
    q = Dev<__half>(hq.size());
    q.CopyIn(hq.data(), hq.size());
    std::vector<float> hs(heads);
    for (std::uint32_t h = 0; h < heads; ++h) hs[h] = 0.1f * rng.Next();
    sinks = Dev<float>(heads);
    sinks.CopyIn(hs.data(), hs.size());
    if (nsel != 0u) {
      std::vector<std::int32_t> hsel(std::size_t(tokens) * nsel);
      for (std::uint32_t t = 0; t < tokens; ++t) {
        for (std::uint32_t j = 0; j < nsel; ++j) {
          hsel[std::size_t(t) * nsel + j] =
              (j % 23u == 7u) ? -1
                              : static_cast<std::int32_t>(rng.Below(raw));
        }
      }
      sel = Dev<std::int32_t>(hsel.size());
      sel.CopyIn(hsel.data(), hsel.size());
    }
    const std::size_t out_n = std::size_t(tokens) * heads * kDv;
    out_f16_ref = Dev<float>(out_n);
    out_f16_q8 = Dev<float>(out_n);
    out_half_ref = Dev<__half>(out_n);
    out_half_q8 = Dev<__half>(out_n);
  }
  std::int32_t* Sel() const { return n_sel != 0u ? sel.p : nullptr; }
};

void RunPrefillParity(const char* name, MlaFixture& fx, std::uint32_t q_pos0,
                      std::uint32_t window, std::uint32_t ring) {
  const float scale = 1.0f / std::sqrt(256.0f);
  Require(hy4_mla_prefill_f16(fx.q.p, fx.f16_cache.p, ring, 0,
                              static_cast<std::int32_t>(q_pos0), window,
                              fx.Sel(), fx.n_sel, fx.sinks.p, scale,
                              fx.out_f16_ref.p, fx.n_tokens, fx.heads, kDk,
                              kDv) == 1,
          "f16 prefill");
  Require(hy4_mla_prefill_q8kv(fx.q.p, fx.q8_cache.p, ring, 0,
                               static_cast<std::int32_t>(q_pos0), window,
                               fx.Sel(), fx.n_sel, fx.sinks.p, scale,
                               fx.out_f16_q8.p, fx.n_tokens, fx.heads, kDk,
                               kDv) == 1,
          "q8 prefill");
  Require(hy4_mla_prefill_f16_out_half(
              fx.q.p, fx.f16_cache.p, ring, 0,
              static_cast<std::int32_t>(q_pos0), window, fx.Sel(), fx.n_sel,
              fx.sinks.p, scale, fx.out_half_ref.p, fx.n_tokens, fx.heads, kDk,
              kDv) == 1,
          "f16 prefill half");
  Require(hy4_mla_prefill_q8kv_out_half(
              fx.q.p, fx.q8_cache.p, ring, 0,
              static_cast<std::int32_t>(q_pos0), window, fx.Sel(), fx.n_sel,
              fx.sinks.p, scale, fx.out_half_q8.p, fx.n_tokens, fx.heads, kDk,
              kDv) == 1,
          "q8 prefill half");
  Require(hipDeviceSynchronize() == hipSuccess, "sync prefill");
  const std::size_t out_n = std::size_t(fx.n_tokens) * fx.heads * kDv;
  std::vector<float> ref(out_n), got(out_n);
  fx.out_f16_ref.CopyOut(ref.data(), out_n);
  fx.out_f16_q8.CopyOut(got.data(), out_n);
  RequireParity(name, Compare(got.data(), ref.data(), out_n), 0.9998, 1e-2);
  std::vector<__half> href(out_n), hgot(out_n);
  fx.out_half_ref.CopyOut(href.data(), out_n);
  fx.out_half_q8.CopyOut(hgot.data(), out_n);
  std::vector<float> hreff(out_n), hgotf(out_n);
  for (std::size_t i = 0; i < out_n; ++i) {
    hreff[i] = __half2float(href[i]);
    hgotf[i] = __half2float(hgot[i]);
  }
  RequireNoNan(hgotf.data(), out_n, name);
  const Parity hp = Compare(hgotf.data(), hreff.data(), out_n);
  Report((std::string(name) + " out_half").c_str(), hp);
  if (hp.nan || hp.cos < 0.9998 || hp.rel_l2 > 1e-2) {
    throw std::runtime_error("q8 out_half parity");
  }
  std::vector<__half> q8_ref_half(out_n);
  for (std::size_t i = 0; i < out_n; ++i) q8_ref_half[i] = __float2half(got[i]);
  std::uint32_t diff = 0;
  for (std::size_t i = 0; i < out_n; ++i) {
    if (std::memcmp(&q8_ref_half[i], &hgot[i], sizeof(__half)) != 0) ++diff;
  }
  std::printf("  %-40s out_half vs float32->f16: %u/%zu differ\n", name, diff,
              out_n);
  (void)diff;
}

void TestPrefill() {
  std::printf("[mla] Q8 prefill/decode vs hy4_mla_prefill_f16\n");
  struct Case {
    const char* name;
    std::uint32_t tokens;
    std::uint32_t heads;
    std::uint32_t raw;
    std::uint32_t n_sel;
    std::uint32_t q_pos0;
  };
  const Case cases[] = {
      {"T=1 decode dense seq=1024", 1u, 16u, 1024u, 0u, 1023u},
      {"T=1 decode sparse n_sel=2048", 1u, 16u, 2048u, 2048u, 2048u},
      {"T=7 spec verify", 7u, 16u, 1024u, 0u, 1000u},
      {"T=7 spec verify sparse", 7u, 16u, 2048u, 2048u, 2048u},
      {"T=16 decode dense", 16u, 16u, 1024u, 0u, 1000u},
      {"T=64 batch decode", 64u, 16u, 512u, 0u, 400u},
      {"T=512 prefill dense", 512u, 16u, 512u, 0u, 0u},
      {"T=2048 prefill dense", 2048u, 16u, 2048u, 0u, 0u},
      {"T=512 prefill sparse n_sel=2048", 512u, 16u, 2048u, 2048u, 2048u},
      {"T=2048 prefill sparse n_sel=2048", 2048u, 16u, 2048u, 2048u, 2048u},
      {"T=7 spec verify heads=32", 7u, 32u, 1024u, 0u, 1000u},
  };
  std::uint32_t seed = 1000u;
  for (const Case& c : cases) {
    MlaFixture fx;
    fx.Build(c.tokens, c.heads, c.raw, c.n_sel, seed++);
    RunPrefillParity(c.name, fx, c.q_pos0, 0u, c.raw);
  }
  // The LDS-staged kernel is the A/B alternative (HY4_Q8_STAGED=1): it has to
  // hold the same parity contract on the short passes.
  setenv("HY4_Q8_STAGED", "1", 1);
  for (const Case& c : cases) {
    if (c.tokens > 64u) continue;
    MlaFixture fx;
    fx.Build(c.tokens, c.heads, c.raw, c.n_sel, seed++);
    char name[128];
    std::snprintf(name, sizeof(name), "%s [staged]", c.name);
    RunPrefillParity(name, fx, c.q_pos0, 0u, c.raw);
  }
  unsetenv("HY4_Q8_STAGED");
}

// ---------------------------------------------------------------------------
// Multi-session prefill: 12 sessions x 4 tokens
// ---------------------------------------------------------------------------
void TestPrefillMulti() {
  std::printf("[mla] Q8 multi-session prefill (12 sessions x 4 tokens)\n");
  constexpr std::uint32_t kSessions = 12u;
  constexpr std::uint32_t kPerSession = 4u;
  constexpr std::uint32_t kTokens = kSessions * kPerSession;
  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kRaw = 256u;
  Rng rng(4321u);
  std::vector<float> norm(kDv);
  for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
  Dev<float> d_norm(norm.size());
  d_norm.CopyIn(norm.data(), norm.size());
  std::vector<float> latent(std::size_t(kRaw) * kDk);
  std::vector<__half*> h_f16(kSessions);
  std::vector<Hy4Q8KvRow*> h_q8(kSessions);
  std::vector<Dev<__half>*> f16(kSessions);
  std::vector<Dev<Hy4Q8KvRow>*> q8(kSessions);
  for (std::uint32_t s = 0; s < kSessions; ++s) {
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
    Dev<float> d_latent(latent.size());
    d_latent.CopyIn(latent.data(), latent.size());
    f16[s] = new Dev<__half>(std::size_t(kRaw) * kDk);
    q8[s] = new Dev<Hy4Q8KvRow>(kRaw);
    Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, f16[s]->p, kRaw, kDk,
                                  kDv, kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
            "multi f16 store");
    Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, q8[s]->p, kRaw, kDk, kDv,
                              kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
            "multi q8 store");
    h_f16[s] = f16[s]->p;
    h_q8[s] = q8[s]->p;
  }
  Dev<__half*> d_f16(kSessions), d_q8(kSessions);
  d_f16.CopyIn(h_f16.data(), h_f16.size());
  d_q8.CopyIn(h_q8.data(), h_q8.size());
  std::vector<std::uint32_t> h_state(kTokens);
  std::vector<std::int32_t> h_pos(kTokens);
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    const std::uint32_t s = t / kPerSession;
    h_state[t] = s;
    h_pos[t] = static_cast<std::int32_t>(40u + s * 11u + (t % kPerSession));
  }
  Dev<std::uint32_t> d_state(kTokens);
  Dev<std::int32_t> d_pos(kTokens);
  d_state.CopyIn(h_state.data(), h_state.size());
  d_pos.CopyIn(h_pos.data(), h_pos.size());
  std::vector<__half> hq(std::size_t(kTokens) * kHeads * kDk);
  for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
  Dev<__half> d_q(hq.size());
  d_q.CopyIn(hq.data(), hq.size());
  std::vector<float> hs(kHeads);
  for (std::uint32_t h = 0; h < kHeads; ++h) hs[h] = 0.1f * rng.Next();
  Dev<float> d_sinks(kHeads);
  d_sinks.CopyIn(hs.data(), hs.size());
  const std::size_t out_n = std::size_t(kTokens) * kHeads * kDv;
  Dev<float> ref(out_n), got(out_n);
  Dev<__half> ref_h(out_n), got_h(out_n);
  const float scale = 1.0f / std::sqrt(256.0f);
  Require(hy4_mla_prefill_f16_multi(
              d_q.p, reinterpret_cast<const void* const*>(d_f16.p), d_state.p,
              d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p, scale, ref.p, kTokens,
              kHeads, kDk, kDv, 0u) == 1,
          "multi f16 prefill");
  Require(hy4_mla_prefill_q8kv_multi(
              d_q.p, reinterpret_cast<const void* const*>(d_q8.p), d_state.p,
              d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p, scale, got.p, kTokens,
              kHeads, kDk, kDv, 0u) == 1,
          "multi q8 prefill");
  Require(hy4_mla_prefill_f16_multi_out_half(
              d_q.p, reinterpret_cast<const void* const*>(d_f16.p), d_state.p,
              d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p, scale, ref_h.p,
              kTokens, kHeads, kDk, kDv, 0u) == 1,
          "multi f16 prefill half");
  Require(hy4_mla_prefill_q8kv_multi_out_half(
              d_q.p, reinterpret_cast<const void* const*>(d_q8.p), d_state.p,
              d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p, scale, got_h.p,
              kTokens, kHeads, kDk, kDv, 0u) == 1,
          "multi q8 prefill half");
  Require(hipDeviceSynchronize() == hipSuccess, "sync multi prefill");
  std::vector<float> vref(out_n), vgot(out_n);
  ref.CopyOut(vref.data(), out_n);
  got.CopyOut(vgot.data(), out_n);
  RequireParity("multi n_sessions=12 c_float",
                Compare(vgot.data(), vref.data(), out_n), 0.9998, 1e-2);
  std::vector<__half> vrefh(out_n), vgoth(out_n);
  ref_h.CopyOut(vrefh.data(), out_n);
  got_h.CopyOut(vgoth.data(), out_n);
  std::vector<float> hr(out_n), hg(out_n);
  for (std::size_t i = 0; i < out_n; ++i) {
    hr[i] = __half2float(vrefh[i]);
    hg[i] = __half2float(vgoth[i]);
  }
  RequireParity("multi n_sessions=12 out_half", Compare(hg.data(), hr.data(), out_n),
                0.9998, 1e-2);
  for (std::uint32_t s = 0; s < kSessions; ++s) {
    delete f16[s];
    delete q8[s];
  }
}

// ---------------------------------------------------------------------------
// Speculative tree verify: 16-node tree vs the F16 tree kernel
// ---------------------------------------------------------------------------
void TestPrefillTree() {
  std::printf("[mla] Q8 tree verify vs hy4_mla_prefill_tree_f16\n");
  constexpr std::uint32_t kT = 16u;
  constexpr std::int32_t kTreeBase = 64;
  constexpr std::uint32_t kRaw = 88u;
  constexpr std::uint32_t kHeads = 16u;
  const std::int32_t parents[kT] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
  std::uint32_t depth[kT] = {};
  std::vector<std::int32_t> h_qpos(kT);
  std::vector<std::uint64_t> h_anc(kT, 0ull);
  for (std::uint32_t u = 1u; u < kT; ++u) {
    const std::uint32_t p = static_cast<std::uint32_t>(parents[u]);
    depth[u] = depth[p] + 1u;
    h_anc[u] = h_anc[p] | (static_cast<std::uint64_t>(u) << (4u * depth[u]));
  }
  for (std::uint32_t u = 0; u < kT; ++u) {
    h_qpos[u] = kTreeBase + static_cast<std::int32_t>(depth[u]);
  }
  Rng rng(9091u);
  for (int sparse = 0; sparse < 2; ++sparse) {
    const std::uint32_t n_sel = sparse ? 128u : 0u;
    std::vector<float> latent(std::size_t(kRaw) * kDk);
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
    std::vector<float> norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
    Dev<float> d_latent(latent.size()), d_norm(norm.size());
    d_latent.CopyIn(latent.data(), latent.size());
    d_norm.CopyIn(norm.data(), norm.size());
    Dev<__half> f16(std::size_t(kRaw) * kDk);
    Dev<Hy4Q8KvRow> q8(kRaw);
    Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, f16.p, kRaw, kDk, kDv,
                                  kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
            "tree f16 store");
    Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, q8.p, kRaw, kDk, kDv, kRot,
                              0u, 0u, kRaw, kTheta, kEps) == 1,
            "tree q8 store");
    std::vector<__half> hq(std::size_t(kT) * kHeads * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
    Dev<__half> d_q(hq.size());
    d_q.CopyIn(hq.data(), hq.size());
    Dev<std::int32_t> d_qpos(kT);
    d_qpos.CopyIn(h_qpos.data(), h_qpos.size());
    Dev<std::uint64_t> d_anc(kT);
    d_anc.CopyIn(h_anc.data(), h_anc.size());
    std::vector<float> hs(kHeads);
    for (std::uint32_t h = 0; h < kHeads; ++h) hs[h] = 0.1f * rng.Next();
    Dev<float> d_sinks(kHeads);
    d_sinks.CopyIn(hs.data(), hs.size());
    Dev<std::int32_t> d_sel;
    const std::int32_t* sel = nullptr;
    if (n_sel != 0u) {
      std::vector<std::int32_t> hsel(std::size_t(kT) * n_sel);
      for (std::uint32_t t = 0; t < kT; ++t) {
        for (std::uint32_t j = 0; j < n_sel; ++j) {
          hsel[std::size_t(t) * n_sel + j] =
              (j % 11u == 3u) ? -1
                              : static_cast<std::int32_t>(rng.Below(kTreeBase + kT));
        }
      }
      d_sel = Dev<std::int32_t>(hsel.size());
      d_sel.CopyIn(hsel.data(), hsel.size());
      sel = d_sel.p;
    }
    const std::size_t out_n = std::size_t(kT) * kHeads * kDv;
    Dev<float> ref(out_n), got(out_n);
    Dev<__half> ref_h(out_n), got_h(out_n);
    const float scale = 1.0f / std::sqrt(256.0f);
    Require(hy4_mla_prefill_tree_f16(d_q.p, f16.p, d_qpos.p, d_anc.p, kTreeBase,
                                     kRaw, 0, 0u, sel, n_sel, d_sinks.p, scale,
                                     ref.p, kT, kHeads, kDk, kDv) == 1,
            "tree f16");
    Require(hy4_mla_prefill_tree_q8kv(d_q.p, q8.p, d_qpos.p, d_anc.p, kTreeBase,
                                      kRaw, 0, 0u, sel, n_sel, d_sinks.p, scale,
                                      got.p, kT, kHeads, kDk, kDv) == 1,
            "tree q8");
    Require(hy4_mla_prefill_tree_f16_out_half(
                d_q.p, f16.p, d_qpos.p, d_anc.p, kTreeBase, kRaw, 0, 0u, sel,
                n_sel, d_sinks.p, scale, ref_h.p, kT, kHeads, kDk, kDv) == 1,
            "tree f16 half");
    Require(hy4_mla_prefill_tree_q8kv_out_half(
                d_q.p, q8.p, d_qpos.p, d_anc.p, kTreeBase, kRaw, 0, 0u, sel,
                n_sel, d_sinks.p, scale, got_h.p, kT, kHeads, kDk, kDv) == 1,
            "tree q8 half");
    Require(hipDeviceSynchronize() == hipSuccess, "sync tree");
    std::vector<float> vref(out_n), vgot(out_n);
    ref.CopyOut(vref.data(), out_n);
    got.CopyOut(vgot.data(), out_n);
    RequireParity(sparse ? "tree 16-node sparse c_float"
                         : "tree 16-node c_float",
                  Compare(vgot.data(), vref.data(), out_n), 0.9998, 1e-2);
    std::vector<__half> vrefh(out_n), vgoth(out_n);
    ref_h.CopyOut(vrefh.data(), out_n);
    got_h.CopyOut(vgoth.data(), out_n);
    std::vector<float> hr(out_n), hg(out_n);
    for (std::size_t i = 0; i < out_n; ++i) {
      hr[i] = __half2float(vrefh[i]);
      hg[i] = __half2float(vgoth[i]);
    }
    RequireParity(sparse ? "tree 16-node sparse out_half"
                         : "tree 16-node out_half",
                  Compare(hg.data(), hr.data(), out_n), 0.9998, 1e-2);
  }
}

// ---------------------------------------------------------------------------
// Sparse cells / cells batch / ring fallbacks
// ---------------------------------------------------------------------------
struct CellsFixture {
  std::uint32_t n_raw{0};
  std::uint32_t heads{0};
  std::vector<std::int32_t> cells;
  Dev<__half> f16;
  Dev<Hy4Q8KvRow> q8;
  Dev<float> q;
  Dev<float> sinks;
  Dev<std::int32_t> d_cells;
  Dev<std::uint32_t> d_counts;
  Dev<float> scores_ref;
  Dev<float> scores_q8;
  Dev<float> out_ref;
  Dev<float> out_q8;

  void Build(std::uint32_t raw, std::uint32_t n_heads, std::uint32_t tokens,
             std::uint32_t stride, std::uint32_t seed) {
    n_raw = raw;
    heads = n_heads;
    Rng rng(seed);
    std::vector<float> latent(std::size_t(raw) * kDk);
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
    std::vector<float> norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
    Dev<float> d_latent(latent.size()), d_norm(norm.size());
    d_latent.CopyIn(latent.data(), latent.size());
    d_norm.CopyIn(norm.data(), norm.size());
    f16 = Dev<__half>(std::size_t(raw) * kDk);
    q8 = Dev<Hy4Q8KvRow>(raw);
    Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, f16.p, raw, kDk, kDv,
                                  kRot, 0u, 0u, raw, kTheta, kEps) == 1,
            "cells f16 store");
    Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, q8.p, raw, kDk, kDv, kRot,
                              0u, 0u, raw, kTheta, kEps) == 1,
            "cells q8 store");
    std::vector<float> hq(std::size_t(tokens) * heads * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = 0.2f * rng.Next();
    q = Dev<float>(hq.size());
    q.CopyIn(hq.data(), hq.size());
    std::vector<float> hs(heads);
    for (std::uint32_t h = 0; h < heads; ++h) hs[h] = 0.1f * rng.Next();
    sinks = Dev<float>(heads);
    sinks.CopyIn(hs.data(), hs.size());
    cells.resize(std::size_t(tokens) * stride);
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t j = 0; j < stride; ++j) {
        cells[std::size_t(t) * stride + j] =
            (j % 17u == 5u) ? -1 : static_cast<std::int32_t>(rng.Below(raw));
      }
    }
    d_cells = Dev<std::int32_t>(cells.size());
    d_cells.CopyIn(cells.data(), cells.size());
    std::vector<std::uint32_t> counts(tokens, stride);
    if (tokens > 1u) counts[tokens - 1u] = stride / 2u;
    d_counts = Dev<std::uint32_t>(counts.size());
    d_counts.CopyIn(counts.data(), counts.size());
    const std::size_t score_n =
        std::size_t(tokens) * heads * std::max(stride, raw);
    scores_ref = Dev<float>(score_n);
    scores_q8 = Dev<float>(score_n);
    out_ref = Dev<float>(std::size_t(tokens) * heads * kDv);
    out_q8 = Dev<float>(std::size_t(tokens) * heads * kDv);
  }
};

void TestCellsAndRing() {
  std::printf("[cells] Q8 cells / batch / ring vs the F16 kernels\n");
  // The F16 cells path may take the WMMA prefill shortcut, which is a
  // different summation order; pin the deterministic reference path.
  setenv("HY4_ATTN_WMMA", "0", 1);
  constexpr std::uint32_t kHeads = 16u;
  const float scale = 1.0f / std::sqrt(256.0f);
  {
    constexpr std::uint32_t kRaw = 128u, kCells = 64u, kTokens = 3u;
    CellsFixture fx;
    fx.Build(kRaw, kHeads, kTokens, kCells, 555u);
    Require(hy4_mla_attention_cells_f16_buf(
                fx.q.p, fx.f16.p, fx.sinks.p, kTokens, kCells, fx.d_cells.p,
                kHeads, kDk, kDv, scale, fx.out_ref.p, fx.scores_ref.p) == 1,
            "cells f16");
    Require(hy4_mla_attention_cells_q8kv_buf(
                fx.q.p, fx.q8.p, fx.sinks.p, kTokens, kCells, fx.d_cells.p,
                kHeads, kDk, kDv, scale, fx.out_q8.p, fx.scores_q8.p) == 1,
            "cells q8");
    Require(hipDeviceSynchronize() == hipSuccess, "sync cells");
    const std::size_t out_n = std::size_t(kTokens) * kHeads * kDv;
    std::vector<float> ref(out_n), got(out_n);
    fx.out_ref.CopyOut(ref.data(), out_n);
    fx.out_q8.CopyOut(got.data(), out_n);
    RequireParity("cells n_cells=64", Compare(got.data(), ref.data(), out_n),
                  0.9998, 1e-2);
  }
  {
    constexpr std::uint32_t kRaw = 160u, kCells = 48u, kTokens = 8u;
    CellsFixture fx;
    fx.Build(kRaw, kHeads, kTokens, kCells, 777u);
    Require(hy4_mla_attention_cells_batch_f16_buf(
                fx.q.p, fx.f16.p, fx.sinks.p, kTokens, kCells, fx.d_cells.p,
                fx.d_counts.p, kHeads, kDk, kDv, scale, fx.out_ref.p,
                fx.scores_ref.p) == 1,
            "cells batch f16");
    Require(hy4_mla_attention_cells_batch_q8kv_buf(
                fx.q.p, fx.q8.p, fx.sinks.p, kTokens, kCells, fx.d_cells.p,
                fx.d_counts.p, kHeads, kDk, kDv, scale, fx.out_q8.p,
                fx.scores_q8.p) == 1,
            "cells batch q8");
    Require(hipDeviceSynchronize() == hipSuccess, "sync cells batch");
    const std::size_t out_n = std::size_t(kTokens) * kHeads * kDv;
    std::vector<float> ref(out_n), got(out_n);
    fx.out_ref.CopyOut(ref.data(), out_n);
    fx.out_q8.CopyOut(got.data(), out_n);
    RequireParity("cells batch (per-token counts)",
                  Compare(got.data(), ref.data(), out_n), 0.9998, 1e-2);
  }
  {
    constexpr std::uint32_t kRaw = 192u, kTokens = 5u;
    constexpr std::uint32_t kQPos0 = 120u;
    CellsFixture fx;
    fx.Build(kRaw, kHeads, kTokens, 16u, 999u);
    Require(hy4_mla_attention_ring_f16_buf(
                fx.q.p, fx.f16.p, fx.sinks.p, kTokens, kRaw, kQPos0, 0u, kHeads,
                kDk, kDv, 0u, kRaw, scale, fx.out_ref.p, fx.scores_ref.p) == 1,
            "ring f16");
    Require(hy4_mla_attention_ring_q8kv_buf(
                fx.q.p, fx.q8.p, fx.sinks.p, kTokens, kRaw, kQPos0, 0u, kHeads,
                kDk, kDv, 0u, kRaw, scale, fx.out_q8.p, fx.scores_q8.p) == 1,
            "ring q8");
    Require(hipDeviceSynchronize() == hipSuccess, "sync ring");
    const std::size_t out_n = std::size_t(kTokens) * kHeads * kDv;
    std::vector<float> ref(out_n), got(out_n);
    fx.out_ref.CopyOut(ref.data(), out_n);
    fx.out_q8.CopyOut(got.data(), out_n);
    RequireParity("ring n_raw=192", Compare(got.data(), ref.data(), out_n),
                  0.9998, 1e-2);
  }
  unsetenv("HY4_ATTN_WMMA");
}

// ---------------------------------------------------------------------------
// DFly2 block attention: 1, 6 and 12 sessions
// ---------------------------------------------------------------------------
void TestDfly() {
  std::printf("[dfly] Q8 block attention vs hy4_dfly_mla_f16\n");
  constexpr std::uint32_t kBlock = 8u;
  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kRaw = 2048u;
  constexpr std::uint32_t kNsel = 2048u;
  const float scale = 1.0f / std::sqrt(256.0f);
  Rng rng(31337u);
  std::vector<float> norm(kDv);
  for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
  Dev<float> d_norm(norm.size());
  d_norm.CopyIn(norm.data(), norm.size());
  std::vector<float> latent(std::size_t(kRaw) * kDk);
  for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
  Dev<float> d_latent(latent.size());
  d_latent.CopyIn(latent.data(), latent.size());
  // One target cache per session, in both precisions.
  std::vector<Dev<__half>*> f16(12, nullptr);
  std::vector<Dev<Hy4Q8KvRow>*> q8(12, nullptr);
  std::vector<Dev<std::int32_t>*> sel(12, nullptr);
  std::vector<std::vector<__half>> block_kv(12);
  for (std::uint32_t s = 0; s < 12u; ++s) {
    f16[s] = new Dev<__half>(std::size_t(kRaw) * kDk);
    q8[s] = new Dev<Hy4Q8KvRow>(kRaw);
    Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, f16[s]->p, kRaw, kDk,
                                  kDv, kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
            "dfly f16 store");
    Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, q8[s]->p, kRaw, kDk, kDv,
                              kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
            "dfly q8 store");
    sel[s] = new Dev<std::int32_t>(kNsel);
    std::vector<std::int32_t> hsel(kNsel);
    for (std::uint32_t j = 0; j < kNsel; ++j) {
      hsel[j] = (j % 29u == 5u) ? -1 : static_cast<std::int32_t>(rng.Below(kRaw));
    }
    sel[s]->CopyIn(hsel.data(), hsel.size());
    block_kv[s].resize(std::size_t(kBlock) * kDk);
    for (std::size_t i = 0; i < block_kv[s].size(); ++i) {
      block_kv[s][i] = __float2half(0.2f * rng.Next());
    }
  }
  for (std::uint32_t ns : {1u, 6u, 12u}) {
    const std::uint32_t n_tok = ns * kBlock;
    std::vector<__half> hq(std::size_t(n_tok) * kHeads * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
    Dev<__half> d_q(hq.size());
    d_q.CopyIn(hq.data(), hq.size());
    std::vector<__half> hbkv(std::size_t(ns) * kBlock * kDk);
    for (std::uint32_t s = 0; s < ns; ++s) {
      std::memcpy(&hbkv[std::size_t(s) * kBlock * kDk], block_kv[s].data(),
                  block_kv[s].size() * sizeof(__half));
    }
    Dev<__half> d_bkv(hbkv.size());
    d_bkv.CopyIn(hbkv.data(), hbkv.size());
    std::vector<float> hs(kHeads);
    for (std::uint32_t h = 0; h < kHeads; ++h) hs[h] = 0.1f * rng.Next();
    Dev<float> d_sinks(kHeads);
    d_sinks.CopyIn(hs.data(), hs.size());
    const std::size_t out_n = std::size_t(n_tok) * kHeads * kDv;
    Dev<float> got(out_n), ref(out_n);

    // Q8 path with up to 12 sessions in one launch.
    Hy4DflyMlaMeta12 meta12{};
    for (std::uint32_t s = 0; s < ns; ++s) {
      meta12.kv_by_session[s] = q8[s]->p;
      meta12.sel_by_session[s] = sel[s]->p;
      meta12.n_sel[s] = kNsel;
    }
    Require(hy4_dfly_mla_q8kv(d_q.p, d_bkv.p, &meta12, ns, kBlock, kRaw,
                              d_sinks.p, scale, got.p, kHeads, kDk, kDv) == 1,
            "dfly q8");

    // F16 reference: hy4_dfly_mla_f16 takes at most 8 sessions, so run it in
    // groups of 6 with the same per-session split policy (n_tokens 48 -> 4
    // splits, the same as the 12-session Q8 launch).
    for (std::uint32_t s0 = 0; s0 < ns; s0 += 6u) {
      const std::uint32_t cnt = std::min(6u, ns - s0);
      Hy4DflyMlaMeta m8{};
      for (std::uint32_t j = 0; j < cnt; ++j) {
        m8.kv_by_session[j] = f16[s0 + j]->p;
        m8.sel_by_session[j] = sel[s0 + j]->p;
        m8.n_sel[j] = kNsel;
      }
      Require(hy4_dfly_mla_f16(
                  d_q.p + std::size_t(s0) * kBlock * kHeads * kDk,
                  d_bkv.p + std::size_t(s0) * kBlock * kDk, &m8, cnt, kBlock,
                  kRaw, d_sinks.p, scale,
                  ref.p + std::size_t(s0) * kBlock * kHeads * kDv, kHeads, kDk,
                  kDv) == 1,
              "dfly f16");
    }
    Require(hipDeviceSynchronize() == hipSuccess, "sync dfly");
    std::vector<float> vref(out_n), vgot(out_n);
    ref.CopyOut(vref.data(), out_n);
    got.CopyOut(vgot.data(), out_n);
    char name[96];
    std::snprintf(name, sizeof(name), "dfly n_sessions=%u n_sel=2048", ns);
    RequireParity(name, Compare(vgot.data(), vref.data(), out_n), 0.9998, 1e-2);
  }
  for (std::uint32_t s = 0; s < 12u; ++s) {
    delete sel[s];
    delete q8[s];
    delete f16[s];
  }
}

// ---------------------------------------------------------------------------
// Microbenchmarks
// ---------------------------------------------------------------------------
void BenchAll() {
  std::printf("[bench] Q8 KV vs F16 KV (ms per call, 20 iterations)\n");
  const float scale = 1.0f / std::sqrt(256.0f);
  struct Case {
    const char* name;
    std::uint32_t tokens;
    std::uint32_t heads;
    std::uint32_t raw;
    std::uint32_t n_sel;
    std::uint32_t q_pos0;
    int iters;
  };
  const Case cases[] = {
      {"T=1 sparse n_sel=2048", 1u, 16u, 2048u, 2048u, 2048u, 100},
      {"T=7 spec verify", 7u, 16u, 1024u, 0u, 1000u, 50},
      {"T=48 (12x4 multi)", 48u, 16u, 256u, 0u, 0u, 20},
      {"T=2048 prefill dense", 2048u, 16u, 2048u, 0u, 0u, 5},
  };
  std::uint32_t seed = 5000u;
  for (const Case& c : cases) {
    if (c.tokens == 48u) continue;  // multi is timed below, it needs 12 caches
    MlaFixture fx;
    fx.Build(c.tokens, c.heads, c.raw, c.n_sel, seed++);
    const std::int32_t* sel = fx.Sel();
    BenchPair(
        c.name,
        [&]() {
          Require(hy4_mla_prefill_q8kv(fx.q.p, fx.q8_cache.p, c.raw, 0,
                                       static_cast<std::int32_t>(c.q_pos0), 0u,
                                       sel, fx.n_sel, fx.sinks.p, scale,
                                       fx.out_f16_q8.p, c.tokens, c.heads, kDk,
                                       kDv) == 1,
                  "bench q8");
        },
        [&]() {
          Require(hy4_mla_prefill_f16(fx.q.p, fx.f16_cache.p, c.raw, 0,
                                      static_cast<std::int32_t>(c.q_pos0), 0u,
                                      sel, fx.n_sel, fx.sinks.p, scale,
                                      fx.out_f16_ref.p, c.tokens, c.heads, kDk,
                                      kDv) == 1,
                  "bench f16");
        },
        c.iters);
  }

  // 12-session multi decode.
  {
    constexpr std::uint32_t kSessions = 12u, kPer = 4u, kHeads = 16u, kRaw = 256u;
    const std::uint32_t n_tok = kSessions * kPer;
    Rng rng(6060u);
    std::vector<float> norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
    Dev<float> d_norm(norm.size());
    d_norm.CopyIn(norm.data(), norm.size());
    std::vector<float> latent(std::size_t(kRaw) * kDk);
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
    Dev<float> d_latent(latent.size());
    d_latent.CopyIn(latent.data(), latent.size());
    std::vector<__half*> h_f16(kSessions);
    std::vector<Hy4Q8KvRow*> h_q8(kSessions);
    std::vector<Dev<__half>*> f16;
    std::vector<Dev<Hy4Q8KvRow>*> q8;
    for (std::uint32_t s = 0; s < kSessions; ++s) {
      auto* a = new Dev<__half>(std::size_t(kRaw) * kDk);
      auto* b = new Dev<Hy4Q8KvRow>(kRaw);
      Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, a->p, kRaw, kDk, kDv,
                                    kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
              "bench multi f16");
      Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, b->p, kRaw, kDk, kDv, kRot,
                                0u, 0u, kRaw, kTheta, kEps) == 1,
              "bench multi q8");
      h_f16[s] = a->p;
      h_q8[s] = b->p;
      f16.push_back(a);
      q8.push_back(b);
    }
    Dev<__half*> d_f16(kSessions), d_q8(kSessions);
    d_f16.CopyIn(h_f16.data(), h_f16.size());
    d_q8.CopyIn(h_q8.data(), h_q8.size());
    std::vector<std::uint32_t> h_state(n_tok);
    std::vector<std::int32_t> h_pos(n_tok);
    for (std::uint32_t t = 0; t < n_tok; ++t) {
      h_state[t] = t / kPer;
      h_pos[t] = static_cast<std::int32_t>(40u + (t / kPer) * 11u + (t % kPer));
    }
    Dev<std::uint32_t> d_state(n_tok);
    Dev<std::int32_t> d_pos(n_tok);
    d_state.CopyIn(h_state.data(), h_state.size());
    d_pos.CopyIn(h_pos.data(), h_pos.size());
    std::vector<__half> hq(std::size_t(n_tok) * kHeads * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
    Dev<__half> d_q(hq.size());
    d_q.CopyIn(hq.data(), hq.size());
    std::vector<float> hs(kHeads);
    for (std::uint32_t h = 0; h < kHeads; ++h) hs[h] = 0.1f * rng.Next();
    Dev<float> d_sinks(kHeads);
    d_sinks.CopyIn(hs.data(), hs.size());
    const std::size_t out_n = std::size_t(n_tok) * kHeads * kDv;
    Dev<float> a(out_n), b(out_n);
    BenchPair(
        "T=48 (12x4 multi)",
        [&]() {
          Require(hy4_mla_prefill_q8kv_multi(
                      d_q.p, reinterpret_cast<const void* const*>(d_q8.p),
                      d_state.p, d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p,
                      scale, a.p, n_tok, kHeads, kDk, kDv, 0u) == 1,
                  "bench multi q8");
        },
        [&]() {
          Require(hy4_mla_prefill_f16_multi(
                      d_q.p, reinterpret_cast<const void* const*>(d_f16.p),
                      d_state.p, d_pos.p, kRaw, 0, 0u, nullptr, 0u, d_sinks.p,
                      scale, b.p, n_tok, kHeads, kDk, kDv, 0u) == 1,
                  "bench multi f16");
        },
        20);
    for (std::uint32_t s = 0; s < kSessions; ++s) {
      delete f16[s];
      delete q8[s];
    }
  }

  // DFly block attention, 6 and 12 sessions.
  {
    constexpr std::uint32_t kBlock = 8u, kHeads = 16u, kRaw = 2048u,
                           kNsel = 2048u;
    Rng rng(7070u);
    std::vector<float> norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i) norm[i] = 0.9f + 0.2f * std::fabs(rng.Next());
    Dev<float> d_norm(norm.size());
    d_norm.CopyIn(norm.data(), norm.size());
    std::vector<float> latent(std::size_t(kRaw) * kDk);
    for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = 0.3f * rng.Next();
    Dev<float> d_latent(latent.size());
    d_latent.CopyIn(latent.data(), latent.size());
    for (std::uint32_t ns : {6u, 12u}) {
      const std::uint32_t n_tok = ns * kBlock;
      std::vector<Dev<__half>*> f16;
      std::vector<Dev<Hy4Q8KvRow>*> q8;
      std::vector<Dev<std::int32_t>*> sels;
      Hy4DflyMlaMeta12 meta12{};
      Hy4DflyMlaMeta m8{};
      for (std::uint32_t s = 0; s < ns; ++s) {
        auto* a = new Dev<__half>(std::size_t(kRaw) * kDk);
        auto* b = new Dev<Hy4Q8KvRow>(kRaw);
        auto* c = new Dev<std::int32_t>(kNsel);
        Require(hy4_kv_store_ring_f16(d_latent.p, d_norm.p, a->p, kRaw, kDk,
                                      kDv, kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
                "bench dfly f16 store");
        Require(hy4_kv_store_q8kv(d_latent.p, d_norm.p, b->p, kRaw, kDk, kDv,
                                  kRot, 0u, 0u, kRaw, kTheta, kEps) == 1,
                "bench dfly q8 store");
        std::vector<std::int32_t> hsel(kNsel);
        for (std::uint32_t j = 0; j < kNsel; ++j) {
          hsel[j] = (j % 29u == 5u) ? -1 : static_cast<std::int32_t>(rng.Below(kRaw));
        }
        c->CopyIn(hsel.data(), hsel.size());
        f16.push_back(a);
        q8.push_back(b);
        sels.push_back(c);
        meta12.kv_by_session[s] = b->p;
        meta12.sel_by_session[s] = c->p;
        meta12.n_sel[s] = kNsel;
        if (s < 8u) {
          m8.kv_by_session[s] = a->p;
          m8.sel_by_session[s] = c->p;
          m8.n_sel[s] = kNsel;
        }
      }
      std::vector<__half> hq(std::size_t(n_tok) * kHeads * kDk);
      for (std::size_t i = 0; i < hq.size(); ++i) hq[i] = __float2half(0.2f * rng.Next());
      Dev<__half> d_q(hq.size());
      d_q.CopyIn(hq.data(), hq.size());
      std::vector<__half> hbkv(std::size_t(ns) * kBlock * kDk);
      for (std::size_t i = 0; i < hbkv.size(); ++i) hbkv[i] = __float2half(0.2f * rng.Next());
      Dev<__half> d_bkv(hbkv.size());
      d_bkv.CopyIn(hbkv.data(), hbkv.size());
      std::vector<float> hs(kHeads);
      for (std::uint32_t h = 0; h < kHeads; ++h) hs[h] = 0.1f * rng.Next();
      Dev<float> d_sinks(kHeads);
      d_sinks.CopyIn(hs.data(), hs.size());
      const std::size_t out_n = std::size_t(n_tok) * kHeads * kDv;
      Dev<float> out(out_n);
      auto dfly_q8 = [&]() {
        Require(hy4_dfly_mla_q8kv(d_q.p, d_bkv.p, &meta12, ns, kBlock, kRaw,
                                  d_sinks.p, scale, out.p, kHeads, kDk, kDv) ==
                    1,
                "bench dfly q8");
      };
      auto dfly_f16 = [&]() {
        if (ns <= 8u) {
          Require(hy4_dfly_mla_f16(d_q.p, d_bkv.p, &m8, ns, kBlock, kRaw,
                                   d_sinks.p, scale, out.p, kHeads, kDk,
                                   kDv) == 1,
                  "bench dfly f16");
          return;
        }
        // 12 sessions: two 6-session F16 launches with the same split policy.
        for (std::uint32_t s0 = 0; s0 < ns; s0 += 6u) {
          const std::uint32_t cnt = std::min(6u, ns - s0);
          Hy4DflyMlaMeta part{};
          for (std::uint32_t j = 0; j < cnt; ++j) {
            part.kv_by_session[j] = f16[s0 + j]->p;
            part.sel_by_session[j] = sels[s0 + j]->p;
            part.n_sel[j] = kNsel;
          }
          Require(hy4_dfly_mla_f16(
                      d_q.p + std::size_t(s0) * kBlock * kHeads * kDk,
                      d_bkv.p + std::size_t(s0) * kBlock * kDk, &part, cnt,
                      kBlock, kRaw, d_sinks.p, scale,
                      out.p + std::size_t(s0) * kBlock * kHeads * kDv, kHeads,
                      kDk, kDv) == 1,
                  "bench dfly f16 split");
        }
      };
      char name[96];
      std::snprintf(name, sizeof(name), "dfly_mla n_sessions=%u (n_sel=2048)",
                    ns);
      BenchPair(name, dfly_q8, dfly_f16, 20);
      for (std::uint32_t s = 0; s < ns; ++s) {
        delete sels[s];
        delete q8[s];
        delete f16[s];
      }
    }
  }
}

void TestStoreTiming() {
  std::printf("[bench] KV store (ms per call, 50 iterations, 32 tokens)\n");
  StoreFixture fx;
  fx.Build(32u, 64u, 0u, 2024u, false);
  fx.StoreBoth();
  const float q8_ms = BenchMs(
      [&]() {
        Require(hy4_kv_store_q8kv(fx.d_kv.p, fx.d_norm.p, fx.q8.p, fx.tokens,
                                  kDk, kDv, kRot, 0u, 0u, fx.ring, kTheta,
                                  kEps) == 1,
                "bench store q8");
      },
      50);
  const float f16_ms = BenchMs(
      [&]() {
        Require(hy4_kv_store_ring_f16(fx.d_kv.p, fx.d_norm.p, fx.f16.p,
                                      fx.tokens, kDk, kDv, kRot, 0u, 0u,
                                      fx.ring, kTheta, kEps) == 1,
                "bench store f16");
      },
      50);
  BenchReport("kv_store n_tokens=32", q8_ms, f16_ms);}

}  // namespace

int main() {
  int dev = 0;
  Require(hipGetDevice(&dev) == hipSuccess, "hipGetDevice");
  hipDeviceProp_t prop{};
  Require(hipGetDeviceProperties(&prop, dev) == hipSuccess, "props");
  std::printf("hy4_q8kv_test on %s (gfx1151 target, Q8 KV row 672 B)\n",
              prop.gcnArchName);
  std::printf("sizeof(hy4q8kv row)=%zu qs=%zu scales=%zu kpe=%zu\n",
              sizeof(Hy4Q8KvRow), sizeof(Hy4Q8KvRow::qs),
              sizeof(Hy4Q8KvRow::scales), sizeof(Hy4Q8KvRow::kpe));
  TestStore();
  TestStoreVariants();
  TestCompactTree();
  TestPrefill();
  TestPrefillMulti();
  TestPrefillTree();
  TestCellsAndRing();
  TestDfly();
  TestStoreTiming();
  BenchAll();
  std::printf("HY4_Q8KV_OK\n");
  return 0;
}
