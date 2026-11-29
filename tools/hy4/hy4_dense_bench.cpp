// Dense projection microbenchmark across the shapes one TP2 rank runs, on one
// GPU: the W8A8 route (the engine's default), the upstream FP16 prefill GEMM
// (Q8_0 weights scaled to FP16 in the kernel, FP32 accumulation) and the hy4
// F16 dense kernel. Reports ms, TFLOPS and each candidate's largest error
// against W8A8.  Usage: hy4_dense_bench [tokens...]  (default 2135)
//   hy4_dense_bench --sustain <seconds>  one wide GEMM back to back, with the
//                    per-second rate, to show how sustained load changes it.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"

extern "C" int hy4_f16_dense(int type, const void* w, const void* x, void* out,
                             std::uint32_t m, std::uint32_t n,
                             std::uint32_t k, std::uint32_t groups,
                             std::uint32_t io, hipStream_t stream);
extern "C" int hy4_f16_dense_pair(int type, const void* w1, void* out1,
                                   std::uint32_t m1, const void* w2, void* out2,
                                   std::uint32_t m2, const void* x,
                                   std::uint32_t n, std::uint32_t k,
                                   std::uint32_t io, hipStream_t stream);
extern "C" int hy4_gemv(int type, const void* w, const float* x, float* y,
                        std::uint32_t m, std::uint32_t k, std::uint32_t n,
                        void* scratch, hipStream_t stream);
extern "C" std::uint64_t hy4_gemv_scratch_bytes(void);
extern "C" int hy4_gemv_swiglu(int type, const void* gate, const void* up,
                               const float* x, float* y, std::uint32_t m,
                               std::uint32_t k, float limit, std::uint32_t n,
                               void* scratch, hipStream_t stream);
extern "C" int hy4_attn_gemm_f32(const float* x, const float* w, float* out,
                                 std::uint32_t tokens, std::uint32_t rows,
                                 std::uint32_t cols, bool fast,
                                 hipStream_t stream);

namespace qrocm = gufo::models::qwen38_flash_next::rocm;

namespace {

constexpr int kQ8Type = 8;  // HY4_TYPE_Q8_0
constexpr int kIters = 8;

struct Shape {
  const char* name;
  std::size_t m;
  std::size_t k;
};

const Shape kShapes[] = {
    {"router 512x3072", 512, 3072},
    {"wkv 576x3072", 576, 3072},
    {"wq_a 1024x3072", 1024, 3072},
    {"wq_b_s 2048x1024", 2048, 1024},
    {"routed_down 1536x3072", 1536, 3072},
    {"routed_up 3072x1536", 3072, 1536},
    {"wq_b_s 4096x1024", 4096, 1024},
    {"wo_s 3072x4096", 3072, 4096},
    {"gate_s 4096x3072", 4096, 3072},
    {"gate_w 8192x3072", 8192, 3072},
    {"wo_w 3072x8192", 3072, 8192},
    {"wq_b_w 8192x1024", 8192, 1024},
    {"engram_kv_b 15360x1536", 15360, 1536},
    {"gate_x 13824x3072", 13824, 3072},
    {"wo_x 3072x13824", 3072, 13824},
};

// The hyper-connection mixes: F32 weights with 8 or 16 rows over a wide
// input, which the engine runs through hy4_attn_gemm_f32, not a Q8 route.
const Shape kMixShapes[] = {
    {"hc mix 8x12288", 8, 12288},
    {"hc mix 16x3072", 16, 3072},
};

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(status));
    std::exit(1);
  }
}

template <typename F>
double TimeMs(F&& body) {
  hipEvent_t start = nullptr;
  hipEvent_t end = nullptr;
  Check(hipEventCreate(&start), "event create");
  Check(hipEventCreate(&end), "event create");
  body();
  body();
  Check(hipDeviceSynchronize(), "warm sync");
  Check(hipEventRecord(start), "event record");
  for (int i = 0; i < kIters; ++i) body();
  Check(hipEventRecord(end), "event record");
  Check(hipDeviceSynchronize(), "sync");
  float ms = 0.0F;
  Check(hipEventElapsedTime(&ms, start, end), "event elapsed");
  Check(hipEventDestroy(start), "event destroy");
  Check(hipEventDestroy(end), "event destroy");
  return ms / kIters;
}

/// Largest absolute difference from `reference`, relative to the largest
/// reference magnitude.
double RelativeError(const std::vector<float>& candidate,
                     const std::vector<float>& reference) {
  double peak = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    peak = std::max<double>(peak, std::abs(reference[i]));
    worst = std::max<double>(worst, std::abs(candidate[i] - reference[i]));
  }
  return peak > 0.0 ? worst / peak : 0.0;
}

void RunMixShape(const Shape& shape, std::size_t tokens) {
  const std::size_t rows = shape.m;
  const std::size_t cols = shape.k;
  const double gflop = 2.0 * tokens * rows * cols / 1e9;
  std::mt19937 rng(4321u + static_cast<unsigned>(rows * 31 + cols));
  std::normal_distribution<float> value(0.0F, 0.5F);
  std::vector<float> host_w(rows * cols);
  for (float& v : host_w) v = value(rng) * 0.02F;
  std::vector<float> host_x(tokens * cols);
  for (float& v : host_x) v = value(rng);
  float* w = nullptr;
  float* x = nullptr;
  float* out = nullptr;
  Check(hipMalloc(&w, host_w.size() * sizeof(float)), "malloc mix w");
  Check(hipMalloc(&x, host_x.size() * sizeof(float)), "malloc mix x");
  Check(hipMalloc(&out, tokens * rows * sizeof(float)), "malloc mix out");
  Check(hipMemcpy(w, host_w.data(), host_w.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy mix w");
  Check(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy mix x");
  const auto mix = [&] {
    return hy4_attn_gemm_f32(
        x, w, out, static_cast<std::uint32_t>(tokens),
        static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(cols),
        rows >= 8, nullptr);
  };
  const int mix_rc = mix();
  const double mix_ms = mix_rc == 0 ? -1.0 : TimeMs(mix);
  const double mix_tf = mix_ms > 0.0 ? gflop / mix_ms : 0.0;
  std::printf("%-20s %5zux%-5zu %8zu  %8.3f %7.1f  f32 mix gemm (rc %d)\n",
              shape.name, rows, cols, tokens, mix_ms, mix_tf, mix_rc);
  std::fflush(stdout);
  hipFree(w);
  hipFree(x);
  hipFree(out);
}

void RunShape(const Shape& shape, std::size_t tokens) {
  const std::size_t m = shape.m;
  const std::size_t k = shape.k;
  const double gflop = 2.0 * tokens * m * k / 1e9;
  std::mt19937 rng(1234u + static_cast<unsigned>(m * 31 + k));
  std::uniform_real_distribution<float> scale(0.004F, 0.016F);
  std::uniform_int_distribution<int> quant(-128, 127);
  std::normal_distribution<float> value(0.0F, 0.5F);
  std::vector<unsigned char> host_w(m * k / 32 * 34);
  for (std::size_t b = 0; b < m * k / 32; ++b) {
    const unsigned short d = [&] {
      __half half = __float2half(scale(rng));
      unsigned short bits = 0;
      std::memcpy(&bits, &half, sizeof(bits));
      return bits;
    }();
    host_w[b * 34] = static_cast<unsigned char>(d & 0xff);
    host_w[b * 34 + 1] = static_cast<unsigned char>(d >> 8);
    for (int i = 0; i < 32; ++i)
      host_w[b * 34 + 2 + i] = static_cast<unsigned char>(quant(rng) & 0xff);
  }
  std::vector<float> host_x(tokens * k);
  for (float& v : host_x) v = value(rng);

  void* w = nullptr;
  float* x = nullptr;
  void* xq = nullptr;
  __half* xh = nullptr;
  float* out_a = nullptr;
  float* out_b = nullptr;
  float* out_c = nullptr;
  Check(hipMalloc(&w, host_w.size()), "malloc w");
  Check(hipMalloc(&x, host_x.size() * sizeof(float)), "malloc x");
  Check(hipMalloc(&xq, qrocm::Q8TiledBytes(tokens, k)), "malloc xq");
  Check(hipMalloc(&xh, tokens * k * sizeof(__half)), "malloc xh");
  Check(hipMalloc(&out_a, tokens * m * sizeof(float)), "malloc out a");
  Check(hipMalloc(&out_b, tokens * m * sizeof(float)), "malloc out b");
  Check(hipMalloc(&out_c, tokens * m * sizeof(float)), "malloc out c");
  Check(hipMemcpy(w, host_w.data(), host_w.size(), hipMemcpyHostToDevice),
        "copy w");
  Check(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "copy x");

  const double w8a8_ms = TimeMs([&] {
    qrocm::QuantizeQ8Tiled(x, xq, tokens, k, nullptr);
    const bool ok = qrocm::W8A8Gemm(w, xq, out_a, tokens, m, k, nullptr);
    if (!ok) std::fprintf(stderr, "W8A8Gemm declined m=%zu k=%zu\n", m, k);
  });
  const double up16_ms = TimeMs([&] {
    gufo::hip::LaunchFloatToFp16(x, xh, tokens * k, nullptr);
    gufo::hip::LaunchBatchedQuantGEMMFp16(gufo::core::GgmlType::kQ8_0, w, xh,
                                          out_b, tokens, m, k, nullptr);
  });
  const double up16_gemm_ms = TimeMs([&] {
    gufo::hip::LaunchBatchedQuantGEMMFp16(gufo::core::GgmlType::kQ8_0, w, xh,
                                          out_b, tokens, m, k, nullptr);
  });
  const int hy4_rc = hy4_f16_dense(kQ8Type, w, x, out_c,
                                   static_cast<std::uint32_t>(m),
                                   static_cast<std::uint32_t>(tokens),
                                   static_cast<std::uint32_t>(k), 1, 0, nullptr);
  const double hy4_ms =
      hy4_rc == 0 ? TimeMs([&] {
        hy4_f16_dense(kQ8Type, w, x, out_c, static_cast<std::uint32_t>(m),
                      static_cast<std::uint32_t>(tokens),
                      static_cast<std::uint32_t>(k), 1, 0, nullptr);
      })
                  : -1.0;

  std::vector<float> ref(tokens * m);
  std::vector<float> got(tokens * m);
  Check(hipMemcpy(ref.data(), out_a, ref.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "copy ref");
  Check(hipMemcpy(got.data(), out_b, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost),
        "copy up16");
  const double up16_err = RelativeError(got, ref);
  double hy4_err = -1.0;
  if (hy4_rc == 0) {
    Check(hipMemcpy(got.data(), out_c, got.size() * sizeof(float),
                    hipMemcpyDeviceToHost),
          "copy hy4");
    hy4_err = RelativeError(got, ref);
  }
  std::printf("%-20s %5zux%-5zu %8zu  %8.3f %7.1f  %8.3f %7.1f %8.3f %7.1f "
              "%9.2e  %8.3f %7.1f %9.2e\n",
              shape.name, m, k, tokens, w8a8_ms, gflop / w8a8_ms, up16_ms,
              gflop / up16_ms, up16_gemm_ms, gflop / up16_gemm_ms, up16_err,
              hy4_ms, hy4_ms > 0 ? gflop / hy4_ms : 0.0, hy4_err);
  std::fflush(stdout);
  hipFree(w);
  hipFree(x);
  hipFree(xq);
  hipFree(xh);
  hipFree(out_a);
  hipFree(out_b);
  hipFree(out_c);
}

/// Runs the wide gate GEMM back to back and prints its rate for each second
/// of wall time, so clock behaviour under sustained load is visible.
void Sustain(int seconds, std::size_t tokens) {
  const std::size_t m = 8192;
  const std::size_t k = 3072;
  const double gflop = 2.0 * tokens * m * k / 1e9;
  void* w = nullptr;
  float* x = nullptr;
  void* xq = nullptr;
  float* out = nullptr;
  Check(hipMalloc(&w, m * k / 32 * 34), "malloc w");
  Check(hipMalloc(&x, tokens * k * sizeof(float)), "malloc x");
  Check(hipMalloc(&xq, qrocm::Q8TiledBytes(tokens, k)), "malloc xq");
  Check(hipMalloc(&out, tokens * m * sizeof(float)), "malloc out");
  Check(hipMemset(w, 0x11, m * k / 32 * 34), "fill w");
  Check(hipMemset(x, 0, tokens * k * sizeof(float)), "fill x");
  hipEvent_t start = nullptr;
  hipEvent_t end = nullptr;
  Check(hipEventCreate(&start), "event create");
  Check(hipEventCreate(&end), "event create");
  const auto t0 = std::chrono::steady_clock::now();
  std::printf("sustain: gate %zux%zu at %zu tokens\n", m, k, tokens);
  for (int second = 1; second <= seconds; ++second) {
    Check(hipEventRecord(start), "event record");
    int calls = 0;
    double elapsed = 0.0;
    do {
      qrocm::QuantizeQ8Tiled(x, xq, tokens, k, nullptr);
      qrocm::W8A8Gemm(w, xq, out, tokens, m, k, nullptr);
      ++calls;
      elapsed = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t0)
                    .count();
    } while (elapsed < static_cast<double>(second));
    Check(hipEventRecord(end), "event record");
    Check(hipEventSynchronize(end), "event sync");
    float ms = 0.0F;
    Check(hipEventElapsedTime(&ms, start, end), "event elapsed");
    std::printf("  second %2d: %4d calls, %6.3f ms each, %5.1f TFLOPS\n",
                second, calls, ms / calls, gflop * calls / ms);
    std::fflush(stdout);
  }
  Check(hipEventDestroy(start), "event destroy");
  Check(hipEventDestroy(end), "event destroy");
  hipFree(w);
  hipFree(x);
  hipFree(xq);
  hipFree(out);
}

template <typename F>
double TimeMsRotate(int iters, std::size_t ncopy, F&& body) {
  hipEvent_t start = nullptr;
  hipEvent_t end = nullptr;
  Check(hipEventCreate(&start), "event create");
  Check(hipEventCreate(&end), "event create");
  for (int i = 0; i < 4; ++i) body(i % ncopy);
  Check(hipDeviceSynchronize(), "warm sync");
  Check(hipEventRecord(start), "event record");
  for (int i = 0; i < iters; ++i) body(i % ncopy);
  Check(hipEventRecord(end), "event record");
  Check(hipDeviceSynchronize(), "sync");
  float ms = 0.0F;
  Check(hipEventElapsedTime(&ms, start, end), "event elapsed");
  Check(hipEventDestroy(start), "event destroy");
  Check(hipEventDestroy(end), "event destroy");
  return ms / iters;
}

std::vector<unsigned char> MakeFakeQ8(std::size_t m, std::size_t k,
                                      unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> scale(0.004F, 0.016F);
  std::uniform_int_distribution<int> quant(-128, 127);
  std::vector<unsigned char> host_w(m * k / 32 * 34);
  for (std::size_t b = 0; b < m * k / 32; ++b) {
    const unsigned short d = [&] {
      __half half = __float2half(scale(rng));
      unsigned short bits = 0;
      std::memcpy(&bits, &half, sizeof(bits));
      return bits;
    }();
    host_w[b * 34] = static_cast<unsigned char>(d & 0xff);
    host_w[b * 34 + 1] = static_cast<unsigned char>(d >> 8);
    for (int i = 0; i < 32; ++i) {
      host_w[b * 34 + 2 + i] = static_cast<unsigned char>(quant(rng) & 0xff);
    }
  }
  return host_w;
}

void RunSmall(const std::string& only) {
  qfn_mmq_init(0);
  const Shape small_shapes[] = {
      {"head 60416x3072", 60416, 3072},
      {"dfly_ffn 4608x3072", 4608, 3072},
      {"gate_w 8192x3072", 8192, 3072},
      {"wo_w 3072x8192", 3072, 8192},
      {"dfly_corr 3072x6144", 3072, 6144},
      {"routed_up 3072x1536", 3072, 1536},
      {"shexp 1536x3072", 1536, 3072},
      {"wq_a 1024x3072", 1024, 3072},
      {"wkv 576x3072", 576, 3072},
  };
  const std::size_t kTokens[] = {1, 2, 3, 4, 5, 6, 7, 8};
  constexpr int kSmallIters = 16;

  void* scratch = nullptr;
  const std::uint64_t scratch_bytes = hy4_gemv_scratch_bytes();
  Check(hipMalloc(&scratch, scratch_bytes), "malloc gemv scratch");
  Check(hipMemset(scratch, 0, scratch_bytes), "zero gemv scratch");

  std::printf("\n=== SMALL-N DRAM-COLD Q8_0 BENCHMARK ===\n");
  std::printf("%-20s %4s %4s  %8s %8s %8s %8s %8s  %-8s %8s\n",
              "shape", "N", "cpy", "gemv_sp", "gemv_ns", "mmq", "hy4f16",
              "up16_q", "winner", "f16_err");

  for (const Shape& s : small_shapes) {
    if (!only.empty() && std::string(s.name).find(only) == std::string::npos) {
      continue;
    }
    const std::size_t m = s.m;
    const std::size_t k = s.k;
    const std::size_t wbytes = m * (k / 32) * 34;
    const std::size_t ncopy =
        std::max<std::size_t>(1, (160ull << 20) / std::max<std::size_t>(1, wbytes));
    const std::vector<unsigned char> host_w =
        MakeFakeQ8(m, k, static_cast<unsigned>(1234u + m * 31 + k));

    constexpr std::size_t kMaxN = 8;
    std::mt19937 rng(5678u + static_cast<unsigned>(m + k));
    std::normal_distribution<float> val(0.0F, 0.5F);
    std::vector<float> host_x(kMaxN * k);
    for (float& v : host_x) v = val(rng);

    char* w_pool = nullptr;
    float* x = nullptr;
    __half* xh = nullptr;
    float* out_ref = nullptr;
    float* out_test = nullptr;
    Check(hipMalloc(&w_pool, ncopy * wbytes), "malloc small w_pool");
    Check(hipMalloc(&x, host_x.size() * sizeof(float)), "malloc small x");
    Check(hipMalloc(&xh, kMaxN * k * sizeof(__half)), "malloc small xh");
    Check(hipMalloc(&out_ref, kMaxN * m * sizeof(float)), "malloc small ref");
    Check(hipMalloc(&out_test, kMaxN * m * sizeof(float)), "malloc small test");
    for (std::size_t c = 0; c < ncopy; ++c) {
      Check(hipMemcpy(w_pool + c * wbytes, host_w.data(), wbytes,
                      hipMemcpyHostToDevice),
            "copy small w");
    }
    Check(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "copy small x");

    for (const std::size_t n : kTokens) {
      const double gsp = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        hy4_gemv(kQ8Type, w_pool + c * wbytes, x, out_test,
                 static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k),
                 static_cast<std::uint32_t>(n), scratch, nullptr);
      });
      const double gns = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        hy4_gemv(kQ8Type, w_pool + c * wbytes, x, out_test,
                 static_cast<std::uint32_t>(m), static_cast<std::uint32_t>(k),
                 static_cast<std::uint32_t>(n), nullptr, nullptr);
      });
      const double mmq = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        qfn_mmq_q8_0_dense(w_pool + c * wbytes, x, out_ref,
                           static_cast<int>(m), static_cast<int>(n),
                           static_cast<int>(k), nullptr);
      });
      const int f16_rc = hy4_f16_dense(
          kQ8Type, w_pool, x, out_test, static_cast<std::uint32_t>(m),
          static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(k), 1, 0,
          nullptr);
      const double f16 = f16_rc == 0
          ? TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
              hy4_f16_dense(kQ8Type, w_pool + c * wbytes, x, out_test,
                            static_cast<std::uint32_t>(m),
                            static_cast<std::uint32_t>(n),
                            static_cast<std::uint32_t>(k), 1, 0, nullptr);
            })
          : 999.0;
      const double up16 = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        gufo::hip::LaunchFloatToFp16(x, xh, n * k, nullptr);
        gufo::hip::LaunchBatchedQuantGEMMFp16(
            gufo::core::GgmlType::kQ8_0, w_pool + c * wbytes, xh, out_test, n,
            m, k, nullptr);
      });

      double f16_err = -1.0;
      if (f16_rc == 0) {
        qfn_mmq_q8_0_dense(w_pool, x, out_ref, static_cast<int>(m),
                           static_cast<int>(n), static_cast<int>(k), nullptr);
        hy4_f16_dense(kQ8Type, w_pool, x, out_test,
                      static_cast<std::uint32_t>(m),
                      static_cast<std::uint32_t>(n),
                      static_cast<std::uint32_t>(k), 1, 0, nullptr);
        std::vector<float> h_ref(n * m), h_got(n * m);
        Check(hipMemcpy(h_ref.data(), out_ref, n * m * sizeof(float),
                        hipMemcpyDeviceToHost),
              "copy small ref");
        Check(hipMemcpy(h_got.data(), out_test, n * m * sizeof(float),
                        hipMemcpyDeviceToHost),
              "copy small got");
        f16_err = RelativeError(h_got, h_ref);
      }

      const struct {
        const char* name;
        double ms;
      } cands[] = {
          {"gemv_sp", gsp},
          {"gemv_ns", gns},
          {"mmq", mmq},
          {"hy4f16", f16},
          {"up16_q", up16},
      };
      const char* win = cands[0].name;
      double best = cands[0].ms;
      for (const auto& c : cands) {
        if (c.ms < best) {
          best = c.ms;
          win = c.name;
        }
      }
      std::printf("%-20s %4zu %4zu  %8.3f %8.3f %8.3f %8.3f %8.3f  %-8s %8.2e\n",
                  s.name, n, ncopy, gsp, gns, mmq, f16, up16, win, f16_err);
    }
    std::fflush(stdout);
    Check(hipFree(w_pool), "free small w_pool");
    Check(hipFree(x), "free small x");
    Check(hipFree(xh), "free small xh");
    Check(hipFree(out_ref), "free small ref");
    Check(hipFree(out_test), "free small test");
  }

  // Paired SwiGLU projections (dfly ffn, dfly corr, shared expert).
  const Shape pair_shapes[] = {
      {"dfly_ffn_p 4608x3072", 4608, 3072},
      {"dfly_corr_p 3072x6144", 3072, 6144},
      {"shexp_p 1536x3072", 1536, 3072},
  };
  std::printf("\n=== SMALL-N DRAM-COLD Q8_0 PAIRED SWIGLU ===\n");
  std::printf("%-21s %4s %4s  %8s %8s %8s %8s  %-9s\n",
              "shape", "N", "cpy", "gsw_sp", "gsw_ns", "mmqx2", "f16p+sw",
              "winner");
  for (const Shape& s : pair_shapes) {
    if (!only.empty() && std::string(s.name).find(only) == std::string::npos) {
      continue;
    }
    const std::size_t m = s.m;
    const std::size_t k = s.k;
    const std::size_t wbytes = m * (k / 32) * 34;
    const std::size_t ncopy =
        std::max<std::size_t>(1, (80ull << 20) / std::max<std::size_t>(1, wbytes));
    const std::vector<unsigned char> h1 =
        MakeFakeQ8(m, k, static_cast<unsigned>(2234u + m + k));
    const std::vector<unsigned char> h2 =
        MakeFakeQ8(m, k, static_cast<unsigned>(3234u + m + k));

    constexpr std::size_t kMaxN = 8;
    std::mt19937 rng(777u + static_cast<unsigned>(m));
    std::normal_distribution<float> val(0.0F, 0.5F);
    std::vector<float> host_x(kMaxN * k);
    for (float& v : host_x) v = val(rng);

    char* w1 = nullptr;
    char* w2 = nullptr;
    float* x = nullptr;
    float* oa = nullptr;
    float* ob = nullptr;
    float* oc = nullptr;
    Check(hipMalloc(&w1, ncopy * wbytes), "malloc p w1");
    Check(hipMalloc(&w2, ncopy * wbytes), "malloc p w2");
    Check(hipMalloc(&x, host_x.size() * sizeof(float)), "malloc p x");
    Check(hipMalloc(&oa, kMaxN * m * sizeof(float)), "malloc p oa");
    Check(hipMalloc(&ob, kMaxN * m * sizeof(float)), "malloc p ob");
    Check(hipMalloc(&oc, kMaxN * m * sizeof(float)), "malloc p oc");
    for (std::size_t c = 0; c < ncopy; ++c) {
      Check(hipMemcpy(w1 + c * wbytes, h1.data(), wbytes, hipMemcpyHostToDevice),
            "copy p w1");
      Check(hipMemcpy(w2 + c * wbytes, h2.data(), wbytes, hipMemcpyHostToDevice),
            "copy p w2");
    }
    Check(hipMemcpy(x, host_x.data(), host_x.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "copy p x");

    for (const std::size_t n : kTokens) {
      const double gsp = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        hy4_gemv_swiglu(kQ8Type, w1 + c * wbytes, w2 + c * wbytes, x, oc,
                        static_cast<std::uint32_t>(m),
                        static_cast<std::uint32_t>(k), 0.0F,
                        static_cast<std::uint32_t>(n), scratch, nullptr);
      });
      const double gns = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        hy4_gemv_swiglu(kQ8Type, w1 + c * wbytes, w2 + c * wbytes, x, oc,
                        static_cast<std::uint32_t>(m),
                        static_cast<std::uint32_t>(k), 0.0F,
                        static_cast<std::uint32_t>(n), nullptr, nullptr);
      });
      const double mmqx2 = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        qfn_mmq_q8_0_dense(w1 + c * wbytes, x, oa, static_cast<int>(m),
                           static_cast<int>(n), static_cast<int>(k), nullptr);
        qfn_mmq_q8_0_dense(w2 + c * wbytes, x, ob, static_cast<int>(m),
                           static_cast<int>(n), static_cast<int>(k), nullptr);
        hy4_swiglu_clamp(oa, ob, oc, static_cast<std::uint32_t>(n * m),
                         1e30F);
      });
      const double f16p = TimeMsRotate(kSmallIters, ncopy, [&](std::size_t c) {
        hy4_f16_dense_pair(kQ8Type, w1 + c * wbytes, oa,
                           static_cast<std::uint32_t>(m), w2 + c * wbytes, ob,
                           static_cast<std::uint32_t>(m), x,
                           static_cast<std::uint32_t>(n),
                           static_cast<std::uint32_t>(k), 0u, nullptr);
        hy4_swiglu_clamp(oa, ob, oc, static_cast<std::uint32_t>(n * m),
                         1e30F);
      });
      const struct {
        const char* name;
        double ms;
      } cands[] = {
          {"gsw_sp", gsp},
          {"gsw_ns", gns},
          {"mmqx2", mmqx2},
          {"f16p+sw", f16p},
      };
      const char* win = cands[0].name;
      double best = cands[0].ms;
      for (const auto& c : cands) {
        if (c.ms < best) {
          best = c.ms;
          win = c.name;
        }
      }
      std::printf("%-21s %4zu %4zu  %8.3f %8.3f %8.3f %8.3f  %-9s\n",
                  s.name, n, ncopy, gsp, gns, mmqx2, f16p, win);
    }
    std::fflush(stdout);
    Check(hipFree(w1), "free p w1");
    Check(hipFree(w2), "free p w2");
    Check(hipFree(x), "free p x");
    Check(hipFree(oa), "free p oa");
    Check(hipFree(ob), "free p ob");
    Check(hipFree(oc), "free p oc");
  }
  Check(hipFree(scratch), "free scratch");
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::size_t> batches;
  std::string only;  ///< --only <text>: run the shapes whose name contains it
  bool small = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--sustain" && i + 1 < argc) {
      Sustain(std::atoi(argv[++i]), 2135);
      return 0;
    }
    if (arg == "--small") {
      small = true;
      continue;
    }
    if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
      continue;
    }
    batches.push_back(std::stoul(arg));
  }
  if (small) {
    RunSmall(only);
    return 0;
  }
  if (batches.empty()) batches.push_back(2135);

  std::printf("%9s %10s %8s  %8s %7s  %8s %7s %8s %7s %9s  %8s %7s %9s\n",
              "shape", "m,k", "tokens", "w8a8", "TF", "up16", "TF", "gemm",
              "TF", "err", "hy4f16", "TF", "err");
  for (const std::size_t tokens : batches) {
    for (const Shape& shape : kShapes) {
      if (only.empty() || std::string(shape.name).find(only) != std::string::npos) {
        RunShape(shape, tokens);
      }
    }
    for (const Shape& shape : kMixShapes) {
      if (only.empty() || std::string(shape.name).find(only) != std::string::npos) {
        RunMixShape(shape, tokens);
      }
    }
  }
  return 0;
}
