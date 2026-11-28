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

extern "C" int hy4_f16_dense(int type, const void* w, const void* x, void* out,
                             std::uint32_t m, std::uint32_t n,
                             std::uint32_t k, std::uint32_t groups,
                             std::uint32_t io, hipStream_t stream);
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

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::size_t> batches;
  std::string only;  ///< --only <text>: run the shapes whose name contains it
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--sustain" && i + 1 < argc) {
      Sustain(std::atoi(argv[++i]), 2135);
      return 0;
    }
    if (arg == "--only" && i + 1 < argc) {
      only = argv[++i];
      continue;
    }
    batches.push_back(std::stoul(arg));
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
