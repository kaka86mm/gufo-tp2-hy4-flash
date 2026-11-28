// Times the sparse cell attention of one decode step on random data, to
// price it without the engine, and checks its value pass against a
// double-precision reference.
//
//   cells_attention_test [cells]
//
// cells is the selected cells of the step (default 2051: the full selection
// window at a long context).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

namespace {

void Check(hipError_t result, const char* what) {
  if (result != hipSuccess) {
    std::cout << what << ": " << hipGetErrorString(result) << "\n";
    std::exit(1);
  }
}

std::uint64_t g_state = 0x243f6a8885a308d3ull;

std::uint32_t Next() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  return static_cast<std::uint32_t>(g_state >> 32);
}

float Unit() {
  return static_cast<float>(Next() >> 8) / 16777216.0f;
}

float Normal() {
  const float u = std::max(1.0e-7f, Unit());
  return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * Unit());
}

constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kKvWidth = 576;
constexpr std::uint32_t kVWidth = 512;
constexpr std::uint32_t kRows = 8192;
constexpr float kScale = 0.0416667f;

float Best(const std::function<void()>& launch) {
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  Check(hipEventCreate(&start), "event");
  Check(hipEventCreate(&stop), "event");
  launch();
  Check(hipDeviceSynchronize(), "warm-up");
  float best = 1e30f;
  for (int r = 0; r < 5; ++r) {
    Check(hipEventRecord(start), "record");
    launch();
    Check(hipEventRecord(stop), "record");
    Check(hipEventSynchronize(stop), "synchronize");
    float ms = 0.0f;
    Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
    best = std::min(best, ms);
  }
  hipEventDestroy(start);
  hipEventDestroy(stop);
  return best;
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t cells = argc > 1 ? std::atoi(argv[1]) : 2051;
  const std::uint32_t stride = cells + 1;
  std::vector<float> q(kHeads * kKvWidth);
  std::vector<__half> cache(static_cast<std::size_t>(kRows) * kKvWidth);
  std::vector<float> sinks(kHeads);
  std::vector<std::int32_t> cell_list(stride);
  for (float& v : q) v = 0.5f * Normal();
  for (__half& v : cache) v = __float2half(Normal());
  for (std::uint32_t h = 0; h < kHeads; ++h) {
    sinks[h] = 0.25f * static_cast<float>(h);
  }
  // Ascending cells like a real selection over a long context.
  for (std::uint32_t j = 0; j < cells; ++j) {
    cell_list[j] = static_cast<std::int32_t>(j);
  }
  cell_list[cells] = -1;
  float* d_q = nullptr;
  __half* d_cache = nullptr;
  float* d_sinks = nullptr;
  std::int32_t* d_cells = nullptr;
  float* d_scores = nullptr;
  float* d_out = nullptr;
  float* d_weights = nullptr;
  std::int32_t* d_list = nullptr;
  Check(hipMalloc(&d_q, q.size() * sizeof(float)), "alloc q");
  Check(hipMalloc(&d_cache, cache.size() * sizeof(__half)), "alloc cache");
  Check(hipMalloc(&d_sinks, sinks.size() * sizeof(float)), "alloc sinks");
  Check(hipMalloc(&d_cells, cell_list.size() * sizeof(std::int32_t)), "alloc cells");
  Check(hipMalloc(&d_scores, kHeads * stride * sizeof(float)), "alloc scores");
  Check(hipMalloc(&d_out, kHeads * kVWidth * sizeof(float)), "alloc out");
  Check(hipMalloc(&d_weights, kHeads * stride * sizeof(float)), "alloc weights");
  Check(hipMalloc(&d_list, stride * sizeof(std::int32_t)), "alloc list");
  Check(hipMemcpy(d_q, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice), "upload q");
  Check(hipMemcpy(d_cache, cache.data(), cache.size() * sizeof(__half), hipMemcpyHostToDevice), "upload cache");
  Check(hipMemcpy(d_sinks, sinks.data(), sinks.size() * sizeof(float), hipMemcpyHostToDevice), "upload sinks");
  Check(hipMemcpy(d_cells, cell_list.data(), cell_list.size() * sizeof(std::int32_t), hipMemcpyHostToDevice), "upload cells");

  // The value pass of one token against a double-precision reference, with
  // holes in the list and lengths off the group size.
  std::vector<float> out(kHeads * kVWidth);
  std::vector<std::uint32_t> sizes;
  for (const std::uint32_t n : {1u, 31u, 32u, 33u, 70u, 513u, cells}) {
    if (n <= cells) sizes.push_back(n);
  }
  for (const std::uint32_t n : sizes) {
    std::vector<float> w(static_cast<std::size_t>(kHeads) * n);
    std::vector<std::int32_t> holes(n);
    for (float& v : w) v = Unit();
    for (std::uint32_t j = 0; j < n; ++j) {
      holes[j] = j % 29 == 7 ? -1 : static_cast<std::int32_t>((j * 7919) % kRows);
    }
    Check(hipMemcpy(d_weights, w.data(), w.size() * sizeof(float), hipMemcpyHostToDevice), "upload weights");
    Check(hipMemcpy(d_list, holes.data(), holes.size() * sizeof(std::int32_t), hipMemcpyHostToDevice), "upload list");
    if (hy4_mqa_value_f16(d_weights, d_cache, d_list, 1, n, kHeads, kKvWidth,
                          kVWidth, 0, 0, d_out) != 1) {
      std::cout << "value pass failed to launch\n";
      return 1;
    }
    Check(hipDeviceSynchronize(), "value pass run");
    Check(hipMemcpy(out.data(), d_out, out.size() * sizeof(float), hipMemcpyDeviceToHost), "download");
    double worst = 0.0;
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      for (std::uint32_t v = 0; v < kVWidth; ++v) {
        double reference = 0.0;
        for (std::uint32_t j = 0; j < n; ++j) {
          if (holes[j] >= 0) {
            reference +=
                static_cast<double>(w[static_cast<std::size_t>(h) * n + j]) *
                static_cast<double>(__half2float(
                    cache[static_cast<std::size_t>(holes[j]) * kKvWidth + v]));
          }
        }
        const double got = out[static_cast<std::size_t>(h) * kVWidth + v];
        worst = std::max(worst,
                         std::fabs(got - reference) / std::max(1e-6, std::fabs(reference)));
      }
    }
    std::cout << "value pass, " << n << " cells: max relative difference "
              << std::scientific << std::setprecision(2) << worst << "\n";
  }

  const float decode = Best([&] {
    if (hy4_mla_attention_cells_f16_buf(d_q, d_cache, d_sinks, 1, stride,
                                       d_cells, kHeads, kKvWidth, kVWidth,
                                       kScale, d_out, d_scores) != 1) {
      std::cout << "decode attention failed to launch\n";
      std::exit(1);
    }
  });
  Check(hipMemcpy(out.data(), d_out, out.size() * sizeof(float), hipMemcpyDeviceToHost), "download");
  const std::uint64_t finite =
      std::count_if(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
  std::cout << std::fixed << std::setprecision(4) << "one decode step, "
            << cells << " cells: " << decode << " ms per layer (" << finite
            << " of " << out.size() << " outputs finite)\n";
  hipFree(d_q);
  hipFree(d_cache);
  hipFree(d_sinks);
  hipFree(d_cells);
  hipFree(d_scores);
  hipFree(d_out);
  hipFree(d_weights);
  hipFree(d_list);
  return 0;
}
