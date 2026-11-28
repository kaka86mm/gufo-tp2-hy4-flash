// Compares the fused prefill attention's prefetched key loads with the
// path that loads each tile at the top of the tile, bit for bit, and times
// both on the shapes the sparse and the sliding-window layers run.
//
//   mla_prefill_test [tokens] [cells] [rows] [reps]
//
// tokens are the rows of one prompt chunk that select their own keys (the
// chunk's rows below the selection window take the dense path), cells the
// keys a token selects, in groups of kpool = 4 like the pools, rows the KV
// ring. HY4_MLA_PREFETCH=0 selects the unprefetched kernel.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

// Declared by the engine, not by the kernel header.
extern "C" int hy4_mla_prefill_f16(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

namespace {

void Check(hipError_t result, const char* what) {
  if (result != hipSuccess) {
    std::cout << what << ": " << hipGetErrorString(result) << "\n";
    std::exit(1);
  }
}

std::uint64_t g_state = 0x9e3779b97f4a7c15ull;

std::uint32_t Next() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  return static_cast<std::uint32_t>(g_state >> 32);
}

float Normal() {
  const float u = std::max(1.0e-7f, static_cast<float>(Next() >> 8) / 16777216.0f);
  return std::sqrt(-2.0f * std::log(u)) *
         std::cos(6.2831853f * static_cast<float>(Next() >> 8) / 16777216.0f);
}

constexpr std::uint32_t kDk = 576;
constexpr std::uint32_t kDv = 512;
constexpr std::uint32_t kKpool = 4;
constexpr std::uint32_t kWindow = 2048;  // rows below it take the dense path
constexpr float kScale = 0.0625f;        // 1 / sqrt(256)

struct Case {
  const char* what;
  std::uint32_t heads;
  bool sparse;
};

void Exercise(const Case& c, std::uint32_t tokens, std::uint32_t cells,
              std::uint32_t rows, std::uint32_t reps) {
  const std::uint32_t stride = kWindow;
  const std::uint32_t key_count = rows;
  if (kWindow + tokens > key_count) {
    std::cout << "rows must cover the selection window and the tokens\n";
    std::exit(1);
  }
  std::vector<float> q(tokens * c.heads * kDk);
  std::vector<float> keys(static_cast<std::size_t>(key_count) * kDk);
  std::vector<float> sinks(c.heads);
  std::vector<std::int32_t> cell_list(static_cast<std::size_t>(tokens) * stride, -1);
  std::vector<std::uint32_t> counts(tokens);
  for (float& v : q) v = 0.5f * Normal();
  for (float& v : keys) v = Normal();
  for (std::uint32_t h = 0; h < c.heads; ++h) {
    sinks[h] = -3.0f + 0.25f * static_cast<float>(h);
  }
  for (std::uint32_t t = 0; t < tokens; ++t) {
    if (!c.sparse) {
      counts[t] = 0;
      continue;
    }
    // Pools of the token's history, a random sample of them, ascending as
    // the selection emits them, each expanded to its kpool cells, and a
    // ragged tail as the token's own partial pool leaves.
    const std::uint32_t position = kWindow + t;
    const std::uint32_t n = std::min(cells, position);
    const std::uint32_t full = n / kKpool;
    // The first cell of the oldest pool the sample may draw.
    const std::uint32_t first_base = (position / kKpool - full) * kKpool;
    std::vector<std::uint32_t> bases;
    std::vector<std::uint8_t> taken(full, 0);
    while (bases.size() < full) {
      const std::uint32_t k = Next() % full;
      if (taken[k]) continue;
      taken[k] = 1;
      bases.push_back(first_base + k * kKpool);
    }
    std::sort(bases.begin(), bases.end());
    std::int32_t* out = cell_list.data() + static_cast<std::size_t>(t) * stride;
    std::uint32_t n_cells = 0;
    for (const std::uint32_t base : bases) {
      for (std::uint32_t j = 0; j < kKpool && n_cells < n; ++j) {
        out[n_cells++] = static_cast<std::int32_t>(base + j);
      }
    }
    // A hole in the list, and the count a row short of the stride.
    if (n_cells > 9) out[n_cells / 2] = -1;
    counts[t] = std::max<std::uint32_t>(1, n_cells - (t % 3));
  }
  const std::size_t out_count = static_cast<std::size_t>(tokens) * c.heads * kDv;
  __half* d_q = nullptr;
  __half* d_keys = nullptr;
  float* d_sinks = nullptr;
  std::int32_t* d_cells = nullptr;
  float* d_out = nullptr;
  Check(hipMalloc(&d_q, q.size() * sizeof(__half)), "alloc q");
  Check(hipMalloc(&d_keys, keys.size() * sizeof(__half)), "alloc keys");
  Check(hipMalloc(&d_sinks, sinks.size() * sizeof(float)), "alloc sinks");
  Check(hipMalloc(&d_cells, cell_list.size() * sizeof(std::int32_t)), "alloc cells");
  Check(hipMalloc(&d_out, out_count * sizeof(float)), "alloc out");
  {
    std::vector<__half> half(q.size());
    for (std::size_t i = 0; i < q.size(); ++i) half[i] = __float2half(q[i]);
    Check(hipMemcpy(d_q, half.data(), half.size() * sizeof(__half), hipMemcpyHostToDevice), "upload q");
    half.resize(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) half[i] = __float2half(keys[i]);
    Check(hipMemcpy(d_keys, half.data(), half.size() * sizeof(__half), hipMemcpyHostToDevice), "upload keys");
    Check(hipMemcpy(d_sinks, sinks.data(), sinks.size() * sizeof(float), hipMemcpyHostToDevice), "upload sinks");
    Check(hipMemcpy(d_cells, cell_list.data(), cell_list.size() * sizeof(std::int32_t), hipMemcpyHostToDevice), "upload cells");
  }
  const auto run = [&](bool prefetch) {
    setenv("HY4_MLA_PREFETCH", prefetch ? "1" : "0", 1);
    Check(hipMemset(d_out, 0, out_count * sizeof(float)), "clear out");
    // Rows past the selection window: every one is above n_sel, so the
    // sparse cases read their lists and the window cases their 512 keys.
    if (hy4_mla_prefill_f16(d_q, d_keys, key_count, 0, kWindow,
                            c.sparse ? 0u : 512u,
                            c.sparse ? d_cells : nullptr, stride, d_sinks,
                            kScale, d_out, tokens, c.heads, kDk, kDv) != 1) {
      std::cout << "attention failed to launch\n";
      std::exit(1);
    }
    Check(hipGetLastError(), "attention launch");
    Check(hipDeviceSynchronize(), "attention run");
  };
  std::vector<float> first(out_count), second(out_count);
  run(false);
  Check(hipMemcpy(first.data(), d_out, out_count * sizeof(float), hipMemcpyDeviceToHost), "download");
  run(true);
  Check(hipMemcpy(second.data(), d_out, out_count * sizeof(float), hipMemcpyDeviceToHost), "download");
  std::uint64_t different = 0;
  double worst = 0.0;
  std::uint64_t non_finite = 0;
  for (std::size_t i = 0; i < out_count; ++i) {
    if (!std::isfinite(second[i])) ++non_finite;
    if (first[i] != second[i]) {
      ++different;
      worst = std::max(worst, std::fabs(static_cast<double>(first[i]) - second[i]));
    }
  }
  std::cout << c.what << ": tokens " << tokens << " cells " << cells << " rows "
            << rows << " heads " << c.heads << " -> " << different << " of "
            << out_count << " outputs differ" << (different == 0 ? "  IDENTICAL" : "  DIFFER")
            << " (non-finite " << non_finite << ")\n";
  hipEvent_t start = nullptr;
  hipEvent_t stop = nullptr;
  Check(hipEventCreate(&start), "event");
  Check(hipEventCreate(&stop), "event");
  for (int pass = 0; pass < 2; ++pass) {
    run(pass == 1);
    float best = 1e30f;
    for (std::uint32_t r = 0; r < reps; ++r) {
      Check(hipEventRecord(start), "record");
      if (hy4_mla_prefill_f16(d_q, d_keys, key_count, 0, kWindow,
                              c.sparse ? 0u : 512u,
                              c.sparse ? d_cells : nullptr, stride, d_sinks,
                              kScale, d_out, tokens, c.heads, kDk, kDv) != 1) {
        std::cout << "attention failed to launch\n";
        std::exit(1);
      }
      Check(hipEventRecord(stop), "record");
      Check(hipEventSynchronize(stop), "synchronize");
      float ms = 0.0f;
      Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
      best = std::min(best, ms);
    }
    std::cout << std::fixed << std::setprecision(3) << "    " << best << " ms  "
              << (pass == 1 ? "next tile's keys in flight" : "keys loaded at the top of each tile")
              << "  (" << best / tokens * 1e3 << " us a token)\n";
  }
  hipEventDestroy(start);
  hipEventDestroy(stop);
  hipFree(d_q);
  hipFree(d_keys);
  hipFree(d_sinks);
  hipFree(d_cells);
  hipFree(d_out);
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t tokens = argc > 1 ? std::atoi(argv[1]) : 6144;
  const std::uint32_t cells = argc > 2 ? std::atoi(argv[2]) : 2046;
  const std::uint32_t rows = argc > 3 ? std::atoi(argv[3]) : 8192;
  const std::uint32_t reps = argc > 4 ? std::atoi(argv[4]) : 3;
  Exercise({"sparse, ragged", 16, true}, 37, 300, 2200, 1);
  Exercise({"sparse, one cell", 16, true}, 5, 1, 2200, 1);
  Exercise({"sparse, chunk shape", 16, true}, tokens, cells, rows, reps);
  Exercise({"window, odd rows", 32, false}, 33, 0, 2200, 1);
  Exercise({"window, chunk shape", 32, false}, tokens, 0, rows, reps);
  return 0;
}
