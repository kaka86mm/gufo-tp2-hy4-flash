// Compares the tiled prefill indexer scoring kernel with the per-pair kernel
// it replaced, and times both.
//
//   indexer_scores_test [n_tokens] [pools] [heads] [width] [reps]
//
// Both paths run through hy4_indexer_select_batch on the same random queries,
// weights and keys; the per-pair kernel is selected with HY4_INDEXER_TILED=0,
// which the launcher reads on every call.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <iostream>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

// The pruned path's buffers of its last run, for the "prune" mode.
extern "C" void hy4_indexer_prune_debug(const std::int32_t** cand,
                                        const std::uint32_t** count,
                                        const float** exact,
                                        std::uint32_t* room);

namespace {

void Check(hipError_t result, const char* what) {
  if (result != hipSuccess) {
    std::cout << what << ": " << hipGetErrorString(result) << "\n";
    std::exit(1);
  }
}

// An F16 value as a double, for the host.
double HalfToDouble(unsigned short h) {
  const unsigned sign = (h >> 15) & 1u;
  const unsigned exponent = (h >> 10) & 0x1fu;
  const unsigned fraction = h & 0x3ffu;
  double value;
  if (exponent == 0)
    value = std::ldexp(static_cast<double>(fraction), -24);
  else if (exponent == 31)
    value = fraction ? std::numeric_limits<double>::quiet_NaN()
                     : std::numeric_limits<double>::infinity();
  else
    value = std::ldexp(static_cast<double>(fraction | 0x400u),
                       static_cast<int>(exponent) - 25);
  return sign ? -value : value;
}

std::uint64_t g_state = 0x9e3779b97f4a7c15ull;

float Uniform() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 7;
  g_state ^= g_state << 17;
  return static_cast<float>((g_state >> 40) & 0xffffu) / 65536.0f;
}

float Normal() {
  const float u = std::max(1e-7f, Uniform());
  return std::sqrt(-2.0f * std::log(u)) * std::cos(6.2831853f * Uniform());
}

struct Inputs {
  std::vector<float> iq;
  std::vector<float> weights;
  std::vector<float> keys;
  std::vector<std::uint32_t> n_pool;
};

struct Output {
  std::vector<float> scores;
  std::vector<std::int32_t> selected;
};

// Copies of the tiled scoring kernel with one part changed each, to price
// the parts on this GPU. kPoolSpan is the pools a lane covers; with
// kQueriesFromMemory the queries are read straight from memory instead of
// being staged through shared memory; kProducts is how many of the four
// products of a pair are accumulated (1 leaves the loads and a quarter of
// the arithmetic).
using floatv4 = float __attribute__((ext_vector_type(4)));
constexpr std::uint32_t kVDepth = 16;
constexpr std::uint32_t kVRow4 = 4;
constexpr std::uint32_t kVStride4 = kVRow4 + 1;
constexpr std::uint32_t kVTokens = 64;
constexpr std::uint32_t kVTokenSpan = 8;

template <std::uint32_t kPoolSpan, bool kQueriesFromMemory, int kProducts>
__global__ __launch_bounds__(256, 1) void VariantKernel(
    const float* __restrict__ iq, const float* __restrict__ weights,
    const float* __restrict__ pool_cache,
    const std::uint32_t* __restrict__ n_pool_t, std::uint32_t stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t n_tokens, float* __restrict__ scores) {
  constexpr std::uint32_t kPools = 32 * kPoolSpan;
  constexpr std::uint32_t kFetch4 = kPools * kVRow4 / 256;
  __shared__ __attribute__((aligned(16))) floatv4 b_tile[2][kPools][kVStride4];
  __shared__ __attribute__((aligned(16)))
      floatv4 a_tile[kQueriesFromMemory ? 1 : 2][kVTokens][kVRow4];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t token0 = blockIdx.x * kVTokens;
  const std::uint32_t pool0 = blockIdx.y * kPools;
  const std::uint32_t token_span = std::min(kVTokens, n_tokens - token0);
  const std::uint32_t last_pool = n_pool_t[token0 + token_span - 1];
  if (pool0 >= last_pool) return;
  const std::uint32_t pool_count = std::min(kPools, last_pool - pool0);

  const std::uint32_t a_token = tid / kVRow4;
  const std::uint32_t a_c0 = tid % kVRow4;
  const bool a_live = a_token < token_span;
  const std::uint32_t b_pool = tid % kPools;
  const std::uint32_t b_c0 = (tid / kPools) * kFetch4;
  const bool b_live = b_pool < pool_count;
  const std::uint32_t per_head = width / kVDepth;
  const std::uint32_t steps = heads * per_head;
  const floatv4 zero = {0.0F, 0.0F, 0.0F, 0.0F};
  const floatv4* a_base =
      reinterpret_cast<const floatv4*>(iq) +
      (static_cast<std::uint64_t>(token0 + (a_live ? a_token : 0u)) * heads *
       width) / 4 + a_c0;
  const floatv4* b_base =
      reinterpret_cast<const floatv4*>(pool_cache) +
      (static_cast<std::uint64_t>(pool0 + (b_live ? b_pool : 0u)) * width) / 4 +
      b_c0;
  const std::uint32_t warp_token = token0 + warp * kVTokenSpan;
  const floatv4* q_base =
      reinterpret_cast<const floatv4*>(iq) +
      (static_cast<std::uint64_t>(warp_token < n_tokens ? warp_token : token0) *
       heads * width) / 4;
  const float* w_base =
      weights +
      static_cast<std::uint64_t>(warp_token < n_tokens ? warp_token : token0) *
          heads;

  struct Fetch {
    floatv4 a;
    floatv4 b[kFetch4];
  };
  const auto fetch = [&](std::uint32_t step) {
    Fetch f;
    if constexpr (!kQueriesFromMemory) f.a = a_base[step * kVRow4];
#pragma unroll
    for (std::uint32_t c = 0; c < kFetch4; ++c) {
      f.b[c] = b_base[(step % per_head) * kVRow4 + c];
    }
    return f;
  };
  const auto keep = [&](std::uint32_t buffer, const Fetch& f) {
    if constexpr (!kQueriesFromMemory) {
      a_tile[buffer][a_token][a_c0] = a_live ? f.a : zero;
    }
#pragma unroll
    for (std::uint32_t c = 0; c < kFetch4; ++c) {
      b_tile[buffer][b_pool][b_c0 + c] = b_live ? f.b[c] : zero;
    }
  };

  float acc[kVTokenSpan][kPoolSpan];
  float sum[kVTokenSpan][kPoolSpan];
#pragma unroll
  for (std::uint32_t ti = 0; ti < kVTokenSpan; ++ti) {
#pragma unroll
    for (std::uint32_t j = 0; j < kPoolSpan; ++j) {
      acc[ti][j] = 0.0F;
      sum[ti][j] = 0.0F;
    }
  }
  struct Operands {
    floatv4 key[kPoolSpan];
    floatv4 a[kVTokenSpan];
  };
  const auto load_ops = [&](std::uint32_t buffer, std::uint32_t step,
                            std::uint32_t c, Operands& ops) {
#pragma unroll
    for (std::uint32_t j = 0; j < kPoolSpan; ++j) {
      ops.key[j] = b_tile[buffer][lane + 32 * j][c];
    }
#pragma unroll
    for (std::uint32_t ti = 0; ti < kVTokenSpan; ++ti) {
      if constexpr (kQueriesFromMemory) {
        ops.a[ti] =
            q_base[(ti < token_span - warp * kVTokenSpan ? ti : 0u) * heads *
                       width / 4 +
                   step * kVRow4 + c];
      } else {
        ops.a[ti] = a_tile[buffer][warp * kVTokenSpan + ti][c];
      }
    }
  };
  const auto multiply = [&](const Operands& ops) {
#pragma unroll
    for (std::uint32_t ti = 0; ti < kVTokenSpan; ++ti) {
#pragma unroll
      for (std::uint32_t j = 0; j < kPoolSpan; ++j) {
        float v = acc[ti][j];
        v += ops.a[ti].x * ops.key[j].x;
        if (kProducts > 1) v += ops.a[ti].y * ops.key[j].y;
        if (kProducts > 2) v += ops.a[ti].z * ops.key[j].z;
        if (kProducts > 3) v += ops.a[ti].w * ops.key[j].w;
        acc[ti][j] = v;
      }
    }
  };

  std::uint32_t buffer = 0;
  Fetch pending = fetch(0);
  keep(buffer, pending);
  if (steps > 1) pending = fetch(1);
  for (std::uint32_t step = 0; step < steps; ++step) {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    Operands ops[2];
    load_ops(buffer, step, 0, ops[0]);
#pragma unroll
    for (std::uint32_t c = 0; c < kVRow4; ++c) {
      if (c + 1 < kVRow4) load_ops(buffer, step, c + 1, ops[(c + 1) & 1u]);
      multiply(ops[c & 1u]);
    }
    if (step % per_head == per_head - 1) {
      const std::uint32_t head = step / per_head;
#pragma unroll
      for (std::uint32_t ti = 0; ti < kVTokenSpan; ++ti) {
        const float w =
            w_base[(ti < token_span - warp * kVTokenSpan ? ti : 0u) * heads +
                   head];
#pragma unroll
        for (std::uint32_t j = 0; j < kPoolSpan; ++j) {
          sum[ti][j] += w * fmaxf(acc[ti][j], 0.0F);
          acc[ti][j] = 0.0F;
        }
      }
    }
    if (step + 1 < steps) {
      keep(buffer ^ 1u, pending);
      buffer ^= 1u;
      if (step + 2 < steps) pending = fetch(step + 2);
    }
  }

  for (std::uint32_t ti = 0; ti < kVTokenSpan; ++ti) {
    const std::uint32_t token = token0 + warp * kVTokenSpan + ti;
    if (token >= n_tokens) break;
    const std::uint32_t n_pool = n_pool_t[token];
    float* row =
        scores + static_cast<std::uint64_t>(token) * stride + pool0 + lane;
#pragma unroll
    for (std::uint32_t j = 0; j < kPoolSpan; ++j) {
      if (pool0 + lane + 32 * j < n_pool) {
        row[32 * j] = sum[ti][j] * weight_scale;
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t n_tokens = argc > 1 ? std::atoi(argv[1]) : 4096;
  const std::uint32_t pools = argc > 2 ? std::atoi(argv[2]) : 16384;
  const std::uint32_t heads = argc > 3 ? std::atoi(argv[3]) : 16;
  const std::uint32_t width = argc > 4 ? std::atoi(argv[4]) : 128;
  const std::uint32_t reps = argc > 5 ? std::atoi(argv[5]) : 3;
  // A selection window as wide as the pool row turns the top-k into a copy,
  // so the timing is the scoring alone; nothing is compared then.
  const std::uint32_t max_pools = argc > 6 ? std::atoi(argv[6]) : 512;
  const bool compare = max_pools == 512;
  // Which two runs are compared: "old" the per-pair kernel against the tiled
  // one, "new" the tiled kernel against a second run of itself, "self" the
  // per-pair kernel against itself, to tell a race from a wrong result.
  const std::string mode = argc > 7 ? argv[7] : "old";
  const bool first_tiled =
      mode == "new" || mode == "ablate" || mode == "decode" || mode == "prune";
  const bool second_tiled = mode != "self";
  // "prune": the blocked kernel against the pruned path (the pre-scores and
  // the certified cut): the selections have to be the same pools, and every
  // candidate's exact score the blocked kernel's own bits.
  const bool prune_mode = mode == "prune";
  const std::uint32_t kpool = 4;
  const std::uint32_t top_k = 2048;
  const std::uint32_t cell_stride = top_k + kpool;

  std::uint32_t regs = 0, shared = 0, local = 0;
  if (hy4_indexer_tiled_resources(&regs, &shared, &local) != 1) {
    std::cout << "tiled kernel attributes unavailable\n";
    return 1;
  }
  std::cout << "tiled kernel: " << regs << " vgprs, " << shared
            << " bytes shared, " << local << " bytes spill\n";

  Inputs in;
  in.iq.resize(static_cast<std::size_t>(n_tokens) * heads * width);
  // pool_cache holds one key of `width` floats per pool, shared by the heads.
  in.keys.resize(static_cast<std::size_t>(pools) * width);
  for (float& v : in.iq) v = Normal();
  for (float& v : in.keys) v = Normal();
  in.weights.resize(static_cast<std::size_t>(n_tokens) * heads);
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    float total = 0.0f;
    for (std::uint32_t h = 0; h < heads; ++h) {
      // A quarter of the model's indexer weights are negative: so here.
      const float e = std::exp(0.5f * Normal()) * (Uniform() < 0.25f ? -1.0f : 1.0f);
      in.weights[static_cast<std::size_t>(t) * heads + h] = e;
      total += std::fabs(e);
    }
    for (std::uint32_t h = 0; h < heads; ++h) {
      in.weights[static_cast<std::size_t>(t) * heads + h] /= total;
    }
  }
  in.n_pool.resize(n_tokens);
  const std::uint32_t base = pools > n_tokens / kpool
                                 ? pools - n_tokens / kpool
                                 : 0;
  std::uint64_t pairs = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    in.n_pool[t] = std::min(pools, base + (t + 1) / kpool);
    pairs += in.n_pool[t];
  }

  float* d_iq = nullptr;
  float* d_weights = nullptr;
  float* d_keys = nullptr;
  std::uint32_t* d_n_pool = nullptr;
  float* d_scores = nullptr;
  std::int32_t* d_selected = nullptr;
  std::int32_t* d_cells = nullptr;
  const std::size_t score_count =
      static_cast<std::size_t>(n_tokens) * pools;
  Check(hipMalloc(&d_iq, in.iq.size() * sizeof(float)), "alloc iq");
  Check(hipMalloc(&d_weights, in.weights.size() * sizeof(float)),
        "alloc weights");
  Check(hipMalloc(&d_keys, in.keys.size() * sizeof(float)), "alloc keys");
  Check(hipMalloc(&d_n_pool, in.n_pool.size() * sizeof(std::uint32_t)),
        "alloc n_pool");
  Check(hipMalloc(&d_scores, score_count * sizeof(float)), "alloc scores");
  Check(hipMalloc(&d_selected,
                  static_cast<std::size_t>(n_tokens) * max_pools *
                      sizeof(std::int32_t)),
        "alloc selected");
  Check(hipMalloc(&d_cells, static_cast<std::size_t>(n_tokens) * cell_stride *
                                sizeof(std::int32_t)),
        "alloc cells");
  Check(hipMemcpy(d_iq, in.iq.data(), in.iq.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "upload iq");
  Check(hipMemcpy(d_weights, in.weights.data(),
                  in.weights.size() * sizeof(float), hipMemcpyHostToDevice),
        "upload weights");
  Check(hipMemcpy(d_keys, in.keys.data(), in.keys.size() * sizeof(float),
                  hipMemcpyHostToDevice),
        "upload keys");
  Check(hipMemcpy(d_n_pool, in.n_pool.data(),
                  in.n_pool.size() * sizeof(std::uint32_t),
                  hipMemcpyHostToDevice),
        "upload n_pool");

  const float scale = 1.0f / std::sqrt(static_cast<float>(width * heads));
  const auto run = [&](bool tiled, bool prune) {
    setenv("HY4_INDEXER_TILED", tiled ? "1" : "0", 1);
    setenv("HY4_NO_INDEXER_PRUNE", prune ? "0" : "1", 1);
    // Every score starts as a NaN: one the kernel leaves behind is a pool it
    // did not score.
    Check(hipMemset(d_scores, 0xff, score_count * sizeof(float)),
          "poison scores");
    if (hy4_indexer_select_batch(d_iq, d_weights, d_keys, d_n_pool, n_tokens,
                                 pools, heads, width, scale, max_pools, top_k,
                                 kpool, 0, cell_stride, d_scores, d_selected,
                                 d_cells) != 1) {
      std::cout << "select_batch failed to launch\n";
      std::exit(1);
    }
    Check(hipGetLastError(), "select_batch");
    Check(hipDeviceSynchronize(), "select_batch run");
    Output out;
    out.scores.resize(score_count);
    out.selected.resize(static_cast<std::size_t>(n_tokens) * max_pools);
    Check(hipMemcpy(out.scores.data(), d_scores, score_count * sizeof(float),
                    hipMemcpyDeviceToHost),
          "download scores");
    Check(hipMemcpy(out.selected.data(), d_selected,
                    out.selected.size() * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost),
          "download selected");
    return out;
  };

  const Output old_out = compare ? run(first_tiled, false) : Output{};
  const Output new_out = run(second_tiled, prune_mode);

  if (prune_mode) {
    // The pruned path's pre-scores are F16, with the bound of their error
    // on their pool, in the first half of the scores buffer.
    const auto* stored = reinterpret_cast<const unsigned short*>(new_out.scores.data());
    const auto pre_of = [&](std::size_t index) { return HalfToDouble(stored[index]); };
    const std::int32_t* d_cand = nullptr;
    const std::uint32_t* d_count = nullptr;
    const float* d_exact = nullptr;
    std::uint32_t room = 0;
    hy4_indexer_prune_debug(&d_cand, &d_count, &d_exact, &room);
    if (d_cand == nullptr || room == 0) {
      std::cout << "the pruned path did not run\n";
      return 1;
    }
    std::vector<std::int32_t> cand(static_cast<std::size_t>(n_tokens) * room);
    std::vector<std::uint32_t> count(n_tokens);
    std::vector<float> exact(static_cast<std::size_t>(n_tokens) * room);
    Check(hipMemcpy(cand.data(), d_cand, cand.size() * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost), "download candidates");
    Check(hipMemcpy(count.data(), d_count, count.size() * sizeof(std::uint32_t),
                    hipMemcpyDeviceToHost), "download counts");
    Check(hipMemcpy(exact.data(), d_exact, exact.size() * sizeof(float),
                    hipMemcpyDeviceToHost), "download exact");
    std::uint64_t total = 0, compared = 0, other_bits = 0, unordered = 0;
    std::uint32_t least = count[0], most = 0, tokens_differ = 0, overflow = 0;
    double worst = 0.0, worst_ratio = 0.0;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      const std::uint32_t k = std::min(in.n_pool[t], max_pools);
      total += count[t];
      least = std::min(least, count[t]);
      most = std::max(most, count[t]);
      if (count[t] > room) ++overflow;
      bool same = count[t] <= room && k <= count[t];
      for (std::uint32_t i = 0; same && i < k; ++i) {
        same = new_out.selected[static_cast<std::size_t>(t) * max_pools + i] ==
               old_out.selected[static_cast<std::size_t>(t) * max_pools + i];
      }
      if (!same) ++tokens_differ;
      // The bound: sum_h |w_h| |q_h| from the host's own sums.
      double factor = 0.0;
      for (std::uint32_t h = 0; h < heads; ++h) {
        double squares = 0.0;
        for (std::uint32_t i = 0; i < width; ++i) {
          const double q = in.iq[(static_cast<std::size_t>(t) * heads + h) * width + i];
          squares += q * q;
        }
        factor += std::fabs(in.weights[static_cast<std::size_t>(t) * heads + h]) *
                  std::sqrt(squares);
      }
      for (std::uint32_t j = 0; j < std::min(count[t], room); ++j) {
        const std::uint32_t pool = static_cast<std::uint32_t>(
            cand[static_cast<std::size_t>(t) * room + j]);
        if (j > 0 && cand[static_cast<std::size_t>(t) * room + j] <=
                         cand[static_cast<std::size_t>(t) * room + j - 1]) {
          ++unordered;
        }
        if (pool >= in.n_pool[t]) continue;
        const float a = old_out.scores[static_cast<std::size_t>(t) * pools + pool];
        const float b = exact[static_cast<std::size_t>(t) * room + j];
        ++compared;
        if (std::memcmp(&a, &b, 4) != 0) {
          ++other_bits;
          worst = std::max(worst, std::fabs(static_cast<double>(a) - b));
        }
        // The stored pre-score carries the bound of its error on the pool
        // (the engine's constant, kPruneError): without it, against the
        // exact score, as a share of that bound.
        double squares = 0.0;
        for (std::uint32_t i = 0; i < width; ++i) {
          const double v = in.keys[static_cast<std::size_t>(pool) * width + i];
          squares += v * v;
        }
        const double bound = 1.1e-3 * scale * factor * std::sqrt(squares);
        const double pre = pre_of(static_cast<std::size_t>(t) * pools + pool) - bound;
        worst_ratio = std::max(worst_ratio, std::fabs(pre - static_cast<double>(a)) / bound);
      }
    }
    // The coverage of the candidate sets against the blocked kernel's own
    // scores. Every pool at or over the k-th largest exact score has to be
    // a candidate: the engine's cut is the k-th largest pre-score less the
    // largest margin, and that k-th largest is at most the k-th exact score
    // plus the largest margin. What the candidates reach below the k-th is
    // told apart: the margin band under the k-th exact score, and how many
    // of its pools are candidates (the pre-scores' errors are a few
    // percent of the margin, so most of the band is left out by design).
    std::uint64_t at_k = 0, at_k_missed = 0, band = 0, band_taken = 0;
    {
      std::vector<double> key_length(pools);
      for (std::uint32_t p = 0; p < pools; ++p) {
        double squares = 0.0;
        for (std::uint32_t i = 0; i < width; ++i) {
          const double v = in.keys[static_cast<std::size_t>(p) * width + i];
          squares += v * v;
        }
        key_length[p] = std::sqrt(squares);
      }
      std::vector<float> row(pools);
      std::vector<unsigned char> taken(pools);
      for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const std::uint32_t n = in.n_pool[t];
        if (n == 0) continue;
        std::copy_n(old_out.scores.data() + static_cast<std::size_t>(t) * pools, n, row.begin());
        const std::uint32_t k = std::min(n, max_pools);
        std::nth_element(row.begin(), row.begin() + (n - k), row.begin() + n);
        const double kth = row[n - k];
        std::fill(taken.begin(), taken.begin() + n, 0);
        for (std::uint32_t j = 0; j < std::min(count[t], room); ++j) {
          const std::uint32_t pool = static_cast<std::uint32_t>(
              cand[static_cast<std::size_t>(t) * room + j]);
          if (pool < n) taken[pool] = 1;
        }
        double factor = 0.0;
        for (std::uint32_t h = 0; h < heads; ++h) {
          double squares = 0.0;
          for (std::uint32_t i = 0; i < width; ++i) {
            const double q = in.iq[(static_cast<std::size_t>(t) * heads + h) * width + i];
            squares += q * q;
          }
          factor += std::fabs(in.weights[static_cast<std::size_t>(t) * heads + h]) *
                    std::sqrt(squares);
        }
        const double margin =
            1.1e-3 * scale * factor * *std::max_element(key_length.begin(), key_length.begin() + n);
        for (std::uint32_t p = 0; p < n; ++p) {
          const double score = old_out.scores[static_cast<std::size_t>(t) * pools + p];
          if (score >= kth) {
            ++at_k;
            if (!taken[p]) {
              ++at_k_missed;
              if (at_k_missed <= 5) {
                std::cout << "  token " << t << ": pool " << p << " with exact score "
                          << score << " against the k-th " << kth
                          << " is not a candidate\n";
              }
            }
          } else if (score >= kth - margin) {
            ++band;
            band_taken += taken[p] ? 1 : 0;
          }
        }
      }
    }
    std::cout << "pools at or over the k-th exact score: " << at_k
              << ", of them not candidates: " << at_k_missed << "\n";
    std::cout << "pools in the margin band under the k-th exact score: " << band
              << ", of them candidates: " << band_taken << "\n";
    std::cout << "candidates least " << least << " mean "
              << static_cast<double>(total) / n_tokens << " most " << most
              << "; lists not ascending " << unordered << ", past the room "
              << overflow << "\n";
    // HY4_IDX_DEBUG=<count>: the first scores of a few tokens, pre-score
    // against the blocked kernel's, side by side, and a token a character:
    // a dot where the first scores are within a thousandth of the blocked
    // kernel's, an x where they are not.
    if (const char* debug = std::getenv("HY4_IDX_DEBUG")) {
      const int n = std::min(std::atoi(debug), static_cast<int>(pools));
      std::cout << std::setprecision(6);
      for (const std::uint32_t t :
           {0u, 1u, 2u, 3u, 126u, 127u, 128u, 129u, n_tokens - 2u, n_tokens - 1u}) {
        std::cout << "token " << t << " (n_pool " << in.n_pool[t] << ", candidates "
                  << count[t] << "):";
        for (int p = 0; p < n; ++p) {
          std::cout << "  pool " << p << " pre "
                    << pre_of(static_cast<std::size_t>(t) * pools + p)
                    << " exact "
                    << old_out.scores[static_cast<std::size_t>(t) * pools + p];
        }
        std::cout << "\n";
      }
      std::string pattern;
      for (std::uint32_t t = 0; t < n_tokens; ++t) {
        if (t % 64 == 0) pattern += " ";
        std::uint32_t close = 0;
        constexpr std::uint32_t probe = 64;
        for (std::uint32_t p = 0; p < std::min(probe, in.n_pool[t]); ++p) {
          const double a = old_out.scores[static_cast<std::size_t>(t) * pools + p];
          const double b = pre_of(static_cast<std::size_t>(t) * pools + p);
          if (std::fabs(a - b) <= 1e-3 * std::max(1e-30, std::fabs(a))) ++close;
        }
        pattern += close == std::min(probe, in.n_pool[t]) ? '.' : (close == 0 ? 'X' : 'x');
      }
      std::cout << "pre-scores per token (a tile of 64 between spaces):\n"
                << pattern << "\n";
      // HY4_IDX_DEBUG=pattern: a pool tile (256 pools) for some tokens of
      // the first three token tiles, a character a pool.
      if (std::string(debug) == "pattern") {
        const std::uint32_t probe = std::min<std::uint32_t>(256, pools);
        for (const std::uint32_t t : {0u, 8u, 16u, 17u, 24u, 32u, 48u, 63u, 64u,
                                      72u, 80u, 96u, 120u, 127u, 128u, 136u}) {
          std::cout << "token " << std::setw(3) << t << ":";
          for (std::uint32_t p = 0; p < probe; ++p) {
            const double a = old_out.scores[static_cast<std::size_t>(t) * pools + p];
            const double b = pre_of(static_cast<std::size_t>(t) * pools + p);
            const bool close = std::fabs(a - b) <= 1e-3 * std::max(1e-30, std::fabs(a));
            std::cout << (close ? '.' : 'x');
          }
          std::cout << "\n";
        }
      }
    }
    std::cout << "selection: " << tokens_differ << " of " << n_tokens
              << " tokens differ from the blocked kernel's\n";
    std::cout << std::scientific << std::setprecision(3)
              << "exact scores compared " << compared << ": " << other_bits
              << " not the blocked kernel's bits (worst " << worst << ")\n";
    std::cout << "of the candidates, |pre-score - exact| / bound is at most "
              << worst_ratio << "\n";
    // Both paths timed, three times each, the better two kept out of order.
    const auto timed = [&](bool prune, const char* what) {
      setenv("HY4_INDEXER_TILED", "1", 1);
      setenv("HY4_NO_INDEXER_PRUNE", prune ? "0" : "1", 1);
      hipEvent_t start = nullptr;
      hipEvent_t stop = nullptr;
      Check(hipEventCreate(&start), "event");
      Check(hipEventCreate(&stop), "event");
      float best = 1e30f;
      for (std::uint32_t r = 0; r < 3; ++r) {
        Check(hipEventRecord(start), "record");
        hy4_indexer_select_batch(d_iq, d_weights, d_keys, d_n_pool, n_tokens,
                                 pools, heads, width, scale, max_pools, top_k,
                                 kpool, 0, cell_stride, d_scores, d_selected,
                                 d_cells);
        Check(hipEventRecord(stop), "record");
        Check(hipEventSynchronize(stop), "synchronize");
        float ms = 0.0f;
        Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        best = std::min(best, ms);
      }
      hipEventDestroy(start);
      hipEventDestroy(stop);
      std::cout << std::fixed << std::setprecision(3) << best << " ms  " << what
                << ", scores and selection\n";
    };
    timed(false, "blocked kernel");
    timed(true, "pruned path");
    return 0;
  }

  if (mode == "ablate") {
    // The tiled kernel's own scores, just produced, are the reference.
    const auto variant = [&](auto kernel, std::uint32_t tile_pools,
                             const char* what) {
      hipFuncAttributes attr{};
      Check(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)),
            "kernel attributes");
      const dim3 grid((n_tokens + 63) / 64, (pools + tile_pools - 1) / tile_pools);
      hipLaunchKernelGGL(kernel, grid, dim3(256), 0, 0, d_iq, d_weights, d_keys,
                         d_n_pool, pools, heads, width, scale, n_tokens, d_scores);
      Check(hipGetLastError(), "variant launch");
      Check(hipDeviceSynchronize(), "variant run");
      std::vector<float> got(score_count);
      Check(hipMemcpy(got.data(), d_scores, score_count * sizeof(float),
                      hipMemcpyDeviceToHost),
            "download");
      double worst = 0.0;
      std::uint64_t beyond = 0;
      for (std::uint32_t t = 0; t < n_tokens; ++t) {
        const float* a = new_out.scores.data() + static_cast<std::size_t>(t) * pools;
        const float* b = got.data() + static_cast<std::size_t>(t) * pools;
        for (std::uint32_t p = 0; p < in.n_pool[t]; ++p) {
          const double diff = std::fabs(static_cast<double>(a[p]) - b[p]);
          worst = std::max(worst, diff);
          if (diff > 1e-5) ++beyond;
        }
      }
      hipEvent_t start = nullptr;
      hipEvent_t stop = nullptr;
      Check(hipEventCreate(&start), "event");
      Check(hipEventCreate(&stop), "event");
      float best = 1e30f;
      for (std::uint32_t r = 0; r < 3; ++r) {
        Check(hipEventRecord(start), "record");
        hipLaunchKernelGGL(kernel, grid, dim3(256), 0, 0, d_iq, d_weights,
                           d_keys, d_n_pool, pools, heads, width, scale,
                           n_tokens, d_scores);
        Check(hipEventRecord(stop), "record");
        Check(hipEventSynchronize(stop), "synchronize");
        float ms = 0.0f;
        Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
        best = std::min(best, ms);
      }
      hipEventDestroy(start);
      hipEventDestroy(stop);
      std::cout << std::fixed << std::setprecision(2) << best << " ms  " << what
                << "  [" << attr.numRegs << " vgprs, " << attr.localSizeBytes
                << " B spill; max diff " << std::setprecision(1) << std::scientific
                << worst << ", " << std::fixed << beyond << " beyond 1e-5]\n";
    };
    variant(VariantKernel<4, false, 4>, 128, "4 pools/lane, queries staged (production shape)");
    variant(VariantKernel<4, false, 1>, 128, "4 pools/lane, quarter of the products");
    variant(VariantKernel<4, true, 4>, 128, "4 pools/lane, queries from memory");
    variant(VariantKernel<8, false, 4>, 256, "8 pools/lane, queries staged");
    variant(VariantKernel<8, false, 1>, 256, "8 pools/lane, quarter of the products");
    variant(VariantKernel<8, true, 4>, 256, "8 pools/lane, queries from memory");
    return 0;
  }

  if (compare) {
    // HY4_IDX_DEBUG=<count> prints the first scores of token 0 side by side.
    if (const char* count = std::getenv("HY4_IDX_DEBUG")) {
      const int n = std::min(std::atoi(count), static_cast<int>(in.n_pool[0]));
      const float* a = old_out.scores.data();
      const float* b = new_out.scores.data();
      std::cout << std::setprecision(5);
      for (int p = 0; p < n; ++p) {
        std::cout << "pool " << p << ": per-pair " << a[p] << "  batch " << b[p] << "\n";
      }
    }
  double max_abs = 0.0;
  // Where the tiled kernel left scores unscored, by token tile and pool tile
  // (64 tokens, 128 pools): the first few, and how many tiles are hit.
  std::uint64_t tile_reported = 0;
  std::cout << "unscored tiles (token tile, pool tile, unscored, scored):\n";
  for (std::uint32_t tt = 0; tt < (n_tokens + 63) / 64 && tile_reported < 12; ++tt) {
    for (std::uint32_t pt = 0; pt < (pools + 127) / 128 && tile_reported < 12; ++pt) {
      std::uint64_t missing = 0;
      std::uint64_t live = 0;
      for (std::uint32_t t = tt * 64; t < std::min(n_tokens, tt * 64 + 64); ++t) {
        const float* b = new_out.scores.data() + static_cast<std::size_t>(t) * pools;
        for (std::uint32_t p = pt * 128; p < std::min(pools, pt * 128 + 128); ++p) {
          if (p >= in.n_pool[t]) continue;
          ++live;
          if (!std::isfinite(b[p])) ++missing;
        }
      }
      if (missing != 0 && tile_reported < 12) {
        std::cout << "  (" << tt << ", " << pt << ", " << missing << ", " << live << ")\n";
        ++tile_reported;
      }
    }
  }
  double max_rel = 0.0;
  std::uint64_t compared = 0;
  std::uint64_t non_finite = 0;
  std::uint64_t beyond_rounding = 0;
  std::uint32_t worst_t = 0;
  std::uint32_t worst_p = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* a = old_out.scores.data() + static_cast<std::size_t>(t) * pools;
    const float* b = new_out.scores.data() + static_cast<std::size_t>(t) * pools;
    for (std::uint32_t p = 0; p < in.n_pool[t]; ++p) {
      const double diff = std::fabs(static_cast<double>(a[p]) - b[p]);
      if (diff > max_abs) {
        max_abs = diff;
        worst_t = t;
        worst_p = p;
      }
      if (diff > 1e-5) ++beyond_rounding;
      max_rel = std::max(max_rel,
                         diff / std::max(1e-9, std::fabs(static_cast<double>(a[p]))));
      if (!std::isfinite(b[p])) ++non_finite;
      ++compared;
    }
  }
  if (compared != 0 && worst_p >= 1 && worst_p + 1 < pools) {
    const float* a = old_out.scores.data() + static_cast<std::size_t>(worst_t) * pools;
    const float* b = new_out.scores.data() + static_cast<std::size_t>(worst_t) * pools;
    std::cout << std::setprecision(7) << "largest difference at token " << worst_t
              << " pool " << worst_p << " (n_pool " << in.n_pool[worst_t]
              << "): old " << a[worst_p] << " new " << b[worst_p]
              << "; neighbours old " << a[worst_p - 1] << " " << a[worst_p + 1]
              << " new " << b[worst_p - 1] << " " << b[worst_p + 1] << "; "
              << beyond_rounding << " scores differ by more than 1e-5\n";
  }

  std::uint64_t same = 0;
  std::uint64_t differing_tokens = 0;
  std::uint32_t worst_overlap = max_pools;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t k = std::min(in.n_pool[t], max_pools);
    std::vector<std::int32_t> a(
        old_out.selected.begin() + static_cast<std::size_t>(t) * max_pools,
        old_out.selected.begin() + static_cast<std::size_t>(t) * max_pools + k);
    std::vector<std::int32_t> b(
        new_out.selected.begin() + static_cast<std::size_t>(t) * max_pools,
        new_out.selected.begin() + static_cast<std::size_t>(t) * max_pools + k);
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::vector<std::int32_t> both(k);
    const auto end = std::set_intersection(a.begin(), a.end(), b.begin(), b.end(),
                                           both.begin());
    const std::uint64_t overlap =
        static_cast<std::uint64_t>(end - both.begin());
    same += overlap;
    if (overlap != k) {
      ++differing_tokens;
      worst_overlap = std::min(worst_overlap, static_cast<std::uint32_t>(overlap));
    }
  }

  std::cout << std::fixed << std::setprecision(3);
  std::uint64_t old_non_finite = 0;
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* a = old_out.scores.data() + static_cast<std::size_t>(t) * pools;
    for (std::uint32_t p = 0; p < in.n_pool[t]; ++p) {
      if (!std::isfinite(a[p])) ++old_non_finite;
    }
  }
  for (const std::uint32_t t : {0u, n_tokens / 2, n_tokens - 1}) {
    const float* a = old_out.scores.data() + static_cast<std::size_t>(t) * pools;
    const float* b = new_out.scores.data() + static_cast<std::size_t>(t) * pools;
    std::cout << std::setprecision(6) << "token " << t << " n_pool "
              << in.n_pool[t] << " first scores: old " << a[0] << " " << a[1]
              << " " << a[2] << " new " << b[0] << " " << b[1] << " " << b[2]
              << "; selected old " << old_out.selected[static_cast<std::size_t>(t) * max_pools]
              << " new " << new_out.selected[static_cast<std::size_t>(t) * max_pools] << "\n";
  }
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "tokens " << n_tokens << " pools " << pools << " heads " << heads
            << " width " << width << " pairs " << pairs << "\n";
  std::cout << "scores compared " << compared << ": max abs diff " << max_abs
            << " (rel " << std::scientific << max_rel << "), non-finite new "
            << non_finite << " old " << old_non_finite << "\n";
  std::cout << std::fixed << "selection: " << differing_tokens << " of "
            << n_tokens << " tokens differ, same pools " << same << "/"
            << (pairs < static_cast<std::uint64_t>(n_tokens) * max_pools
                    ? pairs
                    : static_cast<std::uint64_t>(n_tokens) * max_pools)
            << ", worst overlap " << worst_overlap << "/" << max_pools << "\n";
  }

  // A selection checked against a reference computed here from the kernel's
  // own scores with the specified rule: every pool above the k-th largest
  // key, then pools tied with it, in ascending pool order, up to k. Entry
  // for entry, order included. Returns how many tokens differ.
  const auto selection_mismatches = [&](const float* rows, std::uint32_t row_stride,
                                        const std::uint32_t* n_pools,
                                        std::uint32_t tokens,
                                        const std::int32_t* selected,
                                        std::uint32_t selected_stride,
                                        std::uint32_t window) {
    const auto ordered_key = [](float f) {
      std::uint32_t u = 0;
      std::memcpy(&u, &f, sizeof(u));
      return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };
    std::uint64_t wrong_tokens = 0;
    std::uint32_t reported = 0;
    for (std::uint32_t t = 0; t < tokens; ++t) {
      const std::uint32_t n = n_pools[t];
      const std::uint32_t k = std::min(n, window);
      if (k == 0) continue;
      const float* row = rows + static_cast<std::size_t>(t) * row_stride;
      std::vector<std::int32_t> expected;
      if (k >= n) {
        for (std::uint32_t p = 0; p < k; ++p) expected.push_back(static_cast<std::int32_t>(p));
      } else {
        std::vector<std::uint32_t> keys(n);
        for (std::uint32_t p = 0; p < n; ++p) keys[p] = ordered_key(row[p]);
        std::nth_element(keys.begin(), keys.begin() + (k - 1), keys.end(), std::greater<std::uint32_t>());
        const std::uint32_t threshold = keys[k - 1];
        for (int pass = 0; pass < 2 && expected.size() < k; ++pass) {
          for (std::uint32_t p = 0; p < n && expected.size() < k; ++p) {
            const std::uint32_t key = ordered_key(row[p]);
            if (pass == 0 ? key > threshold : key == threshold) expected.push_back(static_cast<std::int32_t>(p));
          }
        }
      }
      const std::int32_t* got = selected + static_cast<std::size_t>(t) * selected_stride;
      std::uint32_t first_bad = k;
      for (std::uint32_t i = 0; i < k; ++i) {
        if (got[i] != expected[i]) {
          first_bad = i;
          break;
        }
      }
      if (first_bad != k) {
        ++wrong_tokens;
        if (reported < 5) {
          std::cout << "selection order: token " << t << " n_pool " << n << " differs at " << first_bad
                    << " of " << k << ": got " << got[first_bad] << " expected " << expected[first_bad] << "\n";
          ++reported;
        }
      }
    }
    return wrong_tokens;
  };
  if (compare) {
    std::cout << "selection against the host reference: "
              << selection_mismatches(new_out.scores.data(), pools, in.n_pool.data(),
                                      n_tokens, new_out.selected.data(), max_pools,
                                      max_pools)
              << " of " << n_tokens << " tokens differ\n";
  }

  if (mode == "decode") {
    // The decode path's entry points: one query, scores against every pool
    // in double precision on the host, then the selection against the rule.
    std::uint8_t* d_used = nullptr;
    Check(hipMalloc(&d_used, pools), "alloc used");
    const std::uint32_t sizes[] = {std::min(pools, 7u), std::min(pools, 300u),
                                   std::min(pools, 4096u), pools};
    for (const std::uint32_t n : sizes) {
      Check(hipMemset(d_scores, 0xff, static_cast<std::size_t>(n) * sizeof(float)),
            "poison scores");
      if (hy4_indexer_scores(d_iq, d_weights, d_keys, n, heads, width, scale,
                             d_scores) != 1 ||
          hy4_indexer_topk(d_scores, d_used, d_selected, n,
                           std::min(n, max_pools)) != 1) {
        std::cout << "decode path failed to launch\n";
        return 1;
      }
      Check(hipGetLastError(), "decode path");
      Check(hipDeviceSynchronize(), "decode path run");
      std::vector<float> got(n);
      const std::uint32_t k = std::min(n, max_pools);
      std::vector<std::int32_t> sel(k);
      Check(hipMemcpy(got.data(), d_scores, n * sizeof(float), hipMemcpyDeviceToHost),
            "download");
      Check(hipMemcpy(sel.data(), d_selected, k * sizeof(std::int32_t), hipMemcpyDeviceToHost),
            "download");
      double worst_rel = 0.0;
      std::uint64_t non_finite = 0;
      for (std::uint32_t p = 0; p < n; ++p) {
        double total = 0.0;
        for (std::uint32_t h = 0; h < heads; ++h) {
          double dot = 0.0;
          for (std::uint32_t d = 0; d < width; ++d) {
            dot += static_cast<double>(in.iq[h * width + d]) *
                   static_cast<double>(in.keys[static_cast<std::size_t>(p) * width + d]);
          }
          total += static_cast<double>(in.weights[h]) * std::max(dot, 0.0);
        }
        const double reference = total * scale;
        if (!std::isfinite(got[p])) ++non_finite;
        worst_rel = std::max(worst_rel,
                             std::fabs(static_cast<double>(got[p]) - reference) /
                                 std::max(1e-9, std::fabs(reference)));
      }
      const std::vector<std::uint32_t> one{n};
      std::cout << "decode path, n_pool " << n << ": max rel diff vs double reference "
                << std::scientific << std::setprecision(2) << worst_rel << ", non-finite "
                << non_finite << ", selection mismatches "
                << selection_mismatches(got.data(), n, one.data(), 1, sel.data(), k, max_pools)
                << "\n";
    }
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    Check(hipEventCreate(&start), "event");
    Check(hipEventCreate(&stop), "event");
    float best = 1e30f;
    for (int r = 0; r < 5; ++r) {
      Check(hipEventRecord(start), "record");
      if (hy4_indexer_scores(d_iq, d_weights, d_keys, pools, heads, width, scale,
                             d_scores) != 1 ||
          hy4_indexer_topk(d_scores, d_used, d_selected, pools,
                           std::min(pools, max_pools)) != 1) {
        std::cout << "decode path failed to launch\n";
        return 1;
      }
      Check(hipEventRecord(stop), "record");
      Check(hipEventSynchronize(stop), "synchronize");
      float ms = 0.0f;
      Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
      best = std::min(best, ms);
    }
    hipEventDestroy(start);
    hipEventDestroy(stop);
    std::cout << std::fixed << std::setprecision(4) << best
              << " ms  decode path, scores and selection, n_pool " << pools << "\n";
    hipFree(d_used);
    return 0;
  }

  for (int pass = compare ? 0 : 1; pass < 2; ++pass) {
    const bool tiled = pass == 1;
    setenv("HY4_INDEXER_TILED", tiled ? "1" : "0", 1);
    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    Check(hipEventCreate(&start), "event");
    Check(hipEventCreate(&stop), "event");
    run(tiled, false);
    float best = 1e30f;
    for (std::uint32_t r = 0; r < reps; ++r) {
      Check(hipEventRecord(start), "record");
      if (hy4_indexer_select_batch(d_iq, d_weights, d_keys, d_n_pool, n_tokens,
                                   pools, heads, width, scale, max_pools, top_k,
                                   kpool, 0, cell_stride, d_scores, d_selected,
                                   d_cells) != 1) {
        std::cout << "select_batch failed to launch\n";
        return 1;
      }
      Check(hipEventRecord(stop), "record");
      Check(hipEventSynchronize(stop), "synchronize");
      float ms = 0.0f;
      Check(hipEventElapsedTime(&ms, start, stop), "elapsed");
      best = std::min(best, ms);
    }
    std::cout << (tiled ? "tiled" : "per-pair") << ": " << best
              << " ms, " << (static_cast<double>(pairs) / (best * 1e-3) * 1e-6)
              << " M pairs/s\n";
    hipEventDestroy(start);
    hipEventDestroy(stop);
  }
  return 0;
}
