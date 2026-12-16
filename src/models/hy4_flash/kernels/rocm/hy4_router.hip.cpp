#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

bool FastRouterOff() {
  if (const char* v = std::getenv("HY4_NO_STEP7")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  if (const char* v = std::getenv("HY4_NO_FAST_ROUTER")) {
    if (v[0] != '\0' && v[0] != '0') return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step7", "r")) {
    std::fclose(f);
    return true;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-fast-router", "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step33RouterLdsEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP33")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step33", "r")) {
    std::fclose(f);
    return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP33_ROUTER_LDS")) {
    if (v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step33-router-lds", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

__device__ __forceinline__ float Hy4Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// Warp-per-token exact top-k for 512 experts (k <= 32): each lane holds 16
// experts in registers and resolves top-k via k warp-tournament reductions
// (eliminating the O(N^2) = 262,144 LDS comparisons per token while keeping
// bit-identical lowest-index tie-breaking and rank-ordered sum reduction).
template <std::uint32_t kWarps>
__global__ __launch_bounds__(32 * kWarps) void router_topk_warp512_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    std::uint32_t n_tokens, std::uint32_t k, float scale,
    std::int32_t* __restrict__ selected, float* __restrict__ weights) {
  constexpr std::uint32_t kExperts = 512u;
  constexpr std::uint32_t kPerLane = kExperts / 32u;  // 16
  __shared__ float s_bias[kExperts];
  for (std::uint32_t e = threadIdx.x; e < kExperts; e += 32u * kWarps) {
    s_bias[e] = bias != nullptr ? bias[e] : 0.0f;
  }
  __syncthreads();

  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t t = blockIdx.x * kWarps + warp;
  if (t >= n_tokens) return;

  const float* row = logits + static_cast<std::uint64_t>(t) * kExperts;
  float prob[kPerLane];
  float sc[kPerLane];
#pragma unroll
  for (std::uint32_t m = 0; m < kPerLane; ++m) {
    const std::uint32_t e = lane + 32u * m;
    const float p = Hy4Sigmoid(row[e]);
    prob[m] = p;
    sc[m] = p + s_bias[e];
  }

  std::uint32_t picked = 0u;
  std::int32_t my_sel = 0;
  float my_prob = 0.0f;
  for (std::uint32_t r = 0; r < k; ++r) {
    float best_sc = -INFINITY;
    std::uint32_t best_idx = 0xffffffffu;
    float best_p = 0.0f;
#pragma unroll
    for (std::uint32_t m = 0; m < kPerLane; ++m) {
      if (((picked >> m) & 1u) == 0u) {
        const std::uint32_t e = lane + 32u * m;
        const float v = sc[m];
        if (best_idx == 0xffffffffu || v > best_sc) {
          best_sc = v;
          best_idx = e;
          best_p = prob[m];
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float osc = __shfl_xor(best_sc, off, 32);
      const std::uint32_t oidx = __shfl_xor(best_idx, off, 32);
      const float op = __shfl_xor(best_p, off, 32);
      if (oidx != 0xffffffffu &&
          (best_idx == 0xffffffffu || osc > best_sc ||
           (osc == best_sc && oidx < best_idx))) {
        best_sc = osc;
        best_idx = oidx;
        best_p = op;
      }
    }
    if ((best_idx & 31u) == lane) {
      picked |= (1u << (best_idx >> 5));
    }
    if (lane == r) {
      my_sel = static_cast<std::int32_t>(best_idx);
      my_prob = best_p;
    }
  }

  float sum = 0.0f;
  for (std::uint32_t i = 0; i < k; ++i) {
    sum += __shfl(my_prob, static_cast<int>(i), 32);
  }
  sum = fmaxf(sum, 6.103515625e-5f);
  if (lane < k) {
    const std::uint64_t at = static_cast<std::uint64_t>(t) * k + lane;
    selected[at] = my_sel;
    weights[at] = my_prob / sum * scale;
  }
}

__global__ void router_topk_block_kernel(const float* logits,
                                         const float* bias,
                                         std::uint32_t n_experts,
                                         std::uint32_t k, float scale,
                                         std::int32_t* selected,
                                         float* weights) {
  extern __shared__ float shared[];
  float* score = shared;
  float* prob = shared + n_experts;
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    const float p = Hy4Sigmoid(logits[static_cast<std::uint64_t>(t) * n_experts + e]);
    prob[e] = p;
    score[e] = p + (bias != nullptr ? bias[e] : 0.0f);
  }
  __syncthreads();
  // Exact top-k by rank: every thread counts how many scores beat it, so all
  // 512 experts are resolved in one parallel pass instead of a serial
  // insertion sort on thread 0 (that cost ~140 us per layer).
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    const float sc = score[e];
    std::uint32_t rank = 0;
    for (std::uint32_t j = 0; j < n_experts; ++j) {
      const float other = score[j];
      rank += (other > sc) || (other == sc && j < e);
    }
    if (rank < k) {
      selected[static_cast<std::uint64_t>(t) * k + rank] =
          static_cast<std::int32_t>(e);
      weights[static_cast<std::uint64_t>(t) * k + rank] = prob[e];
    }
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < k; ++i)
    sum += weights[static_cast<std::uint64_t>(t) * k + i];
  sum = fmaxf(sum, 6.103515625e-5f);
  for (std::uint32_t i = 0; i < k; ++i)
    weights[static_cast<std::uint64_t>(t) * k + i] =
        weights[static_cast<std::uint64_t>(t) * k + i] / sum * scale;
}

__global__ void router_topk_kernel(const float* logits, const float* bias,
                                   std::uint32_t n_tokens,
                                   std::uint32_t n_experts, std::uint32_t k,
                                   float scale, std::int32_t* selected,
                                   float* weights) {
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_tokens) return;
  constexpr std::uint32_t kMax = 32;
  float best_score[kMax];
  float best_prob[kMax];
  std::uint32_t best_index[kMax];
  for (std::uint32_t i = 0; i < k; ++i) {
    best_score[i] = -INFINITY;
    best_prob[i] = 0.0f;
    best_index[i] = 0;
  }
  for (std::uint32_t e = 0; e < n_experts; ++e) {
    const float logit = logits[static_cast<std::uint64_t>(t) * n_experts + e];
    const float prob = Hy4Sigmoid(logit);
    const float score = prob + (bias != nullptr ? bias[e] : 0.0f);
    for (std::uint32_t i = 0; i < k; ++i) {
      if (score > best_score[i]) {
        for (std::uint32_t j = k - 1; j > i; --j) {
          best_score[j] = best_score[j - 1];
          best_prob[j] = best_prob[j - 1];
          best_index[j] = best_index[j - 1];
        }
        best_score[i] = score;
        best_prob[i] = prob;
        best_index[i] = e;
        break;
      }
    }
  }
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < k; ++i) sum += best_prob[i];
  sum = fmaxf(sum, 6.103515625e-5f);
  for (std::uint32_t i = 0; i < k; ++i) {
    selected[static_cast<std::uint64_t>(t) * k + i] =
        static_cast<std::int32_t>(best_index[i]);
    weights[static_cast<std::uint64_t>(t) * k + i] =
        best_prob[i] / sum * scale;
  }
}

// Step 33: the fallback top-k with its per-thread kMax arrays in LDS: 64
// threads per block, each with its own 33-stride rows (~24.75 KiB shared,
// bank-conflict-free), so no thread-local dynamic array spills to scratch.
// Same insertion order, strict
// `>` tie-break, and probability/normalization arithmetic as router_topk_kernel.
__global__ __launch_bounds__(64) void router_topk_lds_kernel(
    const float* logits, const float* bias, std::uint32_t n_tokens,
    std::uint32_t n_experts, std::uint32_t k, float scale,
    std::int32_t* selected, float* weights) {
  constexpr std::uint32_t kMax = 32;
  constexpr std::uint32_t kPitch = kMax + 1;
  constexpr std::uint32_t kBlock = 64;
  __shared__ float s_best_score[kBlock][kPitch];
  __shared__ float s_best_prob[kBlock][kPitch];
  __shared__ std::uint32_t s_best_index[kBlock][kPitch];
  const std::uint32_t t = blockIdx.x * kBlock + threadIdx.x;
  if (t >= n_tokens) return;
  const std::uint32_t tid = threadIdx.x;
  float* best_score = s_best_score[tid];
  float* best_prob = s_best_prob[tid];
  std::uint32_t* best_index = s_best_index[tid];
  for (std::uint32_t i = 0; i < k; ++i) {
    best_score[i] = -INFINITY;
    best_prob[i] = 0.0f;
    best_index[i] = 0;
  }
  for (std::uint32_t e = 0; e < n_experts; ++e) {
    const float logit = logits[static_cast<std::uint64_t>(t) * n_experts + e];
    const float prob = Hy4Sigmoid(logit);
    const float score = prob + (bias != nullptr ? bias[e] : 0.0f);
    for (std::uint32_t i = 0; i < k; ++i) {
      if (score > best_score[i]) {
        for (std::uint32_t j = k - 1; j > i; --j) {
          best_score[j] = best_score[j - 1];
          best_prob[j] = best_prob[j - 1];
          best_index[j] = best_index[j - 1];
        }
        best_score[i] = score;
        best_prob[i] = prob;
        best_index[i] = e;
        break;
      }
    }
  }
  float sum = 0.0f;
  for (std::uint32_t i = 0; i < k; ++i) sum += best_prob[i];
  sum = fmaxf(sum, 6.103515625e-5f);
  for (std::uint32_t i = 0; i < k; ++i) {
    selected[static_cast<std::uint64_t>(t) * k + i] =
        static_cast<std::int32_t>(best_index[i]);
    weights[static_cast<std::uint64_t>(t) * k + i] =
        best_prob[i] / sum * scale;
  }
}

}  // namespace

extern "C" int hy4_router_topk(const float* logits, const float* bias,
                               std::uint32_t n_tokens,
                               std::uint32_t n_experts, std::uint32_t k,
                               float scale, std::int32_t* selected,
                               float* weights) {
  if (logits == nullptr || selected == nullptr || weights == nullptr ||
      n_tokens == 0 || n_experts == 0 || k == 0 || k > 32) {
    return 0;
  }
  if (n_experts == 512u && k <= 32u && !FastRouterOff()) {
    if (n_tokens <= 64u) {
      router_topk_warp512_kernel<2><<<(n_tokens + 1u) / 2u, 64>>>(
          logits, bias, n_tokens, k, scale, selected, weights);
    } else {
      router_topk_warp512_kernel<8><<<(n_tokens + 7u) / 8u, 256>>>(
          logits, bias, n_tokens, k, scale, selected, weights);
    }
    return hipGetLastError() == hipSuccess ? 1 : 0;
  }
  const std::size_t shared_bytes =
      static_cast<std::size_t>(n_experts) * 2 * sizeof(float);
  if (shared_bytes <= 48u * 1024u) {
    router_topk_block_kernel<<<n_tokens, 256, shared_bytes>>>(
        logits, bias, n_experts, k, scale, selected, weights);
  } else if (Step33RouterLdsEnabled()) {
    constexpr std::uint32_t kBlock = 64;
    router_topk_lds_kernel<<<(n_tokens + kBlock - 1) / kBlock, kBlock>>>(
        logits, bias, n_tokens, n_experts, k, scale, selected, weights);
  } else {
    router_topk_kernel<<<(n_tokens + 127) / 128, 128>>>(
        logits, bias, n_tokens, n_experts, k, scale, selected, weights);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
