#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

__device__ float Hy4Sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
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
  if (threadIdx.x != 0) return;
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
    const float sc = score[e];
    if (sc <= best_score[k - 1]) continue;
    std::uint32_t pos = k - 1;
    while (pos > 0 && sc > best_score[pos - 1]) {
      best_score[pos] = best_score[pos - 1];
      best_prob[pos] = best_prob[pos - 1];
      best_index[pos] = best_index[pos - 1];
      --pos;
    }
    best_score[pos] = sc;
    best_prob[pos] = prob[e];
    best_index[pos] = e;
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
  const std::size_t shared_bytes =
      static_cast<std::size_t>(n_experts) * 2 * sizeof(float);
  if (shared_bytes <= 48u * 1024u) {
    router_topk_block_kernel<<<n_tokens, 256, shared_bytes>>>(
        logits, bias, n_experts, k, scale, selected, weights);
  } else {
    router_topk_kernel<<<(n_tokens + 127) / 128, 128>>>(
        logits, bias, n_tokens, n_experts, k, scale, selected, weights);
  }
  return hipGetLastError() == hipSuccess ? 1 : 0;
}
