#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

extern "C" {
int hy4_hc_post_norm_mix(const float* residual, const float* block,
                         const float* post, const float* w, float* out,
                         float* mixes, std::uint32_t hc, std::uint32_t hidden,
                         std::uint32_t tokens, std::uint32_t rows, float eps);
int hy4_f16_dense(int type, const void* w, const void* x, void* out,
                  std::uint32_t m, std::uint32_t n, std::uint32_t k,
                  std::uint32_t groups, std::uint32_t io, hipStream_t stream);
int hy4_f16_dense_pair(int type, const void* w1, void* out1, std::uint32_t m1,
                       const void* w2, void* out2, std::uint32_t m2,
                       const void* x, std::uint32_t n, std::uint32_t k,
                       std::uint32_t io, hipStream_t stream);
int hy4_f16_dense_attn_gate(int type, const void* w, const void* x, void* out,
                            std::uint32_t m, std::uint32_t n, std::uint32_t k,
                            std::uint32_t groups, std::uint32_t io,
                            const float* proj, hipStream_t stream);
int hy4_f16_dense_add(int type, const void* w, const void* x, void* out,
                      std::uint32_t m, std::uint32_t n, std::uint32_t k,
                      std::uint32_t groups, std::uint32_t io, const float* add,
                      hipStream_t stream);
int hy4_f16_absorb_q_f16(const float* q_nope, const float* q_pe,
                         const void* wk_b, std::uint32_t n_tokens,
                         std::uint32_t heads, std::uint32_t nope,
                         std::uint32_t kv_width, std::uint32_t rot,
                         void* out_f16, hipStream_t stream);
int hy4_f16_absorb_q_packed_f16(const float* q_packed, const void* wk_b,
                                std::uint32_t n_tokens, std::uint32_t heads,
                                std::uint32_t nope, std::uint32_t kv_width,
                                std::uint32_t rot,
                                const std::uint32_t* rope_pos, float rope_theta,
                                void* out_f16, hipStream_t stream);
int hy4_f16_absorb_q_packed_pos0_f16(
    const float* q_packed, const void* wk_b, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t nope, std::uint32_t kv_width,
    std::uint32_t rot, std::uint32_t pos0, float rope_theta, void* out_f16,
    hipStream_t stream);
int hy4_f16_wv_b_f16(const float* attn, const void* wv_b,
                     std::uint32_t n_tokens, std::uint32_t heads,
                     std::uint32_t kv_width, std::uint32_t v_head_dim,
                     void* out_f16, hipStream_t stream);
int hy4_f16_routed(int type, const void* w, const void* w_up,
                   std::uint64_t expert_bytes, const void* x,
                   std::uint32_t x_div, const std::int32_t* rows,
                   const std::int32_t* bounds, const std::int32_t* tiles,
                   std::uint32_t n_tiles, const float* route_w, float limit,
                   void* y, std::uint32_t m, std::uint32_t k,
                   hipStream_t stream);
int hy4_f16_routed_small(int type, const void* w, const void* w_up,
                         std::uint64_t expert_bytes, const void* x,
                         std::uint32_t x_div, const std::int32_t* rows,
                         const std::int32_t* bounds, const std::int32_t* tiles,
                         std::uint32_t n_tiles, const float* route_w,
                         float limit, void* y, std::uint32_t m, std::uint32_t k,
                         hipStream_t stream);
int hy4_f16_routed_wide(int type, const void* w, const void* w_up,
                        std::uint64_t expert_bytes, const void* x,
                        std::uint32_t x_div, const std::int32_t* rows,
                        const std::int32_t* bounds, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const float* route_w,
                        float limit, void* y, std::uint32_t m, std::uint32_t k,
                        int out_half, hipStream_t stream);
std::uint32_t hy4_f16_routed_plan(const std::int32_t* ids,
                                  std::uint32_t slots,
                                  std::uint32_t n_experts, std::int32_t* rows,
                                  std::int32_t* bounds, std::int32_t* tiles);
int hy4_f16_routed_tiles_gpu_sized(const std::uint32_t* counts,
                                   std::uint32_t n_experts,
                                   std::uint32_t tile_slots,
                                   std::int32_t* tiles, std::uint32_t max_tiles,
                                   hipStream_t stream);
int hy4_stage_partial_f16(const float* partial, void* send,
                          std::uint32_t count, std::uint32_t* sums,
                          std::uint32_t* arrivals, std::uint64_t* ready,
                          std::uint64_t value);
int hy4_add_rows_f16_peer(float* dst, const void* peer, std::uint32_t count);
int hy4_gate(const void* peer, std::uint32_t payload_bytes,
             std::uint64_t value, std::uint32_t max_tries, std::uint32_t note,
             std::uint32_t* counters);
int hy4_recheck(const float* local, std::uint32_t count, int half,
                const void* sums, std::uint64_t value, std::uint32_t note,
                std::uint32_t* counters);
int hy4_check_finite_note(const void* x, std::uint32_t n, int half,
                          unsigned int* slots, std::uint32_t note, int* maxabs);
}

namespace {

void Require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

void RequireNear(float got, float want, float tol, const char* what) {
  if (std::fabs(got - want) > tol) {
    std::fprintf(stderr, "%s: got %.8f want %.8f\n", what, got, want);
    throw std::runtime_error(what);
  }
}

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float* Managed(std::size_t count) {
  float* p = nullptr;
  Require(hipMallocManaged(&p, count * sizeof(float)) == hipSuccess, "hipMallocManaged");
  return p;
}

void TestHc() {
  constexpr std::uint32_t hc = 2;
  constexpr std::uint32_t hidden = 4;
  float* mixes = Managed(4);
  float* scale = Managed(2);
  float* base = Managed(4);
  float* pre = Managed(2);
  float* post = Managed(2);
  float* x = Managed(8);
  float* block = Managed(4);
  float* reduced = Managed(4);
  float* updated = Managed(8);
  const float mixes_host[4] = {0.2f, -0.4f, 0.7f, -0.1f};
  const float scale_host[2] = {1.5f, 0.5f};
  const float base_host[4] = {0.1f, -0.2f, 0.3f, 0.4f};
  const float x_host[8] = {1, 2, 3, 4, 10, 20, 30, 40};
  const float block_host[4] = {0.5f, -0.5f, 1.0f, 2.0f};
  std::memcpy(mixes, mixes_host, sizeof(mixes_host));
  std::memcpy(scale, scale_host, sizeof(scale_host));
  std::memcpy(base, base_host, sizeof(base_host));
  std::memcpy(x, x_host, sizeof(x_host));
  std::memcpy(block, block_host, sizeof(block_host));
  Require(hy4_hc_mix(mixes, scale, base, hc, 2.0f, 1e-6f, pre, post), "hc_mix");
  Require(hipDeviceSynchronize() == hipSuccess, "sync mix");
  RequireNear(pre[0], Sigmoid(mixes_host[0] * scale_host[0] + base_host[0]) + 1e-6f, 1e-6f, "pre0");
  RequireNear(pre[1], Sigmoid(mixes_host[1] * scale_host[0] + base_host[1]) + 1e-6f, 1e-6f, "pre1");
  RequireNear(post[0], 2.0f * Sigmoid(mixes_host[2] * scale_host[1] + base_host[2]) + 1e-6f, 1e-6f, "post0");
  RequireNear(post[1], 2.0f * Sigmoid(mixes_host[3] * scale_host[1] + base_host[3]) + 1e-6f, 1e-6f, "post1");
  Require(hy4_hc_reduce(x, pre, hc, hidden, reduced), "hc_reduce");
  Require(hipDeviceSynchronize() == hipSuccess, "sync reduce");
  for (std::uint32_t i = 0; i < hidden; ++i) {
    RequireNear(reduced[i], x_host[i] * pre[0] + x_host[hidden + i] * pre[1], 1e-6f, "reduce");
  }
  Require(hy4_hc_post(x, block, post, hc, hidden, updated), "hc_post");
  Require(hipDeviceSynchronize() == hipSuccess, "sync post");
  for (std::uint32_t c = 0; c < hc; ++c) {
    for (std::uint32_t i = 0; i < hidden; ++i) {
      RequireNear(updated[c * hidden + i],
                  x_host[c * hidden + i] + post[c] * block_host[i], 1e-6f, "post");
    }
  }
  (void)hipFree(mixes); (void)hipFree(scale); (void)hipFree(base);
  (void)hipFree(pre); (void)hipFree(post); (void)hipFree(x);
  (void)hipFree(block); (void)hipFree(reduced); (void)hipFree(updated);
}

void TestAttention(std::uint32_t window) {
  constexpr std::uint32_t n_tokens = 2;
  constexpr std::uint32_t n_raw = 4;
  constexpr std::uint32_t heads = 2;
  constexpr std::uint32_t kv_width = 12;
  constexpr std::uint32_t v_width = 8;
  constexpr std::uint32_t start_pos = 0;
  std::vector<float> q(n_tokens * heads * kv_width);
  std::vector<float> k(n_raw * kv_width);
  std::vector<float> sinks(heads);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = 0.01f * static_cast<float>((i * 7) % 23) - 0.05f;
  for (std::size_t i = 0; i < k.size(); ++i) k[i] = 0.01f * static_cast<float>((i * 11) % 29) - 0.08f;
  sinks[0] = -0.3f;
  sinks[1] = 0.2f;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kv_width));
  float* dq = nullptr; float* dk = nullptr; float* ds = nullptr; float* dout = nullptr;
  Require(hipMalloc(&dq, q.size() * sizeof(float)) == hipSuccess, "malloc q");
  Require(hipMalloc(&dk, k.size() * sizeof(float)) == hipSuccess, "malloc k");
  Require(hipMalloc(&ds, sinks.size() * sizeof(float)) == hipSuccess, "malloc s");
  Require(hipMalloc(&dout, n_tokens * heads * v_width * sizeof(float)) == hipSuccess, "malloc out");
  Require(hipMemcpy(dq, q.data(), q.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy q");
  Require(hipMemcpy(dk, k.data(), k.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy k");
  Require(hipMemcpy(ds, sinks.data(), sinks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy s");
  Require(hy4_mla_attention(dq, dk, ds, n_tokens, n_raw, start_pos, heads,
                            kv_width, v_width, window, scale, dout), "mla");
  std::vector<float> got(n_tokens * heads * v_width);
  Require(hipMemcpy(got.data(), dout, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "copy out");
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      std::vector<float> scores(n_raw);
      float m = sinks[h];
      for (std::uint32_t j = 0; j < n_raw; ++j) {
        const std::uint32_t pos = start_pos + t;
        scores[j] = -INFINITY;
        if (j <= pos && (window == 0 || j + window > pos)) {
          float dot = 0;
          for (std::uint32_t d = 0; d < kv_width; ++d) {
            dot += q[(t * heads + h) * kv_width + d] * k[j * kv_width + d];
          }
          scores[j] = dot * scale;
          m = std::fmax(m, scores[j]);
        }
      }
      float denom = std::exp(sinks[h] - m);
      for (float s : scores) denom += std::exp(s - m);
      for (std::uint32_t v = 0; v < v_width; ++v) {
        float acc = 0;
        for (std::uint32_t j = 0; j < n_raw; ++j) {
          acc += std::exp(scores[j] - m) * k[j * kv_width + v];
        }
        RequireNear(got[(t * heads + h) * v_width + v], acc / denom, 2e-5f, "mla out");
      }
    }
  }
  (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(ds); (void)hipFree(dout);
}


void TestProjections() {
  constexpr std::uint32_t n_tokens = 2;
  constexpr std::uint32_t heads = 2;
  constexpr std::uint32_t nope = 64;
  constexpr std::uint32_t kv_width = 64;
  constexpr std::uint32_t rot = 8;
  constexpr std::uint32_t v_head_dim = 32;
  constexpr std::uint32_t blocks_per_row = 2;  // nope / 32
  struct Block { __half d; std::int8_t qs[32]; };
  auto make_blocks = [](std::uint32_t rows, std::uint32_t cols,
                        std::vector<Block>* out) {
    out->resize(rows * (cols / 32));
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t b = 0; b < cols / 32; ++b) {
        float values[32];
        float max_abs = 0.0f;
        for (int i = 0; i < 32; ++i) {
          values[i] = 0.01f * static_cast<float>(((r * 37 + b * 19 + i * 13) % 101) - 50);
          max_abs = std::fmax(max_abs, std::fabs(values[i]));
        }
        const float scale = max_abs > 0 ? max_abs / 127.0f : 1.0f;
        Block& block = (*out)[r * (cols / 32) + b];
        block.d = __float2half(scale);
        for (int i = 0; i < 32; ++i) {
          block.qs[i] = static_cast<std::int8_t>(std::lround(values[i] / scale));
        }
      }
    }
  };
  std::vector<Block> wk, wv;
  make_blocks(heads * kv_width, nope, &wk);
  make_blocks(heads * v_head_dim, kv_width, &wv);
  std::vector<float> q_nope(n_tokens * heads * nope);
  std::vector<float> q_pe(n_tokens * heads * rot);
  for (std::size_t i = 0; i < q_nope.size(); ++i) q_nope[i] = 0.01f * static_cast<float>((i * 7) % 31) - 0.15f;
  for (std::size_t i = 0; i < q_pe.size(); ++i) q_pe[i] = 0.01f * static_cast<float>((i * 5) % 17) - 0.08f;
  float* d_qn = nullptr; float* d_qp = nullptr; float* d_wk = nullptr;
  float* d_out = nullptr;
  Require(hipMalloc(&d_qn, q_nope.size() * sizeof(float)) == hipSuccess, "malloc qn");
  Require(hipMalloc(&d_qp, q_pe.size() * sizeof(float)) == hipSuccess, "malloc qp");
  Require(hipMalloc(&d_wk, wk.size() * sizeof(Block)) == hipSuccess, "malloc wk");
  Require(hipMalloc(&d_out, n_tokens * heads * (kv_width + rot) * sizeof(float)) == hipSuccess, "malloc out");
  Require(hipMemcpy(d_qn, q_nope.data(), q_nope.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy qn");
  Require(hipMemcpy(d_qp, q_pe.data(), q_pe.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy qp");
  Require(hipMemcpy(d_wk, wk.data(), wk.size() * sizeof(Block), hipMemcpyHostToDevice) == hipSuccess, "copy wk");
  Require(hy4_absorb_q(d_qn, d_qp, d_wk, n_tokens, heads, nope, kv_width, rot, d_out), "absorb");
  std::vector<float> got(n_tokens * heads * (kv_width + rot));
  Require(hipMemcpy(got.data(), d_out, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "copy absorb");
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      for (std::uint32_t d = 0; d < kv_width; ++d) {
        float want = 0.0f;
        for (std::uint32_t b = 0; b < blocks_per_row; ++b) {
          const Block& block = wk[(h * kv_width + d) * blocks_per_row + b];
          const float scale = __half2float(block.d);
          for (int i = 0; i < 32; ++i) {
            want += scale * static_cast<float>(block.qs[i]) *
                    q_nope[(t * heads + h) * nope + b * 32 + i];
          }
        }
        RequireNear(got[(t * heads + h) * (kv_width + rot) + d], want, 2e-3f, "absorb");
      }
      for (std::uint32_t d = 0; d < rot; ++d) {
        RequireNear(got[(t * heads + h) * (kv_width + rot) + kv_width + d],
                    q_pe[(t * heads + h) * rot + d], 1e-6f, "q_pe");
      }
    }
  }
  // Apply wv_b to the absorbed attention output.
  std::vector<float> attn(n_tokens * heads * kv_width);
  for (std::size_t i = 0; i < attn.size(); ++i) attn[i] = 0.01f * static_cast<float>((i * 3) % 19) - 0.09f;
  float* d_attn = nullptr; float* d_wv = nullptr; float* d_vout = nullptr;
  Require(hipMalloc(&d_attn, attn.size() * sizeof(float)) == hipSuccess, "malloc attn");
  Require(hipMalloc(&d_wv, wv.size() * sizeof(Block)) == hipSuccess, "malloc wv");
  Require(hipMalloc(&d_vout, n_tokens * heads * v_head_dim * sizeof(float)) == hipSuccess, "malloc vout");
  Require(hipMemcpy(d_attn, attn.data(), attn.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy attn");
  Require(hipMemcpy(d_wv, wv.data(), wv.size() * sizeof(Block), hipMemcpyHostToDevice) == hipSuccess, "copy wv");
  Require(hy4_apply_wv(d_attn, d_wv, n_tokens, heads, kv_width, v_head_dim, d_vout), "wv");
  std::vector<float> vgot(n_tokens * heads * v_head_dim);
  Require(hipMemcpy(vgot.data(), d_vout, vgot.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "copy wv");
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      for (std::uint32_t d = 0; d < v_head_dim; ++d) {
        float want = 0.0f;
        for (std::uint32_t b = 0; b < kv_width / 32; ++b) {
          const Block& block = wv[(h * v_head_dim + d) * (kv_width / 32) + b];
          const float scale = __half2float(block.d);
          for (int i = 0; i < 32; ++i) {
            want += scale * static_cast<float>(block.qs[i]) *
                    attn[(t * heads + h) * kv_width + b * 32 + i];
          }
        }
        RequireNear(vgot[(t * heads + h) * v_head_dim + d], want, 2e-3f, "wv");
      }
    }
  }
  (void)hipFree(d_qn); (void)hipFree(d_qp); (void)hipFree(d_wk); (void)hipFree(d_out);
  (void)hipFree(d_attn); (void)hipFree(d_wv); (void)hipFree(d_vout);
}


void TestRouter() {
  constexpr std::uint32_t n_tokens = 3;
  constexpr std::uint32_t n_experts = 8;
  constexpr std::uint32_t k = 3;
  constexpr float scale = 3.998f;
  const float logits_host[n_tokens * n_experts] = {
      0.1f, -0.2f, 0.3f, 0.4f, -0.5f, 0.6f, 0.7f, -0.8f,
      -1.0f, 1.1f, 1.2f, -1.3f, 1.4f, -1.5f, 1.6f, 1.7f,
      2.0f, -2.1f, 0.0f, 0.2f, 0.4f, 0.1f, -0.3f, 0.5f};
  const float bias_host[n_experts] = {0.1f, 0.0f, -0.1f, 0.2f, 0.0f, -0.2f, 0.05f, 0.0f};
  float* logits = nullptr; float* bias = nullptr; float* weights = nullptr;
  std::int32_t* selected = nullptr;
  Require(hipMallocManaged(&logits, sizeof(logits_host)) == hipSuccess, "malloc logits");
  Require(hipMallocManaged(&bias, sizeof(bias_host)) == hipSuccess, "malloc bias");
  Require(hipMallocManaged(&weights, n_tokens * k * sizeof(float)) == hipSuccess, "malloc weights");
  Require(hipMallocManaged(&selected, n_tokens * k * sizeof(std::int32_t)) == hipSuccess, "malloc selected");
  std::memcpy(logits, logits_host, sizeof(logits_host));
  std::memcpy(bias, bias_host, sizeof(bias_host));
  Require(hy4_router_topk(logits, bias, n_tokens, n_experts, k, scale, selected, weights), "router");
  Require(hipDeviceSynchronize() == hipSuccess, "sync router");
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    float probs[n_experts];
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      probs[e] = 1.0f / (1.0f + std::exp(-logits_host[t * n_experts + e]));
    }
    std::vector<std::uint32_t> order(n_experts);
    for (std::uint32_t e = 0; e < n_experts; ++e) order[e] = e;
    std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
      const float sa = probs[a] + bias_host[a];
      const float sb = probs[b] + bias_host[b];
      return sa > sb || (sa == sb && a < b);
    });
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < k; ++i) sum += probs[order[i]];
    for (std::uint32_t i = 0; i < k; ++i) {
      Require(selected[t * k + i] == static_cast<std::int32_t>(order[i]), "router id");
      RequireNear(weights[t * k + i], probs[order[i]] / sum * scale, 1e-5f, "router weight");
    }
  }
  (void)hipFree(logits); (void)hipFree(bias); (void)hipFree(weights); (void)hipFree(selected);
}


void TestKvStoreAndEngram() {
  constexpr std::uint32_t hc = 2;
  constexpr std::uint32_t hidden = 4;
  constexpr std::uint32_t v_width = 8;
  constexpr std::uint32_t rot = 4;
  constexpr std::uint32_t kv_width = v_width + rot;
  constexpr std::uint32_t tokens = 2;
  auto managed = [](std::size_t count) {
    float* p = nullptr;
    Require(hipMallocManaged(&p, count * sizeof(float)) == hipSuccess, "managed");
    return p;
  };
  float* kv = managed(tokens * kv_width);
  float* norm_w = managed(v_width);
  float* cache = managed(tokens * kv_width);
  for (std::uint32_t i = 0; i < tokens * kv_width; ++i) kv[i] = 0.01f * static_cast<float>((i * 7) % 29) - 0.1f;
  for (std::uint32_t i = 0; i < v_width; ++i) norm_w[i] = 0.5f + 0.1f * static_cast<float>(i);
  Require(hy4_kv_store(kv, norm_w, cache, tokens, kv_width, v_width, rot, 5,
                       10000.0f, 1e-5f), "kv_store");
  Require(hipDeviceSynchronize() == hipSuccess, "sync kv");
  for (std::uint32_t t = 0; t < tokens; ++t) {
    float sum = 0.0f;
    for (std::uint32_t i = 0; i < v_width; ++i) sum += kv[t * kv_width + i] * kv[t * kv_width + i];
    const float inv = 1.0f / std::sqrt(sum / v_width + 1e-5f);
    for (std::uint32_t i = 0; i < v_width; ++i) {
      RequireNear(cache[t * kv_width + i], kv[t * kv_width + i] * inv * norm_w[i], 1e-5f, "kv norm");
    }
    for (std::uint32_t p2 = 0; p2 < rot / 2; ++p2) {
      const float theta = static_cast<float>(5 + t) * std::pow(10000.0f, -2.0f * p2 / rot);
      const float c = std::cos(theta), sn = std::sin(theta);
      const float x0 = kv[t * kv_width + v_width + 2 * p2];
      const float x1 = kv[t * kv_width + v_width + 2 * p2 + 1];
      RequireNear(cache[t * kv_width + v_width + 2 * p2], x0 * c - x1 * sn, 1e-5f, "kv rope0");
      RequireNear(cache[t * kv_width + v_width + 2 * p2 + 1], x0 * sn + x1 * c, 1e-5f, "kv rope1");
    }
  }
  float* ex = managed(hc * hidden);
  float* ekv = managed((hc + 1) * hidden);
  float* gate_w = managed(hc * hidden);
  float* hc_scale = managed(hc * hidden);
  float* pre_gamma = managed(hidden);
  const float x_host[8] = {0.2f, -0.1f, 0.4f, 0.3f, -0.2f, 0.5f, -0.3f, 0.1f};
  const float kv_host[12] = {0.1f, 0.2f, -0.1f, 0.3f, 0.4f, -0.2f, 0.2f, 0.1f,
                             -0.3f, 0.2f, 0.1f, 0.4f};
  const float gw_host[8] = {0.5f, -0.2f, 0.3f, 0.1f, -0.1f, 0.4f, 0.2f, -0.3f};
  const float hs_host[8] = {0.01f, 0.02f, -0.01f, 0.03f, 0.02f, -0.02f, 0.01f, 0.0f};
  const float pg_host[4] = {1.0f, 0.5f, -0.5f, 2.0f};
  std::memcpy(ex, x_host, sizeof(x_host));
  std::memcpy(ekv, kv_host, sizeof(kv_host));
  std::memcpy(gate_w, gw_host, sizeof(gw_host));
  std::memcpy(hc_scale, hs_host, sizeof(hs_host));
  std::memcpy(pre_gamma, pg_host, sizeof(pg_host));
  Require(hy4_engram_gate(ex, ekv, gate_w, hc_scale, pre_gamma, hc, hidden, 1e-6f), "engram");
  Require(hipDeviceSynchronize() == hipSuccess, "sync engram");
  for (std::uint32_t c = 0; c < hc; ++c) {
    float xs = 0, ks = 0, vs = 0, dot = 0;
    for (std::uint32_t i = 0; i < hidden; ++i) {
      xs += x_host[c * hidden + i] * x_host[c * hidden + i];
      ks += kv_host[c * hidden + i] * kv_host[c * hidden + i];
      vs += kv_host[hc * hidden + i] * kv_host[hc * hidden + i];
    }
    const float nx = 1.0f / std::sqrt(xs / hidden + 1e-6f);
    const float nk = 1.0f / std::sqrt(ks / hidden + 1e-6f);
    const float nv = 1.0f / std::sqrt(vs / hidden + 1e-6f);
    for (std::uint32_t i = 0; i < hidden; ++i) {
      dot += (x_host[c * hidden + i] * nx) * (kv_host[c * hidden + i] * nk) * gw_host[c * hidden + i];
    }
    dot /= std::sqrt(static_cast<float>(hidden));
    const float gate = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::fmax(std::fabs(dot), 1e-6f)), dot)));
    for (std::uint32_t i = 0; i < hidden; ++i) {
      const float signal = kv_host[hc * hidden + i] * nv * pg_host[i];
      const float want = x_host[c * hidden + i] + signal * (gate + hs_host[c * hidden + i]);
      RequireNear(ex[c * hidden + i], want, 1e-5f, "engram x");
    }
  }
  (void)hipFree(kv); (void)hipFree(norm_w); (void)hipFree(cache);
  (void)hipFree(ex); (void)hipFree(ekv); (void)hipFree(gate_w);
  (void)hipFree(hc_scale); (void)hipFree(pre_gamma);
}


void TestQ8Matvec() {
  constexpr std::uint32_t rows = 3;
  constexpr std::uint32_t cols = 64;
  constexpr std::uint32_t nblocks = cols / 32;
  struct Block { __half d; std::int8_t qs[32]; };
  std::vector<Block> w(rows * nblocks);
  std::vector<float> x(cols);
  for (std::uint32_t i = 0; i < x.size(); ++i) x[i] = 0.01f * static_cast<float>((i * 5) % 17) - 0.04f;
  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t b = 0; b < nblocks; ++b) {
      float values[32];
      float max_abs = 0;
      for (int i = 0; i < 32; ++i) {
        values[i] = 0.01f * static_cast<float>(((r * 17 + b * 23 + i * 7) % 41) - 20);
        max_abs = std::fmax(max_abs, std::fabs(values[i]));
      }
      const float scale = max_abs > 0 ? max_abs / 127.0f : 1.0f;
      Block& block = w[r * nblocks + b];
      block.d = __float2half(scale);
      for (int i = 0; i < 32; ++i) block.qs[i] = static_cast<std::int8_t>(std::lround(values[i] / scale));
    }
  }
  float* dw = nullptr; float* dx = nullptr; float* dout = nullptr;
  Require(hipMalloc(&dw, w.size() * sizeof(Block)) == hipSuccess, "malloc w");
  Require(hipMalloc(&dx, x.size() * sizeof(float)) == hipSuccess, "malloc x");
  Require(hipMalloc(&dout, rows * sizeof(float)) == hipSuccess, "malloc out");
  Require(hipMemcpy(dw, w.data(), w.size() * sizeof(Block), hipMemcpyHostToDevice) == hipSuccess, "copy w");
  Require(hipMemcpy(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "copy x");
  Require(hy4_q8_matvec(dw, dx, dout, rows, cols), "matvec");
  std::vector<float> got(rows);
  Require(hipMemcpy(got.data(), dout, rows * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "copy out");
  for (std::uint32_t r = 0; r < rows; ++r) {
    float want = 0;
    for (std::uint32_t b = 0; b < nblocks; ++b) {
      const Block& block = w[r * nblocks + b];
      const float scale = __half2float(block.d);
      for (int i = 0; i < 32; ++i) want += scale * static_cast<float>(block.qs[i]) * x[b * 32 + i];
    }
    RequireNear(got[r], want, 2e-3f, "matvec");
  }
  (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dout);
}


void TestDenseOps() {
  auto managed = [](std::size_t count) {
    float* p = nullptr;
    Require(hipMallocManaged(&p, count * sizeof(float)) == hipSuccess, "managed");
    return p;
  };
  float* w = managed(8);
  float* x = managed(4);
  float* out = managed(2);
  const float w_host[8] = {1, 2, 3, 4, -1, 0.5f, 2, -2};
  const float x_host[4] = {0.5f, -1, 2, 0.25f};
  std::memcpy(w, w_host, sizeof(w_host));
  std::memcpy(x, x_host, sizeof(x_host));
  Require(hy4_dense_matvec(w, 0, x, out, 2, 4), "dense");
  Require(hipDeviceSynchronize() == hipSuccess, "sync dense");
  RequireNear(out[0], 1*0.5f + 2*-1 + 3*2 + 4*0.25f, 1e-6f, "dense0");
  RequireNear(out[1], -1*0.5f + 0.5f*-1 + 2*2 + -2*0.25f, 1e-6f, "dense1");

  float* gamma = managed(4);
  float* norm = managed(4);
  const float gamma_host[4] = {1, 2, 3, 4};
  std::memcpy(gamma, gamma_host, sizeof(gamma_host));
  Require(hy4_rms_norm(x, gamma, norm, 1, 4, 1e-6f), "norm");
  Require(hipDeviceSynchronize() == hipSuccess, "sync norm");
  float ss = 0;
  for (int i = 0; i < 4; ++i) ss += x_host[i] * x_host[i];
  const float inv = 1.0f / std::sqrt(ss / 4 + 1e-6f);
  for (int i = 0; i < 4; ++i) RequireNear(norm[i], x_host[i] * inv * gamma_host[i], 1e-5f, "norm val");

  float* table = managed(12);
  float* emb = managed(8);
  for (int i = 0; i < 12; ++i) table[i] = static_cast<float>(i);
  Require(hy4_embedding(table, 0, 1, 3, 4, 2, emb), "embedding");
  Require(hipDeviceSynchronize() == hipSuccess, "sync embed");
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < 4; ++i) RequireNear(emb[c * 4 + i], table[4 + i], 1e-6f, "embed");

  float* g = managed(4);
  float* acc = managed(4);
  const float g_host[4] = {0, 1, -1, 2};
  const float acc_host[4] = {1, 1, 1, 1};
  std::memcpy(g, g_host, sizeof(g_host));
  std::memcpy(acc, acc_host, sizeof(acc_host));
  Require(hy4_sigmoid_mul(acc, g, 4), "sigmoid_mul");
  Require(hipDeviceSynchronize() == hipSuccess, "sync sigmoid");
  RequireNear(acc[0], 0.5f, 1e-6f, "sigmoid0");
  RequireNear(acc[2], 1.0f / (1.0f + std::exp(1.0f)), 1e-6f, "sigmoid2");
  Require(hy4_add_rows(acc, g, 4), "add");
  Require(hipDeviceSynchronize() == hipSuccess, "sync add");
  RequireNear(acc[1], 1.0f / (1.0f + std::exp(-1.0f)) + 1.0f, 1e-5f, "add");
  (void)hipFree(w); (void)hipFree(x); (void)hipFree(out); (void)hipFree(gamma);
  (void)hipFree(norm); (void)hipFree(table); (void)hipFree(emb); (void)hipFree(g);
  (void)hipFree(acc);
}


void TestIndexerPool() {
  constexpr std::uint32_t kpool = 4;
  constexpr std::uint32_t width = 8;
  constexpr std::uint32_t rot = 4;
  auto managed = [](std::size_t count) {
    float* p = nullptr;
    Require(hipMallocManaged(&p, count * sizeof(float)) == hipSuccess,
            "managed indexer");
    return p;
  };
  float* iv = managed(kpool * width);
  float* ig = managed(kpool * width);
  float* ape = managed(width * kpool);
  float* norm = managed(width);
  float* out = managed(width);
  for (std::uint32_t s = 0; s < kpool; ++s) {
    for (std::uint32_t d = 0; d < width; ++d) {
      iv[s * width + d] = 0.1f * static_cast<float>((s * 7 + d * 3) % 13) - 0.6f;
      ig[s * width + d] = 0.05f * static_cast<float>((s * 5 + d * 11) % 17) - 0.4f;
    }
  }
  for (std::uint32_t d = 0; d < width; ++d) {
    norm[d] = 0.5f + 0.1f * static_cast<float>(d);
    for (std::uint32_t s = 0; s < kpool; ++s) {
      ape[d * kpool + s] = 0.02f * static_cast<float>((d * 3 + s * 7) % 11);
    }
  }
  Require(hy4_indexer_pool(iv, ig, ape, norm, out, 5, kpool, width, rot,
                           10000.0f, 1e-5f),
          "indexer pool");
  Require(hipDeviceSynchronize() == hipSuccess, "sync indexer pool");
  float want[width];
  for (std::uint32_t d = 0; d < width; ++d) {
    float logits[kpool];
    float m = -INFINITY;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      logits[s] = ig[s * width + d] + ape[d * kpool + s];
      m = std::fmax(m, logits[s]);
    }
    float denom = 0.0f;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      logits[s] = std::exp(logits[s] - m);
      denom += logits[s];
    }
    float v = 0.0f;
    for (std::uint32_t s = 0; s < kpool; ++s) {
      v += logits[s] / denom * iv[s * width + d];
    }
    want[d] = v;
  }
  float ss = 0.0f;
  for (std::uint32_t d = 0; d < width; ++d) ss += want[d] * want[d];
  const float inv = 1.0f / std::sqrt(ss / width + 1e-5f);
  for (std::uint32_t d = 0; d < width; ++d) want[d] *= inv * norm[d];
  for (std::uint32_t p2 = 0; p2 < rot / 2; ++p2) {
    const float theta = 10000.0f * 0.0f;
    (void)theta;
    const float th = 5.0f * std::pow(10000.0f,
                                     -2.0f * static_cast<float>(p2) /
                                         static_cast<float>(rot));
    const float c = std::cos(th);
    const float sn = std::sin(th);
    const float x0 = want[width - rot + 2 * p2];
    const float x1 = want[width - rot + 2 * p2 + 1];
    want[width - rot + 2 * p2] = x0 * c - x1 * sn;
    want[width - rot + 2 * p2 + 1] = x0 * sn + x1 * c;
  }
  for (std::uint32_t d = 0; d < width; ++d) {
    RequireNear(out[d], want[d], 2e-5f, "indexer pool value");
  }
  (void)hipFree(iv); (void)hipFree(ig); (void)hipFree(ape);
  (void)hipFree(norm); (void)hipFree(out);
}

void TestIndexerScoresAndTopK() {
  constexpr std::uint32_t heads = 2;
  constexpr std::uint32_t width = 4;
  constexpr std::uint32_t n_pool = 10;
  auto managed = [](std::size_t count) {
    float* p = nullptr;
    Require(hipMallocManaged(&p, count * sizeof(float)) == hipSuccess,
            "managed scores");
    return p;
  };
  float* iq = managed(heads * width);
  float* weights = managed(heads);
  float* pool = managed(n_pool * width);
  float* scores = managed(n_pool);
  for (std::uint32_t h = 0; h < heads; ++h) {
    weights[h] = 0.5f + static_cast<float>(h);
    for (std::uint32_t d = 0; d < width; ++d) {
      iq[h * width + d] = 0.1f * static_cast<float>((h * 5 + d * 7) % 9) - 0.3f;
    }
  }
  for (std::uint32_t p = 0; p < n_pool; ++p) {
    for (std::uint32_t d = 0; d < width; ++d) {
      pool[p * width + d] = 0.1f * static_cast<float>((p * 11 + d * 3) % 17) - 0.7f;
    }
  }
  const float scale = 0.25f;
  Require(hy4_indexer_scores(iq, weights, pool, n_pool, heads, width, scale,
                             scores),
          "indexer scores");
  Require(hipDeviceSynchronize() == hipSuccess, "sync indexer scores");
  for (std::uint32_t p = 0; p < n_pool; ++p) {
    float want = 0.0f;
    for (std::uint32_t h = 0; h < heads; ++h) {
      float dot = 0.0f;
      for (std::uint32_t d = 0; d < width; ++d) {
        dot += iq[h * width + d] * pool[p * width + d];
      }
      want += std::fmax(dot, 0.0f) * weights[h];
    }
    RequireNear(scores[p], want * scale, 1e-6f, "indexer score");
  }
  std::uint8_t* used = nullptr;
  std::int32_t* selected = nullptr;
  Require(hipMallocManaged(&used, n_pool) == hipSuccess, "managed used");
  Require(hipMallocManaged(&selected, 3 * sizeof(std::int32_t)) == hipSuccess,
          "managed selected");
  Require(hy4_indexer_topk(scores, used, selected, n_pool, 3), "indexer topk");
  Require(hipDeviceSynchronize() == hipSuccess, "sync indexer topk");
  std::vector<std::uint32_t> order(n_pool);
  for (std::uint32_t i = 0; i < n_pool; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
  });
  for (int i = 0; i < 3; ++i) {
    Require(selected[i] == static_cast<std::int32_t>(order[i]),
            "indexer topk order");
  }
  (void)hipFree(iq); (void)hipFree(weights); (void)hipFree(pool);
  (void)hipFree(scores); (void)hipFree(used); (void)hipFree(selected);

  constexpr std::uint32_t big_n = 600;
  constexpr std::uint32_t big_k = 511;
  float* big_scores = managed(big_n);
  std::uint8_t* big_used = nullptr;
  std::int32_t* big_selected = nullptr;
  Require(hipMallocManaged(&big_used, big_n) == hipSuccess, "managed big used");
  Require(hipMallocManaged(&big_selected,
                           big_k * sizeof(std::int32_t)) == hipSuccess,
          "managed big selected");
  for (std::uint32_t i = 0; i < big_n; ++i) {
    big_scores[i] = static_cast<float>((i * 37) % 601) * 0.25f +
                    static_cast<float>(i % 13) * 0.01f;
  }
  Require(hy4_indexer_topk(big_scores, big_used, big_selected, big_n, big_k),
          "indexer big topk");
  Require(hipDeviceSynchronize() == hipSuccess, "sync big topk");
  std::vector<std::uint32_t> big_order(big_n);
  for (std::uint32_t i = 0; i < big_n; ++i) big_order[i] = i;
  std::sort(big_order.begin(), big_order.end(),
            [&](std::uint32_t a, std::uint32_t b) {
              return big_scores[a] > big_scores[b] ||
                     (big_scores[a] == big_scores[b] && a < b);
            });
  std::vector<bool> expected(big_n, false);
  for (std::uint32_t i = 0; i < big_k; ++i) expected[big_order[i]] = true;
  for (std::uint32_t i = 0; i < big_k; ++i) {
    Require(big_selected[i] >= 0 &&
                big_selected[i] < static_cast<std::int32_t>(big_n) &&
                expected[static_cast<std::size_t>(big_selected[i])],
            "indexer big topk member");
    expected[static_cast<std::size_t>(big_selected[i])] = false;
  }
  (void)hipFree(big_scores); (void)hipFree(big_used);
  (void)hipFree(big_selected);
}


void TestDenseMatmulQ8Large() {
  constexpr std::uint32_t rows = 16384;
  constexpr std::uint32_t tokens = 16;
  constexpr std::uint32_t cols = 1024;
  const std::size_t wbytes =
      static_cast<std::size_t>(rows) * (cols / 32) * 34;
  void* w = nullptr;
  float* x = nullptr;
  float* y = nullptr;
  Require(hipMalloc(&w, wbytes) == hipSuccess, "large q8 w");
  Require(hipMalloc(&x, static_cast<std::size_t>(tokens) * cols *
                           sizeof(float)) == hipSuccess,
          "large q8 x");
  Require(hipMalloc(&y, static_cast<std::size_t>(tokens) * rows *
                           sizeof(float)) == hipSuccess,
          "large q8 y");
  Require(hipMemset(w, 0, wbytes) == hipSuccess, "large q8 wmemset");
  Require(hipMemset(x, 0, static_cast<std::size_t>(tokens) * cols *
                              sizeof(float)) == hipSuccess,
          "large q8 xmemset");
  Require(hy4_dense_matmul(w, 3, x, y, rows, tokens, cols) != 0,
          "large q8 matmul");
  Require(hipDeviceSynchronize() == hipSuccess, "large q8 sync");
  (void)hipFree(w); (void)hipFree(x); (void)hipFree(y);
}

void TestMlaSplitAndMulti() {
  constexpr std::uint32_t kDk = 576;
  constexpr std::uint32_t kDv = 512;
  constexpr std::uint32_t kRing = 4096;
  constexpr std::uint32_t kSel = 2048;
  constexpr std::uint32_t kWin = 512;
  constexpr std::uint32_t kRuns = 3;
  constexpr std::uint32_t kPerRun = 6;
  constexpr std::uint32_t kTok = kRuns * kPerRun;
  constexpr std::uint32_t kMaxHeads = 32;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));

  auto make_dev = [](std::size_t bytes) {
    void* p = nullptr;
    Require(hipMalloc(&p, bytes) == hipSuccess, "mla test hipMalloc");
    return p;
  };

  std::vector<__half> h_q(static_cast<std::size_t>(kTok) * kMaxHeads * kDk);
  for (std::size_t i = 0; i < h_q.size(); ++i) {
    h_q[i] = __float2half(0.25f * std::sin(0.013f * static_cast<float>(i % 7919)));
  }
  std::vector<__half*> d_keys(kRuns, nullptr);
  for (std::uint32_t r = 0; r < kRuns; ++r) {
    std::vector<__half> hk(static_cast<std::size_t>(kRing) * kDk);
    for (std::size_t i = 0; i < hk.size(); ++i) {
      hk[i] = __float2half(
          0.25f * std::cos(0.011f * static_cast<float>((i + r * 131) % 6997)));
    }
    d_keys[r] = static_cast<__half*>(make_dev(hk.size() * sizeof(__half)));
    Require(hipMemcpy(d_keys[r], hk.data(), hk.size() * sizeof(__half),
                      hipMemcpyHostToDevice) == hipSuccess,
            "mla test copy keys");
  }
  std::vector<float> h_sinks(kMaxHeads);
  for (std::uint32_t h = 0; h < kMaxHeads; ++h) {
    h_sinks[h] = -0.75f + 0.04f * static_cast<float>(h);
  }
  std::vector<std::int32_t> h_sel(static_cast<std::size_t>(kTok) * kSel);
  for (std::uint32_t t = 0; t < kTok; ++t) {
    for (std::uint32_t j = 0; j < kSel; ++j) {
      h_sel[static_cast<std::size_t>(t) * kSel + j] =
          j < 1900 ? static_cast<std::int32_t>((j * 7 + t * 13) % 2800) : -1;
    }
  }

  void* d_q = make_dev(h_q.size() * sizeof(__half));
  void* d_sinks = make_dev(h_sinks.size() * sizeof(float));
  void* d_sel = make_dev(h_sel.size() * sizeof(std::int32_t));
  Require(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla test copy q");
  Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla test copy sinks");
  Require(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(std::int32_t),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla test copy sel");

  const std::size_t out_floats = static_cast<std::size_t>(kTok) * kMaxHeads * kDv;
  float* d_ref = static_cast<float*>(make_dev(out_floats * sizeof(float)));
  float* d_got = static_cast<float*>(make_dev(out_floats * sizeof(float)));

  auto check_close = [&](std::size_t count, const char* what) {
    Require(hipDeviceSynchronize() == hipSuccess, "mla test sync");
    std::vector<float> ref(count), got(count);
    Require(hipMemcpy(ref.data(), d_ref, count * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "mla test ref d2h");
    Require(hipMemcpy(got.data(), d_got, count * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "mla test got d2h");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < count; ++i) {
      Require(std::isfinite(ref[i]) && std::isfinite(got[i]), what);
      max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    }
    if (!(max_diff < 2e-4f)) {
      std::fprintf(stderr, "%s: max_diff=%.6g\n", what,
                   static_cast<double>(max_diff));
      throw std::runtime_error(what);
    }
  };

  for (std::uint32_t heads : {16u, 32u}) {
    struct Case {
      std::uint32_t n_tokens;
      std::int32_t q_pos0;
      std::uint32_t window;
      bool use_sel;
      const char* name;
    };
    const Case cases[] = {
        {8, 3000, 0, true, "split sparse 8tok"},
        {1, 3500, 0, true, "split sparse 1tok"},
        {8, 3000, kWin, false, "split swa 8tok"},
        {4, 10, 0, false, "split short dense 4tok"},
    };
    for (const Case& c : cases) {
      const std::size_t floats =
          static_cast<std::size_t>(c.n_tokens) * heads * kDv;
      setenv("HY4_MLA_SPLITS", "1", 1);
      Require(hy4_mla_prefill_f16(
                  d_q, d_keys[0], kRing, 0, c.q_pos0, c.window,
                  c.use_sel ? static_cast<const std::int32_t*>(d_sel) : nullptr,
                  kSel, static_cast<const float*>(d_sinks), scale, d_ref,
                  c.n_tokens, heads, kDk, kDv) != 0,
              c.name);
      for (const char* s_str : {"4", "5", "8"}) {
        setenv("HY4_MLA_SPLITS", s_str, 1);
        Require(hy4_mla_prefill_f16(
                    d_q, d_keys[0], kRing, 0, c.q_pos0, c.window,
                    c.use_sel ? static_cast<const std::int32_t*>(d_sel)
                              : nullptr,
                    kSel, static_cast<const float*>(d_sinks), scale, d_got,
                    c.n_tokens, heads, kDk, kDv) != 0,
                c.name);
        check_close(floats, c.name);
      }
    }
  }

  // Multi-state parity across 3 distinct caches (sparse + SWA).
  const std::uint32_t run_pos0[kRuns] = {2900u, 3200u, 3600u};
  const void* h_kv_ptrs[kRuns] = {d_keys[0], d_keys[1], d_keys[2]};
  std::uint32_t h_tok_state[kTok];
  std::int32_t h_q_pos[kTok];
  for (std::uint32_t r = 0; r < kRuns; ++r) {
    for (std::uint32_t i = 0; i < kPerRun; ++i) {
      h_tok_state[r * kPerRun + i] = r;
      h_q_pos[r * kPerRun + i] = static_cast<std::int32_t>(run_pos0[r] + i);
    }
  }
  void* d_kv_ptrs = make_dev(sizeof(h_kv_ptrs));
  void* d_tok_state = make_dev(sizeof(h_tok_state));
  void* d_q_pos = make_dev(sizeof(h_q_pos));
  Require(hipMemcpy(d_kv_ptrs, h_kv_ptrs, sizeof(h_kv_ptrs),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla multi kv ptrs");
  Require(hipMemcpy(d_tok_state, h_tok_state, sizeof(h_tok_state),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla multi tok state");
  Require(hipMemcpy(d_q_pos, h_q_pos, sizeof(h_q_pos),
                    hipMemcpyHostToDevice) == hipSuccess,
          "mla multi q pos");

  constexpr std::uint32_t kMultiHeads = 16;
  const std::size_t multi_floats =
      static_cast<std::size_t>(kTok) * kMultiHeads * kDv;
  for (bool is_swa : {false, true}) {
    setenv("HY4_MLA_SPLITS", "1", 1);
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      const std::size_t tok_off = static_cast<std::size_t>(r) * kPerRun;
      Require(hy4_mla_prefill_f16(
                  static_cast<const __half*>(d_q) + tok_off * kMultiHeads * kDk,
                  d_keys[r], kRing, 0, static_cast<std::int32_t>(run_pos0[r]),
                  is_swa ? kWin : 0u,
                  is_swa ? nullptr
                         : static_cast<const std::int32_t*>(d_sel) +
                               tok_off * kSel,
                  kSel, static_cast<const float*>(d_sinks), scale,
                  d_ref + tok_off * kMultiHeads * kDv, kPerRun, kMultiHeads, kDk,
                  kDv) != 0,
              "mla multi ref");
    }
    for (const char* s_str : {"1", "4"}) {
      setenv("HY4_MLA_SPLITS", s_str, 1);
      Require(hy4_mla_prefill_f16_multi(
                  d_q, static_cast<const void* const*>(d_kv_ptrs),
                  static_cast<const std::uint32_t*>(d_tok_state),
                  static_cast<const std::int32_t*>(d_q_pos), kRing, 0,
                  is_swa ? kWin : 0u,
                  is_swa ? nullptr : static_cast<const std::int32_t*>(d_sel),
                  kSel, static_cast<const float*>(d_sinks), scale, d_got, kTok,
                  kMultiHeads, kDk, kDv, is_swa ? kWin : kSel) != 0,
              is_swa ? "mla multi swa" : "mla multi sparse");
      check_close(multi_floats, is_swa ? "mla multi swa" : "mla multi sparse");
    }
  }
  unsetenv("HY4_MLA_SPLITS");

  (void)hipFree(d_kv_ptrs);
  (void)hipFree(d_tok_state);
  (void)hipFree(d_q_pos);
  (void)hipFree(d_ref);
  (void)hipFree(d_got);
  (void)hipFree(d_q);
  (void)hipFree(d_sinks);
  (void)hipFree(d_sel);
  for (__half* p : d_keys) (void)hipFree(p);
}

void TestIndexerSelectMulti() {
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t kWidth = 128;
  constexpr std::uint32_t kMaxPools = 511;
  constexpr std::uint32_t kTopK = 2048;
  constexpr std::uint32_t kKpool = 4;
  constexpr std::uint32_t kCellStride = 2048;
  const float wscale = 1.0f / std::sqrt(static_cast<float>(kHeads * kWidth));

  auto run_suite = [&](const std::vector<std::uint32_t>& pool_counts,
                       std::uint32_t per_run, const char* tag) {
    const std::uint32_t n_runs = static_cast<std::uint32_t>(pool_counts.size());
    const std::uint32_t n_tokens = n_runs * per_run;
    std::uint32_t max_pool = 0;
    for (std::uint32_t pc : pool_counts) max_pool = std::max(max_pool, pc);
    const std::uint32_t pool_stride = (max_pool + 7u) & ~7u;

    std::vector<float> h_iq(static_cast<std::size_t>(n_tokens) * kHeads * kWidth);
    std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kHeads);
    for (std::size_t i = 0; i < h_iq.size(); ++i) {
      h_iq[i] = 0.5f * std::sin(0.017f * static_cast<float>((i % 4093) + 1));
    }
    for (std::size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = 0.6f * std::cos(0.11f * static_cast<float>((i % 97) + 1));
    }

    float* d_iq = nullptr;
    float* d_w = nullptr;
    float* d_scores = nullptr;
    std::int32_t* d_selected = nullptr;
    std::int32_t* d_ref_cells = nullptr;
    std::int32_t* d_got_cells = nullptr;
    std::uint32_t* d_npool = nullptr;
    Hy4IdxMultiMeta* d_meta = nullptr;
    Require(hipMalloc(&d_iq, h_iq.size() * sizeof(float)) == hipSuccess, "idx iq");
    Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, "idx w");
    Require(hipMalloc(&d_scores,
                      static_cast<std::size_t>(n_tokens) * pool_stride *
                          sizeof(float)) == hipSuccess,
            "idx scores");
    Require(hipMalloc(&d_selected,
                      static_cast<std::size_t>(n_tokens) * kMaxPools *
                          sizeof(std::int32_t)) == hipSuccess,
            "idx sel");
    Require(hipMalloc(&d_ref_cells,
                      static_cast<std::size_t>(n_tokens) * kCellStride *
                          sizeof(std::int32_t)) == hipSuccess,
            "idx ref cells");
    Require(hipMalloc(&d_got_cells,
                      static_cast<std::size_t>(n_tokens) * kCellStride *
                          sizeof(std::int32_t)) == hipSuccess,
            "idx got cells");
    Require(hipMalloc(&d_npool, n_tokens * sizeof(std::uint32_t)) == hipSuccess,
            "idx npool");
    Require(hipMalloc(&d_meta, sizeof(Hy4IdxMultiMeta)) == hipSuccess,
            "idx meta");
    Require(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "copy iq");
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "copy w");

    Hy4IdxMultiMeta h_meta{};
    std::vector<float*> d_pools(n_runs, nullptr);
    for (std::uint32_t r = 0; r < n_runs; ++r) {
      const std::uint32_t pc = pool_counts[r];
      std::vector<float> hp(static_cast<std::size_t>(pc) * kWidth);
      for (std::uint32_t p = 0; p < pc; ++p) {
        const float boost = (p % 19 == 0) ? 1.5f : 0.2f;
        for (std::uint32_t d = 0; d < kWidth; ++d) {
          hp[static_cast<std::size_t>(p) * kWidth + d] =
              boost *
              std::sin(0.031f * static_cast<float>((p * 17 + d + r * 53) % 2053));
        }
      }
      Require(hipMalloc(&d_pools[r], hp.size() * sizeof(float)) == hipSuccess,
              "idx pool");
      Require(hipMemcpy(d_pools[r], hp.data(), hp.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "copy pool");
      const std::uint32_t begin = r * per_run;
      const std::uint32_t end = begin + per_run;
      const std::uint32_t pos0 = pc * kKpool - per_run;
      h_meta.run_pools[r] = d_pools[r];
      h_meta.run_begin[r] = begin;
      h_meta.run_end[r] = end;
      h_meta.run_pool_count[r] = pc;
      for (std::uint32_t i = 0; i < per_run; ++i) {
        const std::uint32_t t = begin + i;
        const std::uint32_t pos = pos0 + i;
        h_meta.tok_run[t] = r;
        h_meta.tok_pos[t] = pos;
        h_meta.tok_n_pool[t] = std::min(pc, (pos + 1) / kKpool);
      }
      Require(hipMemcpy(d_npool + begin, h_meta.tok_n_pool + begin,
                        per_run * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "copy npool");
      Require(hy4_indexer_select_batch(
                  d_iq + static_cast<std::size_t>(begin) * kHeads * kWidth,
                  d_w + static_cast<std::size_t>(begin) * kHeads, d_pools[r],
                  d_npool + begin, per_run, pc, kHeads, kWidth, wscale,
                  kMaxPools, kTopK, kKpool, pos0, kCellStride, d_scores,
                  d_selected,
                  d_ref_cells + static_cast<std::size_t>(begin) * kCellStride) !=
                  0,
              "idx ref batch");
    }
    Require(hipMemcpy(d_meta, &h_meta, sizeof(Hy4IdxMultiMeta),
                      hipMemcpyHostToDevice) == hipSuccess,
            "copy meta");
    Require(hy4_indexer_select_batch_multi(
                d_iq, d_w, d_meta, n_runs, n_tokens, max_pool, pool_stride,
                kHeads, kWidth, wscale, kMaxPools, kTopK, kKpool, kCellStride,
                d_scores, d_selected, d_got_cells) != 0,
            tag);
    Require(hipDeviceSynchronize() == hipSuccess, "idx multi sync");

    std::vector<std::int32_t> ref(static_cast<std::size_t>(n_tokens) *
                                  kCellStride);
    std::vector<std::int32_t> got(ref.size());
    Require(hipMemcpy(ref.data(), d_ref_cells,
                      ref.size() * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "idx ref d2h");
    Require(hipMemcpy(got.data(), d_got_cells,
                      got.size() * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "idx got d2h");
    std::uint64_t mismatches = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      if (ref[i] != got[i]) ++mismatches;
    }
    if (mismatches != 0) {
      std::fprintf(stderr, "%s: %llu cell mismatches out of %zu\n", tag,
                   static_cast<unsigned long long>(mismatches), ref.size());
      throw std::runtime_error(tag);
    }

    for (float* p : d_pools) (void)hipFree(p);
    (void)hipFree(d_meta);
    (void)hipFree(d_npool);
    (void)hipFree(d_got_cells);
    (void)hipFree(d_ref_cells);
    (void)hipFree(d_selected);
    (void)hipFree(d_scores);
    (void)hipFree(d_w);
    (void)hipFree(d_iq);
  };

  const std::vector<std::uint32_t> thin_pools = {9000u, 9503u, 10000u};
  run_suite(thin_pools, 4u, "idx multi pruned");
  const std::vector<std::uint32_t> small_pools = {1000u, 1200u};
  run_suite(small_pools, 4u, "idx multi unpruned");
}

void TestF16SmallDenseAndRouted() {
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  struct Q4KBlk {
    __half d;
    __half dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
  };
  struct Q6KBlk {
    std::uint8_t ql[128];
    std::uint8_t qh[64];
    std::int8_t scales[16];
    __half d;
  };
  static_assert(sizeof(Q8Blk) == 34 && sizeof(Q4KBlk) == 144 &&
                sizeof(Q6KBlk) == 210);

  auto fill_and_decode = [](int type, std::uint32_t rows, std::uint32_t cols,
                            std::uint32_t seed_base,
                            std::vector<std::uint8_t>* raw,
                            std::vector<float>* decoded) {
    const std::uint32_t nb = (type == 8) ? (cols / 32) : (cols / 256);
    const std::size_t blk_bytes =
        type == 8 ? 34u : (type == 12 ? 144u : 210u);
    const std::uint32_t elems_per_blk = (type == 8) ? 32u : 256u;
    raw->resize(static_cast<std::size_t>(rows) * nb * blk_bytes);
    decoded->resize(static_cast<std::size_t>(rows) * cols);
    auto h2f = [](std::uint16_t u) {
      __half h;
      std::memcpy(&h, &u, sizeof(h));
      return __half2float(h);
    };
    for (std::uint32_t r = 0; r < rows; ++r) {
      for (std::uint32_t b = 0; b < nb; ++b) {
        const std::size_t off =
            (static_cast<std::size_t>(r) * nb + b) * blk_bytes;
        float* dst = decoded->data() +
                     (static_cast<std::size_t>(r) * nb + b) * elems_per_blk;
        const std::uint32_t s = seed_base + r * 131u + b * 17u;
        if (type == 8) {
          Q8Blk blk{};
          blk.d = __float2half(0.004f * (1 + (s % 5)));
          const float df = __half2float(blk.d);
          for (int i = 0; i < 32; ++i) {
            blk.qs[i] = static_cast<std::int8_t>(
                static_cast<int>((s * 3 + i * 7) % 31) - 15);
            dst[i] = df * static_cast<float>(blk.qs[i]);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(Q8Blk));
        } else if (type == 12) {
          Q4KBlk blk{};
          blk.d = __float2half(0.008f * (1 + (s % 3)));
          blk.dmin = __float2half(0.004f * (1 + (s % 2)));
          for (int i = 0; i < 12; ++i) {
            blk.scales[i] =
                static_cast<std::uint8_t>(((s + i * 5) % 13) + 1);
          }
          for (int i = 0; i < 128; ++i) {
            blk.qs[i] = static_cast<std::uint8_t>((s * 7 + i * 19) & 0xffu);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
          const float df = h2f(*reinterpret_cast<std::uint16_t*>(&blk.d));
          const float dmf = h2f(*reinterpret_cast<std::uint16_t*>(&blk.dmin));
          for (int j = 0; j < 8; ++j) {
            std::uint32_t sc = 0, mn = 0;
            if (j < 4) {
              sc = blk.scales[j] & 63u;
              mn = blk.scales[j + 4] & 63u;
            } else {
              sc = (blk.scales[j + 4] & 0xfu) |
                   ((blk.scales[j - 4] >> 6) << 4);
              mn = (blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4);
            }
            const float scale = df * static_cast<float>(sc);
            const float bias = dmf * static_cast<float>(mn);
            for (int i = 0; i < 32; ++i) {
              const std::uint8_t qbyte = blk.qs[(j / 2) * 32 + i];
              const std::uint8_t q = (qbyte >> (4 * (j % 2))) & 0xfu;
              dst[j * 32 + i] = scale * static_cast<float>(q) - bias;
            }
          }
        } else {
          Q6KBlk blk{};
          blk.d = __float2half(0.005f * (1 + (s % 4)));
          for (int i = 0; i < 16; ++i) {
            blk.scales[i] =
                static_cast<std::int8_t>(static_cast<int>((s + i * 3) % 15) - 7);
          }
          for (int i = 0; i < 128; ++i) {
            blk.ql[i] = static_cast<std::uint8_t>((s * 11 + i * 13) & 0xffu);
          }
          for (int i = 0; i < 64; ++i) {
            blk.qh[i] = static_cast<std::uint8_t>((s * 5 + i * 29) & 0xffu);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
          const float df = __half2float(blk.d);
          for (int n = 0; n < 2; ++n) {
            for (int g = 0; g < 4; ++g) {
              const int shift = 4 * (g >> 1);
              for (int part = 0; part < 2; ++part) {
                const float sc =
                    df * static_cast<float>(blk.scales[n * 8 + g * 2 + part]);
                for (int i = 0; i < 16; ++i) {
                  const int idx = part * 16 + i;
                  const std::uint8_t ql = blk.ql[64 * n + 32 * (g & 1) + idx];
                  const std::uint8_t qh = blk.qh[32 * n + idx];
                  const int q =
                      static_cast<int>((ql >> shift) & 0xfu) |
                      (static_cast<int>((qh >> (2 * g)) & 0x3u) << 4);
                  dst[(n * 4 + g) * 32 + idx] = sc * static_cast<float>(q - 32);
                }
              }
            }
          }
        }
      }
    }
  };

  // 1. Small-batch dense (Q8_0, Q4_K, Q6_K) at n={1, 7, 16, 17, 32, 48, 64}.
  constexpr std::uint32_t kM = 192, kK = 512, kMaxN = 64;
  std::vector<float> h_x(kMaxN * kK);
  std::vector<__half> h_xh(kMaxN * kK);
  std::vector<float> h_proj(kMaxN * kM);
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x[i] = 0.03f * static_cast<float>(static_cast<int>((i * 17) % 37) - 18);
    h_xh[i] = __float2half(h_x[i]);
    h_x[i] = __half2float(h_xh[i]);
  }
  for (std::size_t i = 0; i < h_proj.size(); ++i) {
    h_proj[i] = 0.04f * static_cast<float>(static_cast<int>((i * 23) % 41) - 20);
  }
  float* d_xf = nullptr;
  __half* d_xh = nullptr;
  float* d_outf = nullptr;
  __half* d_outh = nullptr;
  float* d_proj = nullptr;
  Require(hipMalloc(&d_xf, h_x.size() * sizeof(float)) == hipSuccess, "xf");
  Require(hipMalloc(&d_xh, h_xh.size() * sizeof(__half)) == hipSuccess, "xh");
  Require(hipMalloc(&d_outf, kMaxN * kM * sizeof(float)) == hipSuccess, "outf");
  Require(hipMalloc(&d_outh, kMaxN * kM * sizeof(__half)) == hipSuccess, "outh");
  Require(hipMalloc(&d_proj, h_proj.size() * sizeof(float)) == hipSuccess, "proj");
  Require(hipMemcpy(d_xf, h_x.data(), h_x.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess, "cp xf");
  Require(hipMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(__half),
                    hipMemcpyHostToDevice) == hipSuccess, "cp xh");
  Require(hipMemcpy(d_proj, h_proj.data(), h_proj.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess, "cp proj");

  const std::uint32_t ns[] = {1u, 3u, 7u, 16u, 17u, 32u, 33u, 48u, 49u, 64u};
  for (int type : {8, 12, 14}) {
    std::vector<std::uint8_t> raw_w;
    std::vector<float> dec_w;
    fill_and_decode(type, kM, kK, 100u + static_cast<std::uint32_t>(type),
                    &raw_w, &dec_w);
    void* d_w = nullptr;
    Require(hipMalloc(&d_w, raw_w.size()) == hipSuccess, "malloc dw");
    Require(hipMemcpy(d_w, raw_w.data(), raw_w.size(), hipMemcpyHostToDevice) ==
                hipSuccess, "cp dw");
    for (std::uint32_t n : ns) {
      std::vector<float> ref(n * kM, 0.0f);
      for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t r = 0; r < kM; ++r) {
          float acc = 0.0f;
          for (std::uint32_t c = 0; c < kK; ++c) {
            acc += dec_w[r * kK + c] * h_x[t * kK + c];
          }
          ref[t * kM + r] = acc;
        }
      }
      for (std::uint32_t io : {0u, 1u}) {
        Require(hy4_f16_dense(type, d_w, io ? static_cast<const void*>(d_xh)
                                            : static_cast<const void*>(d_xf),
                              d_outf, kM, n, kK, 1u, io, nullptr) == 0,
                "hy4_f16_dense small");
        std::vector<float> got(n * kM);
        Require(hipMemcpy(got.data(), d_outf, got.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "d2h dense");
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < got.size(); ++i) {
          max_abs = std::fmax(max_abs, std::fabs(got[i] - ref[i]));
        }
        Require(max_abs < 2e-2f, "f16 dense small max_abs");
      }
    }
    if (type == 8) {
      for (std::uint32_t n : {16u, 48u}) {
        Require(hy4_f16_dense_attn_gate(type, d_w, d_xh, d_outh, kM, n, kK, 1u,
                                        3u, d_proj, nullptr) == 0,
                "hy4_f16_dense_attn_gate");
        std::vector<__half> got_h(n * kM);
        Require(hipMemcpy(got_h.data(), d_outh, got_h.size() * sizeof(__half),
                          hipMemcpyDeviceToHost) == hipSuccess, "d2h gate");
        float max_abs = 0.0f;
        for (std::uint32_t t = 0; t < n; ++t) {
          for (std::uint32_t r = 0; r < kM; ++r) {
            float mm = 0.0f;
            for (std::uint32_t c = 0; c < kK; ++c) {
              mm += dec_w[r * kK + c] * h_x[t * kK + c];
            }
            const float want = h_proj[t * kM + r] * Sigmoid(mm);
            max_abs = std::fmax(
                max_abs, std::fabs(__half2float(got_h[t * kM + r]) - want));
          }
        }
        Require(max_abs < 2e-2f, "f16 dense attn_gate max_abs");
      }
    }
    (void)hipFree(d_w);
  }
  (void)hipFree(d_proj); (void)hipFree(d_outh); (void)hipFree(d_outf);
  (void)hipFree(d_xh); (void)hipFree(d_xf);

  // 1b. Grouped Q8 dense (groups=16, m=256, k=512, io=0) and hy4_f16_dense_add.
  {
    constexpr std::uint32_t kGm = 256, kGk = 512, kGroups = 16;
    std::vector<std::uint8_t> raw_gw;
    std::vector<float> dec_gw;
    fill_and_decode(8, kGroups * kGm, kGk, 150u, &raw_gw, &dec_gw);
    std::vector<float> h_gx(kMaxN * kGroups * kGk);
    for (std::size_t i = 0; i < h_gx.size(); ++i) {
      h_gx[i] = 0.02f * static_cast<float>(static_cast<int>((i * 19) % 31) - 15);
    }
    void* d_gw = nullptr;
    float *d_gx = nullptr, *d_gout = nullptr;
    Require(hipMalloc(&d_gw, raw_gw.size()) == hipSuccess, "gw");
    Require(hipMalloc(&d_gx, h_gx.size() * sizeof(float)) == hipSuccess, "gx");
    Require(hipMalloc(&d_gout, kMaxN * kGroups * kGm * sizeof(float)) == hipSuccess, "gout");
    Require(hipMemcpy(d_gw, raw_gw.data(), raw_gw.size(), hipMemcpyHostToDevice) == hipSuccess, "cp gw");
    Require(hipMemcpy(d_gx, h_gx.data(), h_gx.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp gx");
    for (std::uint32_t n : {3u, 7u, 16u, 32u, 48u, 64u}) {
      Require(hy4_f16_dense(8, d_gw, d_gx, d_gout, kGm, n, kGk, kGroups, 0u, nullptr) == 0,
              "hy4_f16_dense grouped");
      std::vector<float> got(n * kGroups * kGm);
      Require(hipMemcpy(got.data(), d_gout, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h grp");
      float max_abs = 0.0f;
      for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t z = 0; z < kGroups; ++z) {
          for (std::uint32_t r = 0; r < kGm; ++r) {
            float acc = 0.0f;
            const std::size_t xo = (static_cast<std::size_t>(t) * kGroups + z) * kGk;
            const std::size_t wo = (static_cast<std::size_t>(z) * kGm + r) * kGk;
            for (std::uint32_t c = 0; c < kGk; ++c) acc += dec_gw[wo + c] * h_gx[xo + c];
            const std::size_t idx = (static_cast<std::size_t>(t) * kGroups + z) * kGm + r;
            max_abs = std::fmax(max_abs, std::fabs(got[idx] - acc));
          }
        }
      }
      Require(max_abs < 2e-2f, "grouped f16 dense max_abs");
    }
    (void)hipFree(d_gout); (void)hipFree(d_gx); (void)hipFree(d_gw);

    // hy4_f16_dense_add (Q8_0, io=0 and io=1, n={16, 32, 48, 64}).
    std::vector<std::uint8_t> raw_aw;
    std::vector<float> dec_aw;
    fill_and_decode(8, kM, kK, 220u, &raw_aw, &dec_aw);
    std::vector<float> h_ax(kMaxN * kK), h_add(kMaxN * kM);
    std::vector<__half> h_axh(h_ax.size());
    for (std::size_t i = 0; i < h_ax.size(); ++i) {
      h_ax[i] = 0.03f * static_cast<float>(static_cast<int>((i * 17) % 37) - 18);
      h_axh[i] = __float2half(h_ax[i]);
      h_ax[i] = __half2float(h_axh[i]);
    }
    for (std::size_t i = 0; i < h_add.size(); ++i) {
      h_add[i] = 0.05f * static_cast<float>(static_cast<int>((i * 29) % 43) - 21);
    }
    void* d_aw = nullptr;
    float *d_axf = nullptr, *d_add = nullptr, *d_aout = nullptr;
    __half* d_axh = nullptr;
    Require(hipMalloc(&d_aw, raw_aw.size()) == hipSuccess, "aw");
    Require(hipMalloc(&d_axf, h_ax.size() * sizeof(float)) == hipSuccess, "axf");
    Require(hipMalloc(&d_axh, h_axh.size() * sizeof(__half)) == hipSuccess, "axh");
    Require(hipMalloc(&d_add, h_add.size() * sizeof(float)) == hipSuccess, "add");
    Require(hipMalloc(&d_aout, kMaxN * kM * sizeof(float)) == hipSuccess, "aout");
    Require(hipMemcpy(d_aw, raw_aw.data(), raw_aw.size(), hipMemcpyHostToDevice) == hipSuccess, "cp aw");
    Require(hipMemcpy(d_axf, h_ax.data(), h_ax.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp axf");
    Require(hipMemcpy(d_axh, h_axh.data(), h_axh.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "cp axh");
    Require(hipMemcpy(d_add, h_add.data(), h_add.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp add");
    for (std::uint32_t n : {16u, 32u, 48u, 64u}) {
      for (std::uint32_t io : {0u, 1u}) {
        Require(hy4_f16_dense_add(8, d_aw, io ? static_cast<const void*>(d_axh)
                                              : static_cast<const void*>(d_axf),
                                  d_aout, kM, n, kK, 1u, io, d_add, nullptr) == 0,
                "hy4_f16_dense_add");
        std::vector<float> got(n * kM);
        Require(hipMemcpy(got.data(), d_aout, got.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h add");
        float max_abs = 0.0f;
        for (std::uint32_t t = 0; t < n; ++t) {
          for (std::uint32_t r = 0; r < kM; ++r) {
            float acc = h_add[t * kM + r];
            for (std::uint32_t c = 0; c < kK; ++c) acc += dec_aw[r * kK + c] * h_ax[t * kK + c];
            max_abs = std::fmax(max_abs, std::fabs(got[t * kM + r] - acc));
          }
        }
        Require(max_abs < 2e-2f, "f16 dense_add max_abs");
      }
    }
    (void)hipFree(d_aout); (void)hipFree(d_add); (void)hipFree(d_axh);
    (void)hipFree(d_axf); (void)hipFree(d_aw);

    // 1c. hy4_f16_absorb_q_f16 and hy4_f16_absorb_q_packed_f16
    // (nope=128/192, heads=16/32, kv_width=512, rot=64).
    constexpr std::uint32_t kAbsKv = 512, kAbsRot = 64;
    const std::uint32_t run_bases[6] = {0u, 1024u, 17321u, 48000u, 50123u, 65537u};
    for (std::uint32_t abs_nope : {128u, 192u}) {
      for (std::uint32_t heads : {16u, 32u}) {
        std::vector<std::uint8_t> raw_wkb;
        std::vector<float> dec_wkb;
        fill_and_decode(8, heads * kAbsKv, abs_nope, 400u + heads + abs_nope,
                        &raw_wkb, &dec_wkb);
        std::vector<float> h_qn(kMaxN * heads * abs_nope);
        std::vector<float> h_qp(kMaxN * heads * kAbsRot);
        std::vector<float> h_qpacked(kMaxN * heads * (abs_nope + kAbsRot));
        for (std::size_t i = 0; i < h_qn.size(); ++i) {
          h_qn[i] =
              0.02f * static_cast<float>(static_cast<int>((i * 11) % 29) - 14);
        }
        for (std::size_t i = 0; i < h_qp.size(); ++i) {
          h_qp[i] =
              0.03f * static_cast<float>(static_cast<int>((i * 17) % 31) - 15);
        }
        for (std::uint32_t t = 0; t < kMaxN; ++t) {
          for (std::uint32_t hd = 0; hd < heads; ++hd) {
            const std::size_t dst_off =
                (static_cast<std::size_t>(t) * heads + hd) * (abs_nope + kAbsRot);
            const std::size_t qn_off =
                (static_cast<std::size_t>(t) * heads + hd) * abs_nope;
            const std::size_t qp_off =
                (static_cast<std::size_t>(t) * heads + hd) * kAbsRot;
            std::memcpy(h_qpacked.data() + dst_off, h_qn.data() + qn_off,
                        abs_nope * sizeof(float));
            std::memcpy(h_qpacked.data() + dst_off + abs_nope,
                        h_qp.data() + qp_off, kAbsRot * sizeof(float));
          }
        }
        void* d_wkb = nullptr;
        float *d_qn = nullptr, *d_qp = nullptr, *d_qpacked = nullptr;
        float *d_ref_qn = nullptr, *d_ref_qp = nullptr;
        std::uint32_t* d_rpos = nullptr;
        __half* d_abs_out = nullptr;
        const std::uint32_t stride = kAbsKv + kAbsRot;
        Require(hipMalloc(&d_wkb, raw_wkb.size()) == hipSuccess, "wkb");
        Require(hipMalloc(&d_qn, h_qn.size() * sizeof(float)) == hipSuccess, "qn");
        Require(hipMalloc(&d_qp, h_qp.size() * sizeof(float)) == hipSuccess, "qp");
        Require(hipMalloc(&d_qpacked, h_qpacked.size() * sizeof(float)) == hipSuccess, "qpck");
        Require(hipMalloc(&d_ref_qn, h_qn.size() * sizeof(float)) == hipSuccess, "rqn");
        Require(hipMalloc(&d_ref_qp, h_qp.size() * sizeof(float)) == hipSuccess, "rqp");
        Require(hipMalloc(&d_rpos, kMaxN * sizeof(std::uint32_t)) == hipSuccess, "rpos");
        Require(hipMalloc(&d_abs_out, kMaxN * heads * stride * sizeof(__half)) == hipSuccess, "abs_out");
        Require(hipMemcpy(d_wkb, raw_wkb.data(), raw_wkb.size(), hipMemcpyHostToDevice) == hipSuccess, "cp wkb");
        Require(hipMemcpy(d_qn, h_qn.data(), h_qn.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp qn");
        Require(hipMemcpy(d_qp, h_qp.data(), h_qp.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp qp");
        Require(hipMemcpy(d_qpacked, h_qpacked.data(), h_qpacked.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp qpck");

        for (std::uint32_t n : {1u, 3u, 7u, 16u, 32u, 48u, 64u}) {
          Require(hy4_f16_absorb_q_f16(d_qn, d_qp, d_wkb, n, heads, abs_nope,
                                       kAbsKv, kAbsRot, d_abs_out, nullptr) == 0,
                  "hy4_f16_absorb_q_f16");
          std::vector<__half> got(n * heads * stride);
          Require(hipMemcpy(got.data(), d_abs_out, got.size() * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess, "d2h abs");
          float max_abs = 0.0f;
          for (std::uint32_t t = 0; t < n; ++t) {
            for (std::uint32_t hd = 0; hd < heads; ++hd) {
              const std::size_t qn_off = (static_cast<std::size_t>(t) * heads + hd) * abs_nope;
              const std::size_t qp_off = (static_cast<std::size_t>(t) * heads + hd) * kAbsRot;
              const std::size_t out_off = (static_cast<std::size_t>(t) * heads + hd) * stride;
              for (std::uint32_t r = 0; r < kAbsKv; ++r) {
                float acc = 0.0f;
                const std::size_t w_off = (static_cast<std::size_t>(hd) * kAbsKv + r) * abs_nope;
                for (std::uint32_t c = 0; c < abs_nope; ++c) acc += dec_wkb[w_off + c] * h_qn[qn_off + c];
                max_abs = std::fmax(max_abs, std::fabs(__half2float(got[out_off + r]) - acc));
              }
              for (std::uint32_t r = 0; r < kAbsRot; ++r) {
                const float want = __half2float(__float2half(h_qp[qp_off + r]));
                max_abs = std::fmax(max_abs, std::fabs(__half2float(got[out_off + kAbsKv + r]) - want));
              }
            }
          }
          Require(max_abs < 2e-2f, "f16_absorb_q_f16 max_abs");

          for (float rope_theta : {10000.0f, 10000000.0f}) {
            std::vector<std::uint32_t> h_rpos(n);
            std::vector<std::pair<std::uint32_t, std::uint32_t>> runs;
            std::uint32_t cur_t = 0, s_idx = 0;
            while (cur_t < n) {
              const std::uint32_t len = std::min(n - cur_t, (s_idx % 8u) + 1u);
              const std::uint32_t base = run_bases[s_idx % 6u];
              for (std::uint32_t k = 0; k < len; ++k) {
                h_rpos[cur_t + k] = base + k;
              }
              runs.push_back({cur_t, len});
              cur_t += len;
              ++s_idx;
            }
            Require(hipMemcpy(d_rpos, h_rpos.data(), n * sizeof(std::uint32_t),
                              hipMemcpyHostToDevice) == hipSuccess, "cp rpos");
            Require(hy4_split_q(d_qpacked, d_ref_qn, d_ref_qp, n, heads,
                                abs_nope + kAbsRot, abs_nope, kAbsRot) != 0,
                    "ref split q");
            for (const auto& [r_beg, r_len] : runs) {
              Require(hy4_rope_pairs(d_ref_qp +
                                         static_cast<std::size_t>(r_beg) *
                                             heads * kAbsRot,
                                     r_len, heads, kAbsRot, h_rpos[r_beg],
                                     rope_theta) != 0,
                      "ref rope pairs");
            }
            std::vector<float> h_ref_qp(n * heads * kAbsRot);
            Require(hipMemcpy(h_ref_qp.data(), d_ref_qp,
                              h_ref_qp.size() * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess, "d2h ref qp");
            Require(hy4_f16_absorb_q_packed_f16(
                        d_qpacked, d_wkb, n, heads, abs_nope, kAbsKv, kAbsRot,
                        d_rpos, rope_theta, d_abs_out, nullptr) == 0,
                    "hy4_f16_absorb_q_packed_f16");
            Require(hipMemcpy(got.data(), d_abs_out,
                              got.size() * sizeof(__half),
                              hipMemcpyDeviceToHost) == hipSuccess, "d2h packed abs");
            float max_kv_abs = 0.0f, max_rope_abs = 0.0f;
            for (std::uint32_t t = 0; t < n; ++t) {
              for (std::uint32_t hd = 0; hd < heads; ++hd) {
                const std::size_t qn_off = (static_cast<std::size_t>(t) * heads + hd) * abs_nope;
                const std::size_t qp_off = (static_cast<std::size_t>(t) * heads + hd) * kAbsRot;
                const std::size_t out_off = (static_cast<std::size_t>(t) * heads + hd) * stride;
                for (std::uint32_t r = 0; r < kAbsKv; ++r) {
                  float acc = 0.0f;
                  const std::size_t w_off = (static_cast<std::size_t>(hd) * kAbsKv + r) * abs_nope;
                  for (std::uint32_t c = 0; c < abs_nope; ++c) acc += dec_wkb[w_off + c] * h_qn[qn_off + c];
                  max_kv_abs = std::fmax(max_kv_abs, std::fabs(__half2float(got[out_off + r]) - acc));
                }
                for (std::uint32_t r = 0; r < kAbsRot; ++r) {
                  const float want = __half2float(__float2half(h_ref_qp[qp_off + r]));
                  max_rope_abs = std::fmax(max_rope_abs, std::fabs(__half2float(got[out_off + kAbsKv + r]) - want));
                }
              }
            }
            Require(max_kv_abs < 2e-2f, "f16_absorb_q_packed_f16 kv max_abs");
            Require(max_rope_abs <= 1e-4f, "f16_absorb_q_packed_f16 rope max_abs");
          }
        }
        (void)hipFree(d_abs_out); (void)hipFree(d_rpos);
        (void)hipFree(d_ref_qp); (void)hipFree(d_ref_qn);
        (void)hipFree(d_qpacked); (void)hipFree(d_qp);
        (void)hipFree(d_qn); (void)hipFree(d_wkb);
      }
    }
  }

  // 2. Small-bucket routed MoE (buckets {0, 1, 5, 16, 24} -> 46 slots, x_div=2)
  constexpr std::uint32_t kExperts = 6, kToks = 23, kUsed = 2, kSlots = 46;
  constexpr std::uint32_t kLatent = 512, kFf = 256;
  const std::uint32_t bcounts[kExperts] = {0u, 1u, 5u, 16u, 24u, 0u};
  std::vector<std::int32_t> h_ids(kSlots);
  std::uint32_t cur_s = 0;
  for (std::uint32_t e = 0; e < kExperts; ++e) {
    for (std::uint32_t c = 0; c < bcounts[e]; ++c) {
      h_ids[cur_s++] = static_cast<std::int32_t>(e);
    }
  }
  std::vector<std::int32_t> h_rows(kSlots), h_bounds(kExperts + 1),
      h_tiles128(kExperts + kSlots);
  const std::uint32_t n_tiles128 = hy4_f16_routed_plan(
      h_ids.data(), kSlots, kExperts, h_rows.data(), h_bounds.data(),
      h_tiles128.data());

  std::vector<std::uint8_t> raw_g, raw_u, raw_dn;
  std::vector<float> unused_dec;
  fill_and_decode(12, kExperts * kFf, kLatent, 300u, &raw_g, &unused_dec);
  fill_and_decode(12, kExperts * kFf, kLatent, 600u, &raw_u, &unused_dec);
  fill_and_decode(14, kExperts * kLatent, kFf, 900u, &raw_dn, &unused_dec);

  std::vector<__half> h_mx(kToks * kLatent);
  for (std::size_t i = 0; i < h_mx.size(); ++i) {
    h_mx[i] = __float2half(
        0.04f * static_cast<float>(static_cast<int>((i * 13) % 29) - 14));
  }
  void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
  __half *d_mx = nullptr, *d_mid_ref = nullptr, *d_mid_got = nullptr;
  float *d_dn_ref = nullptr, *d_dn_got = nullptr;
  std::int32_t *d_rows = nullptr, *d_bounds = nullptr, *d_t128 = nullptr,
               *d_t16 = nullptr;
  std::uint32_t* d_counts = nullptr;
  Require(hipMalloc(&d_wg, raw_g.size()) == hipSuccess, "wg");
  Require(hipMalloc(&d_wu, raw_u.size()) == hipSuccess, "wu");
  Require(hipMalloc(&d_wd, raw_dn.size()) == hipSuccess, "wd");
  Require(hipMalloc(&d_mx, h_mx.size() * sizeof(__half)) == hipSuccess, "mx");
  Require(hipMalloc(&d_mid_ref, kSlots * kFf * sizeof(__half)) == hipSuccess, "mr");
  Require(hipMalloc(&d_mid_got, kSlots * kFf * sizeof(__half)) == hipSuccess, "mg");
  Require(hipMalloc(&d_dn_ref, kSlots * kLatent * sizeof(float)) == hipSuccess, "dr");
  Require(hipMalloc(&d_dn_got, kSlots * kLatent * sizeof(float)) == hipSuccess, "dg");
  Require(hipMalloc(&d_rows, kSlots * sizeof(std::int32_t)) == hipSuccess, "rows");
  Require(hipMalloc(&d_bounds, (kExperts + 1) * sizeof(std::int32_t)) == hipSuccess, "bounds");
  Require(hipMalloc(&d_t128, n_tiles128 * sizeof(std::int32_t)) == hipSuccess, "t128");
  Require(hipMalloc(&d_t16, kSlots * sizeof(std::int32_t)) == hipSuccess, "t16");
  Require(hipMalloc(&d_counts, kExperts * sizeof(std::uint32_t)) == hipSuccess, "cnt");

  Require(hipMemcpy(d_wg, raw_g.data(), raw_g.size(), hipMemcpyHostToDevice) == hipSuccess, "cp wg");
  Require(hipMemcpy(d_wu, raw_u.data(), raw_u.size(), hipMemcpyHostToDevice) == hipSuccess, "cp wu");
  Require(hipMemcpy(d_wd, raw_dn.data(), raw_dn.size(), hipMemcpyHostToDevice) == hipSuccess, "cp wd");
  Require(hipMemcpy(d_mx, h_mx.data(), h_mx.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "cp mx");
  Require(hipMemcpy(d_rows, h_rows.data(), kSlots * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "cp rows");
  Require(hipMemcpy(d_bounds, h_bounds.data(), (kExperts + 1) * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "cp bounds");
  Require(hipMemcpy(d_t128, h_tiles128.data(), n_tiles128 * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "cp t128");
  Require(hipMemcpy(d_counts, bcounts, kExperts * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess, "cp cnt");

  const std::uint64_t eb_gu = static_cast<std::uint64_t>(kLatent / 256) * 144u * kFf;
  const std::uint64_t eb_dn = static_cast<std::uint64_t>(kFf / 256) * 210u * kLatent;
  Require(hy4_f16_routed_tiles_gpu_sized(d_counts, kExperts, 16u, d_t16, kSlots,
                                         nullptr) == 0,
          "tiles gpu 16");
  Require(hy4_f16_routed(12, d_wg, d_wu, eb_gu, d_mx, kUsed, d_rows, d_bounds,
                         d_t128, n_tiles128, nullptr, 0.0f, d_mid_ref, kFf,
                         kLatent, nullptr) == 0,
          "routed ref gu");
  Require(hy4_f16_routed_small(12, d_wg, d_wu, eb_gu, d_mx, kUsed, d_rows,
                               d_bounds, d_t16, kSlots, nullptr, 0.0f,
                               d_mid_got, kFf, kLatent, nullptr) == 0,
          "routed small gu");
  Require(hy4_f16_routed(14, d_wd, nullptr, eb_dn, d_mid_ref, 1u, d_rows,
                         d_bounds, d_t128, n_tiles128, nullptr, 0.0f, d_dn_ref,
                         kLatent, kFf, nullptr) == 0,
          "routed ref dn");
  Require(hy4_f16_routed_small(14, d_wd, nullptr, eb_dn, d_mid_got, 1u, d_rows,
                               d_bounds, d_t16, kSlots, nullptr, 0.0f, d_dn_got,
                               kLatent, kFf, nullptr) == 0,
          "routed small dn");
  Require(hipDeviceSynchronize() == hipSuccess, "routed small sync");

  std::vector<float> ref_dn(kSlots * kLatent), got_dn(kSlots * kLatent);
  Require(hipMemcpy(ref_dn.data(), d_dn_ref, ref_dn.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess, "cp dref");
  Require(hipMemcpy(got_dn.data(), d_dn_got, got_dn.size() * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess, "cp dgot");
  float max_abs = 0.0f;
  for (std::size_t i = 0; i < ref_dn.size(); ++i) {
    max_abs = std::fmax(max_abs, std::fabs(got_dn[i] - ref_dn[i]));
  }
  Require(max_abs < 1e-3f, "routed small max_abs");

  (void)hipFree(d_counts); (void)hipFree(d_t16); (void)hipFree(d_t128);
  (void)hipFree(d_bounds); (void)hipFree(d_rows); (void)hipFree(d_dn_got);
  (void)hipFree(d_dn_ref); (void)hipFree(d_mid_got); (void)hipFree(d_mid_ref);
  (void)hipFree(d_mx); (void)hipFree(d_wd); (void)hipFree(d_wu); (void)hipFree(d_wg);

  // 1c. Deep-K small3_sk2 Q8_0 (single k=4096 and pair k=3072, n={33, 48},
  // run twice consecutively to test atomic counter auto-reset and verify
  // against both FP32 reference and HY4_NO_F16_SMALL3_SK2=1 baseline).
  {
    const bool sk2_disabled = std::getenv("HY4_NO_F16_SMALL3_SK2") != nullptr;
    constexpr std::uint32_t kSm1 = 128, kSm2 = 64, kSk1 = 4096, kSk2 = 3072, kSnMax = 48;
    std::vector<std::uint8_t> raw1, raw1_p, raw2_p;
    std::vector<float> dec1, dec1_p, dec2_p;
    fill_and_decode(8, kSm1, kSk1, 310u, &raw1, &dec1);
    fill_and_decode(8, kSm1, kSk2, 320u, &raw1_p, &dec1_p);
    fill_and_decode(8, kSm2, kSk2, 330u, &raw2_p, &dec2_p);
    std::vector<float> h_sx(kSnMax * kSk1);
    std::vector<__half> h_sxh(h_sx.size());
    for (std::size_t i = 0; i < h_sx.size(); ++i) {
      h_sx[i] = 0.02f * static_cast<float>(static_cast<int>((i * 13) % 29) - 14);
      h_sxh[i] = __float2half(h_sx[i]);
      h_sx[i] = __half2float(h_sxh[i]);
    }
    void *d_w1 = nullptr, *d_w1p = nullptr, *d_w2p = nullptr;
    __half* d_sxh = nullptr;
    float *d_o1 = nullptr, *d_o2 = nullptr, *d_o1_b = nullptr, *d_o2_b = nullptr;
    Require(hipMalloc(&d_w1, raw1.size()) == hipSuccess, "sk2 w1");
    Require(hipMalloc(&d_w1p, raw1_p.size()) == hipSuccess, "sk2 w1p");
    Require(hipMalloc(&d_w2p, raw2_p.size()) == hipSuccess, "sk2 w2p");
    Require(hipMalloc(&d_sxh, h_sxh.size() * sizeof(__half)) == hipSuccess, "sk2 xh");
    Require(hipMalloc(&d_o1, kSnMax * kSm1 * sizeof(float)) == hipSuccess, "sk2 o1");
    Require(hipMalloc(&d_o2, kSnMax * kSm2 * sizeof(float)) == hipSuccess, "sk2 o2");
    Require(hipMalloc(&d_o1_b, kSnMax * kSm1 * sizeof(float)) == hipSuccess, "sk2 o1b");
    Require(hipMalloc(&d_o2_b, kSnMax * kSm2 * sizeof(float)) == hipSuccess, "sk2 o2b");
    Require(hipMemcpy(d_w1, raw1.data(), raw1.size(), hipMemcpyHostToDevice) == hipSuccess, "cp sk2 w1");
    Require(hipMemcpy(d_w1p, raw1_p.data(), raw1_p.size(), hipMemcpyHostToDevice) == hipSuccess, "cp sk2 w1p");
    Require(hipMemcpy(d_w2p, raw2_p.data(), raw2_p.size(), hipMemcpyHostToDevice) == hipSuccess, "cp sk2 w2p");
    Require(hipMemcpy(d_sxh, h_sxh.data(), h_sxh.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "cp sk2 xh");

    for (std::uint32_t n : {33u, 48u}) {
      // Single matrix k=4096 (twice consecutively)
      for (int rep = 0; rep < 2; ++rep) {
        Require(hy4_f16_dense(8, d_w1, d_sxh, d_o1, kSm1, n, kSk1, 1u, 1u, nullptr) == 0,
                "sk2 single");
      }
      if (!sk2_disabled) {
        setenv("HY4_NO_F16_SMALL3_SK2", "1", 1);
        Require(hy4_f16_dense(8, d_w1, d_sxh, d_o1_b, kSm1, n, kSk1, 1u, 1u, nullptr) == 0,
                "sk2 single off");
        unsetenv("HY4_NO_F16_SMALL3_SK2");
      }
      std::vector<float> got1(n * kSm1), base1(n * kSm1);
      Require(hipMemcpy(got1.data(), d_o1, got1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 1");
      if (!sk2_disabled) {
        Require(hipMemcpy(base1.data(), d_o1_b, base1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 1b");
      }
      float max_ref = 0.0f, max_base = 0.0f;
      for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t r = 0; r < kSm1; ++r) {
          float acc = 0.0f;
          for (std::uint32_t c = 0; c < kSk1; ++c)
            acc += dec1[r * kSk1 + c] * h_sx[t * kSk1 + c];
          Require(std::isfinite(got1[t * kSm1 + r]), "sk2 single nan");
          max_ref = std::fmax(max_ref, std::fabs(got1[t * kSm1 + r] - acc));
          if (!sk2_disabled)
            max_base = std::fmax(max_base, std::fabs(got1[t * kSm1 + r] - base1[t * kSm1 + r]));
        }
      }
      Require(max_ref < 5e-2f, "sk2 single ref max_abs");
      if (!sk2_disabled) Require(max_base < 2e-3f, "sk2 single vs base max_abs");

      // Pair matrix k=3072 (twice consecutively)
      for (int rep = 0; rep < 2; ++rep) {
        Require(hy4_f16_dense_pair(8, d_w1p, d_o1, kSm1, d_w2p, d_o2, kSm2, d_sxh,
                                   n, kSk2, 1u, nullptr) == 0,
                "sk2 pair");
      }
      if (!sk2_disabled) {
        setenv("HY4_NO_F16_SMALL3_SK2", "1", 1);
        Require(hy4_f16_dense_pair(8, d_w1p, d_o1_b, kSm1, d_w2p, d_o2_b, kSm2, d_sxh,
                                   n, kSk2, 1u, nullptr) == 0,
                "sk2 pair off");
        unsetenv("HY4_NO_F16_SMALL3_SK2");
      }
      std::vector<float> got2(n * kSm2), base2(n * kSm2);
      Require(hipMemcpy(got1.data(), d_o1, got1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 p1");
      Require(hipMemcpy(got2.data(), d_o2, got2.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 p2");
      if (!sk2_disabled) {
        Require(hipMemcpy(base1.data(), d_o1_b, base1.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 p1b");
        Require(hipMemcpy(base2.data(), d_o2_b, base2.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h sk2 p2b");
      }
      float max_ref1 = 0.0f, max_base1 = 0.0f, max_ref2 = 0.0f, max_base2 = 0.0f;
      for (std::uint32_t t = 0; t < n; ++t) {
        for (std::uint32_t r = 0; r < kSm1; ++r) {
          float acc = 0.0f;
          for (std::uint32_t c = 0; c < kSk2; ++c)
            acc += dec1_p[r * kSk2 + c] * h_sx[t * kSk2 + c];
          Require(std::isfinite(got1[t * kSm1 + r]), "sk2 pair1 nan");
          max_ref1 = std::fmax(max_ref1, std::fabs(got1[t * kSm1 + r] - acc));
          if (!sk2_disabled)
            max_base1 = std::fmax(max_base1, std::fabs(got1[t * kSm1 + r] - base1[t * kSm1 + r]));
        }
        for (std::uint32_t r = 0; r < kSm2; ++r) {
          float acc = 0.0f;
          for (std::uint32_t c = 0; c < kSk2; ++c)
            acc += dec2_p[r * kSk2 + c] * h_sx[t * kSk2 + c];
          Require(std::isfinite(got2[t * kSm2 + r]), "sk2 pair2 nan");
          max_ref2 = std::fmax(max_ref2, std::fabs(got2[t * kSm2 + r] - acc));
          if (!sk2_disabled)
            max_base2 = std::fmax(max_base2, std::fabs(got2[t * kSm2 + r] - base2[t * kSm2 + r]));
        }
      }
      Require(max_ref1 < 5e-2f && max_ref2 < 5e-2f, "sk2 pair ref max_abs");
      if (!sk2_disabled) Require(max_base1 < 2e-3f && max_base2 < 2e-3f, "sk2 pair vs base max_abs");
    }
    (void)hipFree(d_o2_b); (void)hipFree(d_o1_b); (void)hipFree(d_o2); (void)hipFree(d_o1);
    (void)hipFree(d_sxh); (void)hipFree(d_w2p); (void)hipFree(d_w1p); (void)hipFree(d_w1);
  }
}

void TestF16AllReduce() {
  auto f16_rne = [](float f) -> float {
    return __half2float(__float2half_rn(f));
  };
  constexpr std::size_t kSumBlockBytes = 8192u;
  constexpr std::uint64_t kMagicValue = 42u;
  for (std::uint32_t count : {8192u, 4102u, 4101u}) {
    const std::uint32_t payload_bytes =
        count * static_cast<std::uint32_t>(sizeof(std::uint16_t));
    // Gate expects sums right after payload_bytes when payload_bytes is 4B-aligned;
    // for odd element counts (not valid wire bytes for Verbs), use a 4B-aligned sums offset.
    const bool gate_layout = (payload_bytes % 4u) == 0u;
    const std::size_t sums_off = (payload_bytes + 3u) & ~std::size_t{3};
    const std::size_t sum_blocks =
        (payload_bytes + kSumBlockBytes - 1u) / kSumBlockBytes;
    const std::size_t send_bytes =
        sums_off + sum_blocks * sizeof(std::uint32_t);
    std::vector<float> h_local(count), h_dst_init(count);
    for (std::uint32_t i = 0; i < count; ++i) {
      const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
      const float base =
          (i < 32u) ? (1200.0f + static_cast<float>(i * 16u))
                    : (0.03125f * static_cast<float>(static_cast<int>(i % 97) - 48));
      h_local[i] = sign * base;
      h_dst_init[i] = 0.25f * static_cast<float>(static_cast<int>(i % 19) - 9);
    }
    float* d_local = nullptr;
    float* d_dst = nullptr;
    std::uint8_t* d_send = nullptr;
    std::uint32_t* d_arrivals = nullptr;
    std::uint64_t* d_ready = nullptr;
    std::uint32_t* d_gate_cnt = nullptr;
    std::uint32_t* d_recheck_cnt = nullptr;
    unsigned int* d_slots = nullptr;
    int* d_maxabs = nullptr;
    Require(hipMalloc(&d_local, count * sizeof(float)) == hipSuccess, "f16 local");
    Require(hipMalloc(&d_dst, (count + 4u) * sizeof(float)) == hipSuccess, "f16 dst");
    Require(hipMalloc(&d_send, send_bytes + 16u) == hipSuccess, "f16 send");
    Require(hipMalloc(&d_arrivals, sizeof(std::uint32_t)) == hipSuccess, "f16 arr");
    Require(hipMalloc(&d_ready, sizeof(std::uint64_t)) == hipSuccess, "f16 ready");
    Require(hipMalloc(&d_gate_cnt, 8 * sizeof(std::uint32_t)) == hipSuccess, "f16 gate");
    Require(hipMalloc(&d_recheck_cnt, 8 * sizeof(std::uint32_t)) == hipSuccess, "f16 rech");
    Require(hipMalloc(&d_slots, 3 * sizeof(unsigned int)) == hipSuccess, "f16 slots");
    Require(hipMalloc(&d_maxabs, sizeof(int)) == hipSuccess, "f16 maxabs");

    Require(hipMemset(d_send, 0, send_bytes + 16u) == hipSuccess, "f16 zero send");
    Require(hipMemset(d_arrivals, 0, sizeof(std::uint32_t)) == hipSuccess, "f16 zero arr");
    Require(hipMemset(d_ready, 0, sizeof(std::uint64_t)) == hipSuccess, "f16 zero ready");
    Require(hipMemset(d_gate_cnt, 0, 8 * sizeof(std::uint32_t)) == hipSuccess, "f16 zero gate");
    const std::uint32_t never = 0xffffffffu;
    Require(hipMemcpy(d_gate_cnt + 3, &never, sizeof(never), hipMemcpyHostToDevice) == hipSuccess, "f16 gate never");
    Require(hipMemset(d_recheck_cnt, 0, 8 * sizeof(std::uint32_t)) == hipSuccess, "f16 zero rech");
    Require(hipMemcpy(d_recheck_cnt + 1, &never, sizeof(never), hipMemcpyHostToDevice) == hipSuccess, "f16 rech n1");
    Require(hipMemcpy(d_recheck_cnt + 4, &never, sizeof(never), hipMemcpyHostToDevice) == hipSuccess, "f16 rech n4");
    const unsigned int init_slots[3] = {0u, 0xffffffffu, 0xffffffffu};
    Require(hipMemcpy(d_slots, init_slots, sizeof(init_slots), hipMemcpyHostToDevice) == hipSuccess, "f16 init slots");
    Require(hipMemset(d_maxabs, 0, sizeof(int)) == hipSuccess, "f16 zero maxabs");

    Require(hipMemcpy(d_local, h_local.data(), count * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp f16 local");
    Require(hipMemcpy(d_dst, h_dst_init.data(), count * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp f16 dst");

    auto* d_sums = reinterpret_cast<std::uint32_t*>(d_send + sums_off);
    Require(hy4_stage_partial_f16(d_local, d_send, count, d_sums, d_arrivals,
                                  d_ready, kMagicValue) == 1,
            "hy4_stage_partial_f16");
    if (gate_layout) {
      Require(hy4_gate(d_send, payload_bytes, kMagicValue, 400u, 7u, d_gate_cnt) == 1,
              "hy4_gate f16");
    }
    Require(hy4_recheck(d_local, count, 1, d_sums, kMagicValue, 7u,
                        d_recheck_cnt) == 1,
            "hy4_recheck f16");
    Require(hy4_check_finite_note(d_send, count, 1, d_slots, 7u, d_maxabs) == 1,
            "hy4_check_finite_note f16");
    Require(hy4_add_rows_f16_peer(d_dst, d_send, count) == 1,
            "hy4_add_rows_f16_peer");
    Require(hipDeviceSynchronize() == hipSuccess, "sync f16");

    std::uint64_t ready_val = 0;
    std::uint32_t gate_cnt[8] = {}, recheck_cnt[8] = {};
    unsigned int slots_out[3] = {};
    int maxabs_bits = 0;
    std::vector<float> got(count);
    Require(hipMemcpy(&ready_val, d_ready, sizeof(ready_val), hipMemcpyDeviceToHost) == hipSuccess, "d2h ready");
    Require(hipMemcpy(gate_cnt, d_gate_cnt, sizeof(gate_cnt), hipMemcpyDeviceToHost) == hipSuccess, "d2h gate");
    Require(hipMemcpy(recheck_cnt, d_recheck_cnt, sizeof(recheck_cnt), hipMemcpyDeviceToHost) == hipSuccess, "d2h rech");
    Require(hipMemcpy(slots_out, d_slots, sizeof(slots_out), hipMemcpyDeviceToHost) == hipSuccess, "d2h slots");
    Require(hipMemcpy(&maxabs_bits, d_maxabs, sizeof(maxabs_bits), hipMemcpyDeviceToHost) == hipSuccess, "d2h maxabs");
    Require(hipMemcpy(got.data(), d_dst, count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h dst");

    Require(ready_val == kMagicValue, "f16 ready mismatch");
    Require(gate_cnt[0] == 0 && gate_cnt[2] == 0, "f16 gate retried or failed");
    Require(recheck_cnt[0] == 0 && recheck_cnt[3] == 0 && recheck_cnt[6] > 0 &&
                recheck_cnt[7] == recheck_cnt[6],
            "f16 recheck mismatch");
    Require(slots_out[0] == 0, "f16 check_finite flagged non-finite");
    float maxabs_val = 0.0f;
    std::memcpy(&maxabs_val, &maxabs_bits, sizeof(maxabs_val));
    Require(maxabs_val > 1000.0f, "f16 maxabs < 1000");
    for (std::uint32_t i = 0; i < count; ++i) {
      const float want = h_dst_init[i] + f16_rne(h_local[i]);
      Require(std::isfinite(got[i]), "f16 add nan");
      RequireNear(got[i], want, 1e-5f, "f16 add exact");
    }

    // Exercise scalar fallback on unaligned dst+1 and peer+2 bytes.
    const std::uint32_t sub_count = count - 1u;
    Require(hipMemcpy(d_dst + 1, h_dst_init.data(), sub_count * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp f16 unaligned dst");
    Require(hy4_add_rows_f16_peer(
                d_dst + 1, reinterpret_cast<const std::uint16_t*>(d_send) + 1,
                sub_count) == 1,
            "hy4_add_rows_f16_peer unaligned");
    Require(hipDeviceSynchronize() == hipSuccess, "sync f16 unaligned");
    std::vector<float> got_unaligned(sub_count);
    Require(hipMemcpy(got_unaligned.data(), d_dst + 1,
                      sub_count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
            "d2h f16 unaligned");
    for (std::uint32_t i = 0; i < sub_count; ++i) {
      const float want = h_dst_init[i] + f16_rne(h_local[i + 1u]);
      RequireNear(got_unaligned[i], want, 1e-5f, "f16 unaligned add exact");
    }

    // Verify NaN detection in hy4_check_finite_note(half=1).
    const std::uint16_t f16_nan = 0x7e00u;
    Require(hipMemcpy(d_send + 2u * 5u, &f16_nan, sizeof(f16_nan),
                      hipMemcpyHostToDevice) == hipSuccess,
            "inject f16 nan");
    Require(hipMemcpy(d_slots, init_slots, sizeof(init_slots),
                      hipMemcpyHostToDevice) == hipSuccess,
            "reinit slots");
    Require(hy4_check_finite_note(d_send, count, 1, d_slots, 9u, d_maxabs) == 1,
            "hy4_check_finite_note f16 nan");
    Require(hipDeviceSynchronize() == hipSuccess, "sync f16 nan");
    Require(hipMemcpy(slots_out, d_slots, sizeof(slots_out),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "d2h nan slots");
    Require(slots_out[0] == 1u && slots_out[1] == 9u && slots_out[2] == 5u,
            "f16 check_finite missed injected nan");

    (void)hipFree(d_maxabs); (void)hipFree(d_slots); (void)hipFree(d_recheck_cnt);
    (void)hipFree(d_gate_cnt); (void)hipFree(d_ready); (void)hipFree(d_arrivals);
    (void)hipFree(d_send); (void)hipFree(d_dst); (void)hipFree(d_local);
  }
}

void TestStep5bOps() {
  // 1. hy4_dense_matmul_f32_small: row4 (tokens=48) and row1 (tokens=7).
  for (std::uint32_t tokens : {48u, 7u}) {
    constexpr std::uint32_t kRows = 16;
    constexpr std::uint32_t kCols = 3072;
    std::vector<float> hw(static_cast<std::size_t>(kRows) * kCols);
    std::vector<float> hx(static_cast<std::size_t>(tokens) * kCols);
    for (std::size_t i = 0; i < hw.size(); ++i) {
      hw[i] = 0.25f * std::sin(0.019f * static_cast<float>((i % 3989) + 1));
    }
    for (std::size_t i = 0; i < hx.size(); ++i) {
      hx[i] = 0.25f * std::cos(0.013f * static_cast<float>((i % 2999) + 1));
    }
    float *dw = nullptr, *dx = nullptr, *dout = nullptr;
    Require(hipMalloc(&dw, hw.size() * sizeof(float)) == hipSuccess, "f32 w");
    Require(hipMalloc(&dx, hx.size() * sizeof(float)) == hipSuccess, "f32 x");
    Require(hipMalloc(&dout,
                      static_cast<std::size_t>(tokens) * kRows * sizeof(float)) ==
                hipSuccess,
            "f32 out");
    Require(hipMemcpy(dw, hw.data(), hw.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp f32 w");
    Require(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp f32 x");
    Require(hy4_dense_matmul_f32_small(dw, dx, dout, kRows, tokens, kCols) == 1,
            "hy4_dense_matmul_f32_small");
    Require(hipDeviceSynchronize() == hipSuccess, "sync f32 small");
    std::vector<float> got(static_cast<std::size_t>(tokens) * kRows);
    Require(hipMemcpy(got.data(), dout, got.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "d2h f32 small");
    for (std::uint32_t t = 0; t < tokens; ++t) {
      for (std::uint32_t r = 0; r < kRows; ++r) {
        double ref = 0.0;
        for (std::uint32_t c = 0; c < kCols; ++c) {
          ref += static_cast<double>(hw[static_cast<std::size_t>(r) * kCols + c]) *
                 static_cast<double>(hx[static_cast<std::size_t>(t) * kCols + c]);
        }
        RequireNear(got[static_cast<std::size_t>(t) * kRows + r],
                    static_cast<float>(ref), 1e-4f, "f32_small");
      }
    }
    (void)hipFree(dout);
    (void)hipFree(dx);
    (void)hipFree(dw);
  }

  // 2. hy4_indexer_prep_batch_multi vs per-run store+pool+sync+rope.
  {
    constexpr std::uint32_t kRuns = 6;
    const std::uint32_t run_rows[kRuns] = {8u, 5u, 1u, 7u, 3u, 6u};
    const std::uint32_t run_pos0[kRuns] = {37u, 100u, 127u, 255u, 4094u, 503u};
    constexpr std::uint32_t kHeads = 16;
    constexpr std::uint32_t kKpool = 4;
    constexpr std::uint32_t kWidth = 128;
    constexpr std::uint32_t kRot = 64;
    constexpr std::uint32_t kRing = 4096;
    constexpr std::uint32_t kMaxPoolsPerRun = 16;
    const float kTheta = 1000000.0f;
    const float kEps = 1e-6f;
    std::uint32_t total_tok = 0, max_rows = 0, max_pools = 0;
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      total_tok += run_rows[r];
      max_rows = std::max(max_rows, run_rows[r]);
    }
    std::vector<float> hiv(static_cast<std::size_t>(total_tok) * kWidth);
    std::vector<float> hig(static_cast<std::size_t>(total_tok) * kWidth);
    std::vector<float> hiq(static_cast<std::size_t>(total_tok) * kHeads * kWidth);
    std::vector<float> hape(static_cast<std::size_t>(kKpool) * kWidth);
    std::vector<float> hnorm(kWidth);
    for (std::size_t i = 0; i < hiv.size(); ++i) {
      hiv[i] = 0.4f * std::sin(0.023f * static_cast<float>((i % 1997) + 1));
      hig[i] = 0.3f * std::cos(0.017f * static_cast<float>((i % 1993) + 1));
    }
    for (std::size_t i = 0; i < hiq.size(); ++i) {
      hiq[i] = 0.5f * std::sin(0.011f * static_cast<float>((i % 3001) + 1));
    }
    for (std::size_t i = 0; i < hape.size(); ++i) {
      hape[i] = 0.1f * std::sin(0.037f * static_cast<float>(i + 1));
    }
    for (std::uint32_t i = 0; i < kWidth; ++i) {
      hnorm[i] = 0.8f + 0.01f * static_cast<float>(i % 19);
    }

    float *div = nullptr, *dig = nullptr, *diq_ref = nullptr, *diq_got = nullptr;
    float *dape = nullptr, *dnorm = nullptr;
    Hy4IdxPrepMultiMeta* dmeta = nullptr;
    Require(hipMalloc(&div, hiv.size() * sizeof(float)) == hipSuccess, "prep iv");
    Require(hipMalloc(&dig, hig.size() * sizeof(float)) == hipSuccess, "prep ig");
    Require(hipMalloc(&diq_ref, hiq.size() * sizeof(float)) == hipSuccess, "prep qref");
    Require(hipMalloc(&diq_got, hiq.size() * sizeof(float)) == hipSuccess, "prep qgot");
    Require(hipMalloc(&dape, hape.size() * sizeof(float)) == hipSuccess, "prep ape");
    Require(hipMalloc(&dnorm, hnorm.size() * sizeof(float)) == hipSuccess, "prep nw");
    Require(hipMalloc(&dmeta, sizeof(Hy4IdxPrepMultiMeta)) == hipSuccess, "prep meta");
    Require(hipMemcpy(div, hiv.data(), hiv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp iv");
    Require(hipMemcpy(dig, hig.data(), hig.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp ig");
    Require(hipMemcpy(diq_ref, hiq.data(), hiq.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp qref");
    Require(hipMemcpy(diq_got, hiq.data(), hiq.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp qgot");
    Require(hipMemcpy(dape, hape.data(), hape.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp ape");
    Require(hipMemcpy(dnorm, hnorm.data(), hnorm.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp nw");

    std::vector<float*> r_iv_ref(kRuns), r_ig_ref(kRuns), r_pool_ref(kRuns);
    std::vector<void*> r_p16_ref(kRuns);
    std::vector<float*> r_pn_ref(kRuns);
    std::vector<float*> r_iv_got(kRuns), r_ig_got(kRuns), r_pool_got(kRuns);
    std::vector<void*> r_p16_got(kRuns);
    std::vector<float*> r_pn_got(kRuns);
    Hy4IdxPrepMultiMeta hmeta{};
    std::uint32_t begin = 0;
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      const std::uint32_t rows = run_rows[r];
      const std::uint32_t pos0 = run_pos0[r];
      const std::uint32_t ring_bytes = kRing * kWidth * sizeof(float);
      Require(hipMalloc(&r_iv_ref[r], ring_bytes) == hipSuccess, "riv0");
      Require(hipMalloc(&r_ig_ref[r], ring_bytes) == hipSuccess, "rig0");
      Require(hipMalloc(&r_iv_got[r], ring_bytes) == hipSuccess, "riv1");
      Require(hipMalloc(&r_ig_got[r], ring_bytes) == hipSuccess, "rig1");
      std::vector<float> seed_iv(kRing * kWidth, 0.07f * static_cast<float>(r + 1));
      std::vector<float> seed_ig(kRing * kWidth, -0.05f * static_cast<float>(r + 1));
      Require(hipMemcpy(r_iv_ref[r], seed_iv.data(), ring_bytes, hipMemcpyHostToDevice) == hipSuccess, "siv0");
      Require(hipMemcpy(r_ig_ref[r], seed_ig.data(), ring_bytes, hipMemcpyHostToDevice) == hipSuccess, "sig0");
      Require(hipMemcpy(r_iv_got[r], seed_iv.data(), ring_bytes, hipMemcpyHostToDevice) == hipSuccess, "siv1");
      Require(hipMemcpy(r_ig_got[r], seed_ig.data(), ring_bytes, hipMemcpyHostToDevice) == hipSuccess, "sig1");
      Require(hipMalloc(&r_pool_ref[r], kMaxPoolsPerRun * kWidth * sizeof(float)) == hipSuccess, "rp0");
      Require(hipMalloc(&r_p16_ref[r], kMaxPoolsPerRun * kWidth * sizeof(__half)) == hipSuccess, "rp16_0");
      Require(hipMalloc(&r_pn_ref[r], kMaxPoolsPerRun * sizeof(float)) == hipSuccess, "rpn0");
      Require(hipMalloc(&r_pool_got[r], kMaxPoolsPerRun * kWidth * sizeof(float)) == hipSuccess, "rp1");
      Require(hipMalloc(&r_p16_got[r], kMaxPoolsPerRun * kWidth * sizeof(__half)) == hipSuccess, "rp16_1");
      Require(hipMalloc(&r_pn_got[r], kMaxPoolsPerRun * sizeof(float)) == hipSuccess, "rpn1");

      const std::uint32_t first_end = pos0 + (kKpool - 1u - pos0 % kKpool) % kKpool;
      const std::uint32_t pools =
          first_end < pos0 + rows ? (pos0 + rows - 1u - first_end) / kKpool + 1u : 0u;
      max_pools = std::max(max_pools, pools);
      Require(hy4_indexer_store_chunk(div + static_cast<std::size_t>(begin) * kWidth,
                                      dig + static_cast<std::size_t>(begin) * kWidth,
                                      r_iv_ref[r], r_ig_ref[r], rows, kWidth, pos0, kRing) == 1,
              "ref store");
      if (pools > 0) {
        Require(hy4_indexer_pool_batch(r_iv_ref[r], r_ig_ref[r], dape, dnorm,
                                       r_pool_ref[r], first_end + 1u - kKpool, pools,
                                       kKpool, kWidth, kRot, kTheta, kEps, kRing) == 1,
                "ref pool");
        Require(hy4_indexer_sync_pool_f16(r_pool_ref[r], r_p16_ref[r], r_pn_ref[r],
                                          0u, pools, kWidth) == 1,
                "ref sync f16");
      }
      Require(hy4_rope_tail_tokens(diq_ref + static_cast<std::size_t>(begin) * kHeads * kWidth,
                                   rows, kHeads, kWidth, kRot, pos0, kTheta) == 1,
              "ref rope");

      hmeta.dst_iv[r] = r_iv_got[r];
      hmeta.dst_ig[r] = r_ig_got[r];
      hmeta.pool_out[r] = r_pool_got[r];
      hmeta.pool_f16_out[r] = r_p16_got[r];
      hmeta.pool_norm_out[r] = r_pn_got[r];
      hmeta.run_begin[r] = begin;
      hmeta.run_rows[r] = rows;
      hmeta.run_pos0[r] = pos0;
      hmeta.run_first_group[r] = first_end + 1u - kKpool;
      hmeta.run_pools[r] = pools;
      begin += rows;
    }
    Require(hipMemcpy(dmeta, &hmeta, sizeof(hmeta), hipMemcpyHostToDevice) == hipSuccess, "cp pmeta");
    Require(hy4_indexer_prep_batch_multi(div, dig, diq_got, dape, dnorm, dmeta,
                                         kRuns, max_rows, max_pools, kHeads,
                                         kKpool, kWidth, kRot, kTheta, kEps, kRing) == 1,
            "prep batch multi");
    Require(hipDeviceSynchronize() == hipSuccess, "sync prep multi");

    std::vector<float> qref(hiq.size()), qgot(hiq.size());
    Require(hipMemcpy(qref.data(), diq_ref, hiq.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h qref");
    Require(hipMemcpy(qgot.data(), diq_got, hiq.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h qgot");
    for (std::size_t i = 0; i < hiq.size(); ++i) {
      RequireNear(qgot[i], qref[i], 1e-6f, "prep iq rope");
    }
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      const std::uint32_t pools = hmeta.run_pools[r];
      if (pools > 0) {
        std::vector<float> pr(pools * kWidth), pg(pools * kWidth);
        std::vector<std::uint16_t> p16r(pools * kWidth), p16g(pools * kWidth);
        std::vector<float> pnr(pools), png(pools);
        Require(hipMemcpy(pr.data(), r_pool_ref[r], pr.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h pr");
        Require(hipMemcpy(pg.data(), r_pool_got[r], pg.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h pg");
        Require(hipMemcpy(p16r.data(), r_p16_ref[r], p16r.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h p16r");
        Require(hipMemcpy(p16g.data(), r_p16_got[r], p16g.size() * sizeof(std::uint16_t), hipMemcpyDeviceToHost) == hipSuccess, "d2h p16g");
        Require(hipMemcpy(pnr.data(), r_pn_ref[r], pnr.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h pnr");
        Require(hipMemcpy(png.data(), r_pn_got[r], png.size() * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "d2h png");
        for (std::size_t i = 0; i < pr.size(); ++i) {
          RequireNear(pg[i], pr[i], 1e-6f, "prep pool");
          Require(p16g[i] == p16r[i], "prep pool f16 exact");
        }
        for (std::size_t i = 0; i < pnr.size(); ++i) {
          Require(png[i] == pnr[i], "prep pool norm exact");
        }
      }
      (void)hipFree(r_iv_ref[r]); (void)hipFree(r_ig_ref[r]);
      (void)hipFree(r_pool_ref[r]); (void)hipFree(r_p16_ref[r]); (void)hipFree(r_pn_ref[r]);
      (void)hipFree(r_iv_got[r]); (void)hipFree(r_ig_got[r]);
      (void)hipFree(r_pool_got[r]); (void)hipFree(r_p16_got[r]); (void)hipFree(r_pn_got[r]);
    }
    (void)hipFree(dmeta); (void)hipFree(dnorm); (void)hipFree(dape);
    (void)hipFree(diq_got); (void)hipFree(diq_ref); (void)hipFree(dig); (void)hipFree(div);
  }

  // 3. hy4_indexer_select_batch_f16pool (T=7, pools=12500) &
  //    hy4_indexer_select_batch_multi_f16pool (6x8=48, pools=12500, overflow=0 & overflow=1).
  {
    constexpr std::uint32_t kHeads = 16;
    constexpr std::uint32_t kWidth = 128;
    constexpr std::uint32_t kKpool = 4;
    constexpr std::uint32_t kMaxPools = 511;
    constexpr std::uint32_t kTopK = 2048;
    constexpr std::uint32_t kCellStride = 2048;
    constexpr std::uint32_t kPools = 12500;
    const float wscale = 1.0f / std::sqrt(static_cast<float>(kTopK));

    auto run_select_check = [&](std::uint32_t n_runs, std::uint32_t per_run,
                                bool force_overflow, const char* what) {
      const std::uint32_t n_tokens = n_runs * per_run;
      const std::uint32_t pool_stride = (kPools + 7u) & ~7u;
      std::vector<float> h_iq(static_cast<std::size_t>(n_tokens) * kHeads * kWidth);
      std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kHeads);
      for (std::size_t i = 0; i < h_iq.size(); ++i) {
        h_iq[i] = 0.45f * std::sin(0.017f * static_cast<float>((i % 4093) + 1));
      }
      for (std::size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = 0.6f * std::cos(0.11f * static_cast<float>((i % 97) + 1));
      }
      if (force_overflow) {
        for (std::uint32_t h = 0; h < kHeads; ++h) {
          h_w[static_cast<std::size_t>(2) * kHeads + h] = 1.0e6f;
        }
      }
      float *d_iq = nullptr, *d_w = nullptr, *d_scores = nullptr;
      std::int32_t *d_sel = nullptr, *d_ref = nullptr, *d_got = nullptr;
      std::uint32_t* d_npool = nullptr;
      Hy4IdxMultiMeta* d_meta = nullptr;
      Require(hipMalloc(&d_iq, h_iq.size() * sizeof(float)) == hipSuccess, what);
      Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, what);
      Require(hipMalloc(&d_scores, static_cast<std::size_t>(n_tokens) * pool_stride * sizeof(float)) == hipSuccess, what);
      Require(hipMalloc(&d_sel, static_cast<std::size_t>(n_tokens) * kMaxPools * sizeof(std::int32_t)) == hipSuccess, what);
      Require(hipMalloc(&d_ref, static_cast<std::size_t>(n_tokens) * kCellStride * sizeof(std::int32_t)) == hipSuccess, what);
      Require(hipMalloc(&d_got, static_cast<std::size_t>(n_tokens) * kCellStride * sizeof(std::int32_t)) == hipSuccess, what);
      Require(hipMalloc(&d_npool, n_tokens * sizeof(std::uint32_t)) == hipSuccess, what);
      Require(hipMalloc(&d_meta, sizeof(Hy4IdxMultiMeta)) == hipSuccess, what);
      Require(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, what);
      Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, what);

      Hy4IdxMultiMeta h_meta{};
      std::vector<float*> d_pools(n_runs, nullptr), d_pnorms(n_runs, nullptr);
      std::vector<void*> d_p16s(n_runs, nullptr);
      for (std::uint32_t r = 0; r < n_runs; ++r) {
        std::vector<float> hp(static_cast<std::size_t>(kPools) * kWidth);
        for (std::uint32_t p = 0; p < kPools; ++p) {
          const float boost = (p % 23 == 0) ? 1.6f : 0.25f;
          for (std::uint32_t d = 0; d < kWidth; ++d) {
            hp[static_cast<std::size_t>(p) * kWidth + d] =
                boost * std::sin(0.029f * static_cast<float>((p * 17 + d + r * 41) % 2053));
          }
        }
        Require(hipMalloc(&d_pools[r], hp.size() * sizeof(float)) == hipSuccess, what);
        Require(hipMalloc(&d_p16s[r], static_cast<std::size_t>(kPools) * kWidth * sizeof(__half)) == hipSuccess, what);
        Require(hipMalloc(&d_pnorms[r], kPools * sizeof(float)) == hipSuccess, what);
        Require(hipMemcpy(d_pools[r], hp.data(), hp.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, what);
        Require(hy4_indexer_sync_pool_f16(d_pools[r], d_p16s[r], d_pnorms[r], 0u, kPools, kWidth) == 1, what);

        const std::uint32_t begin = r * per_run;
        const std::uint32_t end = begin + per_run;
        const std::uint32_t pos0 = kPools * kKpool - per_run;
        h_meta.run_pools[r] = d_pools[r];
        h_meta.run_pools_f16[r] = d_p16s[r];
        h_meta.run_pool_norms[r] = d_pnorms[r];
        h_meta.run_begin[r] = begin;
        h_meta.run_end[r] = end;
        h_meta.run_pool_count[r] = kPools;
        for (std::uint32_t i = 0; i < per_run; ++i) {
          const std::uint32_t t = begin + i;
          const std::uint32_t pos = pos0 + i;
          h_meta.tok_run[t] = r;
          h_meta.tok_pos[t] = pos;
          h_meta.tok_n_pool[t] = std::min(kPools, (pos + 1u) / kKpool);
        }
        Require(hipMemcpy(d_npool + begin, h_meta.tok_n_pool + begin,
                          per_run * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess,
                what);
        Require(hy4_indexer_select_batch(
                    d_iq + static_cast<std::size_t>(begin) * kHeads * kWidth,
                    d_w + static_cast<std::size_t>(begin) * kHeads, d_pools[r],
                    d_npool + begin, per_run, kPools, kHeads, kWidth, wscale,
                    kMaxPools, kTopK, kKpool, pos0, kCellStride, d_scores, d_sel,
                    d_ref + static_cast<std::size_t>(begin) * kCellStride) == 1,
                what);
      }
      if (n_runs == 1u) {
        Require(hy4_indexer_select_batch_f16pool(
                    d_iq, d_w, d_pools[0], d_p16s[0], d_pnorms[0], d_npool,
                    n_tokens, kPools, kHeads, kWidth, wscale, kMaxPools, kTopK,
                    kKpool, kPools * kKpool - per_run, kCellStride, d_scores,
                    d_sel, d_got) == 1,
                what);
      } else {
        Require(hipMemcpy(d_meta, &h_meta, sizeof(h_meta), hipMemcpyHostToDevice) == hipSuccess, what);
        Require(hy4_indexer_select_batch_multi_f16pool(
                    d_iq, d_w, d_meta, n_runs, n_tokens, kPools, pool_stride,
                    kHeads, kWidth, wscale, kMaxPools, kTopK, kKpool,
                    kCellStride, d_scores, d_sel, d_got) == 1,
                what);
      }
      Require(hipDeviceSynchronize() == hipSuccess, what);
      std::vector<std::int32_t> ref(static_cast<std::size_t>(n_tokens) * kCellStride);
      std::vector<std::int32_t> got(ref.size());
      Require(hipMemcpy(ref.data(), d_ref, ref.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost) == hipSuccess, what);
      Require(hipMemcpy(got.data(), d_got, got.size() * sizeof(std::int32_t), hipMemcpyDeviceToHost) == hipSuccess, what);
      for (std::size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != ref[i]) {
          std::fprintf(stderr, "%s: cell mismatch at %zu: got=%d ref=%d\n", what, i, got[i], ref[i]);
          throw std::runtime_error(what);
        }
      }
      for (std::uint32_t r = 0; r < n_runs; ++r) {
        (void)hipFree(d_pools[r]); (void)hipFree(d_p16s[r]); (void)hipFree(d_pnorms[r]);
      }
      (void)hipFree(d_meta); (void)hipFree(d_npool); (void)hipFree(d_got);
      (void)hipFree(d_ref); (void)hipFree(d_sel); (void)hipFree(d_scores);
      (void)hipFree(d_w); (void)hipFree(d_iq);
    };

    run_select_check(1u, 7u, false, "idx_select_f16pool_T7");
    run_select_check(6u, 8u, false, "idx_select_multi_f16pool_T48");
    run_select_check(6u, 8u, true, "idx_select_multi_f16pool_overflow");
  }

  // 4. B3 (SWA H=32, T=48, win=512, ring=4607) and C3 (MLA H=16, T=7, n_sel=2048).
  {
    constexpr std::uint32_t kDk = 576;
    constexpr std::uint32_t kDv = 512;
    constexpr std::uint32_t kRuns = 6;
    constexpr std::uint32_t kTokSwa = 48;
    constexpr std::uint32_t kTokMla = 7;
    constexpr std::uint32_t kRingSwa = 4607;
    constexpr std::uint32_t kRingMla = 5000;
    constexpr std::uint32_t kWin = 512;
    constexpr std::uint32_t kSel = 2048;
    const float scale = 1.0f / std::sqrt(256.0f);

    std::vector<__half> h_q(static_cast<std::size_t>(kTokSwa) * 32u * kDk);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = __float2half(0.25f * std::sin(0.013f * static_cast<float>((i % 7919) + 1)));
    }
    std::vector<float> h_sinks(32u);
    for (std::uint32_t h = 0; h < 32u; ++h) h_sinks[h] = -0.6f + 0.03f * static_cast<float>(h);
    std::vector<std::int32_t> h_sel(static_cast<std::size_t>(kTokMla) * kSel);
    for (std::uint32_t t = 0; t < kTokMla; ++t) {
      for (std::uint32_t j = 0; j < kSel; ++j) {
        h_sel[static_cast<std::size_t>(t) * kSel + j] =
            j < 1950 ? static_cast<std::int32_t>((j * 5 + t * 17) % 4500) : -1;
      }
    }
    void *d_q = nullptr, *d_sinks = nullptr, *d_sel = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;
    Require(hipMalloc(&d_q, h_q.size() * sizeof(__half)) == hipSuccess, "b3 q");
    Require(hipMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == hipSuccess, "b3 s");
    Require(hipMalloc(&d_sel, h_sel.size() * sizeof(std::int32_t)) == hipSuccess, "c3 sel");
    Require(hipMalloc(&d_ref, static_cast<std::size_t>(kTokSwa) * 32u * kDv * sizeof(float)) == hipSuccess, "b3 ref");
    Require(hipMalloc(&d_got, static_cast<std::size_t>(kTokSwa) * 32u * kDv * sizeof(float)) == hipSuccess, "b3 got");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "cp q");
    Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp s");
    Require(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "cp sel");

    std::vector<__half*> d_keys(kRuns);
    const void* h_kptrs[kRuns];
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      std::vector<__half> hk(static_cast<std::size_t>(kRingMla) * kDk);
      for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __float2half(0.25f * std::cos(0.011f * static_cast<float>((i + r * 173) % 6997)));
      }
      Require(hipMalloc(&d_keys[r], hk.size() * sizeof(__half)) == hipSuccess, "b3 k");
      Require(hipMemcpy(d_keys[r], hk.data(), hk.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "cp k");
      h_kptrs[r] = d_keys[r];
    }
    const void** d_kptrs = nullptr;
    std::uint32_t* d_tok_st = nullptr;
    std::int32_t* d_qpos = nullptr;
    std::uint32_t h_tok_st[kTokSwa];
    std::int32_t h_qpos[kTokSwa];
    for (std::uint32_t t = 0; t < kTokSwa; ++t) {
      h_tok_st[t] = t / 8u;
      h_qpos[t] = 48000 + static_cast<std::int32_t>(t % 8u);
    }
    Require(hipMalloc(&d_kptrs, sizeof(h_kptrs)) == hipSuccess, "kptrs");
    Require(hipMalloc(&d_tok_st, sizeof(h_tok_st)) == hipSuccess, "tst");
    Require(hipMalloc(&d_qpos, sizeof(h_qpos)) == hipSuccess, "qpos");
    Require(hipMemcpy(d_kptrs, h_kptrs, sizeof(h_kptrs), hipMemcpyHostToDevice) == hipSuccess, "cp kptrs");
    Require(hipMemcpy(d_tok_st, h_tok_st, sizeof(h_tok_st), hipMemcpyHostToDevice) == hipSuccess, "cp tst");
    Require(hipMemcpy(d_qpos, h_qpos, sizeof(h_qpos), hipMemcpyHostToDevice) == hipSuccess, "cp qpos");

    auto cmp_close = [&](std::size_t count, const char* what) {
      Require(hipDeviceSynchronize() == hipSuccess, what);
      std::vector<float> ref(count), got(count);
      Require(hipMemcpy(ref.data(), d_ref, count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, what);
      Require(hipMemcpy(got.data(), d_got, count * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, what);
      float md = 0.0f;
      for (std::size_t i = 0; i < count; ++i) {
        Require(std::isfinite(ref[i]) && std::isfinite(got[i]), what);
        md = std::max(md, std::fabs(got[i] - ref[i]));
      }
      if (!(md < 1e-3f)) {
        std::fprintf(stderr, "%s: max_diff=%.6g\n", what, static_cast<double>(md));
        throw std::runtime_error(what);
      }
    };

    setenv("HY4_NO_MLA_SPLIT8", "1", 1);
    Require(hy4_mla_prefill_f16_multi(d_q, d_kptrs, d_tok_st, d_qpos, kRingSwa,
                                      0, kWin, nullptr, 0u,
                                      static_cast<const float*>(d_sinks), scale,
                                      d_ref, kTokSwa, 32u, kDk, kDv, kWin) == 1,
            "b3 ref");
    unsetenv("HY4_NO_MLA_SPLIT8");
    Require(hy4_mla_prefill_f16_multi(d_q, d_kptrs, d_tok_st, d_qpos, kRingSwa,
                                      0, kWin, nullptr, 0u,
                                      static_cast<const float*>(d_sinks), scale,
                                      d_got, kTokSwa, 32u, kDk, kDv, kWin) == 1,
            "b3 got");
    cmp_close(static_cast<std::size_t>(kTokSwa) * 32u * kDv, "mla_B3_SWA_T48");

    setenv("HY4_NO_MLA_SPLIT8", "1", 1);
    Require(hy4_mla_prefill_f16(d_q, d_keys[0], kRingMla, 0, 4800, 0u,
                                static_cast<const std::int32_t*>(d_sel), kSel,
                                static_cast<const float*>(d_sinks), scale,
                                d_ref, kTokMla, 16u, kDk, kDv) == 1,
            "c3 ref");
    unsetenv("HY4_NO_MLA_SPLIT8");
    Require(hy4_mla_prefill_f16(d_q, d_keys[0], kRingMla, 0, 4800, 0u,
                                static_cast<const std::int32_t*>(d_sel), kSel,
                                static_cast<const float*>(d_sinks), scale,
                                d_got, kTokMla, 16u, kDk, kDv) == 1,
            "c3 got");
    cmp_close(static_cast<std::size_t>(kTokMla) * 16u * kDv, "mla_C3_T7");

    for (auto* p : d_keys) (void)hipFree(p);
    (void)hipFree(d_qpos); (void)hipFree(d_tok_st); (void)hipFree(d_kptrs);
    (void)hipFree(d_got); (void)hipFree(d_ref); (void)hipFree(d_sel);
    (void)hipFree(d_sinks); (void)hipFree(d_q);
  }
}

void TestStep6Ops() {
  // 1. hy4_head_argmax: BF16 and Q8_0 across T = {1, 6, 48, 52}, both direct and TP2 stage.
  {
    constexpr std::uint32_t kRows = 2112u;  // 33 * 64
    constexpr std::uint32_t kCols = 512u;   // multiple of 256
    constexpr std::uint32_t kMaxT = 56u;
    std::vector<std::uint16_t> w_bf16(kRows * kCols);
    std::vector<float> w_bf16_f(kRows * kCols);
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    std::vector<Q8Blk> w_q8(kRows * (kCols / 32u));
    std::vector<float> w_q8_f(kRows * kCols);
    std::uint32_t seed = 98765u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) - 8388608) /
             8388608.0f;
    };
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t c = 0; c < kCols; ++c) {
        float v = 0.25f * rnd();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        w_bf16[r * kCols + c] = bf;
        const std::uint32_t bf_f = static_cast<std::uint32_t>(bf) << 16;
        std::memcpy(&w_bf16_f[r * kCols + c], &bf_f, 4);
      }
      for (std::uint32_t b = 0; b < kCols / 32u; ++b) {
        Q8Blk& blk = w_q8[r * (kCols / 32u) + b];
        const float d = 0.02f * (1.0f + std::fabs(rnd()));
        blk.d = __float2half(d);
        const float df = __half2float(blk.d);
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(std::lrintf(60.0f * rnd()));
          blk.qs[i] = static_cast<std::int8_t>(std::max(-127, std::min(127, q)));
          w_q8_f[r * kCols + b * 32u + i] = df * static_cast<float>(blk.qs[i]);
        }
      }
    }
    std::vector<float> h_x(kMaxT * kCols);
    for (std::uint32_t t = 0; t < kMaxT; ++t) {
      const std::uint32_t win_r = (t * 61u + 17u) % kRows;
      for (std::uint32_t c = 0; c < kCols; ++c) {
        // Nudge x toward win_r so the top-1 peak has a clean margin over noise.
        h_x[t * kCols + c] = 0.5f * rnd() + 0.8f * w_bf16_f[win_r * kCols + c] +
                             0.4f * w_q8_f[win_r * kCols + c];
      }
    }
    void *d_wbf = nullptr, *d_wq8 = nullptr;
    float *d_x = nullptr, *d_tp0 = nullptr, *d_tp1 = nullptr;
    std::int32_t *d_idx = nullptr, *d_pick = nullptr;
    Require(hipMalloc(&d_wbf, w_bf16.size() * sizeof(std::uint16_t)) == hipSuccess, "s6 wbf");
    Require(hipMalloc(&d_wq8, w_q8.size() * sizeof(Q8Blk)) == hipSuccess, "s6 wq8");
    Require(hipMalloc(&d_x, h_x.size() * sizeof(float)) == hipSuccess, "s6 x");
    Require(hipMalloc(&d_idx, kMaxT * sizeof(std::int32_t)) == hipSuccess, "s6 idx");
    Require(hipMalloc(&d_pick, kMaxT * sizeof(std::int32_t)) == hipSuccess, "s6 pick");
    Require(hipMalloc(&d_tp0, 4 * kMaxT * sizeof(float)) == hipSuccess, "s6 tp0");
    Require(hipMalloc(&d_tp1, 4 * kMaxT * sizeof(float)) == hipSuccess, "s6 tp1");
    Require(hipMemcpy(d_wbf, w_bf16.data(), w_bf16.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "cp wbf");
    Require(hipMemcpy(d_wq8, w_q8.data(), w_q8.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "cp wq8");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "cp s6 x");

    for (int wtype : {30, 8}) {
      const void* dw = (wtype == 30) ? d_wbf : d_wq8;
      const auto& wf = (wtype == 30) ? w_bf16_f : w_q8_f;
      for (std::uint32_t nt : {1u, 6u, 48u, 52u}) {
        Require(hy4_head_argmax(wtype, dw, d_x, kRows, nt, kCols, d_idx, nullptr, 0u, nullptr) == 0,
                "s6 head direct");
        std::vector<std::int32_t> got(nt);
        Require(hipMemcpy(got.data(), d_idx, nt * sizeof(std::int32_t), hipMemcpyDeviceToHost) == hipSuccess,
                "s6 d2h idx");
        for (std::uint32_t t = 0; t < nt; ++t) {
          float best = -1e30f;
          std::int32_t bi = 0;
          for (std::uint32_t r = 0; r < kRows; ++r) {
            float s = 0.0f;
            for (std::uint32_t c = 0; c < kCols; ++c) {
              s += wf[r * kCols + c] * __half2float(__float2half(h_x[t * kCols + c]));
            }
            if (s > best) {
              best = s;
              bi = static_cast<std::int32_t>(r);
            }
          }
          Require(got[t] == bi, "s6 head argmax mismatch");
        }
        // TP2 split simulation: rank 0 [0..kRows/2), rank 1 [kRows/2..kRows)
        const std::uint32_t half_r = kRows / 2u;
        const std::size_t row_b = (wtype == 30) ? (kCols * 2u) : ((kCols / 32u) * 34u);
        Require(hy4_head_argmax(wtype, dw, d_x, half_r, nt, kCols, nullptr, d_tp0, 0u, nullptr) == 0,
                "s6 tp r0");
        Require(hy4_head_argmax(wtype, static_cast<const char*>(dw) + half_r * row_b,
                                d_x, half_r, nt, kCols, nullptr, d_tp1, 1u, nullptr) == 0,
                "s6 tp r1");
        Require(hy4_add_rows(d_tp0, d_tp1, 4u * nt) != 0, "s6 tp sum");
        Require(hy4_argmax_pick_tp2(d_tp0, nt, half_r, d_pick) != 0, "s6 tp pick");
        std::vector<std::int32_t> got_tp(nt);
        Require(hipMemcpy(got_tp.data(), d_pick, nt * sizeof(std::int32_t), hipMemcpyDeviceToHost) == hipSuccess,
                "s6 d2h tp");
        for (std::uint32_t t = 0; t < nt; ++t) {
          Require(got_tp[t] == got[t], "s6 head tp2 mismatch");
        }
      }
    }
    (void)hipFree(d_tp1); (void)hipFree(d_tp0); (void)hipFree(d_pick);
    (void)hipFree(d_idx); (void)hipFree(d_x); (void)hipFree(d_wq8); (void)hipFree(d_wbf);
  }

  // 2. hy4_dfly_kv_store_f16 & hy4_dfly_mla_f16 vs reference gather + cells MLA.
  {
    constexpr std::uint32_t kNs = 3u, kBlk = 8u, kN = kNs * kBlk;
    constexpr std::uint32_t kDk = 576u, kDv = 512u, kRot = 64u, kRing = 512u;
    constexpr std::uint32_t kHeads = 16u, kSel = 300u;
    const float theta = 10000.0f, eps = 1e-6f;
    const float scale = 1.0f / std::sqrt(256.0f);
    std::uint32_t seed = 24680u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return 0.2f * (static_cast<float>(seed & 0xffffu) / 32768.0f - 1.0f);
    };

    std::vector<float> h_kva(kN * kDk), h_knorm(kDv), h_sinks(kHeads), h_qf(kN * kHeads * kDk);
    std::vector<__half> h_qh(kN * kHeads * kDk);
    std::vector<std::uint32_t> h_rpos(kN);
    for (auto& v : h_kva) v = rnd();
    for (auto& v : h_knorm) v = 0.8f + 0.4f * std::fabs(rnd());
    for (auto& v : h_sinks) v = rnd();
    for (std::size_t i = 0; i < h_qf.size(); ++i) {
      h_qh[i] = __float2half(rnd());
      h_qf[i] = __half2float(h_qh[i]);
    }
    for (std::uint32_t s = 0; s < kNs; ++s) {
      for (std::uint32_t b = 0; b < kBlk; ++b) h_rpos[s * kBlk + b] = 400u + s * 20u + b;
    }

    float *d_kva = nullptr, *d_kva_ref = nullptr, *d_knorm = nullptr, *d_sinks = nullptr;
    float *d_qf = nullptr, *d_out = nullptr, *d_ref = nullptr, *d_scores = nullptr;
    __half *d_qh = nullptr, *d_bkv = nullptr, *d_bkv_ref = nullptr, *d_keys_pack = nullptr;
    std::uint32_t* d_rpos = nullptr;
    std::int32_t* d_cells = nullptr;
    __half* d_kv_state[kNs] = {};
    std::int32_t* d_sel_state[kNs] = {};

    Require(hipMalloc(&d_kva, h_kva.size() * 4) == hipSuccess, "s6 kva");
    Require(hipMalloc(&d_kva_ref, h_kva.size() * 4) == hipSuccess, "s6 kvar");
    Require(hipMalloc(&d_knorm, h_knorm.size() * 4) == hipSuccess, "s6 knorm");
    Require(hipMalloc(&d_sinks, h_sinks.size() * 4) == hipSuccess, "s6 sinks");
    Require(hipMalloc(&d_qf, h_qf.size() * 4) == hipSuccess, "s6 qf");
    Require(hipMalloc(&d_qh, h_qh.size() * 2) == hipSuccess, "s6 qh");
    Require(hipMalloc(&d_bkv, kN * kDk * 2) == hipSuccess, "s6 bkv");
    Require(hipMalloc(&d_bkv_ref, kN * kDk * 2) == hipSuccess, "s6 bkvr");
    Require(hipMalloc(&d_rpos, kN * 4) == hipSuccess, "s6 rpos");
    Require(hipMalloc(&d_out, kN * kHeads * kDv * 4) == hipSuccess, "s6 out");
    Require(hipMalloc(&d_ref, kN * kHeads * kDv * 4) == hipSuccess, "s6 ref");
    Require(hipMalloc(&d_keys_pack, (kSel + kBlk) * kDk * 2) == hipSuccess, "s6 kpack");
    Require(hipMalloc(&d_cells, kBlk * (kSel + kBlk) * 4) == hipSuccess, "s6 cells");
    Require(hipMalloc(&d_scores, kBlk * kHeads * (kSel + kBlk) * 4) == hipSuccess, "s6 sc");

    Require(hipMemcpy(d_kva, h_kva.data(), h_kva.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp kva");
    Require(hipMemcpy(d_kva_ref, h_kva.data(), h_kva.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp kvar");
    Require(hipMemcpy(d_knorm, h_knorm.data(), h_knorm.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp kn");
    Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp snk");
    Require(hipMemcpy(d_qf, h_qf.data(), h_qf.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp qf");
    Require(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "cp qh");
    Require(hipMemcpy(d_rpos, h_rpos.data(), kN * 4, hipMemcpyHostToDevice) == hipSuccess, "cp rpos");

    Require(hy4_dfly_kv_store_f16(d_kva, d_knorm, d_rpos, d_bkv, kN, kDk, kDv,
                                  kRot, theta, eps) == 1,
            "s6 dfly kv store");
    Require(hy4_rms_norm_strided(d_kva_ref, d_knorm, d_kva_ref, kN, kDv, kDk, eps) == 1,
            "s6 ref kv norm");
    for (std::uint32_t s = 0; s < kNs; ++s) {
      Require(hy4_rope_tail_tokens(d_kva_ref + s * kBlk * kDk, kBlk, 1u, kDk,
                                   kRot, h_rpos[s * kBlk], theta) == 1,
              "s6 ref kv rope");
    }
    Require(hy4_f32_to_f16_flat(d_kva_ref, d_bkv_ref, kN * kDk) == 1, "s6 ref kv f16");
    std::vector<__half> got_bkv(kN * kDk), ref_bkv(kN * kDk);
    Require(hipMemcpy(got_bkv.data(), d_bkv, got_bkv.size() * 2, hipMemcpyDeviceToHost) == hipSuccess, "d2h bkv");
    Require(hipMemcpy(ref_bkv.data(), d_bkv_ref, ref_bkv.size() * 2, hipMemcpyDeviceToHost) == hipSuccess, "d2h bkvr");
    for (std::size_t i = 0; i < got_bkv.size(); ++i) {
      Require(std::fabs(__half2float(got_bkv[i]) - __half2float(ref_bkv[i])) < 1e-3f,
              "s6 dfly kv store mismatch");
    }

    Hy4DflyMlaMeta meta{};
    for (std::uint32_t s = 0; s < kNs; ++s) {
      std::vector<__half> h_kv(kRing * kDk);
      for (auto& v : h_kv) v = __float2half(rnd());
      Require(hipMalloc(&d_kv_state[s], h_kv.size() * 2) == hipSuccess, "s6 kvst");
      Require(hipMemcpy(d_kv_state[s], h_kv.data(), h_kv.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "cp kvst");
      std::vector<std::int32_t> h_sel(kSel);
      for (std::uint32_t j = 0; j < kSel; ++j) {
        h_sel[j] = (j + 5u >= kSel) ? -1 : static_cast<std::int32_t>((j * 7u + s * 13u) % kRing);
      }
      Require(hipMalloc(&d_sel_state[s], kSel * 4) == hipSuccess, "s6 selst");
      Require(hipMemcpy(d_sel_state[s], h_sel.data(), kSel * 4, hipMemcpyHostToDevice) == hipSuccess, "cp selst");

      const bool has_sel = (s != 1u);
      const std::uint32_t n_sel = has_sel ? kSel : 200u;
      const std::uint32_t stride = n_sel + kBlk;
      meta.kv_by_session[s] = d_kv_state[s];
      meta.sel_by_session[s] = has_sel ? d_sel_state[s] : nullptr;
      meta.n_sel[s] = n_sel;

      Require(hy4_dfly_cells(meta.sel_by_session[s], n_sel, kBlk, d_cells, stride) == 1, "s6 ref cells");
      if (has_sel) {
        Require(hy4_dfly_gather_half(d_kv_state[s], d_sel_state[s], n_sel, kDk, kRing, d_keys_pack) == 1,
                "s6 ref gather");
      } else {
        Require(hipMemcpy(d_keys_pack, d_kv_state[s], n_sel * kDk * 2, hipMemcpyDeviceToDevice) == hipSuccess,
                "s6 ref cp kv");
      }
      Require(hipMemcpy(d_keys_pack + n_sel * kDk, d_bkv + s * kBlk * kDk, kBlk * kDk * 2,
                        hipMemcpyDeviceToDevice) == hipSuccess,
              "s6 ref cp bkv");
      Require(hy4_mla_attention_cells_f16_buf(
                  d_qf + s * kBlk * kHeads * kDk, d_keys_pack, d_sinks, kBlk,
                  stride, d_cells, kHeads, kDk, kDv, scale,
                  d_ref + s * kBlk * kHeads * kDv, d_scores) == 1,
              "s6 ref mla");
    }
    Require(hy4_dfly_mla_f16(d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks,
                             scale, d_out, kHeads, kDk, kDv) == 1,
            "s6 dfly mla");
    std::vector<float> got_mla(kN * kHeads * kDv), ref_mla(kN * kHeads * kDv);
    Require(hipMemcpy(got_mla.data(), d_out, got_mla.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h mla");
    Require(hipMemcpy(ref_mla.data(), d_ref, ref_mla.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h mlar");
    float max_err = 0.0f;
    for (std::size_t i = 0; i < got_mla.size(); ++i) {
      Require(std::isfinite(got_mla[i]), "s6 mla nan");
      max_err = std::fmax(max_err, std::fabs(got_mla[i] - ref_mla[i]));
    }
    Require(max_err < 3e-3f, "s6 dfly mla max_err");

    for (std::uint32_t s = 0; s < kNs; ++s) {
      (void)hipFree(d_kv_state[s]);
      (void)hipFree(d_sel_state[s]);
    }
    (void)hipFree(d_scores); (void)hipFree(d_cells); (void)hipFree(d_keys_pack);
    (void)hipFree(d_ref); (void)hipFree(d_out); (void)hipFree(d_rpos);
    (void)hipFree(d_bkv_ref); (void)hipFree(d_bkv); (void)hipFree(d_qh);
    (void)hipFree(d_qf); (void)hipFree(d_sinks); (void)hipFree(d_knorm);
    (void)hipFree(d_kva_ref); (void)hipFree(d_kva);
  }

  // 3. hy4_dfly_slot_prep_batch parity (na=1 dev_prev_token & na=4 meta).
  {
    constexpr std::uint32_t kNs = 6u, kBlk = 8u, kHid = 512u, kVocab = 64u;
    std::vector<float> h_xn(kNs * kBlk * kHid), h_emb(kVocab * kHid), h_hn(kHid), h_en(kHid);
    for (std::size_t i = 0; i < h_xn.size(); ++i) h_xn[i] = 0.01f * static_cast<float>((i % 37) - 18);
    for (std::size_t i = 0; i < h_emb.size(); ++i) h_emb[i] = 0.02f * static_cast<float>((i % 29) - 14);
    for (std::uint32_t i = 0; i < kHid; ++i) {
      h_hn[i] = 0.9f + 0.001f * static_cast<float>(i % 17);
      h_en[i] = 1.1f - 0.001f * static_cast<float>(i % 13);
    }
    float *d_xn = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_en = nullptr;
    float *d_hs = nullptr, *d_cat = nullptr, *d_cat_ref = nullptr, *d_tmp = nullptr;
    std::int32_t* d_prev = nullptr;
    Require(hipMalloc(&d_xn, h_xn.size() * 4) == hipSuccess, "s6 sp xn");
    Require(hipMalloc(&d_emb, h_emb.size() * 4) == hipSuccess, "s6 sp emb");
    Require(hipMalloc(&d_hn, kHid * 4) == hipSuccess, "s6 sp hn");
    Require(hipMalloc(&d_en, kHid * 4) == hipSuccess, "s6 sp en");
    Require(hipMalloc(&d_hs, 4 * kHid * 4) == hipSuccess, "s6 sp hs");
    Require(hipMalloc(&d_cat, 4 * 2 * kHid * 4) == hipSuccess, "s6 sp cat");
    Require(hipMalloc(&d_cat_ref, 4 * 2 * kHid * 4) == hipSuccess, "s6 sp catr");
    Require(hipMalloc(&d_tmp, 4 * kHid * 4) == hipSuccess, "s6 sp tmp");
    Require(hipMalloc(&d_prev, 4 * sizeof(std::int32_t)) == hipSuccess, "s6 sp prev");
    Require(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp sp xn");
    Require(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "cp sp emb");
    Require(hipMemcpy(d_hn, h_hn.data(), kHid * 4, hipMemcpyHostToDevice) == hipSuccess, "cp sp hn");
    Require(hipMemcpy(d_en, h_en.data(), kHid * 4, hipMemcpyHostToDevice) == hipSuccess, "cp sp en");

    Hy4DflySlotMeta sm{};
    sm.active[0] = 0u; sm.active[1] = 2u; sm.active[2] = 3u; sm.active[3] = 5u;
    sm.prev_tokens[0] = 7; sm.prev_tokens[1] = 19; sm.prev_tokens[2] = 42; sm.prev_tokens[3] = 61;
    Require(hy4_dfly_slot_prep_batch(d_xn, d_emb, 0u, kVocab, d_hn, d_en,
                                     nullptr, &sm, 4u, kBlk, 3u, kHid, 1e-6f,
                                     d_hs, d_cat) == 1,
            "s6 slot prep batch");
    Require(hipMemcpy(d_prev, sm.prev_tokens, 4 * 4, hipMemcpyHostToDevice) == hipSuccess, "cp sp prev");
    Require(hy4_embedding_batch(d_emb, 0u, d_prev, 4u, kVocab, kHid, 1u, d_tmp) == 1, "s6 sp ref emb");
    for (std::uint32_t j = 0; j < 4u; ++j) {
      Require(hipMemcpy(d_cat_ref + j * 2 * kHid, d_xn + (sm.active[j] * kBlk + 3u) * kHid,
                        kHid * 4, hipMemcpyDeviceToDevice) == hipSuccess, "sp ref hs");
      Require(hipMemcpy(d_cat_ref + j * 2 * kHid + kHid, d_tmp + j * kHid,
                        kHid * 4, hipMemcpyDeviceToDevice) == hipSuccess, "sp ref em");
    }
    Require(hy4_rms_norm_strided(d_cat_ref, d_hn, d_cat_ref, 4u, kHid, 2 * kHid, 1e-6f) == 1, "sp ref hn");
    Require(hy4_rms_norm_strided(d_cat_ref + kHid, d_en, d_cat_ref + kHid, 4u, kHid, 2 * kHid, 1e-6f) == 1, "sp ref en");

    std::vector<float> got_c(4 * 2 * kHid), ref_c(4 * 2 * kHid), got_hs(4 * kHid);
    Require(hipMemcpy(got_c.data(), d_cat, got_c.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h cat");
    Require(hipMemcpy(ref_c.data(), d_cat_ref, ref_c.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h catr");
    Require(hipMemcpy(got_hs.data(), d_hs, got_hs.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h hs");
    for (std::size_t i = 0; i < got_c.size(); ++i) {
      Require(std::fabs(got_c[i] - ref_c[i]) < 1e-5f, "s6 slot prep cat mismatch");
    }
    for (std::uint32_t j = 0; j < 4u; ++j) {
      for (std::uint32_t i = 0; i < kHid; ++i) {
        Require(got_hs[j * kHid + i] == h_xn[(sm.active[j] * kBlk + 3u) * kHid + i],
                "s6 slot prep hs mismatch");
      }
    }
    (void)hipFree(d_prev); (void)hipFree(d_tmp); (void)hipFree(d_cat_ref);
    (void)hipFree(d_cat); (void)hipFree(d_hs); (void)hipFree(d_en);
    (void)hipFree(d_hn); (void)hipFree(d_emb); (void)hipFree(d_xn);
  }
}

void TestStep7PrefillOps() {
  // 1. Warp-512 router top-k bit-exact parity across T = {1, 48, 300} with ties.
  for (std::uint32_t T : {1u, 48u, 300u}) {
    constexpr std::uint32_t kE = 512u, kK = 16u;
    std::vector<float> h_logits(static_cast<std::size_t>(T) * kE);
    std::vector<float> h_bias(kE);
    for (std::uint32_t e = 0; e < kE; ++e) {
      h_bias[e] = 0.01f * static_cast<float>((e % 17) - 8);
    }
    for (std::uint32_t t = 0; t < T; ++t) {
      for (std::uint32_t e = 0; e < kE; ++e) {
        // Intentional periodic collisions to verify exact lowest-index tie-break.
        h_logits[static_cast<std::size_t>(t) * kE + e] =
            0.25f * static_cast<float>((t * 7u + (e % 64u)) % 23u) - 2.5f -
            h_bias[e];
      }
    }
    float *d_logits = nullptr, *d_bias = nullptr, *d_w_ref = nullptr,
          *d_w_got = nullptr;
    std::int32_t *d_sel_ref = nullptr, *d_sel_got = nullptr;
    Require(hipMalloc(&d_logits, h_logits.size() * 4) == hipSuccess, "s7 r log");
    Require(hipMalloc(&d_bias, h_bias.size() * 4) == hipSuccess, "s7 r bias");
    Require(hipMalloc(&d_w_ref, T * kK * 4) == hipSuccess, "s7 r wref");
    Require(hipMalloc(&d_w_got, T * kK * 4) == hipSuccess, "s7 r wgot");
    Require(hipMalloc(&d_sel_ref, T * kK * 4) == hipSuccess, "s7 r sref");
    Require(hipMalloc(&d_sel_got, T * kK * 4) == hipSuccess, "s7 r sgot");
    Require(hipMemcpy(d_logits, h_logits.data(), h_logits.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp log");
    Require(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp bias");
    setenv("HY4_NO_FAST_ROUTER", "1", 1);
    Require(hy4_router_topk(d_logits, d_bias, T, kE, kK, 2.5f, d_sel_ref,
                            d_w_ref) == 1,
            "s7 router ref");
    unsetenv("HY4_NO_FAST_ROUTER");
    Require(hy4_router_topk(d_logits, d_bias, T, kE, kK, 2.5f, d_sel_got,
                            d_w_got) == 1,
            "s7 router warp");
    std::vector<std::int32_t> sref(T * kK), sgot(T * kK);
    std::vector<float> wref(T * kK), wgot(T * kK);
    Require(hipMemcpy(sref.data(), d_sel_ref, sref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 sref d2h");
    Require(hipMemcpy(sgot.data(), d_sel_got, sgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 sgot d2h");
    Require(hipMemcpy(wref.data(), d_w_ref, wref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 wref d2h");
    Require(hipMemcpy(wgot.data(), d_w_got, wgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 wgot d2h");
    for (std::size_t i = 0; i < sref.size(); ++i) {
      Require(sref[i] == sgot[i], "s7 router selected bit-exact");
      Require(std::memcmp(&wref[i], &wgot[i], sizeof(float)) == 0,
              "s7 router weights bit-exact");
    }
    (void)hipFree(d_sel_got);
    (void)hipFree(d_sel_ref);
    (void)hipFree(d_w_got);
    (void)hipFree(d_w_ref);
    (void)hipFree(d_bias);
    (void)hipFree(d_logits);
  }

  // 2. Wide absorb_q_packed_pos0_f16 and wv_b_f16 at T = 150 (> 64, non-mult of 64).
  {
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    constexpr std::uint32_t kT = 150u, kH = 4u, kNope = 128u, kRot = 64u,
                            kKv = 512u, kVh = 256u;
    constexpr std::uint32_t kQDim = kNope + kRot;
    std::vector<float> h_q(static_cast<std::size_t>(kT) * kH * kQDim);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = 0.05f * std::sin(0.019f * static_cast<float>((i % 997) + 1));
    }
    std::vector<Q8Blk> h_wkb(static_cast<std::size_t>(kH) * kKv * (kNope / 32u));
    for (std::size_t i = 0; i < h_wkb.size(); ++i) {
      h_wkb[i].d = __float2half(0.005f * static_cast<float>(1 + (i % 4)));
      for (int j = 0; j < 32; ++j) {
        h_wkb[i].qs[j] = static_cast<std::int8_t>(((i * 13 + j * 7) % 41) - 20);
      }
    }
    float *d_q = nullptr, *d_nope = nullptr, *d_pe = nullptr, *d_abs_ref = nullptr,
          *d_abs_got_f = nullptr;
    void *d_wkb = nullptr, *d_abs_got_h = nullptr;
    Require(hipMalloc(&d_q, h_q.size() * 4) == hipSuccess, "s7 q");
    Require(hipMalloc(&d_nope, static_cast<std::size_t>(kT) * kH * kNope * 4) ==
                hipSuccess,
            "s7 nope");
    Require(hipMalloc(&d_pe, static_cast<std::size_t>(kT) * kH * kRot * 4) ==
                hipSuccess,
            "s7 pe");
    Require(hipMalloc(&d_abs_ref,
                      static_cast<std::size_t>(kT) * kH * (kKv + kRot) * 4) ==
                hipSuccess,
            "s7 abs ref");
    Require(hipMalloc(&d_abs_got_f,
                      static_cast<std::size_t>(kT) * kH * (kKv + kRot) * 4) ==
                hipSuccess,
            "s7 abs gotf");
    Require(hipMalloc(&d_abs_got_h,
                      static_cast<std::size_t>(kT) * kH * (kKv + kRot) * 2) ==
                hipSuccess,
            "s7 abs goth");
    Require(hipMalloc(&d_wkb, h_wkb.size() * sizeof(Q8Blk)) == hipSuccess,
            "s7 wkb");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7 cp q");
    Require(hipMemcpy(d_wkb, h_wkb.data(), h_wkb.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp wkb");

    Require(hy4_f16_absorb_q_packed_pos0_f16(
                d_q, d_wkb, kT, kH, kNope, kKv, kRot, 1234u, 10000.0f,
                d_abs_got_h, nullptr) == 0,
            "s7 absorb pos0");
    Require(hy4_half_to_float(
                d_abs_got_h, d_abs_got_f,
                static_cast<std::uint64_t>(kT) * kH * (kKv + kRot)) == 1,
            "s7 abs h2f");
    Require(hy4_split_q(d_q, d_nope, d_pe, kT, kH, kQDim, kNope, kRot) == 1,
            "s7 split q");
    Require(hy4_rope_pairs(d_pe, kT, kH, kRot, 1234u, 10000.0f) == 1,
            "s7 rope q");
    Require(hy4_absorb_q(d_nope, d_pe, d_wkb, kT, kH, kNope, kKv, kRot,
                         d_abs_ref) == 1,
            "s7 absorb ref");
    std::vector<float> aref(static_cast<std::size_t>(kT) * kH * (kKv + kRot)),
        agot(aref.size());
    Require(hipMemcpy(aref.data(), d_abs_ref, aref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 aref d2h");
    Require(hipMemcpy(agot.data(), d_abs_got_f, agot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 agot d2h");
    for (std::size_t i = 0; i < aref.size(); ++i) {
      RequireNear(agot[i], aref[i], 1.5e-2f, "s7 absorb pos0 parity");
    }

    // wv_b_f16 parity at T = 150
    std::vector<float> h_attn(static_cast<std::size_t>(kT) * kH * kKv);
    for (std::size_t i = 0; i < h_attn.size(); ++i) {
      h_attn[i] = 0.04f * std::cos(0.013f * static_cast<float>((i % 1013) + 1));
    }
    std::vector<Q8Blk> h_wvb(static_cast<std::size_t>(kH) * kVh * (kKv / 32u));
    for (std::size_t i = 0; i < h_wvb.size(); ++i) {
      h_wvb[i].d = __float2half(0.004f * static_cast<float>(1 + (i % 5)));
      for (int j = 0; j < 32; ++j) {
        h_wvb[i].qs[j] = static_cast<std::int8_t>(((i * 11 + j * 5) % 37) - 18);
      }
    }
    float *d_attn = nullptr, *d_wv_ref = nullptr, *d_wv_got_f = nullptr;
    void *d_wvb = nullptr, *d_wv_got_h = nullptr;
    Require(hipMalloc(&d_attn, h_attn.size() * 4) == hipSuccess, "s7 attn");
    Require(hipMalloc(&d_wvb, h_wvb.size() * sizeof(Q8Blk)) == hipSuccess,
            "s7 wvb");
    Require(hipMalloc(&d_wv_ref, static_cast<std::size_t>(kT) * kH * kVh * 4) ==
                hipSuccess,
            "s7 wv ref");
    Require(hipMalloc(&d_wv_got_f,
                      static_cast<std::size_t>(kT) * kH * kVh * 4) ==
                hipSuccess,
            "s7 wv gotf");
    Require(hipMalloc(&d_wv_got_h,
                      static_cast<std::size_t>(kT) * kH * kVh * 2) ==
                hipSuccess,
            "s7 wv goth");
    Require(hipMemcpy(d_attn, h_attn.data(), h_attn.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp attn");
    Require(hipMemcpy(d_wvb, h_wvb.data(), h_wvb.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp wvb");
    Require(hy4_f16_wv_b_f16(d_attn, d_wvb, kT, kH, kKv, kVh, d_wv_got_h,
                             nullptr) == 0,
            "s7 wv_b_f16");
    Require(hy4_half_to_float(d_wv_got_h, d_wv_got_f,
                              static_cast<std::uint64_t>(kT) * kH * kVh) == 1,
            "s7 wv h2f");
    Require(hy4_apply_wv(d_attn, d_wvb, kT, kH, kKv, kVh, d_wv_ref) == 1,
            "s7 wv ref");
    std::vector<float> vref(static_cast<std::size_t>(kT) * kH * kVh),
        vgot(vref.size());
    Require(hipMemcpy(vref.data(), d_wv_ref, vref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 vref d2h");
    Require(hipMemcpy(vgot.data(), d_wv_got_f, vgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 vgot d2h");
    for (std::size_t i = 0; i < vref.size(); ++i) {
      RequireNear(vgot[i], vref[i], 2e-2f, "s7 wv_b_f16 parity");
    }

    (void)hipFree(d_wv_got_h);
    (void)hipFree(d_wv_got_f);
    (void)hipFree(d_wv_ref);
    (void)hipFree(d_wvb);
    (void)hipFree(d_attn);
    (void)hipFree(d_wkb);
    (void)hipFree(d_abs_got_h);
    (void)hipFree(d_abs_got_f);
    (void)hipFree(d_abs_ref);
    (void)hipFree(d_pe);
    (void)hipFree(d_nope);
    (void)hipFree(d_q);
  }

  // 3. SwaPrefillBlockKernel parity (T = 150, H = 32, window = 64, ring = 128).
  {
    constexpr std::uint32_t kT = 150u, kH = 32u, kDk = 576u, kDv = 512u,
                            kRing = 128u, kWin = 64u;
    std::vector<__half> h_q(static_cast<std::size_t>(kT) * kH * kDk);
    std::vector<__half> h_kv(static_cast<std::size_t>(kRing) * kDk);
    std::vector<float> h_sinks(kH);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = __float2half(0.08f * std::sin(0.023f * static_cast<float>((i % 887) + 1)));
    }
    for (std::size_t i = 0; i < h_kv.size(); ++i) {
      h_kv[i] = __float2half(0.08f * std::cos(0.017f * static_cast<float>((i % 653) + 1)));
    }
    for (std::uint32_t h = 0; h < kH; ++h) h_sinks[h] = -1.5f + 0.05f * h;

    void *d_q = nullptr, *d_kv = nullptr;
    float *d_sinks = nullptr, *d_ref = nullptr, *d_got = nullptr;
    Require(hipMalloc(&d_q, h_q.size() * 2) == hipSuccess, "s7 swa q");
    Require(hipMalloc(&d_kv, h_kv.size() * 2) == hipSuccess, "s7 swa kv");
    Require(hipMalloc(&d_sinks, kH * 4) == hipSuccess, "s7 swa sinks");
    Require(hipMalloc(&d_ref, static_cast<std::size_t>(kT) * kH * kDv * 4) ==
                hipSuccess,
            "s7 swa ref");
    Require(hipMalloc(&d_got, static_cast<std::size_t>(kT) * kH * kDv * 4) ==
                hipSuccess,
            "s7 swa got");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7 cp swa q");
    Require(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s7 cp swa kv");
    Require(hipMemcpy(d_sinks, h_sinks.data(), kH * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7 cp swa sinks");

    const float scale = 1.0f / std::sqrt(192.0f);
    setenv("HY4_NO_FLASH_SWA", "1", 1);
    Require(hy4_mla_prefill_f16(d_q, d_kv, kRing, 90, 100, kWin, nullptr, 0,
                                d_sinks, scale, d_ref, kT, kH, kDk, kDv) == 1,
            "s7 swa ref");
    unsetenv("HY4_NO_FLASH_SWA");
    Require(hy4_mla_prefill_f16(d_q, d_kv, kRing, 90, 100, kWin, nullptr, 0,
                                d_sinks, scale, d_got, kT, kH, kDk, kDv) == 1,
            "s7 swa flash");
    std::vector<float> ref(static_cast<std::size_t>(kT) * kH * kDv),
        got(ref.size());
    Require(hipMemcpy(ref.data(), d_ref, ref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 swa ref d2h");
    Require(hipMemcpy(got.data(), d_got, got.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 swa got d2h");
    for (std::size_t i = 0; i < ref.size(); ++i) {
      RequireNear(got[i], ref[i], 2e-3f, "s7 flash swa parity");
    }
    (void)hipFree(d_got);
    (void)hipFree(d_ref);
    (void)hipFree(d_sinks);
    (void)hipFree(d_kv);
    (void)hipFree(d_q);
  }

  // 4. routed_f16_wide_kernel (kWideSlots=192 with >128-slot bucket) +
  //    FP16 down + hy4_moe_weighted_sum_f16 parity.
  {
    struct Q4KBlk {
      __half d;
      __half dmin;
      std::uint8_t scales[12];
      std::uint8_t qs[128];
    };
    constexpr std::uint32_t kT = 100u, kUsed = 2u, kE = 4u, kLat = 256u,
                            kFf = 256u;
    constexpr std::uint32_t kSlots = kT * kUsed;  // 200 slots; expert 0 gets 155!
    std::vector<std::int32_t> h_ids(kSlots);
    std::vector<float> h_rw(kSlots);
    std::uint32_t h_counts[kE] = {};
    for (std::uint32_t s = 0; s < kSlots; ++s) {
      const std::int32_t e = (s < 155u) ? 0 : static_cast<std::int32_t>(1 + (s % 3));
      h_ids[s] = e;
      ++h_counts[e];
      h_rw[s] = (s % 2 == 0) ? 0.65f : 0.35f;
    }
    std::vector<std::int32_t> h_rows(kSlots), h_bounds(kE + 1);
    std::vector<std::int32_t> h_tiles128(16);
    const std::uint32_t n_tiles128 = hy4_f16_routed_plan(
        h_ids.data(), kSlots, kE, h_rows.data(), h_bounds.data(),
        h_tiles128.data());

    auto make_q4k = [](std::uint32_t elems, std::uint32_t seed) {
      std::vector<Q4KBlk> v(elems / 256u);
      for (std::size_t i = 0; i < v.size(); ++i) {
        v[i].d = __float2half(0.01f);
        v[i].dmin = __float2half(0.002f);
        for (int j = 0; j < 12; ++j) v[i].scales[j] = 3u + ((i + j + seed) % 5u);
        for (int j = 0; j < 128; ++j) {
          const std::uint8_t lo = (i * 7 + j + seed) & 0xfu;
          const std::uint8_t hi = (i * 11 + j * 3 + seed) & 0xfu;
          v[i].qs[j] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
      }
      return v;
    };
    auto h_wg = make_q4k(kE * kFf * kLat, 1u);
    auto h_wu = make_q4k(kE * kFf * kLat, 2u);
    auto h_wd = make_q4k(kE * kLat * kFf, 3u);
    std::vector<__half> h_x(static_cast<std::size_t>(kT) * kLat);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = __float2half(0.1f * std::sin(0.03f * static_cast<float>(i + 1)));
    }

    void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_x = nullptr,
         *d_mid_ref = nullptr, *d_mid_got = nullptr, *d_dn_f16 = nullptr;
    float *d_dn_ref = nullptr, *d_rw = nullptr, *d_lat_ref = nullptr,
          *d_lat_got = nullptr;
    std::int32_t *d_rows = nullptr, *d_bounds = nullptr, *d_t128 = nullptr,
                 *d_t192 = nullptr;
    std::uint32_t* d_counts = nullptr;
    Require(hipMalloc(&d_wg, h_wg.size() * sizeof(Q4KBlk)) == hipSuccess, "s7 wg");
    Require(hipMalloc(&d_wu, h_wu.size() * sizeof(Q4KBlk)) == hipSuccess, "s7 wu");
    Require(hipMalloc(&d_wd, h_wd.size() * sizeof(Q4KBlk)) == hipSuccess, "s7 wd");
    Require(hipMalloc(&d_x, h_x.size() * 2) == hipSuccess, "s7 mx");
    Require(hipMalloc(&d_mid_ref, static_cast<std::size_t>(kSlots) * kFf * 2) ==
                hipSuccess,
            "s7 midr");
    Require(hipMalloc(&d_mid_got, static_cast<std::size_t>(kSlots) * kFf * 2) ==
                hipSuccess,
            "s7 midg");
    Require(hipMalloc(&d_dn_ref, static_cast<std::size_t>(kSlots) * kLat * 4) ==
                hipSuccess,
            "s7 dnr");
    Require(hipMalloc(&d_dn_f16, static_cast<std::size_t>(kSlots) * kLat * 2) ==
                hipSuccess,
            "s7 dnf16");
    Require(hipMalloc(&d_rw, h_rw.size() * 4) == hipSuccess, "s7 rw");
    Require(hipMalloc(&d_lat_ref, static_cast<std::size_t>(kT) * kLat * 4) ==
                hipSuccess,
            "s7 latr");
    Require(hipMalloc(&d_lat_got, static_cast<std::size_t>(kT) * kLat * 4) ==
                hipSuccess,
            "s7 latg");
    Require(hipMalloc(&d_rows, h_rows.size() * 4) == hipSuccess, "s7 mrows");
    Require(hipMalloc(&d_bounds, h_bounds.size() * 4) == hipSuccess, "s7 mbnd");
    Require(hipMalloc(&d_t128, n_tiles128 * 4) == hipSuccess, "s7 t128");
    Require(hipMalloc(&d_t192, 16 * 4) == hipSuccess, "s7 t192");
    Require(hipMalloc(&d_counts, kE * 4) == hipSuccess, "s7 cnts");
    Require(hipMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(Q4KBlk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp wg");
    Require(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * sizeof(Q4KBlk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp wu");
    Require(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * sizeof(Q4KBlk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp wd");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "cp mx");
    Require(hipMemcpy(d_rw, h_rw.data(), h_rw.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp rw");
    Require(hipMemcpy(d_rows, h_rows.data(), h_rows.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp mrows");
    Require(hipMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp mbnd");
    Require(hipMemcpy(d_t128, h_tiles128.data(), n_tiles128 * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp t128");
    Require(hipMemcpy(d_counts, h_counts, kE * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "cp cnts");

    const std::uint64_t eb = (kLat / 256u) * 144ull * kFf;
    Require(hy4_f16_routed(12, d_wg, d_wu, eb, d_x, kUsed, d_rows, d_bounds,
                           d_t128, n_tiles128, nullptr, 7.0f, d_mid_ref, kFf,
                           kLat, nullptr) == 0,
            "s7 routed128 gu");
    Require(hy4_f16_routed(12, d_wd, nullptr, eb, d_mid_ref, 1u, d_rows,
                           d_bounds, d_t128, n_tiles128, nullptr, 0.0f,
                           d_dn_ref, kLat, kFf, nullptr) == 0,
            "s7 routed128 dn");
    Require(hy4_moe_weighted_sum(d_dn_ref, d_rw, d_lat_ref, kT, kUsed, kLat) ==
                1,
            "s7 wsum ref");

    Require(hy4_f16_routed_tiles_gpu_sized(d_counts, kE, 192u, d_t192, 8u,
                                           nullptr) == 0,
            "s7 tiles 192");
    Require(hy4_f16_routed_wide(12, d_wg, d_wu, eb, d_x, kUsed, d_rows, d_bounds,
                                d_t192, 8u, nullptr, 7.0f, d_mid_got, kFf, kLat,
                                1, nullptr) == 0,
            "s7 wide gu");

    float* d_dn_got_f32 = nullptr;
    Require(hipMalloc(&d_dn_got_f32,
                      static_cast<std::size_t>(kT) * kUsed * kLat * 4) ==
                hipSuccess,
            "s7 mdn f32");
    Require(hy4_f16_routed_wide(12, d_wd, nullptr, eb, d_mid_got, 1u, d_rows,
                                d_bounds, d_t192, 8u, nullptr, 0.0f,
                                d_dn_got_f32, kLat, kFf, 0, nullptr) == 0,
            "s7 wide dn f32");
    Require(hy4_moe_weighted_sum(d_dn_got_f32, d_rw, d_lat_got, kT, kUsed,
                                 kLat) == 1,
            "s7 wsum f32");

    std::vector<float> lref(static_cast<std::size_t>(kT) * kLat),
        lgot(lref.size());
    Require(hipMemcpy(lref.data(), d_lat_ref, lref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 lref d2h");
    Require(hipMemcpy(lgot.data(), d_lat_got, lgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 lgot f32 d2h");
    for (std::size_t i = 0; i < lref.size(); ++i) {
      RequireNear(lgot[i], lref[i], 1e-4f, "s7 wide moe f32 exact parity");
    }
    (void)hipFree(d_dn_got_f32);

    Require(hy4_f16_routed_wide(12, d_wd, nullptr, eb, d_mid_got, 1u, d_rows,
                                d_bounds, d_t192, 8u, nullptr, 0.0f, d_dn_f16,
                                kLat, kFf, 1, nullptr) == 0,
            "s7 wide dn f16");
    Require(hy4_moe_weighted_sum_f16(d_dn_f16, d_rw, d_lat_got, kT, kUsed,
                                     kLat) == 1,
            "s7 wsum f16");
    Require(hipMemcpy(lgot.data(), d_lat_got, lgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 lgot f16 d2h");
    for (std::size_t i = 0; i < lref.size(); ++i) {
      RequireNear(lgot[i], lref[i], 5e-3f + 1e-3f * std::fabs(lref[i]),
                  "s7 wide moe + wsum_f16 parity");
    }

    Require(hy4_f16_routed_coalesced(12, d_wg, d_wu, eb, d_x, kUsed, d_rows,
                                     d_bounds, d_t128, n_tiles128, nullptr,
                                     7.0f, d_mid_got, kFf, kLat, 1,
                                     nullptr) == 0,
            "s7 coal gu");
    Require(hy4_f16_routed_coalesced(12, d_wd, nullptr, eb, d_mid_got, 1u,
                                     d_rows, d_bounds, d_t128, n_tiles128,
                                     nullptr, 0.0f, d_dn_f16, kLat, kFf, 1,
                                     nullptr) == 0,
            "s7 coal dn f16");
    Require(hy4_moe_weighted_sum_f16(d_dn_f16, d_rw, d_lat_got, kT, kUsed,
                                     kLat) == 1,
            "s7 coal wsum f16");
    Require(hipMemcpy(lgot.data(), d_lat_got, lgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7 coal lgot f16 d2h");
    for (std::size_t i = 0; i < lref.size(); ++i) {
      RequireNear(lgot[i], lref[i], 5e-3f + 1e-3f * std::fabs(lref[i]),
                  "s7 coalesced moe + wsum_f16 parity");
    }

    (void)hipFree(d_counts);
    (void)hipFree(d_t192);
    (void)hipFree(d_t128);
    (void)hipFree(d_bounds);
    (void)hipFree(d_rows);
    (void)hipFree(d_lat_got);
    (void)hipFree(d_lat_ref);
    (void)hipFree(d_rw);
    (void)hipFree(d_dn_f16);
    (void)hipFree(d_dn_ref);
    (void)hipFree(d_mid_got);
    (void)hipFree(d_mid_ref);
    (void)hipFree(d_x);
    (void)hipFree(d_wd);
    (void)hipFree(d_wu);
    (void)hipFree(d_wg);
  }

  // 4. Test hy4_absorb_q_packed_pos0_f16_tiled + hy4_hc_reduce_norm_f16 +
  // hy4_rms_norm_f16
  {
    hy4_proj_clear_weight_cache();
    constexpr std::uint32_t kT = 128, kH = 4, kNope = 192, kRot = 64,
                            kKvLora = 512, kKvWidth = 576, kKeyDim = 256;
    std::vector<float> h_q(static_cast<std::size_t>(kT) * kH * kKeyDim);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = 0.05f * std::sin(static_cast<float>(i % 997));
    }
    const std::size_t w_bytes =
        static_cast<std::size_t>(kH) * kKvLora * (kNope / 32u) * 34u;
    std::vector<std::uint8_t> h_w(w_bytes, 0);
    for (std::size_t b = 0; b < w_bytes; b += 34u) {
      const __half d = __float2half(0.02f);
      std::memcpy(&h_w[b], &d, 2);
      for (int q = 0; q < 32; ++q) {
        h_w[b + 2 + q] =
            static_cast<std::uint8_t>(static_cast<std::int8_t>(((b + q) % 15) - 7));
      }
    }
    float *d_q = nullptr, *d_nope = nullptr, *d_pe = nullptr;
    void *d_w = nullptr, *d_ref = nullptr, *d_got = nullptr;
    Require(hipMalloc(&d_q, h_q.size() * 4) == hipSuccess, "s7p q");
    Require(hipMalloc(&d_nope, static_cast<std::size_t>(kT) * kH * kNope * 4) ==
                hipSuccess,
            "s7p nope");
    Require(hipMalloc(&d_pe, static_cast<std::size_t>(kT) * kH * kRot * 4) ==
                hipSuccess,
            "s7p pe");
    Require(hipMalloc(&d_w, w_bytes) == hipSuccess, "s7p w");
    Require(hipMalloc(&d_ref,
                      static_cast<std::size_t>(kT) * kH * kKvWidth * 2) ==
                hipSuccess,
            "s7p ref");
    Require(hipMalloc(&d_got,
                      static_cast<std::size_t>(kT) * kH * kKvWidth * 2) ==
                hipSuccess,
            "s7p got");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7p cp q");
    Require(hipMemcpy(d_w, h_w.data(), w_bytes, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7p cp w");
    Require(hy4_split_q(d_q, d_nope, d_pe, kT, kH, kKeyDim, kNope, kRot) == 1,
            "s7p split");
    Require(hy4_rope_pairs(d_pe, kT, kH, kRot, 64u, 10000.0f) == 1, "s7p rope");
    Require(hy4_absorb_q_f16(d_nope, d_pe, d_w, kT, kH, kNope, kKvLora, kRot,
                             d_ref) == 1,
            "s7p abs ref");
    Require(hy4_absorb_q_packed_pos0_f16_tiled(d_q, d_w, kT, kH, kNope, kKvLora,
                                               kRot, 64u, 10000.0f, d_got,
                                               nullptr) == 1,
            "s7p abs tiled");
    std::vector<__half> hr(static_cast<std::size_t>(kT) * kH * kKvWidth),
        hg(hr.size());
    Require(hipMemcpy(hr.data(), d_ref, hr.size() * 2, hipMemcpyDeviceToHost) ==
                hipSuccess,
            "s7p d2h ref");
    Require(hipMemcpy(hg.data(), d_got, hg.size() * 2, hipMemcpyDeviceToHost) ==
                hipSuccess,
            "s7p d2h got");
    for (std::size_t i = 0; i < hr.size(); ++i) {
      RequireNear(__half2float(hg[i]), __half2float(hr[i]), 1e-3f,
                  "s7 packed absorb tiled parity");
    }
    hy4_proj_clear_weight_cache();
    (void)hipFree(d_got);
    (void)hipFree(d_ref);
    (void)hipFree(d_w);
    (void)hipFree(d_pe);
    (void)hipFree(d_nope);
    (void)hipFree(d_q);

    // hc_reduce_norm_f16 + rms_norm_f16
    constexpr std::uint32_t kRows = 64, kHc = 4, kHid = 512;
    std::vector<float> hx(kRows * kHc * kHid), hw(kRows * kHc), hnw(kHid);
    for (std::size_t i = 0; i < hx.size(); ++i)
      hx[i] = 0.1f * std::cos(static_cast<float>(i % 251));
    for (std::size_t i = 0; i < hw.size(); ++i)
      hw[i] = 0.25f + 0.05f * static_cast<float>(i % 4);
    for (std::size_t i = 0; i < hnw.size(); ++i)
      hnw[i] = 1.0f + 0.01f * static_cast<float>(i % 17);
    float *dx = nullptr, *dw = nullptr, *dnw = nullptr, *d_f32_ref = nullptr,
          *d_f32_got = nullptr;
    __half* d_f16_got = nullptr;
    Require(hipMalloc(&dx, hx.size() * 4) == hipSuccess, "rn x");
    Require(hipMalloc(&dw, hw.size() * 4) == hipSuccess, "rn w");
    Require(hipMalloc(&dnw, hnw.size() * 4) == hipSuccess, "rn nw");
    Require(hipMalloc(&d_f32_ref, kRows * kHid * 4) == hipSuccess, "rn ref");
    Require(hipMalloc(&d_f32_got, kRows * kHid * 4) == hipSuccess, "rn got");
    Require(hipMalloc(&d_f16_got, kRows * kHid * 2) == hipSuccess, "rn f16");
    Require(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "rn cpx");
    Require(hipMemcpy(dw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "rn cpw");
    Require(hipMemcpy(dnw, hnw.data(), hnw.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "rn cpnw");
    Require(hy4_hc_reduce_batch(dx, dw, kHc, kHid, kRows, d_f32_ref) == 1,
            "rn red ref");
    Require(hy4_rms_norm(d_f32_ref, dnw, d_f32_ref, kRows, kHid, 1e-6f) == 1,
            "rn rms ref");
    Require(hy4_hc_reduce_norm_f16(dx, dw, dnw, d_f32_got, d_f16_got, kHc, kHid,
                                   kRows, 1e-6f) == 1,
            "rn f16");
    std::vector<float> rref(kRows * kHid), rgot(kRows * kHid);
    std::vector<__half> rh(kRows * kHid);
    Require(hipMemcpy(rref.data(), d_f32_ref, rref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rn d2h ref");
    Require(hipMemcpy(rgot.data(), d_f32_got, rgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rn d2h got");
    Require(hipMemcpy(rh.data(), d_f16_got, rh.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rn d2h f16");
    for (std::size_t i = 0; i < rref.size(); ++i) {
      RequireNear(rgot[i], rref[i], 1e-5f, "hc_reduce_norm_f16 f32");
      RequireNear(__half2float(rh[i]), __half2float(__float2half(rref[i])),
                  1e-3f, "hc_reduce_norm_f16 f16");
    }
    Require(hy4_rms_norm(dx, dnw, d_f32_ref, kRows, kHid, 1e-6f) == 1,
            "rms ref2");
    Require(hy4_rms_norm_f16(dx, dnw, d_f32_got, d_f16_got, kRows, kHid,
                             1e-6f) == 1,
            "rms f16");
    Require(hipMemcpy(rref.data(), d_f32_ref, rref.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rms2 ref");
    Require(hipMemcpy(rgot.data(), d_f32_got, rgot.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rms2 got");
    Require(hipMemcpy(rh.data(), d_f16_got, rh.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "rms2 f16");
    for (std::size_t i = 0; i < rref.size(); ++i) {
      RequireNear(rgot[i], rref[i], 1e-5f, "rms_norm_f16 f32");
      RequireNear(__half2float(rh[i]), __half2float(__float2half(rref[i])),
                  1e-3f, "rms_norm_f16 f16");
    }
    (void)hipFree(d_f16_got);
    (void)hipFree(d_f32_got);
    (void)hipFree(d_f32_ref);
    (void)hipFree(dnw);
    (void)hipFree(dw);
    (void)hipFree(dx);
  }

  // 5. Test 256x256 hy4_absorb_q_packed_pos0_f16_tiled (T=512),
  //    hy4_apply_wv_f16_in_half, SwaPrefill64 out_half,
  //    0-bit-diff hy4_hc_step_fused_f16 (peer_mode 0..4), and SP2 pack/unpack.
  {
    hy4_proj_clear_weight_cache();
    constexpr std::uint32_t kT = 512, kH = 4, kNope = 192, kRot = 64,
                            kKvLora = 512, kKvWidth = 576, kKeyDim = 256,
                            kVHead = 256;
    std::vector<float> h_q(static_cast<std::size_t>(kT) * kH * kKeyDim);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = 0.05f * std::sin(static_cast<float>((i * 7) % 1997));
    }
    const std::size_t wk_bytes =
        static_cast<std::size_t>(kH) * kKvLora * (kNope / 32u) * 34u;
    std::vector<std::uint8_t> h_wk(wk_bytes, 0);
    for (std::size_t b = 0; b < wk_bytes; b += 34u) {
      const __half d = __float2half(0.02f);
      std::memcpy(&h_wk[b], &d, 2);
      for (int q = 0; q < 32; ++q) {
        h_wk[b + 2 + q] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(((b + q * 3) % 15) - 7));
      }
    }
    float *d_q = nullptr, *d_nope = nullptr, *d_pe = nullptr;
    void *d_wk = nullptr, *d_ref = nullptr, *d_got = nullptr;
    Require(hipMalloc(&d_q, h_q.size() * 4) == hipSuccess, "s7_256 q");
    Require(hipMalloc(&d_nope, static_cast<std::size_t>(kT) * kH * kNope * 4) ==
                hipSuccess,
            "s7_256 nope");
    Require(hipMalloc(&d_pe, static_cast<std::size_t>(kT) * kH * kRot * 4) ==
                hipSuccess,
            "s7_256 pe");
    Require(hipMalloc(&d_wk, wk_bytes) == hipSuccess, "s7_256 wk");
    Require(hipMalloc(&d_ref,
                      static_cast<std::size_t>(kT) * kH * kKvWidth * 2) ==
                hipSuccess,
            "s7_256 ref");
    Require(hipMalloc(&d_got,
                      static_cast<std::size_t>(kT) * kH * kKvWidth * 2) ==
                hipSuccess,
            "s7_256 got");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7_256 cp q");
    Require(hipMemcpy(d_wk, h_wk.data(), wk_bytes, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s7_256 cp wk");
    Require(hy4_split_q(d_q, d_nope, d_pe, kT, kH, kKeyDim, kNope, kRot) == 1,
            "s7_256 split");
    Require(hy4_rope_pairs(d_pe, kT, kH, kRot, 128u, 10000.0f) == 1,
            "s7_256 rope");
    Require(hy4_absorb_q_f16(d_nope, d_pe, d_wk, kT, kH, kNope, kKvLora, kRot,
                             d_ref) == 1,
            "s7_256 abs ref");
    Require(hy4_absorb_q_packed_pos0_f16_tiled(d_q, d_wk, kT, kH, kNope,
                                               kKvLora, kRot, 128u, 10000.0f,
                                               d_got, nullptr) == 1,
            "s7_256 abs got");
    std::vector<std::uint16_t> uref(
        static_cast<std::size_t>(kT) * kH * kKvWidth),
        ugot(uref.size());
    Require(hipMemcpy(uref.data(), d_ref, uref.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7_256 d2h ref");
    Require(hipMemcpy(ugot.data(), d_got, ugot.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s7_256 d2h got");
    for (std::size_t i = 0; i < uref.size(); ++i) {
      __half hr_v, hg_v;
      std::memcpy(&hr_v, &uref[i], 2);
      std::memcpy(&hg_v, &ugot[i], 2);
      RequireNear(__half2float(hg_v), __half2float(hr_v), 1e-3f,
                  "s7_256 packed absorb parity");
    }

    // Test hy4_apply_wv_f16_in_half vs hy4_apply_wv_f16 on rounded FP16 input
    const std::size_t wv_bytes =
        static_cast<std::size_t>(kH) * kVHead * (kKvLora / 32u) * 34u;
    std::vector<std::uint8_t> h_wv(wv_bytes, 0);
    for (std::size_t b = 0; b < wv_bytes; b += 34u) {
      const __half d = __float2half(0.015f);
      std::memcpy(&h_wv[b], &d, 2);
      for (int q = 0; q < 32; ++q) {
        h_wv[b + 2 + q] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>(((b + q * 5) % 13) - 6));
      }
    }
    std::vector<__half> h_att_h(static_cast<std::size_t>(kT) * kH * kKvLora);
    std::vector<float> h_att_f(h_att_h.size());
    for (std::size_t i = 0; i < h_att_h.size(); ++i) {
      h_att_h[i] = __float2half(0.1f * std::cos(static_cast<float>(i % 509)));
      h_att_f[i] = __half2float(h_att_h[i]);
    }
    void *d_wv = nullptr, *d_att_h = nullptr, *d_wv_ref = nullptr,
         *d_wv_got = nullptr;
    float* d_att_f = nullptr;
    Require(hipMalloc(&d_wv, wv_bytes) == hipSuccess, "wv bytes");
    Require(hipMalloc(&d_att_h, h_att_h.size() * 2) == hipSuccess, "wv att_h");
    Require(hipMalloc(&d_att_f, h_att_f.size() * 4) == hipSuccess, "wv att_f");
    Require(hipMalloc(&d_wv_ref,
                      static_cast<std::size_t>(kT) * kH * kVHead * 2) ==
                hipSuccess,
            "wv ref");
    Require(hipMalloc(&d_wv_got,
                      static_cast<std::size_t>(kT) * kH * kVHead * 2) ==
                hipSuccess,
            "wv got");
    Require(hipMemcpy(d_wv, h_wv.data(), wv_bytes, hipMemcpyHostToDevice) ==
                hipSuccess,
            "cp wv");
    Require(hipMemcpy(d_att_h, h_att_h.data(), h_att_h.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp att_h");
    Require(hipMemcpy(d_att_f, h_att_f.data(), h_att_f.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp att_f");
    hy4_proj_clear_weight_cache();
    Require(hy4_apply_wv_f16(d_att_f, d_wv, kT, kH, kKvLora, kVHead,
                             static_cast<float*>(d_wv_ref)) == 1,
            "apply_wv_f16 ref");
    Require(hy4_apply_wv_f16_in_half(d_att_h, d_wv, kT, kH, kKvLora, kVHead,
                                     d_wv_got, nullptr) == 1,
            "apply_wv_f16_in_half got");
    std::vector<std::uint16_t> wv_r(static_cast<std::size_t>(kT) * kH * kVHead),
        wv_g(wv_r.size());
    Require(hipMemcpy(wv_r.data(), d_wv_ref, wv_r.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "d2h wv_r");
    Require(hipMemcpy(wv_g.data(), d_wv_got, wv_g.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "d2h wv_g");
    Require(std::memcmp(wv_r.data(), wv_g.data(), wv_r.size() * 2) == 0,
            "apply_wv_f16_in_half 0-bit-diff parity");

    hy4_proj_clear_weight_cache();
    (void)hipFree(d_wv_got);
    (void)hipFree(d_wv_ref);
    (void)hipFree(d_att_f);
    (void)hipFree(d_att_h);
    (void)hipFree(d_wv);
    (void)hipFree(d_got);
    (void)hipFree(d_ref);
    (void)hipFree(d_wk);
    (void)hipFree(d_pe);
    (void)hipFree(d_nope);
    (void)hipFree(d_q);

    // Test SwaPrefill64Kernel<true> (hy4_mla_prefill_f16_out_half) vs
    // hy4_mla_prefill_f16 + RoundActivation
    {
      constexpr std::uint32_t kST = 160, kSH = 16, kRing = 1024, kWin = 512;
      const float sc = 1.0f / std::sqrt(256.0f);
      std::vector<__half> hsq(static_cast<std::size_t>(kST) * kSH * kKvWidth);
      std::vector<__half> hsk(static_cast<std::size_t>(kRing) * kKvWidth);
      std::vector<float> hss(kSH);
      for (std::size_t i = 0; i < hsq.size(); ++i)
        hsq[i] = __float2half(0.2f * std::sin(static_cast<float>(i % 733)));
      for (std::size_t i = 0; i < hsk.size(); ++i)
        hsk[i] = __float2half(0.2f * std::cos(static_cast<float>(i % 619)));
      for (std::uint32_t h = 0; h < kSH; ++h)
        hss[h] = -0.5f + 0.03f * static_cast<float>(h);
      void *dq = nullptr, *dk = nullptr, *ds = nullptr, *dout_h = nullptr;
      float* dout_f = nullptr;
      Require(hipMalloc(&dq, hsq.size() * 2) == hipSuccess, "swa64 q");
      Require(hipMalloc(&dk, hsk.size() * 2) == hipSuccess, "swa64 k");
      Require(hipMalloc(&ds, hss.size() * 4) == hipSuccess, "swa64 s");
      Require(hipMalloc(&dout_f,
                        static_cast<std::size_t>(kST) * kSH * kKvLora * 4) ==
                  hipSuccess,
              "swa64 out_f");
      Require(hipMalloc(&dout_h,
                        static_cast<std::size_t>(kST) * kSH * kKvLora * 2) ==
                  hipSuccess,
              "swa64 out_h");
      Require(hipMemcpy(dq, hsq.data(), hsq.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "swa64 cpq");
      Require(hipMemcpy(dk, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "swa64 cpk");
      Require(hipMemcpy(ds, hss.data(), hss.size() * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "swa64 cps");
      Require(hy4_mla_prefill_f16(dq, dk, kRing, 0, 300, kWin, nullptr, 0,
                                  static_cast<const float*>(ds), sc, dout_f,
                                  kST, kSH, kKvWidth, kKvLora) == 1,
              "swa64 f32");
      Require(hy4_mla_prefill_f16_out_half(dq, dk, kRing, 0, 300, kWin, nullptr,
                                           0, static_cast<const float*>(ds), sc,
                                           dout_h, kST, kSH, kKvWidth,
                                           kKvLora) == 1,
              "swa64 f16");
      std::vector<float> hf(static_cast<std::size_t>(kST) * kSH * kKvLora);
      std::vector<std::uint16_t> hh(hf.size()), href(hf.size());
      Require(hipMemcpy(hf.data(), dout_f, hf.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "swa64 d2h f");
      Require(hipMemcpy(hh.data(), dout_h, hh.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "swa64 d2h h");
      __half* d_href = nullptr;
      Require(hipMalloc(&d_href, hf.size() * 2) == hipSuccess, "swa64 href");
      Require(hy4_f32_to_f16_flat(dout_f, d_href, hf.size()) == 1,
              "swa64 ref f16");
      Require(hipMemcpy(href.data(), d_href, href.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "swa64 d2h href");
      Require(std::memcmp(hh.data(), href.data(), hh.size() * 2) == 0,
              "swa64 out_half 0-bit-diff parity");
      (void)hipFree(d_href);
      (void)hipFree(dout_h);
      (void)hipFree(dout_f);
      (void)hipFree(ds);
      (void)hipFree(dk);
      (void)hipFree(dq);
    }

    // Test 0-bit-diff parity of hy4_f16_routed_coalesced_64 vs 128-slot!
    {
      constexpr std::uint32_t kNE = 8, kTok = 64, kUsed = 4, kSlotsTot = 256;
      constexpr std::uint32_t kLat = 512, kFF = 256;
      std::vector<std::uint8_t> raw_g(kNE * (kLat / 256) * 144 * kFF);
      std::vector<std::uint8_t> raw_u(raw_g.size());
      std::vector<std::uint8_t> raw_d(kNE * (kFF / 256) * 210 * kLat);
      for (std::size_t i = 0; i < raw_g.size(); ++i) {
        raw_g[i] = static_cast<std::uint8_t>((i * 13 + 7) & 0x7fu);
        raw_u[i] = static_cast<std::uint8_t>((i * 17 + 3) & 0x7fu);
      }
      for (std::size_t i = 0; i < raw_d.size(); ++i) {
        raw_d[i] = static_cast<std::uint8_t>((i * 19 + 5) & 0x7fu);
      }
      // Patch valid non-denorm FP16 scales in every Q4K / Q6K block
      const __half h_sc = __float2half(0.01f);
      for (std::size_t b = 0; b < raw_g.size(); b += 144) {
        std::memcpy(&raw_g[b], &h_sc, 2);
        std::memcpy(&raw_g[b + 2], &h_sc, 2);
        std::memcpy(&raw_u[b], &h_sc, 2);
        std::memcpy(&raw_u[b + 2], &h_sc, 2);
      }
      for (std::size_t b = 0; b < raw_d.size(); b += 210) {
        std::memcpy(&raw_d[b + 208], &h_sc, 2);
      }
      std::vector<__half> hx(kTok * kLat);
      for (std::size_t i = 0; i < hx.size(); ++i) {
        hx[i] = __float2half(0.1f * std::sin(static_cast<float>(i % 251)));
      }
      std::vector<std::int32_t> h_ids(kSlotsTot), h_rows(kSlotsTot),
          h_bounds(kNE + 1), h_tiles128(kSlotsTot);
      std::vector<std::uint32_t> h_cnt(kNE, 0u);
      for (std::uint32_t s = 0; s < kSlotsTot; ++s) {
        // Put >64 slots into expert 0 (96 slots) and expert 1 (80 slots)
        const std::uint32_t e = (s < 96) ? 0u : ((s < 176) ? 1u : (2u + (s % 6u)));
        h_ids[s] = static_cast<std::int32_t>(e);
        ++h_cnt[e];
      }
      const std::uint32_t nt128 = hy4_f16_routed_plan(
          h_ids.data(), kSlotsTot, kNE, h_rows.data(), h_bounds.data(),
          h_tiles128.data());
      void *dg = nullptr, *du = nullptr, *dd = nullptr, *dx = nullptr,
           *dup_ref = nullptr, *dup_got = nullptr, *ddn_ref = nullptr,
           *ddn_got = nullptr;
      std::int32_t *d_rows = nullptr, *d_bounds = nullptr, *d_t128 = nullptr,
                   *d_t64 = nullptr;
      std::uint32_t* d_cnt = nullptr;
      Require(hipMalloc(&dg, raw_g.size()) == hipSuccess, "c64 dg");
      Require(hipMalloc(&du, raw_u.size()) == hipSuccess, "c64 du");
      Require(hipMalloc(&dd, raw_d.size()) == hipSuccess, "c64 dd");
      Require(hipMalloc(&dx, hx.size() * 2) == hipSuccess, "c64 dx");
      Require(hipMalloc(&dup_ref, kSlotsTot * kFF * 2) == hipSuccess, "c64 ur");
      Require(hipMalloc(&dup_got, kSlotsTot * kFF * 2) == hipSuccess, "c64 ug");
      Require(hipMalloc(&ddn_ref, kSlotsTot * kLat * 2) == hipSuccess, "c64 dr");
      Require(hipMalloc(&ddn_got, kSlotsTot * kLat * 2) == hipSuccess, "c64 dg2");
      Require(hipMalloc(&d_rows, kSlotsTot * 4) == hipSuccess, "c64 rows");
      Require(hipMalloc(&d_bounds, (kNE + 1) * 4) == hipSuccess, "c64 bnd");
      Require(hipMalloc(&d_t128, kSlotsTot * 4) == hipSuccess, "c64 t128");
      Require(hipMalloc(&d_t64, kSlotsTot * 4) == hipSuccess, "c64 t64");
      Require(hipMalloc(&d_cnt, kNE * 4) == hipSuccess, "c64 cnt");
      Require(hipMemcpy(dg, raw_g.data(), raw_g.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp dg");
      Require(hipMemcpy(du, raw_u.data(), raw_u.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp du");
      Require(hipMemcpy(dd, raw_d.data(), raw_d.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp dd");
      Require(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp dx");
      Require(hipMemcpy(d_rows, h_rows.data(), kSlotsTot * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp rows");
      Require(hipMemcpy(d_bounds, h_bounds.data(), (kNE + 1) * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp bnd");
      Require(hipMemcpy(d_t128, h_tiles128.data(), nt128 * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp t128");
      Require(hipMemcpy(d_cnt, h_cnt.data(), kNE * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp cnt");
      Require(hy4_f16_routed_tiles_gpu_sized(d_cnt, kNE, 64u, d_t64, 32u,
                                             nullptr) == 0,
              "tiles 64");
      const std::uint64_t eb_gu = (kLat / 256u) * 144u * kFF;
      const std::uint64_t eb_dn = (kFF / 256u) * 210u * kLat;
      Require(hy4_f16_routed_coalesced(12, dg, du, eb_gu, dx, kUsed, d_rows,
                                       d_bounds, d_t128, nt128, nullptr, 7.0f,
                                       dup_ref, kFF, kLat, 1, nullptr) == 0,
              "coal128 gu");
      Require(hy4_f16_routed_coalesced_64(12, dg, du, eb_gu, dx, kUsed, d_rows,
                                          d_bounds, d_t64, 32u, nullptr, 7.0f,
                                          dup_got, kFF, kLat, 1, nullptr) == 0,
              "coal64 gu");
      Require(hy4_f16_routed_coalesced(14, dd, nullptr, eb_dn, dup_ref, 1u,
                                       d_rows, d_bounds, d_t128, nt128, nullptr,
                                       0.0f, ddn_ref, kLat, kFF, 1, nullptr) == 0,
              "coal128 dn");
      Require(hy4_f16_routed_coalesced_64(14, dd, nullptr, eb_dn, dup_got, 1u,
                                          d_rows, d_bounds, d_t64, 32u, nullptr,
                                          0.0f, ddn_got, kLat, kFF, 1, nullptr) ==
                  0,
              "coal64 dn");
      std::vector<std::uint16_t> ur(kSlotsTot * kFF), ug(ur.size()),
          dr(kSlotsTot * kLat), dgt(dr.size());
      Require(hipMemcpy(ur.data(), dup_ref, ur.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h ur");
      Require(hipMemcpy(ug.data(), dup_got, ug.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h ug");
      Require(hipMemcpy(dr.data(), ddn_ref, dr.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h dr");
      Require(hipMemcpy(dgt.data(), ddn_got, dgt.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h dgt");
      Require(std::memcmp(ur.data(), ug.data(), ur.size() * 2) == 0,
              "routed_coalesced_64 gate+up 0-bit-diff");
      Require(std::memcmp(dr.data(), dgt.data(), dr.size() * 2) == 0,
              "routed_coalesced_64 down 0-bit-diff");
      (void)hipFree(d_cnt);
      (void)hipFree(d_t64);
      (void)hipFree(d_t128);
      (void)hipFree(d_bounds);
      (void)hipFree(d_rows);
      (void)hipFree(ddn_got);
      (void)hipFree(ddn_ref);
      (void)hipFree(dup_got);
      (void)hipFree(dup_ref);
      (void)hipFree(dx);
      (void)hipFree(dd);
      (void)hipFree(du);
      (void)hipFree(dg);
    }

    // Test 0-bit-diff parity of hy4_f16_routed_coalesced_wide1024 (160-slot,
    // 1024-thread, exact Hy4-Flash local_ff=768, latent=1536) vs 128-slot!
    {
      constexpr std::uint32_t kNE = 8, kTok = 128, kUsed = 4, kSlotsTot = 512;
      constexpr std::uint32_t kLat = 1536, kFF = 768;
      std::vector<std::uint8_t> raw_g(kNE * (kLat / 256) * 144 * kFF);
      std::vector<std::uint8_t> raw_u(raw_g.size());
      std::vector<std::uint8_t> raw_d(kNE * (kFF / 256) * 210 * kLat);
      for (std::size_t i = 0; i < raw_g.size(); ++i) {
        raw_g[i] = static_cast<std::uint8_t>((i * 13 + 7) & 0x7fu);
        raw_u[i] = static_cast<std::uint8_t>((i * 17 + 3) & 0x7fu);
      }
      for (std::size_t i = 0; i < raw_d.size(); ++i) {
        raw_d[i] = static_cast<std::uint8_t>((i * 19 + 5) & 0x7fu);
      }
      const __half h_sc = __float2half(0.01f);
      for (std::size_t b = 0; b < raw_g.size(); b += 144) {
        std::memcpy(&raw_g[b], &h_sc, 2);
        std::memcpy(&raw_g[b + 2], &h_sc, 2);
        std::memcpy(&raw_u[b], &h_sc, 2);
        std::memcpy(&raw_u[b + 2], &h_sc, 2);
      }
      for (std::size_t b = 0; b < raw_d.size(); b += 210) {
        std::memcpy(&raw_d[b + 208], &h_sc, 2);
      }
      std::vector<__half> hx(kTok * kLat);
      for (std::size_t i = 0; i < hx.size(); ++i) {
        hx[i] = __float2half(0.1f * std::sin(static_cast<float>(i % 251)));
      }
      std::vector<std::int32_t> h_ids(kSlotsTot), h_rows(kSlotsTot),
          h_bounds(kNE + 1), h_tiles128(kSlotsTot);
      std::vector<std::uint32_t> h_cnt(kNE, 0u);
      for (std::uint32_t s = 0; s < kSlotsTot; ++s) {
        // Test >160 (210), exact 160 (160), 129 (>128, <160), and small buckets
        const std::uint32_t e =
            (s < 210) ? 0u
                      : ((s < 370) ? 1u
                                   : ((s < 499) ? 2u : (3u + (s % 5u))));
        h_ids[s] = static_cast<std::int32_t>(e);
        ++h_cnt[e];
      }
      const std::uint32_t nt128 = hy4_f16_routed_plan(
          h_ids.data(), kSlotsTot, kNE, h_rows.data(), h_bounds.data(),
          h_tiles128.data());
      void *dg = nullptr, *du = nullptr, *dd = nullptr, *dx = nullptr,
           *dup_ref = nullptr, *dup_got = nullptr, *ddn_ref = nullptr,
           *ddn_got = nullptr;
      std::int32_t *d_rows = nullptr, *d_bounds = nullptr, *d_t128 = nullptr,
                   *d_tw160 = nullptr;
      std::uint32_t* d_cnt = nullptr;
      Require(hipMalloc(&dg, raw_g.size()) == hipSuccess, "w1024 dg");
      Require(hipMalloc(&du, raw_u.size()) == hipSuccess, "w1024 du");
      Require(hipMalloc(&dd, raw_d.size()) == hipSuccess, "w1024 dd");
      Require(hipMalloc(&dx, hx.size() * 2) == hipSuccess, "w1024 dx");
      Require(hipMalloc(&dup_ref, kSlotsTot * kFF * 2) == hipSuccess, "w1024 ur");
      Require(hipMalloc(&dup_got, kSlotsTot * kFF * 2) == hipSuccess, "w1024 ug");
      Require(hipMalloc(&ddn_ref, kSlotsTot * kLat * 2) == hipSuccess, "w1024 dr");
      Require(hipMalloc(&ddn_got, kSlotsTot * kLat * 2) == hipSuccess, "w1024 dg2");
      Require(hipMalloc(&d_rows, kSlotsTot * 4) == hipSuccess, "w1024 rows");
      Require(hipMalloc(&d_bounds, (kNE + 1) * 4) == hipSuccess, "w1024 bnd");
      Require(hipMalloc(&d_t128, kSlotsTot * 4) == hipSuccess, "w1024 t128");
      Require(hipMalloc(&d_tw160, 32 * 4) == hipSuccess, "w1024 tw160");
      Require(hipMalloc(&d_cnt, kNE * 4) == hipSuccess, "w1024 cnt");
      Require(hipMemcpy(dg, raw_g.data(), raw_g.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp w1024 dg");
      Require(hipMemcpy(du, raw_u.data(), raw_u.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp w1024 du");
      Require(hipMemcpy(dd, raw_d.data(), raw_d.size(), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp w1024 dd");
      Require(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp w1024 dx");
      Require(hipMemcpy(d_rows, h_rows.data(), kSlotsTot * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp w1024 rows");
      Require(hipMemcpy(d_bounds, h_bounds.data(), (kNE + 1) * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp w1024 bnd");
      Require(hipMemcpy(d_t128, h_tiles128.data(), nt128 * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp w1024 t128");
      Require(hipMemcpy(d_cnt, h_cnt.data(), kNE * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp w1024 cnt");
      Require(hy4_f16_routed_tiles_gpu_sized(d_cnt, kNE, 160u, d_tw160, 32u,
                                             nullptr) == 0,
              "tiles 160");
      const std::uint64_t eb_gu = (kLat / 256u) * 144u * kFF;
      const std::uint64_t eb_dn = (kFF / 256u) * 210u * kLat;
      Require(hy4_f16_routed_coalesced(12, dg, du, eb_gu, dx, kUsed, d_rows,
                                       d_bounds, d_t128, nt128, nullptr, 7.0f,
                                       dup_ref, kFF, kLat, 1, nullptr) == 0,
              "coal128 w gu");
      Require(hy4_f16_routed_coalesced_wide1024(
                  12, dg, du, eb_gu, dx, kUsed, d_rows, d_bounds, d_tw160, 32u,
                  nullptr, 7.0f, dup_got, kFF, kLat, 1, nullptr) == 0,
              "coalw1024 gu");
      Require(hy4_f16_routed_coalesced(14, dd, nullptr, eb_dn, dup_ref, 1u,
                                       d_rows, d_bounds, d_t128, nt128, nullptr,
                                       0.0f, ddn_ref, kLat, kFF, 1, nullptr) == 0,
              "coal128 w dn");
      Require(hy4_f16_routed_coalesced_wide1024(
                  14, dd, nullptr, eb_dn, dup_got, 1u, d_rows, d_bounds,
                  d_tw160, 32u, nullptr, 0.0f, ddn_got, kLat, kFF, 1,
                  nullptr) == 0,
              "coalw1024 dn");
      std::vector<std::uint16_t> ur(kSlotsTot * kFF), ug(ur.size()),
          dr(kSlotsTot * kLat), dgt(dr.size());
      Require(hipMemcpy(ur.data(), dup_ref, ur.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h w ur");
      Require(hipMemcpy(ug.data(), dup_got, ug.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h w ug");
      Require(hipMemcpy(dr.data(), ddn_ref, dr.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h w dr");
      Require(hipMemcpy(dgt.data(), ddn_got, dgt.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h w dgt");
      Require(std::memcmp(ur.data(), ug.data(), ur.size() * 2) == 0,
              "routed_coalesced_wide1024 gate+up 0-bit-diff");
      Require(std::memcmp(dr.data(), dgt.data(), dr.size() * 2) == 0,
              "routed_coalesced_wide1024 down 0-bit-diff");
      (void)hipFree(d_cnt);
      (void)hipFree(d_tw160);
      (void)hipFree(d_t128);
      (void)hipFree(d_bounds);
      (void)hipFree(d_rows);
      (void)hipFree(ddn_got);
      (void)hipFree(ddn_ref);
      (void)hipFree(dup_got);
      (void)hipFree(dup_ref);
      (void)hipFree(dx);
      (void)hipFree(dd);
      (void)hipFree(du);
      (void)hipFree(dg);
    }

    // Test MlaPrefill16Split16Kernel<true> parity vs Split8 on sparse MLA!
    {
      constexpr std::uint32_t kT = 32, kH = 16, kDk = 576, kDv = 512,
                              kRing = 1024, kNSel = 64, kQPos0 = 600;
      std::vector<__half> hq(kT * kH * kDk), hk(kRing * kDk);
      std::vector<float> hs(kH, -0.25f);
      std::vector<std::int32_t> hsel(kT * kNSel);
      for (std::size_t i = 0; i < hq.size(); ++i)
        hq[i] = __float2half(0.08f * std::sin(static_cast<float>(i % 257)));
      for (std::size_t i = 0; i < hk.size(); ++i)
        hk[i] = __float2half(0.08f * std::cos(static_cast<float>(i % 263)));
      for (std::uint32_t t = 0; t < kT; ++t) {
        for (std::uint32_t s = 0; s < kNSel; ++s) {
          hsel[t * kNSel + s] =
              s < 52 ? static_cast<std::int32_t>((t * 7 + s * 9) % 580) : -1;
        }
      }
      __half *dq = nullptr, *dk = nullptr, *do_s16 = nullptr, *do_s8 = nullptr;
      float* ds = nullptr;
      std::int32_t* dsel = nullptr;
      Require(hipMalloc(&dq, hq.size() * 2) == hipSuccess, "s16 dq");
      Require(hipMalloc(&dk, hk.size() * 2) == hipSuccess, "s16 dk");
      Require(hipMalloc(&ds, hs.size() * 4) == hipSuccess, "s16 ds");
      Require(hipMalloc(&dsel, hsel.size() * 4) == hipSuccess, "s16 dsel");
      Require(hipMalloc(&do_s16, kT * kH * kDv * 2) == hipSuccess, "s16 o16");
      Require(hipMalloc(&do_s8, kT * kH * kDv * 2) == hipSuccess, "s16 o8");
      Require(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp s16 dq");
      Require(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp s16 dk");
      Require(hipMemcpy(ds, hs.data(), hs.size() * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp s16 ds");
      Require(hipMemcpy(dsel, hsel.data(), hsel.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp s16 dsel");
      unsetenv("HY4_NO_MLA_S16");
      Require(hy4_mla_prefill_f16_out_half(dq, dk, kRing, 0, kQPos0, 0u, dsel,
                                           kNSel, ds, 0.0625f, do_s16, kT, kH,
                                           kDk, kDv) == 1,
              "run mla s16");
      setenv("HY4_NO_MLA_S16", "1", 1);
      Require(hy4_mla_prefill_f16_out_half(dq, dk, kRing, 0, kQPos0, 0u, dsel,
                                           kNSel, ds, 0.0625f, do_s8, kT, kH,
                                           kDk, kDv) == 1,
              "run mla s8");
      unsetenv("HY4_NO_MLA_S16");
      std::vector<__half> got16(kT * kH * kDv), got8(got16.size());
      Require(hipMemcpy(got16.data(), do_s16, got16.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h o16");
      Require(hipMemcpy(got8.data(), do_s8, got8.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h o8");
      Require(std::memcmp(got16.data(), got8.data(), got16.size() * 2) == 0,
              "mla fast vs s8 0-bit-diff");
      (void)hipFree(do_s8);
      (void)hipFree(do_s16);
      (void)hipFree(dsel);
      (void)hipFree(ds);
      (void)hipFree(dk);
      (void)hipFree(dq);
    }

    // Test SwaPrefill128Kernel<true> 0-bit-diff parity vs SwaPrefill64Kernel!
    {
      constexpr std::uint32_t kT = 160, kH = 32, kDk = 576, kDv = 512,
                              kRing = 1024, kWin = 128, kQPos0 = 300;
      std::vector<__half> hq(kT * kH * kDk), hk(kRing * kDk);
      std::vector<float> hs(kH, 0.15f);
      for (std::size_t i = 0; i < hq.size(); ++i)
        hq[i] = __float2half(0.07f * std::sin(static_cast<float>(i % 251)));
      for (std::size_t i = 0; i < hk.size(); ++i)
        hk[i] = __float2half(0.07f * std::cos(static_cast<float>(i % 257)));
      __half *dq = nullptr, *dk = nullptr, *do_128 = nullptr, *do_64 = nullptr;
      float* ds = nullptr;
      Require(hipMalloc(&dq, hq.size() * 2) == hipSuccess, "swa128 dq");
      Require(hipMalloc(&dk, hk.size() * 2) == hipSuccess, "swa128 dk");
      Require(hipMalloc(&ds, hs.size() * 4) == hipSuccess, "swa128 ds");
      Require(hipMalloc(&do_128, kT * kH * kDv * 2) == hipSuccess, "swa128 o1");
      Require(hipMalloc(&do_64, kT * kH * kDv * 2) == hipSuccess, "swa128 o0");
      Require(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa128 dq");
      Require(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa128 dk");
      Require(hipMemcpy(ds, hs.data(), hs.size() * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa128 ds");
      unsetenv("HY4_NO_SWA_128");
      Require(hy4_mla_prefill_f16_out_half(dq, dk, kRing, 0, kQPos0, kWin,
                                           nullptr, 0u, ds, 0.0625f, do_128, kT,
                                           kH, kDk, kDv) == 1,
              "run swa 128");
      setenv("HY4_NO_SWA_128", "1", 1);
      Require(hy4_mla_prefill_f16_out_half(dq, dk, kRing, 0, kQPos0, kWin,
                                           nullptr, 0u, ds, 0.0625f, do_64, kT,
                                           kH, kDk, kDv) == 1,
              "run swa 64");
      unsetenv("HY4_NO_SWA_128");
      std::vector<__half> got128(kT * kH * kDv), got64(got128.size());
      Require(hipMemcpy(got128.data(), do_128, got128.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h swa128");
      Require(hipMemcpy(got64.data(), do_64, got64.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h swa64");
      Require(std::memcmp(got128.data(), got64.data(), got128.size() * 2) == 0,
              "swa 128 vs 64 0-bit-diff");
      (void)hipFree(do_64);
      (void)hipFree(do_128);
      (void)hipFree(ds);
      (void)hipFree(dk);
      (void)hipFree(dq);
    }

    // Test 0-bit-diff parity of hy4_hc_step_fused_f16 vs separate HC kernels!
    {
      constexpr std::uint32_t kRows = 64, kHc = 4, kHid = 3072;
      std::vector<float> h_res(kRows * kHc * kHid), h_blk(kRows * kHid),
          h_peer(kRows * kHid), h_pnw(kHid), h_cpost(kRows * kHc),
          h_fn(2 * kHc * kHc * kHid), h_sc(2 * kHc), h_bs(2 * kHc),
          h_nnw(kHid);
      for (std::size_t i = 0; i < h_res.size(); ++i)
        h_res[i] = 0.08f * std::sin(static_cast<float>(i % 1021));
      for (std::size_t i = 0; i < h_blk.size(); ++i) {
        h_blk[i] = 0.12f * std::cos(static_cast<float>(i % 709));
        h_peer[i] = 0.09f * std::sin(static_cast<float>((i + 17) % 613));
      }
      for (std::size_t i = 0; i < kHid; ++i) {
        h_pnw[i] = 0.9f + 0.01f * static_cast<float>(i % 19);
        h_nnw[i] = 1.05f - 0.01f * static_cast<float>(i % 23);
      }
      for (std::size_t i = 0; i < h_cpost.size(); ++i)
        h_cpost[i] = 0.25f + 0.03f * static_cast<float>(i % 7);
      for (std::size_t i = 0; i < h_fn.size(); ++i)
        h_fn[i] = 0.01f * std::cos(static_cast<float>(i % 311));
      for (std::size_t i = 0; i < 2 * kHc; ++i) {
        h_sc[i] = 0.4f + 0.05f * static_cast<float>(i);
        h_bs[i] = -0.1f + 0.03f * static_cast<float>(i);
      }

      auto alloc_f = [](std::size_t n) {
        float* p = nullptr;
        Require(hipMalloc(&p, n * 4) == hipSuccess, "hc_step malloc");
        return p;
      };
      float* d_res = alloc_f(h_res.size());
      float* d_blk_ref = alloc_f(h_blk.size());
      float* d_blk_got = alloc_f(h_blk.size());
      float* d_peer = alloc_f(h_peer.size());
      __half* d_peer_h = nullptr;
      Require(hipMalloc(&d_peer_h, h_peer.size() * 2) == hipSuccess, "peer_h");
      float* d_pnw = alloc_f(kHid);
      float* d_cpost = alloc_f(h_cpost.size());
      float* d_fn = alloc_f(h_fn.size());
      float* d_sc = alloc_f(2 * kHc);
      float* d_bs = alloc_f(2 * kHc);
      float* d_nnw = alloc_f(kHid);

      float* d_state_ref = alloc_f(h_res.size());
      float* d_state_got = alloc_f(h_res.size());
      float* d_mix_ref = alloc_f(kRows * 2 * kHc);
      float* d_pre_ref = alloc_f(kRows * kHc);
      float* d_post_ref = alloc_f(kRows * kHc);
      float* d_post_got = alloc_f(kRows * kHc);
      float* d_nf32_ref = alloc_f(kRows * kHid);
      float* d_nf32_got = alloc_f(kRows * kHid);
      __half *d_nf16_ref = nullptr, *d_nf16_got = nullptr;
      Require(hipMalloc(&d_nf16_ref, kRows * kHid * 2) == hipSuccess, "nf16r");
      Require(hipMalloc(&d_nf16_got, kRows * kHid * 2) == hipSuccess, "nf16g");

      Require(hipMemcpy(d_res, h_res.data(), h_res.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp res");
      Require(hipMemcpy(d_blk_ref, h_blk.data(), h_blk.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp blk ref");
      Require(hipMemcpy(d_blk_got, h_blk.data(), h_blk.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp blk got");
      Require(hipMemcpy(d_peer, h_peer.data(), h_peer.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp peer");
      Require(hy4_f32_to_f16_flat(d_peer, d_peer_h, h_peer.size()) == 1,
              "peer to f16");
      Require(hipMemcpy(d_pnw, h_pnw.data(), kHid * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp pnw");
      Require(hipMemcpy(d_cpost, h_cpost.data(), h_cpost.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp cpost");
      Require(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp fn");
      Require(hipMemcpy(d_sc, h_sc.data(), 2 * kHc * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp sc");
      Require(hipMemcpy(d_bs, h_bs.data(), 2 * kHc * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp bs");
      Require(hipMemcpy(d_nnw, h_nnw.data(), kHid * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp nnw");

      // Reference: add_rows_f16_peer + rms_norm + hc_post_norm_mix +
      //            hc_mix_batch + hc_reduce_norm_f16
      Require(hy4_add_rows_f16_peer(d_blk_ref, d_peer_h, kRows * kHid) == 1,
              "ref add peer f16");
      Require(hy4_rms_norm(d_blk_ref, d_pnw, d_blk_ref, kRows, kHid, 1e-6f) == 1,
              "ref post norm");
      Require(hy4_hc_post_norm_mix(d_res, d_blk_ref, d_cpost, d_fn, d_state_ref,
                                   d_mix_ref, kHc, kHid, kRows, 2 * kHc,
                                   1e-6f) == 1,
              "ref post norm mix");
      Require(hy4_hc_mix_batch(d_mix_ref, d_sc, d_bs, kHc, kRows, 2.0f, 1e-6f,
                               d_pre_ref, d_post_ref) == 1,
              "ref hc mix");
      Require(hy4_hc_reduce_norm_f16(d_state_ref, d_pre_ref, d_nnw, d_nf32_ref,
                                     d_nf16_ref, kHc, kHid, kRows, 1e-6f) == 1,
              "ref hc reduce norm f16");

      // Got: 1-launch hy4_hc_step_fused_f16 with peer_mode=4 (local + f16(peer))
      Require(hy4_hc_step_fused_f16(
                  d_res, d_blk_got, d_peer, /*peer_mode=*/4, d_pnw, d_cpost,
                  d_fn, d_sc, d_bs, d_nnw, d_state_got, nullptr, d_post_got,
                  d_nf32_got, d_nf16_got, kHc, kHid, kRows, 1e-6f, 2.0f,
                  1e-6f) == 1,
              "got hc_step_fused mode 4");

      std::vector<float> s_ref(h_res.size()), s_got(h_res.size());
      std::vector<float> p_ref(kRows * kHc), p_got(kRows * kHc);
      std::vector<float> n_ref(kRows * kHid), n_got(kRows * kHid);
      std::vector<std::uint16_t> nh_ref(kRows * kHid), nh_got(kRows * kHid);
      Require(hipMemcpy(s_ref.data(), d_state_ref, s_ref.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h s_ref");
      Require(hipMemcpy(s_got.data(), d_state_got, s_got.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h s_got");
      Require(hipMemcpy(p_ref.data(), d_post_ref, p_ref.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h p_ref");
      Require(hipMemcpy(p_got.data(), d_post_got, p_got.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h p_got");
      Require(hipMemcpy(n_ref.data(), d_nf32_ref, n_ref.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h n_ref");
      Require(hipMemcpy(n_got.data(), d_nf32_got, n_got.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h n_got");
      Require(hipMemcpy(nh_ref.data(), d_nf16_ref, nh_ref.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h nh_ref");
      Require(hipMemcpy(nh_got.data(), d_nf16_got, nh_got.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h nh_got");

      Require(std::memcmp(s_ref.data(), s_got.data(), s_ref.size() * 4) == 0,
              "hc_step_fused state 0-bit-diff");
      Require(std::memcmp(p_ref.data(), p_got.data(), p_ref.size() * 4) == 0,
              "hc_step_fused post 0-bit-diff");
      Require(std::memcmp(n_ref.data(), n_got.data(), n_ref.size() * 4) == 0,
              "hc_step_fused nf32 0-bit-diff");
      Require(std::memcmp(nh_ref.data(), nh_got.data(), nh_ref.size() * 2) == 0,
              "hc_step_fused nf16 0-bit-diff");

      // Also test peer_mode=3 symmetry: round(local)->f16 + peer_f32 ==
      //                                 peer_f32 + f16(local)
      Require(hy4_hc_step_fused_f16(
                  d_res, d_peer, d_blk_got, /*peer_mode=*/3, d_pnw, d_cpost,
                  d_fn, d_sc, d_bs, d_nnw, d_state_got, nullptr, d_post_got,
                  d_nf32_got, d_nf16_got, kHc, kHid, kRows, 1e-6f, 2.0f,
                  1e-6f) == 1,
              "got hc_step_fused mode 3");
      // Note: here local was d_peer and peer was d_blk_got, so mode 3 computes
      // d_blk_got + float(f16(d_peer)) — identical to d_blk_ref above!
      Require(hipMemcpy(nh_got.data(), d_nf16_got, nh_got.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h nh_got m3");
      Require(std::memcmp(nh_ref.data(), nh_got.data(), nh_ref.size() * 2) == 0,
              "hc_step_fused mode 3 0-bit-diff");

      (void)hipFree(d_nf16_got);
      (void)hipFree(d_nf16_ref);
      (void)hipFree(d_nf32_got);
      (void)hipFree(d_nf32_ref);
      (void)hipFree(d_post_got);
      (void)hipFree(d_post_ref);
      (void)hipFree(d_pre_ref);
      (void)hipFree(d_mix_ref);
      (void)hipFree(d_state_got);
      (void)hipFree(d_state_ref);
      (void)hipFree(d_nnw);
      (void)hipFree(d_bs);
      (void)hipFree(d_sc);
      (void)hipFree(d_fn);
      (void)hipFree(d_cpost);
      (void)hipFree(d_pnw);
      (void)hipFree(d_peer_h);
      (void)hipFree(d_peer);
      (void)hipFree(d_blk_got);
      (void)hipFree(d_blk_ref);
      (void)hipFree(d_res);
    }

    // Test SP2 sel u16 pack/unpack + hy4_indexer_expand_cells roundtrip
    {
      constexpr std::uint32_t kSparse = 64, kMaxP = 511, kCellS = 2048;
      std::vector<std::int32_t> h_sel(kSparse * kMaxP);
      std::vector<std::uint32_t> h_cnt(kSparse, 600u);
      for (std::uint32_t t = 0; t < kSparse; ++t) {
        for (std::uint32_t p = 0; p < kMaxP; ++p) {
          h_sel[t * kMaxP + p] =
              t == 0 && p == 510 ? -1 : static_cast<std::int32_t>(p);
        }
      }
      std::int32_t *d_sel0 = nullptr, *d_sel1 = nullptr, *d_cells = nullptr;
      std::uint32_t* d_cnt = nullptr;
      void* d_u16 = nullptr;
      const std::uint32_t tot_u16 = (kSparse * kMaxP + 1u) & ~1u;
      Require(hipMalloc(&d_sel0, h_sel.size() * 4) == hipSuccess, "sel0");
      Require(hipMalloc(&d_sel1, h_sel.size() * 4) == hipSuccess, "sel1");
      Require(hipMalloc(&d_u16, tot_u16 * 2) == hipSuccess, "u16");
      Require(hipMalloc(&d_cnt, kSparse * 4) == hipSuccess, "cnt");
      Require(hipMalloc(&d_cells, kSparse * kCellS * 4) == hipSuccess, "cells");
      Require(hipMemcpy(d_sel0, h_sel.data(), h_sel.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp sel0");
      Require(hipMemcpy(d_cnt, h_cnt.data(), kSparse * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp cnt");
      Require(hy4_sp2_pack_sel_u16(d_sel0, d_u16, kSparse * kMaxP, tot_u16) == 1,
              "pack sel u16");
      Require(hy4_sp2_unpack_sel_u16(d_u16, d_sel1, kSparse * kMaxP) == 1,
              "unpack sel u16");
      std::vector<std::int32_t> got_sel(h_sel.size());
      Require(hipMemcpy(got_sel.data(), d_sel1, got_sel.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h sel1");
      Require(got_sel == h_sel, "sp2 sel u16 roundtrip exact");
      Require(hy4_indexer_expand_cells(d_sel1, d_cnt, kSparse, kMaxP, kCellS,
                                       4u, 2048u, 2048u, d_cells) == 1,
              "expand cells");
      std::vector<std::int32_t> got_cells(kSparse * kCellS);
      Require(hipMemcpy(got_cells.data(), d_cells, got_cells.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h cells");
      Require(got_cells[0] == 0 && got_cells[3] == 3 &&
                  got_cells[kCellS + 2044] == 2048 &&
                  got_cells[kCellS + 2045] == 2049 &&
                  got_cells[kCellS + 2046] == -1,
              "expand cells values");
      (void)hipFree(d_cells);
      (void)hipFree(d_cnt);
      (void)hipFree(d_u16);
      (void)hipFree(d_sel1);
      (void)hipFree(d_sel0);
    }
  }
}

}  // namespace

int main() {
  TestHc();
  TestAttention(0);
  TestAttention(2);
  TestProjections();
  TestRouter();
  TestIndexerPool();
  TestIndexerScoresAndTopK();
  TestKvStoreAndEngram();
  TestQ8Matvec();
  TestDenseOps();
  TestDenseMatmulQ8Large();
  TestMlaSplitAndMulti();
  TestIndexerSelectMulti();
  TestF16SmallDenseAndRouted();
  TestF16AllReduce();
  TestStep5bOps();
  TestStep6Ops();
  TestStep7PrefillOps();
  std::printf("HY4_OPS_OK\n");
  return 0;
}
