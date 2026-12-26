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
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" {
int hy4_hc_reduce_norm(const float* state, const float* pre, const float* norm_w,
                       float* out, std::uint32_t hc, std::uint32_t hidden,
                       std::uint32_t tokens, float eps);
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
int hy4_f16_dense_triple(int type, const void* w1, void* out1, std::uint32_t m1,
                         const void* w2, void* out2, std::uint32_t m2,
                         const void* w3, void* out3, std::uint32_t m3,
                         const void* x, std::uint32_t n, std::uint32_t k,
                         std::uint32_t io, hipStream_t stream);
int hy4_gemv(int type, const void* w, const float* x, float* y,
             std::uint32_t m, std::uint32_t k, std::uint32_t n, void* scratch,
             hipStream_t stream);
std::uint64_t hy4_gemv_scratch_bytes(void);
int hy4_gemv_pair(int type, const void* w1, float* y1, std::uint32_t m1,
                  const void* w2, float* y2, std::uint32_t m2,
                  const float* x, std::uint32_t k, std::uint32_t n,
                  void* scratch, hipStream_t stream);
int hy4_gemv_triple(int type, const void* w1, float* y1, std::uint32_t m1,
                    const void* w2, float* y2, std::uint32_t m2,
                    const void* w3, float* y3, std::uint32_t m3,
                    const float* x, std::uint32_t k, std::uint32_t n,
                    void* scratch, hipStream_t stream);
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
void hy4_indexer_prune_debug(const std::int32_t** cand,
                             const std::uint32_t** count,
                             const float** exact, std::uint32_t* room);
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

void Step32CheckSlice(const float* got, const float* ref, std::size_t count,
                      const char* tag, const char* phase,
                      std::uint32_t token = 0xffffffffu);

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
      // Step 32 routes this short/conversation regime through
      // MlaPrefillFastKernel (kSplitD=8) even when max_keys < 512; compare
      // numerically against the legacy kSplitD=4 path.
      std::vector<float> v16(got16.size()), v8(got16.size());
      for (std::size_t i = 0; i < got16.size(); ++i) {
        v16[i] = __half2float(got16[i]);
        v8[i] = __half2float(got8[i]);
      }
      Step32CheckSlice(v16.data(), v8.data(), v16.size(),
                       "s16 mla fast vs legacy s4", "half", 0u);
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

void TestTreeSpecOps() {
  // 1. hy4_head_top2 + hy4_top2_pick_tp2: BF16 & Q8_0 across nt={1,4,12,16},
  //    both direct and simulated TP2 shard reduction.
  {
    constexpr std::uint32_t kRows = 2112u;
    constexpr std::uint32_t kCols = 512u;
    constexpr std::uint32_t kMaxT = 16u;
    std::vector<std::uint16_t> w_bf16(kRows * kCols);
    std::vector<float> w_bf16_f(kRows * kCols);
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    std::vector<Q8Blk> w_q8(kRows * (kCols / 32u));
    std::vector<float> w_q8_f(kRows * kCols);
    std::uint32_t seed = 424242u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
             8388608.0f;
    };
    for (std::uint32_t r = 0u; r < kRows; ++r) {
      for (std::uint32_t c = 0u; c < kCols; ++c) {
        const float v = 0.2f * rnd();
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &v, 4);
        const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        w_bf16[r * kCols + c] = bf;
        const std::uint32_t bf_f = static_cast<std::uint32_t>(bf) << 16;
        std::memcpy(&w_bf16_f[r * kCols + c], &bf_f, 4);
      }
      for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
        Q8Blk& blk = w_q8[r * (kCols / 32u) + b];
        const float d = 0.02f * (1.0f + std::fabs(rnd()));
        blk.d = __float2half(d);
        const float df = __half2float(blk.d);
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(std::lrintf(55.0f * rnd()));
          blk.qs[i] =
              static_cast<std::int8_t>(std::max(-127, std::min(127, q)));
          w_q8_f[r * kCols + b * 32u + i] = df * static_cast<float>(blk.qs[i]);
        }
      }
    }
    // Add an exact duplicate-weight tie between row 12 and row 1068 (> half_r)
    // to exercise tie-breaking toward smaller vocab index on t=0.
    for (std::uint32_t c = 0u; c < kCols; ++c) {
      w_bf16[1068u * kCols + c] = w_bf16[12u * kCols + c];
      w_bf16_f[1068u * kCols + c] = w_bf16_f[12u * kCols + c];
    }
    std::vector<float> h_x(kMaxT * kCols);
    for (std::uint32_t t = 0u; t < kMaxT; ++t) {
      const std::uint32_t r1 = t == 0u ? 12u : (t * 61u + 17u) % kRows;
      const std::uint32_t r2 =
          (r1 + 523u) % kRows == 1068u ? (r1 + 525u) % kRows
                                       : (r1 + 523u) % kRows;
      for (std::uint32_t c = 0u; c < kCols; ++c) {
        h_x[t * kCols + c] = 0.25f * rnd() +
                             0.9f * w_bf16_f[r1 * kCols + c] +
                             0.55f * w_bf16_f[r2 * kCols + c] +
                             0.7f * w_q8_f[r1 * kCols + c] +
                             0.42f * w_q8_f[r2 * kCols + c];
      }
    }
    void *d_wbf = nullptr, *d_wq8 = nullptr;
    float *d_x = nullptr, *d_tp0 = nullptr, *d_tp1 = nullptr, *d_tp_sum = nullptr;
    std::int32_t *d_i1 = nullptr, *d_i2 = nullptr;
    float *d_v1 = nullptr, *d_v2 = nullptr;
    Require(hipMalloc(&d_wbf, w_bf16.size() * 2) == hipSuccess, "tree wbf");
    Require(hipMalloc(&d_wq8, w_q8.size() * sizeof(Q8Blk)) == hipSuccess, "tree wq8");
    Require(hipMalloc(&d_x, h_x.size() * 4) == hipSuccess, "tree x");
    Require(hipMalloc(&d_i1, kMaxT * 4) == hipSuccess, "tree i1");
    Require(hipMalloc(&d_i2, kMaxT * 4) == hipSuccess, "tree i2");
    Require(hipMalloc(&d_v1, kMaxT * 4) == hipSuccess, "tree v1");
    Require(hipMalloc(&d_v2, kMaxT * 4) == hipSuccess, "tree v2");
    Require(hipMalloc(&d_tp0, 8u * kMaxT * 4) == hipSuccess, "tree tp0");
    Require(hipMalloc(&d_tp1, 8u * kMaxT * 4) == hipSuccess, "tree tp1");
    Require(hipMalloc(&d_tp_sum, 8u * kMaxT * 4) == hipSuccess, "tree tpsum");
    Require(hipMemcpy(d_wbf, w_bf16.data(), w_bf16.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp tree wbf");
    Require(hipMemcpy(d_wq8, w_q8.data(), w_q8.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp tree wq8");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "cp tree x");

    for (int wtype : {30, 8}) {
      const void* dw = (wtype == 30) ? d_wbf : d_wq8;
      const auto& wf = (wtype == 30) ? w_bf16_f : w_q8_f;
      const std::size_t row_b = (wtype == 30) ? (kCols * 2u)
                                              : (kCols / 32u) * sizeof(Q8Blk);
      const std::uint32_t half_r = kRows / 2u;
      for (std::uint32_t nt : {1u, 4u, 12u, 16u}) {
        std::vector<float> ref_v1(nt, -1e30f), ref_v2(nt, -1e30f);
        std::vector<std::int32_t> ref_i1(nt, -1), ref_i2(nt, -1);
        for (std::uint32_t t = 0u; t < nt; ++t) {
          for (std::uint32_t r = 0u; r < kRows; ++r) {
            float s = 0.0f;
            for (std::uint32_t c = 0u; c < kCols; ++c) {
              s += wf[r * kCols + c] *
                   __half2float(__float2half(h_x[t * kCols + c]));
            }
            if (ref_i1[t] < 0 || s > ref_v1[t] ||
                (s == ref_v1[t] && static_cast<std::int32_t>(r) < ref_i1[t])) {
              ref_v2[t] = ref_v1[t];
              ref_i2[t] = ref_i1[t];
              ref_v1[t] = s;
              ref_i1[t] = static_cast<std::int32_t>(r);
            } else if (ref_i2[t] < 0 || s > ref_v2[t] ||
                       (s == ref_v2[t] &&
                        static_cast<std::int32_t>(r) < ref_i2[t])) {
              ref_v2[t] = s;
              ref_i2[t] = static_cast<std::int32_t>(r);
            }
          }
        }
        Require(hy4_head_top2(wtype, dw, d_x, kRows, nt, kCols, d_i1, d_v1,
                              d_i2, d_v2, nullptr, 0u, nullptr) == 0,
                "hy4_head_top2 direct");
        std::vector<std::int32_t> gi1(nt), gi2(nt);
        std::vector<float> gv1(nt), gv2(nt);
        Require(hipMemcpy(gi1.data(), d_i1, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "d2h gi1");
        Require(hipMemcpy(gi2.data(), d_i2, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "d2h gi2");
        Require(hipMemcpy(gv1.data(), d_v1, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "d2h gv1");
        Require(hipMemcpy(gv2.data(), d_v2, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "d2h gv2");
        for (std::uint32_t t = 0u; t < nt; ++t) {
          Require(gi1[t] == ref_i1[t], "top2 direct idx1");
          Require(gi2[t] == ref_i2[t], "top2 direct idx2");
          RequireNear(gv1[t], ref_v1[t], 3e-2f, "top2 direct val1");
          RequireNear(gv2[t], ref_v2[t], 3e-2f, "top2 direct val2");
        }
        Require(hy4_head_top2(wtype, dw, d_x, half_r, nt, kCols, nullptr,
                              nullptr, nullptr, nullptr, d_tp0, 0u,
                              nullptr) == 0,
                "hy4_head_top2 rank0");
        Require(hy4_head_top2(
                    wtype, static_cast<const char*>(dw) + half_r * row_b, d_x,
                    half_r, nt, kCols, nullptr, nullptr, nullptr, nullptr,
                    d_tp1, 1u, nullptr) == 0,
                "hy4_head_top2 rank1");
        std::vector<float> h_tp0(8u * nt), h_tp1(8u * nt), h_tpsum(8u * nt);
        Require(hipMemcpy(h_tp0.data(), d_tp0, 8u * nt * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "d2h tp0");
        Require(hipMemcpy(h_tp1.data(), d_tp1, 8u * nt * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "d2h tp1");
        for (std::size_t i = 0u; i < h_tpsum.size(); ++i) {
          h_tpsum[i] = h_tp0[i] + h_tp1[i];
        }
        Require(hipMemcpy(d_tp_sum, h_tpsum.data(), 8u * nt * 4,
                          hipMemcpyHostToDevice) == hipSuccess,
                "h2d tpsum");
        Require(hy4_top2_pick_tp2(d_tp_sum, nt, half_r, d_i1, d_v1, d_i2,
                                  d_v2) == 1,
                "hy4_top2_pick_tp2");
        Require(hipMemcpy(gi1.data(), d_i1, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "tp2 d2h gi1");
        Require(hipMemcpy(gi2.data(), d_i2, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "tp2 d2h gi2");
        Require(hipMemcpy(gv1.data(), d_v1, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "tp2 d2h gv1");
        Require(hipMemcpy(gv2.data(), d_v2, nt * 4, hipMemcpyDeviceToHost) ==
                    hipSuccess,
                "tp2 d2h gv2");
        for (std::uint32_t t = 0u; t < nt; ++t) {
          Require(gi1[t] == ref_i1[t], "top2 tp2 idx1");
          Require(gi2[t] == ref_i2[t], "top2 tp2 idx2");
          RequireNear(gv1[t], ref_v1[t], 3e-2f, "top2 tp2 val1");
          RequireNear(gv2[t], ref_v2[t], 3e-2f, "top2 tp2 val2");
        }
      }
    }
    (void)hipFree(d_tp_sum);
    (void)hipFree(d_tp1);
    (void)hipFree(d_tp0);
    (void)hipFree(d_v2);
    (void)hipFree(d_v1);
    (void)hipFree(d_i2);
    (void)hipFree(d_i1);
    (void)hipFree(d_x);
    (void)hipFree(d_wq8);
    (void)hipFree(d_wbf);
  }

  // 2. TestTreeMlaAndIndexerBitExact: 12-node 3-branch tree vs linear per-path
  //    execution across SWA MLA, Sparse Indexer (<8192 and >=8192 pools),
  //    Sparse MLA, KV compaction, Indexer commit, and cell remapping.
  {
    constexpr std::uint32_t kT = 12u;
    constexpr std::uint32_t kDk = 576u;
    constexpr std::uint32_t kDv = 512u;
    constexpr std::uint32_t kRot = 64u;
    constexpr std::uint32_t kIdxW = 128u;
    constexpr std::uint32_t kIdxHeads = 16u;
    constexpr std::uint32_t kKpool = 4u;
    constexpr std::uint32_t kTopK = 2048u;
    constexpr std::uint32_t kMaxPools = 511u;
    constexpr std::uint32_t kCellS = 2048u;
    constexpr float kEps = 1e-6f;
    constexpr float kTheta = 10000.0f;

    const std::int32_t parents[kT] = {-1, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7, 8};
    std::uint32_t depths[kT] = {};
    std::uint64_t anc_packed[kT] = {};
    for (std::uint32_t u = 1u; u < kT; ++u) {
      const std::uint32_t p = static_cast<std::uint32_t>(parents[u]);
      depths[u] = depths[p] + 1u;
      anc_packed[u] = anc_packed[p] | (static_cast<std::uint64_t>(u) << (4u * depths[u]));
    }
    const std::vector<std::vector<std::uint32_t>> paths = {
        {0u, 1u, 3u, 6u, 9u},
        {0u, 1u, 4u, 7u, 10u},
        {0u, 2u, 5u, 8u, 11u},
    };
    std::uint32_t seed = 135791u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
             8388608.0f;
    };

    auto make_rope_q_tree = [&](const std::vector<float>& h_q_nope,
                                const std::vector<float>& h_q_pe,
                                const std::vector<std::uint32_t>& rope_pos,
                                std::uint32_t n_tok, std::uint32_t heads,
                                void* d_q_f16) {
      float* d_pe = nullptr;
      float* d_qf = nullptr;
      std::uint32_t* d_rp = nullptr;
      Require(hipMalloc(&d_pe, h_q_pe.size() * 4) == hipSuccess, "q pe");
      Require(hipMalloc(&d_qf, n_tok * heads * kDk * 4) == hipSuccess, "q f32");
      Require(hipMalloc(&d_rp, n_tok * 4) == hipSuccess, "q rp");
      Require(hipMemcpy(d_pe, h_q_pe.data(), h_q_pe.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp q pe");
      Require(hipMemcpy(d_rp, rope_pos.data(), n_tok * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp q rp");
      Require(hy4_rope_pairs_pos(d_pe, d_rp, n_tok, heads, kRot, kTheta) == 1,
              "hy4_rope_pairs_pos");
      std::vector<float> roped_pe(h_q_pe.size());
      Require(hipMemcpy(roped_pe.data(), d_pe, h_q_pe.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h roped pe");
      std::vector<float> qf(static_cast<std::size_t>(n_tok) * heads * kDk);
      for (std::uint32_t t = 0u; t < n_tok; ++t) {
        for (std::uint32_t h = 0u; h < heads; ++h) {
          float* dst = &qf[(static_cast<std::size_t>(t) * heads + h) * kDk];
          const float* nope =
              &h_q_nope[(static_cast<std::size_t>(t) * heads + h) * kDv];
          const float* pe =
              &roped_pe[(static_cast<std::size_t>(t) * heads + h) * kRot];
          std::memcpy(dst, nope, kDv * 4);
          std::memcpy(dst + kDv, pe, kRot * 4);
        }
      }
      Require(hipMemcpy(d_qf, qf.data(), qf.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp qf");
      Require(hy4_f32_to_f16_flat(d_qf, d_q_f16, qf.size()) == 1, "q f16");
      (void)hipFree(d_rp);
      (void)hipFree(d_qf);
      (void)hipFree(d_pe);
    };

    auto make_rope_q_lin = [&](const std::vector<float>& h_q_nope,
                               const std::vector<float>& h_q_pe,
                               std::uint32_t pos0, std::uint32_t n_tok,
                               std::uint32_t heads, void* d_q_f16) {
      float* d_pe = nullptr;
      float* d_qf = nullptr;
      Require(hipMalloc(&d_pe, h_q_pe.size() * 4) == hipSuccess, "lq pe");
      Require(hipMalloc(&d_qf, n_tok * heads * kDk * 4) == hipSuccess, "lq f");
      Require(hipMemcpy(d_pe, h_q_pe.data(), h_q_pe.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp lq pe");
      Require(hy4_rope_pairs(d_pe, n_tok, heads, kRot, pos0, kTheta) == 1,
              "hy4_rope_pairs");
      std::vector<float> roped_pe(h_q_pe.size());
      Require(hipMemcpy(roped_pe.data(), d_pe, h_q_pe.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h lq pe");
      std::vector<float> qf(static_cast<std::size_t>(n_tok) * heads * kDk);
      for (std::uint32_t t = 0u; t < n_tok; ++t) {
        for (std::uint32_t h = 0u; h < heads; ++h) {
          float* dst = &qf[(static_cast<std::size_t>(t) * heads + h) * kDk];
          const float* nope =
              &h_q_nope[(static_cast<std::size_t>(t) * heads + h) * kDv];
          const float* pe =
              &roped_pe[(static_cast<std::size_t>(t) * heads + h) * kRot];
          std::memcpy(dst, nope, kDv * 4);
          std::memcpy(dst + kDv, pe, kRot * 4);
        }
      }
      Require(hipMemcpy(d_qf, qf.data(), qf.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp lqf");
      Require(hy4_f32_to_f16_flat(d_qf, d_q_f16, qf.size()) == 1, "lq f16");
      (void)hipFree(d_qf);
      (void)hipFree(d_pe);
    };

    // 2a. SWA Tree MLA (heads=32, start_pos=700, ring=1024, window=512).
    {
      constexpr std::uint32_t kHeads = 32u;
      constexpr std::uint32_t kStart = 700u;
      constexpr std::uint32_t kRing = 1024u;
      constexpr std::uint32_t kWin = 512u;
      const float scale = 1.0f / std::sqrt(static_cast<float>(kDk));
      std::vector<float> h_hist_kv(kStart * kDk), h_kv_norm(kDv), h_sinks(kHeads);
      std::vector<float> h_tree_kv(kT * kDk), h_qn(kT * kHeads * kDv),
          h_qp(kT * kHeads * kRot);
      for (float& v : h_hist_kv) v = 0.5f * rnd();
      for (float& v : h_kv_norm) v = 0.8f + 0.3f * rnd();
      for (float& v : h_sinks) v = -0.5f + rnd();
      for (float& v : h_tree_kv) v = 0.5f * rnd();
      for (float& v : h_qn) v = 0.3f * rnd();
      for (float& v : h_qp) v = 0.3f * rnd();

      void *d_kv_clean = nullptr, *d_kv_tree = nullptr, *d_kv_lin = nullptr;
      void *d_q_tree = nullptr, *d_q_lin = nullptr;
      float *d_hist_kv = nullptr, *d_tkv = nullptr, *d_kvn = nullptr,
            *d_sinks = nullptr, *d_out_tree = nullptr, *d_out_lin = nullptr;
      std::uint32_t* d_rp = nullptr;
      std::int32_t* d_qpos = nullptr;
      std::uint64_t* d_anc = nullptr;
      Require(hipMalloc(&d_kv_clean, kRing * kDk * 2) == hipSuccess, "swa kvc");
      Require(hipMalloc(&d_kv_tree, kRing * kDk * 2) == hipSuccess, "swa kvt");
      Require(hipMalloc(&d_kv_lin, kRing * kDk * 2) == hipSuccess, "swa kvl");
      Require(hipMalloc(&d_q_tree, kT * kHeads * kDk * 2) == hipSuccess, "swa qt");
      Require(hipMalloc(&d_q_lin, 5u * kHeads * kDk * 2) == hipSuccess, "swa ql");
      Require(hipMalloc(&d_hist_kv, kStart * kDk * 4) == hipSuccess, "swa hkv");
      Require(hipMalloc(&d_tkv, kT * kDk * 4) == hipSuccess, "swa tkv");
      Require(hipMalloc(&d_kvn, kDv * 4) == hipSuccess, "swa kvn");
      Require(hipMalloc(&d_sinks, kHeads * 4) == hipSuccess, "swa sinks");
      Require(hipMalloc(&d_out_tree, kT * kHeads * kDv * 4) == hipSuccess, "swa ot");
      Require(hipMalloc(&d_out_lin, 5u * kHeads * kDv * 4) == hipSuccess, "swa ol");
      Require(hipMalloc(&d_rp, kT * 4) == hipSuccess, "swa rp");
      Require(hipMalloc(&d_qpos, kT * 4) == hipSuccess, "swa qp");
      Require(hipMalloc(&d_anc, kT * 8) == hipSuccess, "swa anc");
      Require(hipMemcpy(d_hist_kv, h_hist_kv.data(), h_hist_kv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp swa hkv");
      Require(hipMemcpy(d_tkv, h_tree_kv.data(), h_tree_kv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp swa tkv");
      Require(hipMemcpy(d_kvn, h_kv_norm.data(), h_kv_norm.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp swa kvn");
      Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess,
              "cp swa sinks");
      Require(hy4_kv_store_ring_f16(d_hist_kv, d_kvn, d_kv_clean, kStart, kDk,
                                    kDv, kRot, 0u, 0u, kRing, kTheta, kEps) == 1,
              "swa clean hist kv");
      Require(hipMemcpy(d_kv_tree, d_kv_clean, kRing * kDk * 2,
                        hipMemcpyDeviceToDevice) == hipSuccess,
              "cp swa kv tree");
      std::vector<std::uint32_t> rp(kT);
      std::vector<std::int32_t> qp(kT);
      for (std::uint32_t u = 0u; u < kT; ++u) {
        rp[u] = kStart + depths[u];
        qp[u] = static_cast<std::int32_t>(kStart + depths[u]);
      }
      Require(hipMemcpy(d_rp, rp.data(), kT * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa rp");
      Require(hipMemcpy(d_qpos, qp.data(), kT * 4, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa qp");
      Require(hipMemcpy(d_anc, anc_packed, kT * 8, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "cp swa anc");
      Require(hy4_kv_store_ring_f16_pos(d_tkv, d_kvn, d_rp, d_kv_tree, kT, kDk,
                                        kDv, kRot, kStart, kRing, kTheta,
                                        kEps) == 1,
              "swa tree kv");
      make_rope_q_tree(h_qn, h_qp, rp, kT, kHeads, d_q_tree);
      Require(hy4_mla_prefill_tree_f16(d_q_tree, d_kv_tree, d_qpos, d_anc,
                                       static_cast<std::int32_t>(kStart), kRing,
                                       0, kWin, nullptr, 0u, d_sinks, scale,
                                       d_out_tree, kT, kHeads, kDk, kDv) == 1,
              "swa tree mla");
      std::vector<float> got_tree(kT * kHeads * kDv);
      Require(hipMemcpy(got_tree.data(), d_out_tree, got_tree.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "d2h swa ot");

      for (const auto& path : paths) {
        const std::uint32_t plen = static_cast<std::uint32_t>(path.size());
        std::vector<float> pkv(plen * kDk), pqn(plen * kHeads * kDv),
            pqp(plen * kHeads * kRot);
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          std::memcpy(&pkv[d * kDk], &h_tree_kv[u * kDk], kDk * 4);
          std::memcpy(&pqn[d * kHeads * kDv], &h_qn[u * kHeads * kDv],
                      kHeads * kDv * 4);
          std::memcpy(&pqp[d * kHeads * kRot], &h_qp[u * kHeads * kRot],
                      kHeads * kRot * 4);
        }
        Require(hipMemcpy(d_kv_lin, d_kv_clean, kRing * kDk * 2,
                          hipMemcpyDeviceToDevice) == hipSuccess,
                "rst swa lin");
        Require(hipMemcpy(d_tkv, pkv.data(), pkv.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess,
                "cp swa pkv");
        Require(hy4_kv_store_ring_f16(d_tkv, d_kvn, d_kv_lin, plen, kDk, kDv,
                                      kRot, kStart, kStart, kRing, kTheta,
                                      kEps) == 1,
                "swa lin kv");
        make_rope_q_lin(pqn, pqp, kStart, plen, kHeads, d_q_lin);
        Require(hy4_mla_prefill_f16(d_q_lin, d_kv_lin, kRing, 0,
                                    static_cast<std::int32_t>(kStart), kWin,
                                    nullptr, 0u, d_sinks, scale, d_out_lin,
                                    plen, kHeads, kDk, kDv) == 1,
                "swa lin mla");
        std::vector<float> got_lin(plen * kHeads * kDv);
        Require(hipMemcpy(got_lin.data(), d_out_lin, got_lin.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "d2h swa ol");
        std::vector<std::int32_t> qp_lin(plen);
        std::vector<std::uint64_t> anc_lin(plen, 0ull);
        for (std::uint32_t d = 0u; d < plen; ++d) {
          qp_lin[d] = static_cast<std::int32_t>(kStart + d);
          anc_lin[d] = d == 0u ? 0ull
                               : (anc_lin[d - 1u] |
                                  (static_cast<std::uint64_t>(d) << (4u * d)));
        }
        Require(hipMemcpy(d_qpos, qp_lin.data(), plen * 4,
                          hipMemcpyHostToDevice) == hipSuccess,
                "cp swa lqp");
        Require(hipMemcpy(d_anc, anc_lin.data(), plen * 8,
                          hipMemcpyHostToDevice) == hipSuccess,
                "cp swa lanc");
        Require(hy4_mla_prefill_tree_f16(
                    d_q_lin, d_kv_lin, d_qpos, d_anc,
                    static_cast<std::int32_t>(kStart), kRing, 0, kWin, nullptr,
                    0u, d_sinks, scale, d_out_lin, plen, kHeads, kDk, kDv) == 1,
                "swa tree-lin mla");
        std::vector<float> got_tree_lin(plen * kHeads * kDv);
        Require(hipMemcpy(got_tree_lin.data(), d_out_lin, got_tree_lin.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "d2h swa otl");
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          for (std::uint32_t i = 0u; i < kHeads * kDv; ++i) {
            const float vt =
                got_tree[static_cast<std::size_t>(u) * kHeads * kDv + i];
            const float vtl =
                got_tree_lin[static_cast<std::size_t>(d) * kHeads * kDv + i];
            const float vl =
                got_lin[static_cast<std::size_t>(d) * kHeads * kDv + i];
            if (vt != vtl) {
              std::fprintf(stderr,
                           "SWA tree isolation mismatch node %u d=%u i=%u: "
                           "tree=%.9g tree_lin=%.9g\n",
                           u, d, i, vt, vtl);
              throw std::runtime_error("SWA tree 0-ulp isolation failed");
            }
            if (!(std::fabs(vt - vl) < 5e-5f)) {
              std::fprintf(stderr,
                           "SWA tree vs lin diff node %u d=%u i=%u: "
                           "tree=%.9g lin=%.9g\n",
                           u, d, i, vt, vl);
              throw std::runtime_error("SWA tree vs lin tolerance failed");
            }
          }
        }
      }
      (void)hipFree(d_anc);
      (void)hipFree(d_qpos);
      (void)hipFree(d_rp);
      (void)hipFree(d_out_lin);
      (void)hipFree(d_out_tree);
      (void)hipFree(d_sinks);
      (void)hipFree(d_kvn);
      (void)hipFree(d_tkv);
      (void)hipFree(d_hist_kv);
      (void)hipFree(d_q_lin);
      (void)hipFree(d_q_tree);
      (void)hipFree(d_kv_lin);
      (void)hipFree(d_kv_tree);
      (void)hipFree(d_kv_clean);
    }

    // 2b. Sparse Indexer + Sparse MLA + Compaction/Commit/Remap at start_pos=2502
    //     and thin-prune Sparse Indexer check at start_pos=32802 (>=8192 pools).
    {
      constexpr std::uint32_t kHeads = 16u;
      constexpr std::uint32_t kStart = 2502u;
      constexpr std::uint32_t kOldPools = kStart / kKpool;  // 625
      constexpr std::uint32_t kRingRows = 4096u;
      const float mla_scale = 1.0f / std::sqrt(static_cast<float>(kDk));
      const float idx_wscale =
          1.0f / std::sqrt(static_cast<float>(kIdxW * kIdxHeads));

      std::vector<float> h_hist_kv(kStart * kDk), h_hist_iv(kStart * kIdxW),
          h_hist_ig(kStart * kIdxW);
      std::vector<float> h_ape(kIdxW * kKpool), h_pnorm(kIdxW), h_kvn(kDv),
          h_sinks(kHeads);
      std::vector<float> h_tkv(kT * kDk), h_tiv(kT * kIdxW), h_tig(kT * kIdxW),
          h_tiq(kT * kIdxHeads * kIdxW), h_tw(kT * kIdxHeads),
          h_qn(kT * kHeads * kDv), h_qp(kT * kHeads * kRot);
      for (float& v : h_hist_kv) v = 0.4f * rnd();
      for (float& v : h_hist_iv) v = 0.4f * rnd();
      for (float& v : h_hist_ig) v = 0.4f * rnd();
      for (float& v : h_ape) v = 0.2f * rnd();
      for (float& v : h_pnorm) v = 0.8f + 0.3f * rnd();
      for (float& v : h_kvn) v = 0.8f + 0.3f * rnd();
      for (float& v : h_sinks) v = -0.3f + 0.5f * rnd();
      for (float& v : h_tkv) v = 0.4f * rnd();
      for (float& v : h_tiv) v = 0.4f * rnd();
      for (float& v : h_tig) v = 0.4f * rnd();
      for (float& v : h_tiq) v = 0.4f * rnd();
      for (float& v : h_tw) v = 0.5f + 0.3f * rnd();
      for (float& v : h_qn) v = 0.3f * rnd();
      for (float& v : h_qp) v = 0.3f * rnd();

      const std::uint32_t pool_cap = kOldPools + 16u;
      void *d_kv_clean = nullptr, *d_kv_tree = nullptr, *d_kv_lin = nullptr;
      void *d_pool16_clean = nullptr, *d_pool16_t = nullptr, *d_pool16_l = nullptr;
      void *d_q_tree = nullptr, *d_q_lin = nullptr;
      float *d_hist_kv = nullptr, *d_iv_c = nullptr, *d_ig_c = nullptr,
            *d_iv_t = nullptr, *d_ig_t = nullptr, *d_iv_l = nullptr,
            *d_ig_l = nullptr, *d_pool_c = nullptr, *d_pool_t = nullptr,
            *d_pool_l = nullptr, *d_pnorm_c = nullptr, *d_pnorm_t = nullptr,
            *d_pnorm_l = nullptr;
      float *d_ape = nullptr, *d_inorm = nullptr, *d_kvn = nullptr,
            *d_sinks = nullptr;
      float *d_tkv = nullptr, *d_tiv = nullptr, *d_tig = nullptr, *d_tiq = nullptr,
            *d_tw = nullptr, *d_liq = nullptr;
      float *d_scores = nullptr, *d_out_tree = nullptr, *d_out_lin = nullptr;
      std::int32_t *d_sel = nullptr, *d_cells_t = nullptr, *d_cells_l = nullptr;
      std::uint32_t *d_rp = nullptr, *d_npool_l = nullptr;
      std::int32_t* d_qpos = nullptr;
      std::uint64_t* d_anc = nullptr;
      Hy4IdxTreeMeta* d_meta = nullptr;

      Require(hipMalloc(&d_kv_clean, kRingRows * kDk * 2) == hipSuccess, "sp kvc");
      Require(hipMalloc(&d_kv_tree, kRingRows * kDk * 2) == hipSuccess, "sp kvt");
      Require(hipMalloc(&d_kv_lin, kRingRows * kDk * 2) == hipSuccess, "sp kvl");
      Require(hipMalloc(&d_pool16_clean, pool_cap * kIdxW * 2) == hipSuccess, "sp p16c");
      Require(hipMalloc(&d_pool16_t, pool_cap * kIdxW * 2) == hipSuccess, "sp p16t");
      Require(hipMalloc(&d_pool16_l, pool_cap * kIdxW * 2) == hipSuccess, "sp p16l");
      Require(hipMalloc(&d_q_tree, kT * kHeads * kDk * 2) == hipSuccess, "sp qt");
      Require(hipMalloc(&d_q_lin, 5u * kHeads * kDk * 2) == hipSuccess, "sp ql");
      Require(hipMalloc(&d_hist_kv, kStart * kDk * 4) == hipSuccess, "sp hkv");
      Require(hipMalloc(&d_iv_c, kRingRows * kIdxW * 4) == hipSuccess, "sp ivc");
      Require(hipMalloc(&d_ig_c, kRingRows * kIdxW * 4) == hipSuccess, "sp igc");
      Require(hipMalloc(&d_iv_t, kRingRows * kIdxW * 4) == hipSuccess, "sp ivt");
      Require(hipMalloc(&d_ig_t, kRingRows * kIdxW * 4) == hipSuccess, "sp igt");
      Require(hipMalloc(&d_iv_l, kRingRows * kIdxW * 4) == hipSuccess, "sp ivl");
      Require(hipMalloc(&d_ig_l, kRingRows * kIdxW * 4) == hipSuccess, "sp igl");
      Require(hipMalloc(&d_pool_c, pool_cap * kIdxW * 4) == hipSuccess, "sp pc");
      Require(hipMalloc(&d_pool_t, pool_cap * kIdxW * 4) == hipSuccess, "sp pt");
      Require(hipMalloc(&d_pool_l, pool_cap * kIdxW * 4) == hipSuccess, "sp pl");
      Require(hipMalloc(&d_pnorm_c, pool_cap * 4) == hipSuccess, "sp pnc");
      Require(hipMalloc(&d_pnorm_t, pool_cap * 4) == hipSuccess, "sp pnt");
      Require(hipMalloc(&d_pnorm_l, pool_cap * 4) == hipSuccess, "sp pnl");
      Require(hipMalloc(&d_ape, h_ape.size() * 4) == hipSuccess, "sp ape");
      Require(hipMalloc(&d_inorm, h_pnorm.size() * 4) == hipSuccess, "sp inorm");
      Require(hipMalloc(&d_kvn, h_kvn.size() * 4) == hipSuccess, "sp kvn");
      Require(hipMalloc(&d_sinks, h_sinks.size() * 4) == hipSuccess, "sp sinks");
      Require(hipMalloc(&d_tkv, h_tkv.size() * 4) == hipSuccess, "sp tkv");
      Require(hipMalloc(&d_tiv, h_tiv.size() * 4) == hipSuccess, "sp tiv");
      Require(hipMalloc(&d_tig, h_tig.size() * 4) == hipSuccess, "sp tig");
      Require(hipMalloc(&d_tiq, h_tiq.size() * 4) == hipSuccess, "sp tiq");
      Require(hipMalloc(&d_tw, h_tw.size() * 4) == hipSuccess, "sp tw");
      Require(hipMalloc(&d_liq, 5u * kIdxHeads * kIdxW * 4) == hipSuccess, "sp liq");
      Require(hipMalloc(&d_scores, kT * (pool_cap + 16u) * 4) == hipSuccess, "sp sc");
      Require(hipMalloc(&d_out_tree, kT * kHeads * kDv * 4) == hipSuccess, "sp ot");
      Require(hipMalloc(&d_out_lin, 5u * kHeads * kDv * 4) == hipSuccess, "sp ol");
      Require(hipMalloc(&d_sel, kT * kMaxPools * 4) == hipSuccess, "sp sel");
      Require(hipMalloc(&d_cells_t, kT * kCellS * 4) == hipSuccess, "sp cellt");
      Require(hipMalloc(&d_cells_l, 5u * kCellS * 4) == hipSuccess, "sp celll");
      Require(hipMalloc(&d_rp, kT * 4) == hipSuccess, "sp rp");
      Require(hipMalloc(&d_npool_l, 5u * 4) == hipSuccess, "sp npool");
      Require(hipMalloc(&d_qpos, kT * 4) == hipSuccess, "sp qpos");
      Require(hipMalloc(&d_anc, kT * 8) == hipSuccess, "sp anc");
      Require(hipMalloc(&d_meta, sizeof(Hy4IdxTreeMeta)) == hipSuccess, "sp meta");

      Require(hipMemcpy(d_hist_kv, h_hist_kv.data(), h_hist_kv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp hkv");
      Require(hipMemcpy(d_iv_c, h_hist_iv.data(), h_hist_iv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp hiv");
      Require(hipMemcpy(d_ig_c, h_hist_ig.data(), h_hist_ig.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp hig");
      Require(hipMemcpy(d_ape, h_ape.data(), h_ape.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp ape");
      Require(hipMemcpy(d_inorm, h_pnorm.data(), h_pnorm.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp inorm");
      Require(hipMemcpy(d_kvn, h_kvn.data(), h_kvn.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp kvn");
      Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp sinks");
      Require(hipMemcpy(d_tkv, h_tkv.data(), h_tkv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tkv");
      Require(hipMemcpy(d_tiv, h_tiv.data(), h_tiv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tiv");
      Require(hipMemcpy(d_tig, h_tig.data(), h_tig.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tig");
      Require(hipMemcpy(d_tiq, h_tiq.data(), h_tiq.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tiq");
      Require(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tw");

      Require(hy4_kv_store_ring_f16(d_hist_kv, d_kvn, d_kv_clean, kStart, kDk,
                                    kDv, kRot, 0u, 0u, 0u, kTheta, kEps) == 1,
              "sp hist kv");
      Require(hy4_indexer_pool_batch(d_iv_c, d_ig_c, d_ape, d_inorm, d_pool_c,
                                     0u, kOldPools, kKpool, kIdxW, kRot,
                                     kTheta, kEps, kRingRows) == 1,
              "sp hist pool");
      Require(hy4_indexer_sync_pool_f16(d_pool_c, d_pool16_clean, d_pnorm_c, 0u,
                                        kOldPools, kIdxW) == 1,
              "sp hist sync");

      Require(hipMemcpy(d_kv_tree, d_kv_clean, kRingRows * kDk * 2,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp kvt");
      Require(hipMemcpy(d_iv_t, d_iv_c, kRingRows * kIdxW * 4,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp ivt");
      Require(hipMemcpy(d_ig_t, d_ig_c, kRingRows * kIdxW * 4,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp igt");
      Require(hipMemcpy(d_pool_t, d_pool_c, pool_cap * kIdxW * 4,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp pt");
      Require(hipMemcpy(d_pool16_t, d_pool16_clean, pool_cap * kIdxW * 2,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp p16t");
      Require(hipMemcpy(d_pnorm_t, d_pnorm_c, pool_cap * 4,
                        hipMemcpyDeviceToDevice) == hipSuccess, "cp pnt");

      Hy4IdxTreeMeta hmeta{};
      std::uint32_t n_tree_pools = 0u;
      std::int32_t node_pool_id[kT] = {};
      for (std::uint32_t u = 0u; u < kT; ++u) node_pool_id[u] = -1;
      std::vector<std::uint32_t> rp(kT);
      std::vector<std::int32_t> qp(kT);
      for (std::uint32_t u = 0u; u < kT; ++u) {
        const std::uint32_t pos = kStart + depths[u];
        rp[u] = pos;
        qp[u] = static_cast<std::int32_t>(pos);
        hmeta.tok_pos[u] = pos;
        hmeta.rope_pos[u] = pos;
        if ((pos + 1u) % kKpool == 0u) {
          const std::uint32_t p = n_tree_pools++;
          node_pool_id[u] = static_cast<std::int32_t>(p);
          const std::uint32_t gs = pos + 1u - kKpool;
          hmeta.pool_group_start[p] = gs;
          for (std::uint32_t s = 0u; s < kKpool; ++s) {
            const std::uint32_t kp = gs + s;
            if (kp < kStart) {
              hmeta.pool_src_row[p * 8u + s] =
                  -1 - static_cast<std::int32_t>(kp % kRingRows);
              hmeta.pool_kv_slots[p * 8u + s] = static_cast<std::int32_t>(kp);
            } else {
              const std::uint32_t ad = kp - kStart;
              const std::uint32_t anc =
                  static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
              hmeta.pool_src_row[p * 8u + s] = static_cast<std::int32_t>(anc);
              hmeta.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(kStart + anc);
            }
          }
        }
        const std::uint32_t gs_o = pos - (pos % kKpool);
        const std::uint32_t tl = pos - gs_o + 1u;
        hmeta.open_tail_len[u] = tl;
        for (std::uint32_t s = 0u; s < tl; ++s) {
          const std::uint32_t kp = gs_o + s;
          if (kp < kStart) {
            hmeta.open_tail_kv[u * 8u + s] = static_cast<std::int32_t>(kp);
          } else {
            const std::uint32_t ad = kp - kStart;
            const std::uint32_t anc =
                static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
            hmeta.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(kStart + anc);
          }
        }
      }
      Require(n_tree_pools == 2u, "expected 2 sibling tree pools");
      for (std::uint32_t u = 0u; u < kT; ++u) {
        std::uint32_t amask = 0u, max_tp = 0u;
        for (std::uint32_t ad = 0u; ad <= depths[u]; ++ad) {
          const std::uint32_t anc =
              static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
          if (node_pool_id[anc] >= 0) {
            const std::uint32_t tp =
                static_cast<std::uint32_t>(node_pool_id[anc]);
            amask |= (1u << tp);
            max_tp = std::max(max_tp, tp + 1u);
          }
        }
        hmeta.anc_pool_mask[u] = amask;
        hmeta.n_pool_t[u] = kOldPools + max_tp;
      }
      Require(hipMemcpy(d_meta, &hmeta, sizeof(hmeta), hipMemcpyHostToDevice) ==
                  hipSuccess, "cp hmeta");
      Require(hipMemcpy(d_rp, rp.data(), kT * 4, hipMemcpyHostToDevice) ==
                  hipSuccess, "cp sp rp");
      Require(hipMemcpy(d_qpos, qp.data(), kT * 4, hipMemcpyHostToDevice) ==
                  hipSuccess, "cp sp qp");
      Require(hipMemcpy(d_anc, anc_packed, kT * 8, hipMemcpyHostToDevice) ==
                  hipSuccess, "cp sp anc");

      Require(hy4_kv_store_ring_f16_pos(d_tkv, d_kvn, d_rp, d_kv_tree, kT, kDk,
                                        kDv, kRot, kStart, 0u, kTheta, kEps) ==
                  1,
              "sp tree kv");
      make_rope_q_tree(h_qn, h_qp, rp, kT, kHeads, d_q_tree);
      Require(hy4_indexer_tree_prep(
                  d_tiv, d_tig, d_tiq, d_ape, d_inorm, d_iv_t, d_ig_t,
                  d_pool_t + static_cast<std::size_t>(kOldPools) * kIdxW,
                  static_cast<__half*>(d_pool16_t) +
                      static_cast<std::size_t>(kOldPools) * kIdxW,
                  d_pnorm_t + kOldPools, d_meta, kT, n_tree_pools, kOldPools,
                  kIdxHeads, kKpool, kIdxW, kRot, kTheta, kEps) == 1,
              "sp tree idx prep");
      const std::uint32_t pool_stride_t = ((kOldPools + n_tree_pools) + 7u) & ~7u;
      Require(hy4_indexer_tree_select_f16pool(
                  d_tiq, d_tw, d_pool_t, d_pool16_t, d_pnorm_t, d_meta, kT,
                  kOldPools, n_tree_pools, pool_stride_t, kIdxHeads, kIdxW,
                  idx_wscale, kMaxPools, kTopK, kKpool, kCellS, d_scores, d_sel,
                  d_cells_t) == 1,
              "sp tree idx sel");
      Require(hy4_mla_prefill_tree_f16(
                  d_q_tree, d_kv_tree, d_qpos, d_anc,
                  static_cast<std::int32_t>(kStart), kRingRows, 0, 0u,
                  d_cells_t, kCellS, d_sinks, mla_scale, d_out_tree, kT, kHeads,
                  kDk, kDv) == 1,
              "sp tree mla");
      std::vector<float> got_tree(kT * kHeads * kDv);
      Require(hipMemcpy(got_tree.data(), d_out_tree, got_tree.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess, "d2h sp ot");

      for (const auto& path : paths) {
        const std::uint32_t plen = static_cast<std::uint32_t>(path.size());
        std::vector<float> pkv(plen * kDk), piv(plen * kIdxW),
            pig(plen * kIdxW), piq(plen * kIdxHeads * kIdxW),
            pw(plen * kIdxHeads), pqn(plen * kHeads * kDv),
            pqp(plen * kHeads * kRot);
        std::vector<std::uint32_t> np_h(plen);
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          std::memcpy(&pkv[d * kDk], &h_tkv[u * kDk], kDk * 4);
          std::memcpy(&piv[d * kIdxW], &h_tiv[u * kIdxW], kIdxW * 4);
          std::memcpy(&pig[d * kIdxW], &h_tig[u * kIdxW], kIdxW * 4);
          std::memcpy(&piq[d * kIdxHeads * kIdxW], &h_tiq[u * kIdxHeads * kIdxW],
                      kIdxHeads * kIdxW * 4);
          std::memcpy(&pw[d * kIdxHeads], &h_tw[u * kIdxHeads], kIdxHeads * 4);
          std::memcpy(&pqn[d * kHeads * kDv], &h_qn[u * kHeads * kDv],
                      kHeads * kDv * 4);
          std::memcpy(&pqp[d * kHeads * kRot], &h_qp[u * kHeads * kRot],
                      kHeads * kRot * 4);
          np_h[d] = (kStart + d + 1u) / kKpool;
        }
        Require(hipMemcpy(d_kv_lin, d_kv_clean, kRingRows * kDk * 2,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp kvl");
        Require(hipMemcpy(d_iv_l, d_iv_c, kRingRows * kIdxW * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp ivl");
        Require(hipMemcpy(d_ig_l, d_ig_c, kRingRows * kIdxW * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp igl");
        Require(hipMemcpy(d_pool_l, d_pool_c, pool_cap * kIdxW * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp pl");
        Require(hipMemcpy(d_pool16_l, d_pool16_clean, pool_cap * kIdxW * 2,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp p16l");
        Require(hipMemcpy(d_pnorm_l, d_pnorm_c, pool_cap * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst sp pnl");
        Require(hipMemcpy(d_tkv, pkv.data(), pkv.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp pkv");
        Require(hipMemcpy(d_tiv, piv.data(), piv.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp piv");
        Require(hipMemcpy(d_tig, pig.data(), pig.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp pig");
        Require(hipMemcpy(d_liq, piq.data(), piq.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp piq");
        Require(hipMemcpy(d_tw, pw.data(), pw.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp pw");
        Require(hipMemcpy(d_npool_l, np_h.data(), plen * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp sp npool");

        Require(hy4_kv_store_ring_f16(d_tkv, d_kvn, d_kv_lin, plen, kDk, kDv,
                                      kRot, kStart, kStart, 0u, kTheta, kEps) ==
                    1,
                "sp lin kv");
        make_rope_q_lin(pqn, pqp, kStart, plen, kHeads, d_q_lin);
        Require(hy4_indexer_store_chunk(d_tiv, d_tig, d_iv_l, d_ig_l, plen,
                                        kIdxW, kStart, kRingRows) == 1,
                "sp lin idx store");
        Require(hy4_indexer_pool_batch(
                    d_iv_l, d_ig_l, d_ape, d_inorm,
                    d_pool_l + static_cast<std::size_t>(kOldPools) * kIdxW,
                    2500u, 1u, kKpool, kIdxW, kRot, kTheta, kEps,
                    kRingRows) == 1,
                "sp lin idx pool");
        Require(hy4_indexer_sync_pool_f16(d_pool_l, d_pool16_l, d_pnorm_l,
                                          kOldPools, kOldPools + 1u, kIdxW) ==
                    1,
                "sp lin sync");
        Require(hy4_rope_tail_tokens(d_liq, plen, kIdxHeads, kIdxW, kRot,
                                     kStart, kTheta) == 1,
                "sp lin iq rope");
        Require(hy4_indexer_select_batch_f16pool(
                    d_liq, d_tw, d_pool_l, d_pool16_l, d_pnorm_l, d_npool_l,
                    plen, kOldPools + 1u, kIdxHeads, kIdxW, idx_wscale,
                    kMaxPools, kTopK, kKpool, kStart, kCellS, d_scores, d_sel,
                    d_cells_l) == 1,
                "sp lin sel");
        Require(hy4_mla_prefill_f16(
                    d_q_lin, d_kv_lin, kRingRows, 0,
                    static_cast<std::int32_t>(kStart), 0u, d_cells_l, kCellS,
                    d_sinks, mla_scale, d_out_lin, plen, kHeads, kDk, kDv) == 1,
                "sp lin mla");
        std::vector<float> got_lin(plen * kHeads * kDv);
        Require(hipMemcpy(got_lin.data(), d_out_lin, got_lin.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess, "d2h sp ol");
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          for (std::uint32_t i = 0u; i < kHeads * kDv; ++i) {
            if (got_tree[static_cast<std::size_t>(u) * kHeads * kDv + i] !=
                got_lin[static_cast<std::size_t>(d) * kHeads * kDv + i]) {
              std::fprintf(stderr, "Sparse tree vs lin mismatch node %u d=%u i=%u\n",
                           u, d, i);
              throw std::runtime_error("Sparse tree 0-ulp parity failed");
            }
          }
        }
      }

      // 2c. Commit secondary branch paths[2] = {0, 2, 5, 8, 11}: verify KV
      //     compaction, indexer commit, and cell remapping are 100% bit-exact
      //     with linear paths[2] (which is still loaded in *_lin buffers).
      Require(hipMemcpy(d_tiv, h_tiv.data(), h_tiv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "restore tiv");
      Require(hipMemcpy(d_tig, h_tig.data(), h_tig.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "restore tig");
      const auto& p2 = paths[2];
      Hy4TreeKvCompactMeta kv_meta{};
      kv_meta.caches[0] = d_kv_tree;
      kv_meta.ring_cap[0] = 0u;
      for (std::uint32_t d = 0u; d < 5u; ++d) kv_meta.accepted_nodes[d] = p2[d];
      Require(hy4_compact_tree_kv_f16(&kv_meta, 1u, kStart, 5u, kDk) == 1,
              "hy4_compact_tree_kv_f16");

      Hy4IdxTreeCommitMeta cmeta{};
      cmeta.src_iv[0] = d_tiv;
      cmeta.src_ig[0] = d_tig;
      cmeta.ape[0] = d_ape;
      cmeta.norm_weight[0] = d_inorm;
      cmeta.dst_iv[0] = d_iv_t;
      cmeta.dst_ig[0] = d_ig_t;
      cmeta.pool_out[0] = d_pool_t + static_cast<std::size_t>(kOldPools) * kIdxW;
      cmeta.pool_f16_out[0] = static_cast<__half*>(d_pool16_t) +
                              static_cast<std::size_t>(kOldPools) * kIdxW;
      cmeta.pool_norm_out[0] = d_pnorm_t + kOldPools;
      cmeta.theta_base[0] = kTheta;
      for (std::uint32_t d = 0u; d < 5u; ++d) cmeta.accepted_nodes[d] = p2[d];
      Require(hy4_indexer_commit_tree(&cmeta, 1u, 5u, kStart, 2500u, 1u, kKpool,
                                      kIdxW, kRot, kEps, kRingRows) == 1,
              "hy4_indexer_commit_tree");

      std::vector<std::uint16_t> h_kvt(5u * kDk), h_kvl(5u * kDk);
      Require(hipMemcpy(h_kvt.data(),
                        static_cast<const std::uint16_t*>(d_kv_tree) +
                            static_cast<std::size_t>(kStart) * kDk,
                        h_kvt.size() * 2, hipMemcpyDeviceToHost) == hipSuccess,
              "d2h cmp kvt");
      Require(hipMemcpy(h_kvl.data(),
                        static_cast<const std::uint16_t*>(d_kv_lin) +
                            static_cast<std::size_t>(kStart) * kDk,
                        h_kvl.size() * 2, hipMemcpyDeviceToHost) == hipSuccess,
              "d2h cmp kvl");
      Require(h_kvt == h_kvl, "compact tree kv exact");

      std::vector<float> h_pt(kIdxW), h_pl(kIdxW), h_nt(1), h_nl(1);
      std::vector<std::uint16_t> h_p16t(kIdxW), h_p16l(kIdxW);
      Require(hipMemcpy(h_pt.data(),
                        d_pool_t + static_cast<std::size_t>(kOldPools) * kIdxW,
                        kIdxW * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h pt");
      Require(hipMemcpy(h_pl.data(),
                        d_pool_l + static_cast<std::size_t>(kOldPools) * kIdxW,
                        kIdxW * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h pl");
      Require(hipMemcpy(h_p16t.data(),
                        static_cast<const std::uint16_t*>(d_pool16_t) +
                            static_cast<std::size_t>(kOldPools) * kIdxW,
                        kIdxW * 2, hipMemcpyDeviceToHost) == hipSuccess, "d2h p16t");
      Require(hipMemcpy(h_p16l.data(),
                        static_cast<const std::uint16_t*>(d_pool16_l) +
                            static_cast<std::size_t>(kOldPools) * kIdxW,
                        kIdxW * 2, hipMemcpyDeviceToHost) == hipSuccess, "d2h p16l");
      Require(hipMemcpy(h_nt.data(), d_pnorm_t + kOldPools, 4,
                        hipMemcpyDeviceToHost) == hipSuccess, "d2h pnt");
      Require(hipMemcpy(h_nl.data(), d_pnorm_l + kOldPools, 4,
                        hipMemcpyDeviceToHost) == hipSuccess, "d2h pnl");
      Require(h_pt == h_pl, "commit tree pool f32 exact");
      Require(h_p16t == h_p16l, "commit tree pool f16 exact");
      Require(h_nt[0] == h_nl[0], "commit tree pool norm exact");

      std::int32_t node_to_depth[kT];
      for (std::uint32_t u = 0u; u < kT; ++u) node_to_depth[u] = -1;
      for (std::uint32_t d = 0u; d < 5u; ++d) {
        node_to_depth[p2[d]] = static_cast<std::int32_t>(d);
      }
      Require(hy4_remap_tree_cells(
                  d_cells_t + static_cast<std::size_t>(p2[4]) * kCellS, kCellS,
                  kStart, kT, node_to_depth) == 1,
              "hy4_remap_tree_cells");
      std::vector<std::int32_t> h_ct(kCellS), h_cl(kCellS);
      Require(hipMemcpy(h_ct.data(),
                        d_cells_t + static_cast<std::size_t>(p2[4]) * kCellS,
                        kCellS * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h ct");
      Require(hipMemcpy(h_cl.data(),
                        d_cells_l + static_cast<std::size_t>(4u) * kCellS,
                        kCellS * 4, hipMemcpyDeviceToHost) == hipSuccess, "d2h cl");
      Require(h_ct == h_cl, "remap tree cells exact");

      (void)hipFree(d_meta);
      (void)hipFree(d_anc);
      (void)hipFree(d_qpos);
      (void)hipFree(d_npool_l);
      (void)hipFree(d_rp);
      (void)hipFree(d_cells_l);
      (void)hipFree(d_cells_t);
      (void)hipFree(d_sel);
      (void)hipFree(d_out_lin);
      (void)hipFree(d_out_tree);
      (void)hipFree(d_scores);
      (void)hipFree(d_liq);
      (void)hipFree(d_tw);
      (void)hipFree(d_tiq);
      (void)hipFree(d_tig);
      (void)hipFree(d_tiv);
      (void)hipFree(d_tkv);
      (void)hipFree(d_sinks);
      (void)hipFree(d_kvn);
      (void)hipFree(d_inorm);
      (void)hipFree(d_ape);
      (void)hipFree(d_pnorm_l);
      (void)hipFree(d_pnorm_t);
      (void)hipFree(d_pnorm_c);
      (void)hipFree(d_pool_l);
      (void)hipFree(d_pool_t);
      (void)hipFree(d_pool_c);
      (void)hipFree(d_ig_l);
      (void)hipFree(d_iv_l);
      (void)hipFree(d_ig_t);
      (void)hipFree(d_iv_t);
      (void)hipFree(d_ig_c);
      (void)hipFree(d_iv_c);
      (void)hipFree(d_hist_kv);
      (void)hipFree(d_q_lin);
      (void)hipFree(d_q_tree);
      (void)hipFree(d_pool16_l);
      (void)hipFree(d_pool16_t);
      (void)hipFree(d_pool16_clean);
      (void)hipFree(d_kv_lin);
      (void)hipFree(d_kv_tree);
      (void)hipFree(d_kv_clean);
    }

    // 2d. Thin-prune Sparse Indexer path (start_pos = 32802 => 8200 pools >= 8192).
    {
      constexpr std::uint32_t kStart = 32802u;
      constexpr std::uint32_t kOldPools = kStart / kKpool;  // 8200
      constexpr std::uint32_t kRingRows = 256u;
      const float idx_wscale =
          1.0f / std::sqrt(static_cast<float>(kIdxW * kIdxHeads));
      const std::uint32_t pool_cap = kOldPools + 16u;
      std::vector<float> h_st_iv(kRingRows * kIdxW), h_st_ig(kRingRows * kIdxW),
          h_pool(pool_cap * kIdxW, 0.0f), h_ape(kIdxW * kKpool),
          h_inorm(kIdxW), h_tiv(kT * kIdxW), h_tig(kT * kIdxW),
          h_tiq(kT * kIdxHeads * kIdxW), h_tw(kT * kIdxHeads);
      for (float& v : h_st_iv) v = 0.4f * rnd();
      for (float& v : h_st_ig) v = 0.4f * rnd();
      for (std::size_t i = 0u; i < static_cast<std::size_t>(kOldPools) * kIdxW;
           ++i) {
        h_pool[i] = 0.25f * rnd();
      }
      for (float& v : h_ape) v = 0.2f * rnd();
      for (float& v : h_inorm) v = 0.8f + 0.3f * rnd();
      for (float& v : h_tiv) v = 0.4f * rnd();
      for (float& v : h_tig) v = 0.4f * rnd();
      for (float& v : h_tiq) v = 0.4f * rnd();
      for (float& v : h_tw) v = 0.5f + 0.3f * rnd();

      void *d_pool16 = nullptr, *d_pool16_l = nullptr;
      float *d_iv = nullptr, *d_ig = nullptr, *d_pool = nullptr,
            *d_pool_l = nullptr, *d_pnorm = nullptr, *d_pnorm_l = nullptr,
            *d_ape = nullptr, *d_inorm = nullptr, *d_tiv = nullptr,
            *d_tig = nullptr, *d_tiq = nullptr, *d_tw = nullptr,
            *d_scores = nullptr;
      std::int32_t *d_sel = nullptr, *d_cells_t = nullptr, *d_cells_l = nullptr;
      std::uint32_t* d_npool_l = nullptr;
      Hy4IdxTreeMeta* d_meta = nullptr;

      const std::uint32_t pool_stride_t = ((kOldPools + 2u) + 7u) & ~7u;
      Require(hipMalloc(&d_iv, kRingRows * kIdxW * 4) == hipSuccess, "tp iv");
      Require(hipMalloc(&d_ig, kRingRows * kIdxW * 4) == hipSuccess, "tp ig");
      Require(hipMalloc(&d_pool, pool_cap * kIdxW * 4) == hipSuccess, "tp p");
      Require(hipMalloc(&d_pool_l, pool_cap * kIdxW * 4) == hipSuccess, "tp pl");
      Require(hipMalloc(&d_pool16, pool_cap * kIdxW * 2) == hipSuccess, "tp p16");
      Require(hipMalloc(&d_pool16_l, pool_cap * kIdxW * 2) == hipSuccess, "tp p16l");
      Require(hipMalloc(&d_pnorm, pool_cap * 4) == hipSuccess, "tp pn");
      Require(hipMalloc(&d_pnorm_l, pool_cap * 4) == hipSuccess, "tp pnl");
      Require(hipMalloc(&d_ape, h_ape.size() * 4) == hipSuccess, "tp ape");
      Require(hipMalloc(&d_inorm, h_inorm.size() * 4) == hipSuccess, "tp inorm");
      Require(hipMalloc(&d_tiv, h_tiv.size() * 4) == hipSuccess, "tp tiv");
      Require(hipMalloc(&d_tig, h_tig.size() * 4) == hipSuccess, "tp tig");
      Require(hipMalloc(&d_tiq, h_tiq.size() * 4) == hipSuccess, "tp tiq");
      Require(hipMalloc(&d_tw, h_tw.size() * 4) == hipSuccess, "tp tw");
      Require(hipMalloc(&d_scores, kT * pool_stride_t * 4) == hipSuccess, "tp sc");
      Require(hipMalloc(&d_sel, kT * kMaxPools * 4) == hipSuccess, "tp sel");
      Require(hipMalloc(&d_cells_t, kT * kCellS * 4) == hipSuccess, "tp ct");
      Require(hipMalloc(&d_cells_l, 5u * kCellS * 4) == hipSuccess, "tp cl");
      Require(hipMalloc(&d_npool_l, 5u * 4) == hipSuccess, "tp npl");
      Require(hipMalloc(&d_meta, sizeof(Hy4IdxTreeMeta)) == hipSuccess, "tp meta");

      Require(hipMemcpy(d_iv, h_st_iv.data(), h_st_iv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp iv");
      Require(hipMemcpy(d_ig, h_st_ig.data(), h_st_ig.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp ig");
      Require(hipMemcpy(d_pool, h_pool.data(), h_pool.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp p");
      Require(hipMemcpy(d_ape, h_ape.data(), h_ape.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp ape");
      Require(hipMemcpy(d_inorm, h_inorm.data(), h_inorm.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp inorm");
      Require(hipMemcpy(d_tiv, h_tiv.data(), h_tiv.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp tiv");
      Require(hipMemcpy(d_tig, h_tig.data(), h_tig.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp tig");
      Require(hipMemcpy(d_tiq, h_tiq.data(), h_tiq.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp tiq");
      Require(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * 4,
                        hipMemcpyHostToDevice) == hipSuccess, "cp tp tw");
      Require(hy4_indexer_sync_pool_f16(d_pool, d_pool16, d_pnorm, 0u,
                                        kOldPools, kIdxW) == 1,
              "tp sync");

      Hy4IdxTreeMeta hmeta{};
      std::uint32_t n_tree_pools = 0u;
      std::int32_t node_pool_id[kT] = {};
      for (std::uint32_t u = 0u; u < kT; ++u) node_pool_id[u] = -1;
      for (std::uint32_t u = 0u; u < kT; ++u) {
        const std::uint32_t pos = kStart + depths[u];
        hmeta.tok_pos[u] = pos;
        hmeta.rope_pos[u] = pos;
        if ((pos + 1u) % kKpool == 0u) {
          const std::uint32_t p = n_tree_pools++;
          node_pool_id[u] = static_cast<std::int32_t>(p);
          const std::uint32_t gs = pos + 1u - kKpool;
          hmeta.pool_group_start[p] = gs;
          for (std::uint32_t s = 0u; s < kKpool; ++s) {
            const std::uint32_t kp = gs + s;
            if (kp < kStart) {
              hmeta.pool_src_row[p * 8u + s] =
                  -1 - static_cast<std::int32_t>(kp % kRingRows);
              hmeta.pool_kv_slots[p * 8u + s] = static_cast<std::int32_t>(kp);
            } else {
              const std::uint32_t ad = kp - kStart;
              const std::uint32_t anc =
                  static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
              hmeta.pool_src_row[p * 8u + s] = static_cast<std::int32_t>(anc);
              hmeta.pool_kv_slots[p * 8u + s] =
                  static_cast<std::int32_t>(kStart + anc);
            }
          }
        }
        const std::uint32_t gs_o = pos - (pos % kKpool);
        const std::uint32_t tl = pos - gs_o + 1u;
        hmeta.open_tail_len[u] = tl;
        for (std::uint32_t s = 0u; s < tl; ++s) {
          const std::uint32_t kp = gs_o + s;
          if (kp < kStart) {
            hmeta.open_tail_kv[u * 8u + s] = static_cast<std::int32_t>(kp);
          } else {
            const std::uint32_t ad = kp - kStart;
            const std::uint32_t anc =
                static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
            hmeta.open_tail_kv[u * 8u + s] =
                static_cast<std::int32_t>(kStart + anc);
          }
        }
      }
      for (std::uint32_t u = 0u; u < kT; ++u) {
        std::uint32_t amask = 0u, max_tp = 0u;
        for (std::uint32_t ad = 0u; ad <= depths[u]; ++ad) {
          const std::uint32_t anc =
              static_cast<std::uint32_t>((anc_packed[u] >> (4u * ad)) & 0xfu);
          if (node_pool_id[anc] >= 0) {
            const std::uint32_t tp =
                static_cast<std::uint32_t>(node_pool_id[anc]);
            amask |= (1u << tp);
            max_tp = std::max(max_tp, tp + 1u);
          }
        }
        hmeta.anc_pool_mask[u] = amask;
        hmeta.n_pool_t[u] = kOldPools + max_tp;
      }
      Require(hipMemcpy(d_meta, &hmeta, sizeof(hmeta), hipMemcpyHostToDevice) ==
                  hipSuccess, "cp tp meta");
      Require(hy4_indexer_tree_prep(
                  d_tiv, d_tig, d_tiq, d_ape, d_inorm, d_iv, d_ig,
                  d_pool + static_cast<std::size_t>(kOldPools) * kIdxW,
                  static_cast<__half*>(d_pool16) +
                      static_cast<std::size_t>(kOldPools) * kIdxW,
                  d_pnorm + kOldPools, d_meta, kT, n_tree_pools, kOldPools,
                  kIdxHeads, kKpool, kIdxW, kRot, kTheta, kEps) == 1,
              "tp tree prep");
      Require(hy4_indexer_tree_select_f16pool(
                  d_tiq, d_tw, d_pool, d_pool16, d_pnorm, d_meta, kT, kOldPools,
                  n_tree_pools, pool_stride_t, kIdxHeads, kIdxW, idx_wscale,
                  kMaxPools, kTopK, kKpool, kCellS, d_scores, d_sel,
                  d_cells_t) == 1,
              "tp tree sel");

      for (const auto& path : paths) {
        const std::uint32_t plen = static_cast<std::uint32_t>(path.size());
        std::vector<float> piv(plen * kIdxW), pig(plen * kIdxW),
            piq(plen * kIdxHeads * kIdxW), pw(plen * kIdxHeads);
        std::vector<std::uint32_t> np_h(plen);
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          std::memcpy(&piv[d * kIdxW], &h_tiv[u * kIdxW], kIdxW * 4);
          std::memcpy(&pig[d * kIdxW], &h_tig[u * kIdxW], kIdxW * 4);
          std::memcpy(&piq[d * kIdxHeads * kIdxW], &h_tiq[u * kIdxHeads * kIdxW],
                      kIdxHeads * kIdxW * 4);
          std::memcpy(&pw[d * kIdxHeads], &h_tw[u * kIdxHeads], kIdxHeads * 4);
          np_h[d] = (kStart + d + 1u) / kKpool;
        }
        Require(hipMemcpy(d_iv, h_st_iv.data(), h_st_iv.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "rst tp iv");
        Require(hipMemcpy(d_ig, h_st_ig.data(), h_st_ig.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "rst tp ig");
        Require(hipMemcpy(d_pool_l, d_pool, kOldPools * kIdxW * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst tp pl");
        Require(hipMemcpy(d_pool16_l, d_pool16, kOldPools * kIdxW * 2,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst tp p16l");
        Require(hipMemcpy(d_pnorm_l, d_pnorm, kOldPools * 4,
                          hipMemcpyDeviceToDevice) == hipSuccess, "rst tp pnl");
        Require(hipMemcpy(d_tiv, piv.data(), piv.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp tp piv");
        Require(hipMemcpy(d_tig, pig.data(), pig.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp tp pig");
        Require(hipMemcpy(d_tiq, piq.data(), piq.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp tp piq");
        Require(hipMemcpy(d_tw, pw.data(), pw.size() * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp tp pw");
        Require(hipMemcpy(d_npool_l, np_h.data(), plen * 4,
                          hipMemcpyHostToDevice) == hipSuccess, "cp tp npl");
        Require(hy4_indexer_store_chunk(d_tiv, d_tig, d_iv, d_ig, plen, kIdxW,
                                        kStart, kRingRows) == 1, "tp l store");
        Require(hy4_indexer_pool_batch(
                    d_iv, d_ig, d_ape, d_inorm,
                    d_pool_l + static_cast<std::size_t>(kOldPools) * kIdxW,
                    32800u, 1u, kKpool, kIdxW, kRot, kTheta, kEps,
                    kRingRows) == 1, "tp l pool");
        Require(hy4_indexer_sync_pool_f16(d_pool_l, d_pool16_l, d_pnorm_l,
                                          kOldPools, kOldPools + 1u, kIdxW) ==
                    1,
                "tp l sync");
        Require(hy4_rope_tail_tokens(d_tiq, plen, kIdxHeads, kIdxW, kRot,
                                     kStart, kTheta) == 1, "tp l rope");
        Require(hy4_indexer_select_batch_f16pool(
                    d_tiq, d_tw, d_pool_l, d_pool16_l, d_pnorm_l, d_npool_l,
                    plen, kOldPools + 1u, kIdxHeads, kIdxW, idx_wscale,
                    kMaxPools, kTopK, kKpool, kStart, kCellS, d_scores, d_sel,
                    d_cells_l) == 1, "tp l sel");
        std::vector<std::int32_t> h_cl(plen * kCellS);
        std::vector<std::int32_t> h_ct_row(kCellS);
        Require(hipMemcpy(h_cl.data(), d_cells_l, h_cl.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess, "d2h tp cl");
        std::int32_t map[kT];
        for (std::uint32_t u = 0u; u < kT; ++u) map[u] = -1;
        for (std::uint32_t d = 0u; d < plen; ++d) {
          map[path[d]] = static_cast<std::int32_t>(d);
        }
        for (std::uint32_t d = 0u; d < plen; ++d) {
          const std::uint32_t u = path[d];
          Require(hipMemcpy(h_ct_row.data(),
                            d_cells_t + static_cast<std::size_t>(u) * kCellS,
                            kCellS * 4, hipMemcpyDeviceToHost) == hipSuccess,
                  "d2h tp ct");
          for (std::int32_t& c : h_ct_row) {
            if (c >= static_cast<std::int32_t>(kStart) &&
                c < static_cast<std::int32_t>(kStart + kT)) {
              const std::int32_t md = map[c - static_cast<std::int32_t>(kStart)];
              c = md >= 0 ? (static_cast<std::int32_t>(kStart) + md) : -1;
            }
          }
          for (std::uint32_t j = 0u; j < kCellS; ++j) {
            if (h_ct_row[j] != h_cl[static_cast<std::size_t>(d) * kCellS + j]) {
              std::fprintf(stderr,
                           "Thin-prune cell mismatch node %u d=%u j=%u got=%d want=%d\n",
                           u, d, j, h_ct_row[j],
                           h_cl[static_cast<std::size_t>(d) * kCellS + j]);
              throw std::runtime_error("Thin-prune tree cell parity failed");
            }
          }
        }
      }

      (void)hipFree(d_meta);
      (void)hipFree(d_npool_l);
      (void)hipFree(d_cells_l);
      (void)hipFree(d_cells_t);
      (void)hipFree(d_sel);
      (void)hipFree(d_scores);
      (void)hipFree(d_tw);
      (void)hipFree(d_tiq);
      (void)hipFree(d_tig);
      (void)hipFree(d_tiv);
      (void)hipFree(d_inorm);
      (void)hipFree(d_ape);
      (void)hipFree(d_pnorm_l);
      (void)hipFree(d_pnorm);
      (void)hipFree(d_pool16_l);
      (void)hipFree(d_pool16);
      (void)hipFree(d_pool_l);
      (void)hipFree(d_pool);
      (void)hipFree(d_ig);
      (void)hipFree(d_iv);
    }
  }
}

void TestStep9P2Ops() {
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  static_assert(sizeof(Q8Blk) == 34);

  auto make_q8 = [](std::uint32_t rows, std::uint32_t cols, std::uint32_t seed,
                    std::vector<Q8Blk>* raw, std::vector<float>* dec) {
    const std::uint32_t nb = cols / 32u;
    raw->resize(static_cast<std::size_t>(rows) * nb);
    dec->resize(static_cast<std::size_t>(rows) * cols);
    for (std::uint32_t r = 0u; r < rows; ++r) {
      for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::size_t bi = static_cast<std::size_t>(r) * nb + b;
        Q8Blk blk{};
        blk.d = __float2half(0.0025f * static_cast<float>(1u + ((seed + r + b) % 5u)));
        const float df = __half2float(blk.d);
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(((seed + r * 37u + b * 13u + i * 7u) % 29u)) - 14;
          blk.qs[i] = static_cast<std::int8_t>(q);
          (*dec)[bi * 32u + static_cast<std::size_t>(i)] = df * static_cast<float>(q);
        }
        (*raw)[bi] = blk;
      }
    }
  };

  // 1. hy4_hc_step_fused_f16 with out_norm_f16 == nullptr (T=1,8) and non-null (T=12,24),
  //    plus terminal/no-next branch (next_fn_w == nullptr).
  for (std::uint32_t kRows : {1u, 8u, 12u, 24u}) {
    constexpr std::uint32_t kHc = 4u, kHid = 3072u;
    std::vector<float> h_res(static_cast<std::size_t>(kRows) * kHc * kHid),
        h_blk(static_cast<std::size_t>(kRows) * kHid),
        h_pnw(kHid), h_cpost(static_cast<std::size_t>(kRows) * kHc),
        h_fn(2u * kHc * kHc * kHid), h_sc(2u * kHc), h_bs(2u * kHc), h_nnw(kHid);
    for (std::size_t i = 0; i < h_res.size(); ++i) {
      h_res[i] = 0.08f * std::sin(static_cast<float>((i % 997u) + 1u));
    }
    for (std::size_t i = 0; i < h_blk.size(); ++i) {
      h_blk[i] = 0.07f * std::cos(static_cast<float>((i % 883u) + 1u));
    }
    for (std::uint32_t i = 0; i < kHid; ++i) {
      h_pnw[i] = 0.9f + 0.1f * std::sin(0.03f * static_cast<float>(i));
      h_nnw[i] = 0.85f + 0.12f * std::cos(0.02f * static_cast<float>(i));
    }
    for (std::size_t i = 0; i < h_cpost.size(); ++i) {
      h_cpost[i] = 0.25f + 0.08f * static_cast<float>(i % 7u);
    }
    for (std::size_t i = 0; i < h_fn.size(); ++i) {
      h_fn[i] = 0.004f * std::sin(0.017f * static_cast<float>((i % 733u) + 1u));
    }
    for (std::uint32_t i = 0; i < 2u * kHc; ++i) {
      h_sc[i] = 0.15f + 0.02f * static_cast<float>(i);
      h_bs[i] = -0.1f + 0.05f * static_cast<float>(i);
    }

    float *d_res = nullptr, *d_blk_ref = nullptr, *d_blk_got = nullptr,
          *d_pnw = nullptr, *d_cpost = nullptr, *d_fn = nullptr, *d_sc = nullptr,
          *d_bs = nullptr, *d_nnw = nullptr, *d_state_ref = nullptr,
          *d_state_got = nullptr, *d_mix_ref = nullptr, *d_pre_ref = nullptr,
          *d_post_ref = nullptr, *d_post_got = nullptr, *d_pre_got = nullptr,
          *d_nf32_ref = nullptr, *d_nf32_got = nullptr;
    __half *d_nf16_ref = nullptr, *d_nf16_got = nullptr;
    Require(hipMalloc(&d_res, h_res.size() * 4) == hipSuccess, "p2 res");
    Require(hipMalloc(&d_blk_ref, h_blk.size() * 4) == hipSuccess, "p2 blkr");
    Require(hipMalloc(&d_blk_got, h_blk.size() * 4) == hipSuccess, "p2 blkg");
    Require(hipMalloc(&d_pnw, kHid * 4) == hipSuccess, "p2 pnw");
    Require(hipMalloc(&d_cpost, h_cpost.size() * 4) == hipSuccess, "p2 cp");
    Require(hipMalloc(&d_fn, h_fn.size() * 4) == hipSuccess, "p2 fn");
    Require(hipMalloc(&d_sc, 2u * kHc * 4) == hipSuccess, "p2 sc");
    Require(hipMalloc(&d_bs, 2u * kHc * 4) == hipSuccess, "p2 bs");
    Require(hipMalloc(&d_nnw, kHid * 4) == hipSuccess, "p2 nnw");
    Require(hipMalloc(&d_state_ref, h_res.size() * 4) == hipSuccess, "p2 sr");
    Require(hipMalloc(&d_state_got, h_res.size() * 4) == hipSuccess, "p2 sg");
    Require(hipMalloc(&d_mix_ref, static_cast<std::size_t>(kRows) * 2u * kHc * 4) ==
                hipSuccess,
            "p2 mr");
    Require(hipMalloc(&d_pre_ref, static_cast<std::size_t>(kRows) * kHc * 4) ==
                hipSuccess,
            "p2 pr");
    Require(hipMalloc(&d_post_ref, static_cast<std::size_t>(kRows) * kHc * 4) ==
                hipSuccess,
            "p2 por");
    Require(hipMalloc(&d_post_got, static_cast<std::size_t>(kRows) * kHc * 4) ==
                hipSuccess,
            "p2 pog");
    Require(hipMalloc(&d_pre_got, static_cast<std::size_t>(kRows) * kHc * 4) ==
                hipSuccess,
            "p2 prg");
    Require(hipMalloc(&d_nf32_ref, h_blk.size() * 4) == hipSuccess, "p2 nr");
    Require(hipMalloc(&d_nf32_got, h_blk.size() * 4) == hipSuccess, "p2 ng");
    Require(hipMalloc(&d_nf16_ref, h_blk.size() * 2) == hipSuccess, "p2 nhr");
    Require(hipMalloc(&d_nf16_got, h_blk.size() * 2) == hipSuccess, "p2 nhg");

    Require(hipMemcpy(d_res, h_res.data(), h_res.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c1");
    Require(hipMemcpy(d_blk_ref, h_blk.data(), h_blk.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c2");
    Require(hipMemcpy(d_blk_got, h_blk.data(), h_blk.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c3");
    Require(hipMemcpy(d_pnw, h_pnw.data(), kHid * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c4");
    Require(hipMemcpy(d_cpost, h_cpost.data(), h_cpost.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c5");
    Require(hipMemcpy(d_fn, h_fn.data(), h_fn.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c6");
    Require(hipMemcpy(d_sc, h_sc.data(), 2u * kHc * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c7");
    Require(hipMemcpy(d_bs, h_bs.data(), 2u * kHc * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c8");
    Require(hipMemcpy(d_nnw, h_nnw.data(), kHid * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 c9");

    const bool want_f16 = (kRows >= 12u);
    Require(hy4_rms_norm(d_blk_ref, d_pnw, d_blk_ref, kRows, kHid, 1e-6f) == 1, "p2 ref rn");
    Require(hy4_hc_post_norm_mix(d_res, d_blk_ref, d_cpost, d_fn, d_state_ref,
                                 d_mix_ref, kHc, kHid, kRows, 2u * kHc, 1e-6f) == 1,
            "p2 ref pnm");
    Require(hy4_hc_mix_batch(d_mix_ref, d_sc, d_bs, kHc, kRows, 2.0f, 1e-6f,
                             d_pre_ref, d_post_ref) == 1,
            "p2 ref mix");
    if (want_f16) {
      Require(hy4_hc_reduce_norm_f16(d_state_ref, d_pre_ref, d_nnw, d_nf32_ref,
                                     d_nf16_ref, kHc, kHid, kRows, 1e-6f) == 1,
              "p2 ref rnf16");
    } else {
      Require(hy4_hc_reduce_norm(d_state_ref, d_pre_ref, d_nnw, d_nf32_ref,
                                 kHc, kHid, kRows, 1e-6f) == 1,
              "p2 ref rn32");
    }
    Require(hy4_hc_step_fused_f16(
                d_res, d_blk_got, nullptr, 0, d_pnw, d_cpost, d_fn, d_sc, d_bs,
                d_nnw, d_state_got, d_pre_got, d_post_got, d_nf32_got,
                want_f16 ? d_nf16_got : nullptr, kHc, kHid, kRows, 1e-6f, 2.0f,
                1e-6f) == 1,
            "p2 hc step");

    std::vector<float> sref(h_res.size()), sgot(h_res.size()), nref(h_blk.size()),
        ngot(h_blk.size()), preref(kRows * kHc), pregot(kRows * kHc),
        postref(kRows * kHc), postgot(kRows * kHc);
    Require(hipMemcpy(sref.data(), d_state_ref, sref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d1");
    Require(hipMemcpy(sgot.data(), d_state_got, sgot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d2");
    Require(hipMemcpy(nref.data(), d_nf32_ref, nref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d3");
    Require(hipMemcpy(ngot.data(), d_nf32_got, ngot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d4");
    Require(hipMemcpy(preref.data(), d_pre_ref, preref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d5");
    Require(hipMemcpy(pregot.data(), d_pre_got, pregot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d6");
    Require(hipMemcpy(postref.data(), d_post_ref, postref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d7");
    Require(hipMemcpy(postgot.data(), d_post_got, postgot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d8");
    for (std::size_t i = 0; i < sref.size(); ++i) RequireNear(sgot[i], sref[i], 1e-4f, "p2 hc state");
    for (std::size_t i = 0; i < nref.size(); ++i) RequireNear(ngot[i], nref[i], 1e-4f, "p2 hc norm");
    for (std::size_t i = 0; i < preref.size(); ++i) RequireNear(pregot[i], preref[i], 1e-4f, "p2 hc pre");
    for (std::size_t i = 0; i < postref.size(); ++i) RequireNear(postgot[i], postref[i], 1e-4f, "p2 hc post");
    if (want_f16) {
      std::vector<std::uint16_t> nhr(h_blk.size()), nhg(h_blk.size());
      Require(hipMemcpy(nhr.data(), d_nf16_ref, nhr.size() * 2, hipMemcpyDeviceToHost) == hipSuccess, "p2 d9");
      Require(hipMemcpy(nhg.data(), d_nf16_got, nhg.size() * 2, hipMemcpyDeviceToHost) == hipSuccess, "p2 d10");
      Require(std::memcmp(nhr.data(), nhg.data(), nhr.size() * 2) == 0, "p2 hc nf16 bit-exact");
    }

    // No-next tail (out_norm_f32 == nullptr, out_norm_f16 == nullptr).
    Require(hy4_hc_post_batch(d_res, d_blk_ref, d_cpost, kHc, kHid, kRows,
                              d_state_ref) == 1,
            "p2 ref post batch");
    Require(hy4_hc_step_fused_f16(
                d_res, d_blk_got, nullptr, 0, d_pnw, d_cpost, nullptr, nullptr,
                nullptr, nullptr, d_state_got, nullptr, nullptr, nullptr,
                nullptr, kHc, kHid, kRows, 1e-6f, 2.0f, 1e-6f) == 1,
            "p2 hc step no-next");
    Require(hipMemcpy(sref.data(), d_state_ref, sref.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d11");
    Require(hipMemcpy(sgot.data(), d_state_got, sgot.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d12");
    for (std::size_t i = 0; i < sref.size(); ++i) RequireNear(sgot[i], sref[i], 1e-4f, "p2 hc no-next");

    (void)hipFree(d_nf16_got);
    (void)hipFree(d_nf16_ref);
    (void)hipFree(d_nf32_got);
    (void)hipFree(d_nf32_ref);
    (void)hipFree(d_pre_got);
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
    (void)hipFree(d_blk_got);
    (void)hipFree(d_blk_ref);
    (void)hipFree(d_res);
  }

  // 2. Generalized Split-K=2 (dense_f16_small_sk2_kernel<1|2|3, float|_Float16, float>)
  //    across hy4_f16_dense, hy4_f16_dense_pair, and hy4_f16_dense_add with back-to-back runs.
  {
    struct Case {
      std::uint32_t m;
      std::uint32_t k;
      std::uint32_t n;
    };
    for (const Case c : std::vector<Case>{
             {128u, 3072u, 1u},  {128u, 3072u, 9u},  {128u, 3072u, 24u},
             {1536u, 3072u, 9u}, {1536u, 3072u, 40u}, {3072u, 2048u, 12u},
             {3072u, 3072u, 40u}}) {
      std::vector<Q8Blk> w_raw;
      std::vector<float> w_dec;
      make_q8(c.m, c.k, 17u + c.m + c.n, &w_raw, &w_dec);
      std::vector<float> h_xf(static_cast<std::size_t>(c.n) * c.k);
      std::vector<__half> h_xh(h_xf.size());
      std::vector<float> h_add(static_cast<std::size_t>(c.n) * c.m);
      for (std::size_t i = 0; i < h_xf.size(); ++i) {
        const float v = 0.03f * std::sin(0.011f * static_cast<float>((i % 971u) + 1u));
        h_xh[i] = __float2half(v);
        h_xf[i] = __half2float(h_xh[i]);
      }
      for (std::size_t i = 0; i < h_add.size(); ++i) {
        h_add[i] = 0.02f * std::cos(0.017f * static_cast<float>((i % 613u) + 1u));
      }
      void *d_w = nullptr, *d_xh = nullptr;
      float *d_xf = nullptr, *d_out = nullptr, *d_add = nullptr;
      Require(hipMalloc(&d_w, w_raw.size() * sizeof(Q8Blk)) == hipSuccess, "p2 skw");
      Require(hipMalloc(&d_xf, h_xf.size() * 4) == hipSuccess, "p2 skxf");
      Require(hipMalloc(&d_xh, h_xh.size() * 2) == hipSuccess, "p2 skxh");
      Require(hipMalloc(&d_out, h_add.size() * 4) == hipSuccess, "p2 skout");
      Require(hipMalloc(&d_add, h_add.size() * 4) == hipSuccess, "p2 skadd");
      Require(hipMemcpy(d_w, w_raw.data(), w_raw.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "p2 cpw");
      Require(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 cpxf");
      Require(hipMemcpy(d_xh, h_xh.data(), h_xh.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "p2 cpxh");
      Require(hipMemcpy(d_add, h_add.data(), h_add.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 cpadd");

      std::vector<float> ref(h_add.size(), 0.0f);
      for (std::uint32_t t = 0u; t < c.n; ++t) {
        const float* xr = h_xf.data() + static_cast<std::size_t>(t) * c.k;
        for (std::uint32_t r = 0u; r < c.m; ++r) {
          const float* wr = w_dec.data() + static_cast<std::size_t>(r) * c.k;
          float s = 0.0f;
          for (std::uint32_t j = 0u; j < c.k; ++j) s += wr[j] * xr[j];
          ref[static_cast<std::size_t>(t) * c.m + r] = s;
        }
      }
      std::vector<float> got(h_add.size());
      for (int rep = 0; rep < 2; ++rep) {
        Require(hipMemset(d_out, 0, got.size() * 4) == hipSuccess, "p2 zero0");
        Require(hy4_f16_dense(8, d_w, d_xh, d_out, c.m, c.n, c.k, 1u, 1u, nullptr) == 0, "p2 sk2 h");
        Require(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d2h0");
        for (std::size_t i = 0; i < got.size(); ++i) RequireNear(got[i], ref[i], 5e-3f, "p2 sk2 f16in");

        Require(hipMemset(d_out, 0, got.size() * 4) == hipSuccess, "p2 zero1");
        Require(hy4_f16_dense_add(8, d_w, d_xf, d_out, c.m, c.n, c.k, 1u, 0u, d_add, nullptr) == 0, "p2 sk2 add");
        Require(hipMemcpy(got.data(), d_out, got.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 d2h1");
        for (std::size_t i = 0; i < got.size(); ++i) {
          RequireNear(got[i], ref[i] + h_add[i], 5e-3f, "p2 sk2 f32in+add");
        }
      }

      // Also verify hy4_f16_dense_pair (1024 + 576 = 25 blocks <= 64, k = 3072).
      if (c.k == 3072u && c.m == 1536u) {
        void* d_o2 = nullptr;
        Require(hipMalloc(&d_o2, static_cast<std::size_t>(c.n) * 512u * 4) == hipSuccess, "p2 o2");
        for (int rep = 0; rep < 2; ++rep) {
          Require(hy4_f16_dense_pair(8, d_w, d_out, 1024u, d_w, d_o2, 512u,
                                     d_xf, c.n, c.k, 0u, nullptr) == 0,
                  "p2 sk2 pair");
          std::vector<float> g1(static_cast<std::size_t>(c.n) * 1024u),
              g2(static_cast<std::size_t>(c.n) * 512u);
          Require(hipMemcpy(g1.data(), d_out, g1.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 p1");
          Require(hipMemcpy(g2.data(), d_o2, g2.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 p2");
          for (std::uint32_t t = 0u; t < c.n; ++t) {
            for (std::uint32_t r = 0u; r < 1024u; ++r) {
              RequireNear(g1[t * 1024u + r], ref[t * c.m + r], 5e-3f, "p2 pair1");
            }
            for (std::uint32_t r = 0u; r < 512u; ++r) {
              RequireNear(g2[t * 512u + r], ref[t * c.m + r], 5e-3f, "p2 pair2");
            }
          }
        }
        (void)hipFree(d_o2);
      }

      (void)hipFree(d_add);
      (void)hipFree(d_out);
      (void)hipFree(d_xh);
      (void)hipFree(d_xf);
      (void)hipFree(d_w);
    }
  }

  // 3. hy4_f16_dense_swiglu (Q8_0, m=1536, k=3072, n={9,12,24,40,64}, io={1,3}) back-to-back.
  {
    constexpr std::uint32_t kM = 1536u, kK = 3072u;
    std::vector<Q8Blk> wg_raw, wu_raw;
    std::vector<float> wg_dec, wu_dec;
    make_q8(kM, kK, 101u, &wg_raw, &wg_dec);
    make_q8(kM, kK, 202u, &wu_raw, &wu_dec);
    void *d_wg = nullptr, *d_wu = nullptr;
    Require(hipMalloc(&d_wg, wg_raw.size() * sizeof(Q8Blk)) == hipSuccess, "p2 swg");
    Require(hipMalloc(&d_wu, wu_raw.size() * sizeof(Q8Blk)) == hipSuccess, "p2 swu");
    Require(hipMemcpy(d_wg, wg_raw.data(), wg_raw.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "p2 cpwg");
    Require(hipMemcpy(d_wu, wu_raw.data(), wu_raw.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "p2 cpwu");

    for (std::uint32_t n : {9u, 12u, 24u, 40u, 64u}) {
      std::vector<__half> h_xh(static_cast<std::size_t>(n) * kK);
      std::vector<float> h_xf(h_xh.size());
      for (std::size_t i = 0; i < h_xh.size(); ++i) {
        const float v = 0.03f * std::sin(0.015f * static_cast<float>((i % 919u) + 1u));
        h_xh[i] = __float2half(v);
        h_xf[i] = __half2float(h_xh[i]);
      }
      std::vector<float> ref(static_cast<std::size_t>(n) * kM, 0.0f);
      for (std::uint32_t t = 0u; t < n; ++t) {
        const float* xr = h_xf.data() + static_cast<std::size_t>(t) * kK;
        for (std::uint32_t r = 0u; r < kM; ++r) {
          const float* gr = wg_dec.data() + static_cast<std::size_t>(r) * kK;
          const float* ur = wu_dec.data() + static_cast<std::size_t>(r) * kK;
          float g = 0.0f, u = 0.0f;
          for (std::uint32_t j = 0; j < kK; ++j) {
            g += gr[j] * xr[j];
            u += ur[j] * xr[j];
          }
          ref[static_cast<std::size_t>(t) * kM + r] =
              (g / (1.0f + std::exp(-g))) * u;
        }
      }
      void *d_xh = nullptr, *d_out = nullptr;
      Require(hipMalloc(&d_xh, h_xh.size() * 2) == hipSuccess, "p2 sxh");
      Require(hipMalloc(&d_out, ref.size() * 4) == hipSuccess, "p2 sout");
      Require(hipMemcpy(d_xh, h_xh.data(), h_xh.size() * 2, hipMemcpyHostToDevice) == hipSuccess, "p2 csxh");
      for (int rep = 0; rep < 2; ++rep) {
        Require(hipMemset(d_out, 0, ref.size() * 4) == hipSuccess, "p2 zs1");
        Require(hy4_f16_dense_swiglu(8, d_wg, d_wu, d_xh, d_out, kM, n, kK, 1u,
                                     0.0f, nullptr) == 0,
                "p2 swiglu io1");
        std::vector<float> gf(ref.size());
        Require(hipMemcpy(gf.data(), d_out, gf.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 g1");
        for (std::size_t i = 0; i < ref.size(); ++i) {
          const float tol = std::max(2e-3f, 2e-3f * std::fabs(ref[i]));
          RequireNear(gf[i], ref[i], tol, "p2 swiglu io1");
        }

        Require(hipMemset(d_out, 0, ref.size() * 2) == hipSuccess, "p2 zs3");
        Require(hy4_f16_dense_swiglu(8, d_wg, d_wu, d_xh, d_out, kM, n, kK, 3u,
                                     0.0f, nullptr) == 0,
                "p2 swiglu io3");
        std::vector<__half> gh(ref.size());
        Require(hipMemcpy(gh.data(), d_out, gh.size() * 2, hipMemcpyDeviceToHost) == hipSuccess, "p2 g3");
        for (std::size_t i = 0; i < ref.size(); ++i) {
          const float tol = std::max(2e-3f, 2e-3f * std::fabs(ref[i]));
          RequireNear(__half2float(gh[i]), ref[i], tol, "p2 swiglu io3");
        }
      }
      (void)hipFree(d_out);
      (void)hipFree(d_xh);
    }
    (void)hipFree(d_wu);
    (void)hipFree(d_wg);
  }

  // 4. hy4_indexer_kv_fused_q8 (tokens={1,12,24}, width=128) with & without tree_iv/tree_ig.
  {
    constexpr std::uint32_t kW = 128u;
    std::vector<Q8Blk> wv_raw, wg_raw;
    std::vector<float> wv_dec, wg_dec;
    make_q8(kW, kW, 303u, &wv_raw, &wv_dec);
    make_q8(kW, kW, 404u, &wg_raw, &wg_dec);
    std::vector<float> h_nw(kW);
    for (std::uint32_t i = 0; i < kW; ++i) {
      h_nw[i] = 0.8f + 0.2f * std::sin(0.07f * static_cast<float>(i));
    }
    void *d_wv = nullptr, *d_wg = nullptr;
    float* d_nw = nullptr;
    Require(hipMalloc(&d_wv, wv_raw.size() * sizeof(Q8Blk)) == hipSuccess, "p2 iwv");
    Require(hipMalloc(&d_wg, wg_raw.size() * sizeof(Q8Blk)) == hipSuccess, "p2 iwg");
    Require(hipMalloc(&d_nw, kW * 4) == hipSuccess, "p2 inw");
    Require(hipMemcpy(d_wv, wv_raw.data(), wv_raw.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "p2 cwv");
    Require(hipMemcpy(d_wg, wg_raw.data(), wg_raw.size() * sizeof(Q8Blk), hipMemcpyHostToDevice) == hipSuccess, "p2 cwg");
    Require(hipMemcpy(d_nw, h_nw.data(), kW * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 cnw");

    for (std::uint32_t T : {1u, 12u, 24u}) {
      std::vector<float> h_ik(static_cast<std::size_t>(T) * kW);
      for (std::size_t i = 0; i < h_ik.size(); ++i) {
        h_ik[i] = 0.06f * std::sin(0.023f * static_cast<float>((i % 509u) + 1u));
      }
      float *d_ik = nullptr, *d_iv = nullptr, *d_ig = nullptr,
            *d_tiv = nullptr, *d_tig = nullptr;
      Require(hipMalloc(&d_ik, h_ik.size() * 4) == hipSuccess, "p2 ik");
      Require(hipMalloc(&d_iv, h_ik.size() * 4) == hipSuccess, "p2 iv");
      Require(hipMalloc(&d_ig, h_ik.size() * 4) == hipSuccess, "p2 ig");
      Require(hipMalloc(&d_tiv, h_ik.size() * 4) == hipSuccess, "p2 tiv");
      Require(hipMalloc(&d_tig, h_ik.size() * 4) == hipSuccess, "p2 tig");
      Require(hipMemcpy(d_ik, h_ik.data(), h_ik.size() * 4, hipMemcpyHostToDevice) == hipSuccess, "p2 cik");

      std::vector<float> ref_v(h_ik.size()), ref_g(h_ik.size());
      for (std::uint32_t t = 0; t < T; ++t) {
        const float* xr = h_ik.data() + static_cast<std::size_t>(t) * kW;
        float sq = 0.0f;
        for (std::uint32_t j = 0; j < kW; ++j) sq += xr[j] * xr[j];
        const float sc = 1.0f / std::sqrt(sq / static_cast<float>(kW) + 1e-6f);
        float xn[kW];
        for (std::uint32_t j = 0; j < kW; ++j) xn[j] = xr[j] * sc * h_nw[j];
        for (std::uint32_t r = 0; r < kW; ++r) {
          float sv = 0.0f, sg = 0.0f;
          for (std::uint32_t j = 0; j < kW; ++j) {
            sv += wv_dec[static_cast<std::size_t>(r) * kW + j] * xn[j];
            sg += wg_dec[static_cast<std::size_t>(r) * kW + j] * xn[j];
          }
          ref_v[static_cast<std::size_t>(t) * kW + r] = sv;
          ref_g[static_cast<std::size_t>(t) * kW + r] = sg;
        }
      }

      Require(hy4_indexer_kv_fused_q8(d_ik, d_nw, d_wv, d_wg, d_iv, d_ig,
                                      nullptr, nullptr, T, kW, 1e-6f) == 1,
              "p2 idx no-tree");
      std::vector<float> gv(h_ik.size()), gg(h_ik.size()),
          gtv(h_ik.size()), gtg(h_ik.size());
      Require(hipMemcpy(gv.data(), d_iv, gv.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 div0");
      Require(hipMemcpy(gg.data(), d_ig, gg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 dig0");
      for (std::size_t i = 0; i < ref_v.size(); ++i) {
        RequireNear(gv[i], ref_v[i], 1e-4f, "p2 idx iv0");
        RequireNear(gg[i], ref_g[i], 1e-4f, "p2 idx ig0");
      }

      Require(hipMemset(d_iv, 0, gv.size() * 4) == hipSuccess, "p2 ziv");
      Require(hipMemset(d_ig, 0, gg.size() * 4) == hipSuccess, "p2 zig");
      Require(hipMemset(d_tiv, 0, gv.size() * 4) == hipSuccess, "p2 ztiv");
      Require(hipMemset(d_tig, 0, gg.size() * 4) == hipSuccess, "p2 ztig");
      Require(hy4_indexer_kv_fused_q8(d_ik, d_nw, d_wv, d_wg, d_iv, d_ig,
                                      d_tiv, d_tig, T, kW, 1e-6f) == 1,
              "p2 idx tree");
      Require(hipMemcpy(gv.data(), d_iv, gv.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 div1");
      Require(hipMemcpy(gg.data(), d_ig, gg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 dig1");
      Require(hipMemcpy(gtv.data(), d_tiv, gtv.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 dtiv");
      Require(hipMemcpy(gtg.data(), d_tig, gtg.size() * 4, hipMemcpyDeviceToHost) == hipSuccess, "p2 dtig");
      for (std::size_t i = 0; i < ref_v.size(); ++i) {
        RequireNear(gv[i], ref_v[i], 1e-4f, "p2 idx iv1");
        RequireNear(gg[i], ref_g[i], 1e-4f, "p2 idx ig1");
        RequireNear(gtv[i], ref_v[i], 1e-4f, "p2 idx tiv");
        RequireNear(gtg[i], ref_g[i], 1e-4f, "p2 idx tig");
      }

      (void)hipFree(d_tig);
      (void)hipFree(d_tiv);
      (void)hipFree(d_ig);
      (void)hipFree(d_iv);
      (void)hipFree(d_ik);
    }
    (void)hipFree(d_nw);
    (void)hipFree(d_wg);
    (void)hipFree(d_wv);
  }
}

void TestStep10P3P4Ops() {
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
  auto fill_quant = [](int type, std::uint32_t rows, std::uint32_t cols,
                       std::uint32_t seed_base, std::vector<std::uint8_t>* raw) {
    const std::uint32_t nb = (type == 8) ? (cols / 32u) : (cols / 256u);
    const std::size_t blk_bytes =
        (type == 8) ? 34u : (type == 12 ? 144u : 210u);
    raw->resize(static_cast<std::size_t>(rows) * nb * blk_bytes);
    for (std::uint32_t r = 0u; r < rows; ++r) {
      for (std::uint32_t b = 0u; b < nb; ++b) {
        const std::size_t off =
            (static_cast<std::size_t>(r) * nb + b) * blk_bytes;
        const std::uint32_t s = seed_base + r * 131u + b * 17u;
        if (type == 8) {
          Q8Blk blk{};
          blk.d = __float2half(0.004f * static_cast<float>(1u + (s % 5u)));
          for (int i = 0; i < 32; ++i) {
            blk.qs[i] = static_cast<std::int8_t>(
                static_cast<int>((s * 3u + i * 7u) % 31u) - 15);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
        } else if (type == 12) {
          Q4KBlk blk{};
          blk.d = __float2half(0.008f * static_cast<float>(1u + (s % 3u)));
          blk.dmin = __float2half(0.004f * static_cast<float>(1u + (s % 2u)));
          for (int i = 0; i < 12; ++i) {
            blk.scales[i] =
                static_cast<std::uint8_t>(((s + i * 5u) % 13u) + 1u);
          }
          for (int i = 0; i < 128; ++i) {
            blk.qs[i] = static_cast<std::uint8_t>((s * 7u + i * 19u) & 0xffu);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
        } else {
          Q6KBlk blk{};
          blk.d = __float2half(0.005f * static_cast<float>(1u + (s % 4u)));
          for (int i = 0; i < 16; ++i) {
            blk.scales[i] = static_cast<std::int8_t>(
                static_cast<int>((s + i * 3u) % 15u) - 7);
          }
          for (int i = 0; i < 128; ++i) {
            blk.ql[i] = static_cast<std::uint8_t>((s * 11u + i * 13u) & 0xffu);
          }
          for (int i = 0; i < 64; ++i) {
            blk.qh[i] = static_cast<std::uint8_t>((s * 5u + i * 29u) & 0xffu);
          }
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
        }
      }
    }
  };

  // 1. hy4_moe_prep_and_narrow_f16 at T={2, 12, 30, 64}.
  constexpr std::uint32_t kE = 512u, kUsed = 16u, kLatent = 1536u;
  for (std::uint32_t T : {2u, 12u, 30u, 64u}) {
    const std::uint32_t slots = T * kUsed;
    const std::uint32_t tile_slots = (T <= 16u) ? 16u : 32u;
    const std::uint32_t max_tiles = std::min(slots, kE + slots / tile_slots);
    const std::uint32_t max_rows = slots + kE * 16u;
    std::vector<std::int32_t> h_ids(slots);
    std::vector<std::vector<std::int32_t>> expected_buckets(kE);
    for (std::uint32_t t = 0u; t < T; ++t) {
      std::uint32_t start_e = (t * 73u + 19u) % kE;
      for (std::uint32_t u = 0u; u < kUsed; ++u) {
        const std::uint32_t e = (start_e + u * 29u) % kE;
        const std::uint32_t s = t * kUsed + u;
        h_ids[s] = static_cast<std::int32_t>(e);
        expected_buckets[e].push_back(static_cast<std::int32_t>(s));
      }
    }
    const std::uint32_t x_elems = T * kLatent;
    std::vector<float> h_xf(x_elems);
    for (std::uint32_t i = 0u; i < x_elems; ++i) {
      h_xf[i] = 0.05f * std::sin(0.013f * static_cast<float>((i % 701u) + 1u));
    }

    std::int32_t *d_ids = nullptr, *d_bounds = nullptr, *d_rows = nullptr,
                 *d_tiles = nullptr;
    float* d_xf = nullptr;
    __half* d_xh = nullptr;
    Require(hipMalloc(&d_ids, slots * 4u) == hipSuccess, "s10 ids");
    Require(hipMalloc(&d_bounds, (kE + 1u) * 4u) == hipSuccess, "s10 bnd");
    Require(hipMalloc(&d_rows, max_rows * 4u) == hipSuccess, "s10 rows");
    Require(hipMalloc(&d_tiles, max_tiles * 4u) == hipSuccess, "s10 tiles");
    Require(hipMalloc(&d_xf, x_elems * 4u) == hipSuccess, "s10 xf");
    Require(hipMalloc(&d_xh, x_elems * 2u) == hipSuccess, "s10 xh");
    Require(hipMemset(d_rows, 0x5a, max_rows * 4u) == hipSuccess, "s10 zrows");
    Require(hipMemset(d_tiles, 0x5a, max_tiles * 4u) == hipSuccess, "s10 ztiles");
    Require(hipMemcpy(d_ids, h_ids.data(), slots * 4u, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s10 cids");
    Require(hipMemcpy(d_xf, h_xf.data(), x_elems * 4u, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s10 cxf");

    Require(hy4_moe_prep_and_narrow_f16(d_ids, slots, kE, tile_slots, d_bounds,
                                        d_rows, d_tiles, max_tiles, d_xf, d_xh,
                                        x_elems, nullptr) == 0,
            "hy4_moe_prep_and_narrow_f16");
    std::vector<std::int32_t> got_bounds(kE + 1u), got_rows(max_rows),
        got_tiles(max_tiles);
    std::vector<__half> got_xh(x_elems);
    Require(hipMemcpy(got_bounds.data(), d_bounds, (kE + 1u) * 4u,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s10 dbnd");
    Require(hipMemcpy(got_rows.data(), d_rows, max_rows * 4u,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s10 drows");
    Require(hipMemcpy(got_tiles.data(), d_tiles, max_tiles * 4u,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s10 dtiles");
    Require(hipMemcpy(got_xh.data(), d_xh, x_elems * 2u,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s10 dxh");

    Require(got_bounds[0] == 0, "s10 bnd0");
    std::vector<std::int32_t> want_tiles;
    for (std::uint32_t e = 0u; e < kE; ++e) {
      const std::uint32_t c = static_cast<std::uint32_t>(expected_buckets[e].size());
      const std::uint32_t padded = (c + 15u) & ~15u;
      Require(got_bounds[e + 1u] - got_bounds[e] ==
                  static_cast<std::int32_t>(padded),
              "s10 bucket span");
      std::vector<std::int32_t> got_bucket(
          got_rows.begin() + got_bounds[e],
          got_rows.begin() + got_bounds[e] + static_cast<std::ptrdiff_t>(c));
      std::sort(got_bucket.begin(), got_bucket.end());
      std::sort(expected_buckets[e].begin(), expected_buckets[e].end());
      Require(got_bucket == expected_buckets[e], "s10 bucket contents");
      for (std::uint32_t r = c; r < padded; ++r) {
        Require(got_rows[got_bounds[e] + static_cast<std::int32_t>(r)] == -1,
                "s10 bucket pad -1");
      }
      const std::uint32_t nt = c > 0u ? (c + tile_slots - 1u) / tile_slots : 0u;
      for (std::uint32_t j = 0u; j < nt; ++j) {
        want_tiles.push_back(static_cast<std::int32_t>(e | (j << 16)));
      }
    }
    Require(want_tiles.size() <= max_tiles, "s10 want_tiles fit");
    for (std::size_t i = 0u; i < max_tiles; ++i) {
      const std::int32_t want = i < want_tiles.size() ? want_tiles[i] : -1;
      Require(got_tiles[i] == want, "s10 tile map");
    }
    for (std::uint32_t i = 0u; i < x_elems; ++i) {
      const __half wh = __float2half(h_xf[i]);
      Require(std::memcmp(&got_xh[i], &wh, sizeof(__half)) == 0,
              "s10 xh exact");
    }

    (void)hipFree(d_xh); (void)hipFree(d_xf);
    (void)hipFree(d_tiles); (void)hipFree(d_rows);
    (void)hipFree(d_bounds); (void)hipFree(d_ids);
  }

  // 2. hy4_f16_routed_coalesced_16 (T={2, 12}) and hy4_f16_routed_coalesced_32
  //    (T={24, 48}) on Q4_K gate+up (m=768, k=1536) and Q6_K/Q4_K down
  //    (m=1536, k=768) vs hy4_f16_routed reference.
  {
    constexpr std::uint32_t kActiveExperts = 8u, kFf = 768u;
    std::vector<std::uint8_t> raw_g, raw_u, raw_dn_q6, raw_dn_q4;
    fill_quant(12, kActiveExperts * kFf, kLatent, 310u, &raw_g);
    fill_quant(12, kActiveExperts * kFf, kLatent, 620u, &raw_u);
    fill_quant(14, kActiveExperts * kLatent, kFf, 930u, &raw_dn_q6);
    fill_quant(12, kActiveExperts * kLatent, kFf, 1240u, &raw_dn_q4);

    void *d_wg = nullptr, *d_wu = nullptr, *d_wd6 = nullptr, *d_wd4 = nullptr;
    Require(hipMalloc(&d_wg, raw_g.size()) == hipSuccess, "s10 wg");
    Require(hipMalloc(&d_wu, raw_u.size()) == hipSuccess, "s10 wu");
    Require(hipMalloc(&d_wd6, raw_dn_q6.size()) == hipSuccess, "s10 wd6");
    Require(hipMalloc(&d_wd4, raw_dn_q4.size()) == hipSuccess, "s10 wd4");
    Require(hipMemcpy(d_wg, raw_g.data(), raw_g.size(), hipMemcpyHostToDevice) ==
                hipSuccess,
            "s10 cwg");
    Require(hipMemcpy(d_wu, raw_u.data(), raw_u.size(), hipMemcpyHostToDevice) ==
                hipSuccess,
            "s10 cwu");
    Require(hipMemcpy(d_wd6, raw_dn_q6.data(), raw_dn_q6.size(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s10 cwd6");
    Require(hipMemcpy(d_wd4, raw_dn_q4.data(), raw_dn_q4.size(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s10 cwd4");

    const std::uint64_t eb_gu =
        static_cast<std::uint64_t>(kLatent / 256u) * 144u * kFf;
    const std::uint64_t eb_dn6 =
        static_cast<std::uint64_t>(kFf / 256u) * 210u * kLatent;
    const std::uint64_t eb_dn4 =
        static_cast<std::uint64_t>(kFf / 256u) * 144u * kLatent;

    for (std::uint32_t T : {2u, 12u, 24u, 48u}) {
      const std::uint32_t slots = T * kUsed;
      const std::uint32_t tile_slots = (T <= 16u) ? 16u : 32u;
      std::vector<std::int32_t> h_ids(slots);
      for (std::uint32_t t = 0u; t < T; ++t) {
        for (std::uint32_t u = 0u; u < kUsed; ++u) {
          h_ids[t * kUsed + u] =
              static_cast<std::int32_t>((t * 3u + u) % kActiveExperts);
        }
      }
      std::vector<float> h_rw(slots);
      for (std::uint32_t i = 0u; i < slots; ++i) {
        h_rw[i] = 0.05f + 0.01f * static_cast<float>(i % 7u);
      }
      std::vector<float> h_xf(T * kLatent);
      std::vector<__half> h_xh(T * kLatent);
      for (std::uint32_t i = 0u; i < h_xf.size(); ++i) {
        h_xh[i] = __float2half(
            0.03f * static_cast<float>(static_cast<int>((i * 19u) % 31u) - 15));
        h_xf[i] = __half2float(h_xh[i]);
      }

      std::vector<std::int32_t> h_rows128(slots), h_bounds128(kActiveExperts + 1u),
          h_tiles128(kActiveExperts + slots);
      const std::uint32_t nt128 = hy4_f16_routed_plan(
          h_ids.data(), slots, kActiveExperts, h_rows128.data(),
          h_bounds128.data(), h_tiles128.data());

      const std::uint32_t max_rows_gpu = slots + kE * 16u;
      const std::uint32_t max_tiles_gpu =
          std::min(slots, kE + slots / tile_slots);
      std::int32_t *d_ids = nullptr, *d_rows128 = nullptr, *d_bnd128 = nullptr,
                   *d_t128 = nullptr, *d_rows_gpu = nullptr, *d_bnd_gpu = nullptr,
                   *d_tiles_gpu = nullptr;
      float *d_xf = nullptr, *d_rw = nullptr, *d_dn_ref = nullptr,
            *d_dn_got = nullptr;
      __half *d_xh = nullptr, *d_mid_ref = nullptr, *d_mid_got = nullptr,
             *d_dn_hgot = nullptr;
      Require(hipMalloc(&d_ids, slots * 4u) == hipSuccess, "s10r ids");
      Require(hipMalloc(&d_rows128, slots * 4u) == hipSuccess, "s10r r128");
      Require(hipMalloc(&d_bnd128, (kActiveExperts + 1u) * 4u) == hipSuccess, "s10r b128");
      Require(hipMalloc(&d_t128, nt128 * 4u) == hipSuccess, "s10r t128");
      Require(hipMalloc(&d_rows_gpu, max_rows_gpu * 4u) == hipSuccess, "s10r rgpu");
      Require(hipMalloc(&d_bnd_gpu, (kE + 1u) * 4u) == hipSuccess, "s10r bgpu");
      Require(hipMalloc(&d_tiles_gpu, max_tiles_gpu * 4u) == hipSuccess, "s10r tgpu");
      Require(hipMalloc(&d_xf, h_xf.size() * 4u) == hipSuccess, "s10r xf");
      Require(hipMalloc(&d_xh, h_xh.size() * 2u) == hipSuccess, "s10r xh");
      Require(hipMalloc(&d_rw, slots * 4u) == hipSuccess, "s10r rw");
      Require(hipMalloc(&d_mid_ref, slots * kFf * 2u) == hipSuccess, "s10r mref");
      Require(hipMalloc(&d_mid_got, slots * kFf * 2u) == hipSuccess, "s10r mgot");
      Require(hipMalloc(&d_dn_ref, slots * kLatent * 4u) == hipSuccess, "s10r dref");
      Require(hipMalloc(&d_dn_got, slots * kLatent * 4u) == hipSuccess, "s10r dgot");
      Require(hipMalloc(&d_dn_hgot, slots * kLatent * 2u) == hipSuccess, "s10r dhgot");

      Require(hipMemcpy(d_ids, h_ids.data(), slots * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r cids");
      Require(hipMemcpy(d_rows128, h_rows128.data(), slots * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r cr128");
      Require(hipMemcpy(d_bnd128, h_bounds128.data(), (kActiveExperts + 1u) * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r cb128");
      Require(hipMemcpy(d_t128, h_tiles128.data(), nt128 * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r ct128");
      Require(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r cxf");
      Require(hipMemcpy(d_rw, h_rw.data(), slots * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10r crw");

      Require(hy4_moe_prep_and_narrow_f16(d_ids, slots, kE, tile_slots,
                                          d_bnd_gpu, d_rows_gpu, d_tiles_gpu,
                                          max_tiles_gpu, d_xf, d_xh,
                                          T * kLatent, nullptr) == 0,
              "s10r prep");

      const auto step10_fn = (T <= 16u) ? hy4_f16_routed_coalesced_16
                                        : hy4_f16_routed_coalesced_32;
      Require(hy4_f16_routed(12, d_wg, d_wu, eb_gu, d_xh, kUsed, d_rows128,
                             d_bnd128, d_t128, nt128, d_rw, 7.0f, d_mid_ref,
                             kFf, kLatent, nullptr) == 0,
              "s10r ref gu");
      Require(step10_fn(12, d_wg, d_wu, eb_gu, d_xh, kUsed, d_rows_gpu,
                        d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, d_rw, 7.0f,
                        d_mid_got, kFf, kLatent, 1, nullptr) == 0,
              "s10r got gu");

      std::vector<__half> mid_ref(slots * kFf), mid_got(slots * kFf);
      Require(hipMemcpy(mid_ref.data(), d_mid_ref, mid_ref.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess, "s10r dmref");
      Require(hipMemcpy(mid_got.data(), d_mid_got, mid_got.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess, "s10r dmgot");
      for (std::size_t i = 0u; i < mid_ref.size(); ++i) {
        Require(std::memcmp(&mid_ref[i], &mid_got[i], sizeof(__half)) == 0,
                "s10r gu exact 0.0f");
      }

      for (int dn_type : {14, 12}) {
        const void* wd = (dn_type == 14) ? d_wd6 : d_wd4;
        const std::uint64_t eb = (dn_type == 14) ? eb_dn6 : eb_dn4;
        Require(hy4_f16_routed(dn_type, wd, nullptr, eb, d_mid_ref, 1u,
                               d_rows128, d_bnd128, d_t128, nt128, nullptr,
                               0.0f, d_dn_ref, kLatent, kFf, nullptr) == 0,
                "s10r ref dn");
        Require(step10_fn(dn_type, wd, nullptr, eb, d_mid_got, 1u, d_rows_gpu,
                          d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, nullptr, 0.0f,
                          d_dn_got, kLatent, kFf, 0, nullptr) == 0,
                "s10r got dn f32");
        Require(step10_fn(dn_type, wd, nullptr, eb, d_mid_got, 1u, d_rows_gpu,
                          d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, nullptr, 0.0f,
                          d_dn_hgot, kLatent, kFf, 1, nullptr) == 0,
                "s10r got dn f16");

        std::vector<float> dn_ref(slots * kLatent), dn_got(slots * kLatent);
        std::vector<__half> dn_hgot(slots * kLatent);
        Require(hipMemcpy(dn_ref.data(), d_dn_ref, dn_ref.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess, "s10r dref");
        Require(hipMemcpy(dn_got.data(), d_dn_got, dn_got.size() * 4u, hipMemcpyDeviceToHost) == hipSuccess, "s10r dgot");
        Require(hipMemcpy(dn_hgot.data(), d_dn_hgot, dn_hgot.size() * 2u, hipMemcpyDeviceToHost) == hipSuccess, "s10r dhgot");
        float max_f32 = 0.0f, max_f16 = 0.0f;
        for (std::size_t i = 0u; i < dn_ref.size(); ++i) {
          max_f32 = std::fmax(max_f32, std::fabs(dn_got[i] - dn_ref[i]));
          const __half want_h = __float2half(dn_ref[i]);
          Require(std::memcmp(&dn_hgot[i], &want_h, sizeof(__half)) == 0,
                  "s10r dn f16 exact 0-ulp");
          max_f16 = std::fmax(max_f16, std::fabs(__half2float(dn_hgot[i]) - dn_ref[i]));
        }
        Require(max_f32 == 0.0f, "s10r dn f32 0.0f diff");
        (void)max_f16;
      }

      (void)hipFree(d_dn_hgot); (void)hipFree(d_dn_got); (void)hipFree(d_dn_ref);
      (void)hipFree(d_mid_got); (void)hipFree(d_mid_ref); (void)hipFree(d_rw);
      (void)hipFree(d_xh); (void)hipFree(d_xf);
      (void)hipFree(d_tiles_gpu); (void)hipFree(d_bnd_gpu); (void)hipFree(d_rows_gpu);
      (void)hipFree(d_t128); (void)hipFree(d_bnd128); (void)hipFree(d_rows128);
      (void)hipFree(d_ids);
    }

    (void)hipFree(d_wd4); (void)hipFree(d_wd6);
    (void)hipFree(d_wu); (void)hipFree(d_wg);
  }

  // 3. Multi-group hy4_f16_dense (groups=16, m=192, k=512, n={24, 40}, Q8_0)
  //    vs groups=1 per-head calls (0.0f max diff).
  {
    constexpr std::uint32_t kGroups = 16u, kM = 192u, kK = 512u, kMaxN = 40u;
    std::vector<std::uint8_t> raw_w;
    fill_quant(8, kGroups * kM, kK, 1550u, &raw_w);
    const std::size_t grp_w_bytes =
        static_cast<std::size_t>(kM) * (kK / 32u) * 34u;
    std::vector<float> h_x(kMaxN * kGroups * kK);
    for (std::size_t i = 0u; i < h_x.size(); ++i) {
      h_x[i] = 0.03f * static_cast<float>(static_cast<int>((i * 23u) % 37u) - 18);
    }
    std::uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_xg = nullptr, *d_out_multi = nullptr,
          *d_out_ref = nullptr;
    Require(hipMalloc(&d_w, raw_w.size()) == hipSuccess, "s10m w");
    Require(hipMalloc(&d_x, h_x.size() * 4u) == hipSuccess, "s10m x");
    Require(hipMalloc(&d_xg, kMaxN * kK * 4u) == hipSuccess, "s10m xg");
    Require(hipMalloc(&d_out_multi, kMaxN * kGroups * kM * 4u) == hipSuccess, "s10m om");
    Require(hipMalloc(&d_out_ref, kMaxN * kM * 4u) == hipSuccess, "s10m or");
    Require(hipMemcpy(d_w, raw_w.data(), raw_w.size(), hipMemcpyHostToDevice) == hipSuccess, "s10m cw");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u, hipMemcpyHostToDevice) == hipSuccess, "s10m cx");

    for (std::uint32_t n : {24u, 40u}) {
      Require(hy4_f16_dense(8, d_w, d_x, d_out_multi, kM, n, kK, kGroups, 0u,
                            nullptr) == 0,
              "s10m grouped");
      std::vector<float> got(n * kGroups * kM);
      Require(hipMemcpy(got.data(), d_out_multi, got.size() * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s10m dgot");
      for (std::uint32_t z = 0u; z < kGroups; ++z) {
        std::vector<float> xg(n * kK);
        for (std::uint32_t t = 0u; t < n; ++t) {
          std::memcpy(xg.data() + t * kK,
                      h_x.data() + (t * kGroups + z) * kK,
                      kK * sizeof(float));
        }
        Require(hipMemcpy(d_xg, xg.data(), xg.size() * 4u,
                          hipMemcpyHostToDevice) == hipSuccess,
                "s10m cxg");
        Require(hy4_f16_dense(8, d_w + z * grp_w_bytes, d_xg, d_out_ref, kM, n,
                              kK, 1u, 0u, nullptr) == 0,
                "s10m single");
        std::vector<float> ref(n * kM);
        Require(hipMemcpy(ref.data(), d_out_ref, ref.size() * 4u,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s10m dref");
        for (std::uint32_t t = 0u; t < n; ++t) {
          for (std::uint32_t r = 0u; r < kM; ++r) {
            const std::size_t idx = (t * kGroups + z) * kM + r;
            Require(got[idx] == ref[t * kM + r], "s10m exact 0.0f");
          }
        }
      }
    }

    (void)hipFree(d_out_ref); (void)hipFree(d_out_multi);
    (void)hipFree(d_xg); (void)hipFree(d_x); (void)hipFree(d_w);
  }
}

void TestStep11NpuBfpOps() {
  struct __attribute__((packed)) Q8Blk {
    std::uint16_t d;
    std::int8_t qs[32];
  };
  auto encode_ref = [](const float v[8], std::uint8_t* out) {
    int e = 0;
    for (int i = 0; i < 8; ++i) {
      std::uint32_t u = 0;
      std::memcpy(&u, &v[i], 4);
      const int ex = static_cast<int>((u >> 23) & 0xffu);
      if (ex > e) e = ex;
    }
    out[0] = static_cast<std::uint8_t>(e);
    if (e < 6) {
      std::memset(out + 1, 0, 8);
      return;
    }
    const std::uint32_t inv_bits = static_cast<std::uint32_t>(260 - e) << 23;
    float inv = 0.0f;
    std::memcpy(&inv, &inv_bits, 4);
    for (int i = 0; i < 8; ++i) {
      float t = std::nearbyintf(v[i] * inv);
      if (t > 127.0f) t = 127.0f;
      if (t < -128.0f) t = -128.0f;
      out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(t));
    }
  };

  // 1. Test hy4_npu_encode_q8_weights on [1024, 512].
  {
    constexpr std::uint32_t kN = 1024u;
    constexpr std::uint32_t kK = 512u;
    constexpr std::uint32_t kNb = kK / 32u;
    std::vector<Q8Blk> h_w(kN * kNb);
    std::vector<float> h_w_f32(kN * kK);
    for (std::uint32_t n = 0; n < kN; ++n) {
      for (std::uint32_t b = 0; b < kNb; ++b) {
        const std::uint32_t seed = 13u + n * 31u + b * 7u;
        const __half d_h =
            __float2half(0.005f * static_cast<float>(1u + (seed % 7u)));
        std::memcpy(&h_w[n * kNb + b].d, &d_h, 2);
        const float sc = __half2float(d_h);
        for (int i = 0; i < 32; ++i) {
          const std::int8_t q = static_cast<std::int8_t>(
              static_cast<int>((seed * 5u + i * 13u) % 41u) - 20);
          h_w[n * kNb + b].qs[i] = q;
          h_w_f32[n * kK + b * 32u + i] = sc * static_cast<float>(q);
        }
      }
    }
    const std::size_t out_bytes = 8u * 8u * 9216u;
    void* d_w = nullptr;
    std::uint8_t* d_out = nullptr;
    Require(hipMalloc(&d_w, h_w.size() * sizeof(Q8Blk)) == hipSuccess, "s11 w");
    Require(hipMalloc(&d_out, out_bytes) == hipSuccess, "s11 wout");
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s11 h2d w");
    Require(hy4_npu_encode_q8_weights(d_w, d_out, kN, kK, nullptr) == 1,
            "s11 enc call");
    Require(hipDeviceSynchronize() == hipSuccess, "s11 enc sync");
    std::vector<std::uint8_t> got(out_bytes), ref(out_bytes, 0);
    Require(hipMemcpy(got.data(), d_out, out_bytes, hipMemcpyDeviceToHost) ==
                hipSuccess,
            "s11 d2h w");
    for (std::uint32_t col = 0; col < 8u; ++col) {
      for (std::uint32_t lr = 0; lr < 8u; ++lr) {
        const std::uint32_t t = col * 8u + lr;
        for (std::uint32_t gi = 0; gi < 1024u; ++gi) {
          const std::uint32_t sb = gi >> 7;
          const std::uint32_t br = (gi >> 4) & 7u;
          const std::uint32_t b = (gi >> 3) & 1u;
          const std::uint32_t cc = gi & 7u;
          const std::uint32_t nn = col * 128u + sb * 16u + b * 8u + cc;
          const std::uint32_t k0 = lr * 64u + br * 8u;
          float v[8];
          for (int i = 0; i < 8; ++i) v[i] = h_w_f32[nn * kK + k0 + i];
          encode_ref(v, ref.data() + t * 9216u + gi * 9u);
        }
      }
    }
    Require(std::memcmp(got.data(), ref.data(), out_bytes) == 0,
            "s11 encode_q8 exact match");
    (void)hipFree(d_w);
    (void)hipFree(d_out);
  }

  // 2. Test hy4_npu_pack_a_f16 on [600, 512] (non-512-multiple band tail zeroing).
  {
    constexpr std::uint32_t kRows = 600u;
    constexpr std::uint32_t kK = 512u;
    std::vector<__half> h_x(kRows * kK);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = __float2half(0.25f * std::sin(0.019f * static_cast<float>(i + 1)));
    }
    const std::size_t out_bytes = 2u * 4u * 1u * 8u * 4u * 2304u;
    void* d_x = nullptr;
    std::uint8_t* d_a = nullptr;
    Require(hipMalloc(&d_x, h_x.size() * 2u) == hipSuccess, "s11 dx");
    Require(hipMalloc(&d_a, out_bytes) == hipSuccess, "s11 da");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s11 h2d x");
    Require(hy4_npu_pack_a_f16(d_x, d_a, kRows, kK, nullptr) == 1,
            "s11 pack call");
    Require(hipDeviceSynchronize() == hipSuccess, "s11 pack sync");
    std::vector<std::uint8_t> got(out_bytes), ref(out_bytes, 0);
    Require(hipMemcpy(got.data(), d_a, out_bytes, hipMemcpyDeviceToHost) ==
                hipSuccess,
            "s11 d2h a");
    for (std::uint32_t r = 0; r < 4u; ++r) {
      for (std::uint32_t b = 0; b < 2u; ++b) {
        for (std::uint32_t kb = 0; kb < 8u; ++kb) {
          for (std::uint32_t sub = 0; sub < 4u; ++sub) {
            const std::uint32_t s_idx =
                ((((r * 2u + b) * 1u + 0u) * 8u + kb) * 4u + sub);
            for (std::uint32_t rs = 0; rs < 32u; ++rs) {
              for (std::uint32_t bk = 0; bk < 8u; ++bk) {
                const std::uint32_t row = b * 512u + r * 128u + sub * 32u + rs;
                const std::uint32_t k0 = kb * 64u + bk * 8u;
                const std::uint32_t rp = rs >> 4;
                const std::uint32_t half = (rs >> 3) & 1u;
                const std::uint32_t rr = rs & 7u;
                const std::uint32_t off =
                    (rp * 16u + bk * 2u + half) * 72u + rr * 9u;
                if (row < kRows) {
                  float v[8];
                  for (int i = 0; i < 8; ++i) {
                    v[i] = __half2float(h_x[row * kK + k0 + i]);
                  }
                  encode_ref(v, ref.data() + s_idx * 2304u + off);
                }
              }
            }
          }
        }
      }
    }
    Require(std::memcmp(got.data(), ref.data(), out_bytes) == 0,
            "s11 pack_a_f16 exact match");
    (void)hipFree(d_x);
    (void)hipFree(d_a);
  }

  // 3. Test hy4_npu_attn_gate_epilogue_f16 (both FP16 and FP32 attn_proj).
  {
    constexpr std::uint32_t kRows = 600u;
    constexpr std::uint32_t kV = 1024u;
    std::vector<std::uint16_t> h_c(2u * 8u * 512u * 128u, 0);
    std::vector<__half> h_proj_f16(kRows * kV);
    std::vector<float> h_proj_f32(kRows * kV);
    std::vector<float> h_sig(kRows * kV);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::uint32_t b = r >> 9;
      const std::uint32_t rb = r & 511u;
      for (std::uint32_t c = 0; c < kV; ++c) {
        const float gf = 1.5f * std::sin(0.011f * static_cast<float>(r * 17 + c));
        std::uint32_t bits = 0;
        std::memcpy(&bits, &gf, 4);
        const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
        const std::uint32_t col = c >> 7;
        const std::size_t c_idx =
            ((static_cast<std::size_t>(b * 8u + col) * 512u + rb) * 128u) +
            (c & 127u);
        h_c[c_idx] = bf;
        bits = static_cast<std::uint32_t>(bf) << 16;
        float bf_f = 0;
        std::memcpy(&bf_f, &bits, 4);
        const float pf = 0.7f * std::cos(0.013f * static_cast<float>(r * 23 + c));
        h_proj_f32[r * kV + c] = pf;
        h_proj_f16[r * kV + c] = __float2half(pf);
        h_sig[r * kV + c] = 1.0f / (1.0f + std::exp(-bf_f));
      }
    }
    std::uint16_t* d_c = nullptr;
    void *d_pf16 = nullptr, *d_pf32 = nullptr, *d_out = nullptr;
    Require(hipMalloc(&d_c, h_c.size() * 2u) == hipSuccess, "s11 dc");
    Require(hipMalloc(&d_pf16, h_proj_f16.size() * 2u) == hipSuccess, "s11 pf16");
    Require(hipMalloc(&d_pf32, h_proj_f32.size() * 4u) == hipSuccess, "s11 pf32");
    Require(hipMalloc(&d_out, kRows * kV * 2u) == hipSuccess, "s11 dout");
    Require(hipMemcpy(d_c, h_c.data(), h_c.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s11 h2d c");
    Require(hipMemcpy(d_pf16, h_proj_f16.data(), h_proj_f16.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s11 h2d pf16");
    Require(hipMemcpy(d_pf32, h_proj_f32.data(), h_proj_f32.size() * 4u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s11 h2d pf32");
    for (int mode : {1, 0}) {
      Require(hy4_npu_attn_gate_epilogue_f16(
                  d_c, mode ? d_pf16 : d_pf32, mode, d_out, kRows, kV, nullptr) == 1,
              "s11 epi call");
      Require(hipDeviceSynchronize() == hipSuccess, "s11 epi sync");
      std::vector<__half> got(kRows * kV);
      Require(hipMemcpy(got.data(), d_out, got.size() * 2u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s11 d2h epi");
      float max_err = 0.0f;
      for (std::size_t i = 0; i < got.size(); ++i) {
        const float pf = mode ? __half2float(h_proj_f16[i]) : h_proj_f32[i];
        const float expected = pf * h_sig[i];
        max_err = std::max(max_err, std::fabs(__half2float(got[i]) - expected));
      }
      Require(max_err < 2e-3f, "s11 epi max_err");
    }
    (void)hipFree(d_c);
    (void)hipFree(d_pf16);
    (void)hipFree(d_pf32);
    (void)hipFree(d_out);
  }
}

void TestStep12PrefillOps() {
  // 1. Test hy4_npu_linear_epilogue_f32 (with & without bias, aligned &
  //    unaligned out_f32, multiple cols & multi-band rows=600).
  for (std::uint32_t kCols : {3072u, 15360u}) {
    constexpr std::uint32_t kRows = 600u;
    const std::uint32_t kBands = (kRows + 511u) / 512u;
    const std::uint32_t kGroups = kCols / 1024u;
    const std::size_t c_elems =
        static_cast<std::size_t>(kBands) * 8u * kGroups * 512u * 128u;
    std::vector<std::uint16_t> h_c(c_elems, 0u);
    std::vector<float> h_c_f32(static_cast<std::size_t>(kRows) * kCols, 0.0f);
    std::vector<float> h_bias(kCols, 0.0f);
    for (std::uint32_t col = 0; col < kCols; ++col) {
      h_bias[col] = 0.02f * std::sin(0.037f * static_cast<float>(col + 1u));
    }
    for (std::uint32_t row = 0; row < kRows; ++row) {
      const std::uint32_t b = row >> 9;
      const std::uint32_t r_in_band = row & 511u;
      for (std::uint32_t col_idx = 0; col_idx < kCols; ++col_idx) {
        const float val = 0.35f * std::cos(0.013f * static_cast<float>(row) +
                                           0.007f * static_cast<float>(col_idx));
        std::uint32_t bits = 0u;
        std::memcpy(&bits, &val, 4);
        const std::uint16_t bf16 = static_cast<std::uint16_t>(bits >> 16);
        const std::uint32_t rounded_bits = static_cast<std::uint32_t>(bf16)
                                           << 16;
        float rounded = 0.0f;
        std::memcpy(&rounded, &rounded_bits, 4);
        h_c_f32[static_cast<std::size_t>(row) * kCols + col_idx] = rounded;
        const std::uint32_t n_tile = col_idx / 128u;
        const std::uint32_t g = n_tile >> 3;
        const std::uint32_t sub = n_tile & 7u;
        const std::uint32_t col_in_tile = col_idx & 127u;
        const std::size_t c_idx =
            ((((static_cast<std::size_t>(b) * 8u + sub) * kGroups + g) * 512u +
              r_in_band) *
                 128u +
             col_in_tile);
        h_c[c_idx] = bf16;
      }
    }
    std::uint16_t* d_c = nullptr;
    float* d_bias = nullptr;
    float* d_out = nullptr;
    const std::size_t out_elems = static_cast<std::size_t>(kRows) * kCols;
    Require(hipMalloc(&d_c, c_elems * sizeof(std::uint16_t)) == hipSuccess,
            "s12 ep c");
    Require(hipMalloc(&d_bias, kCols * sizeof(float)) == hipSuccess,
            "s12 ep bias");
    Require(hipMalloc(&d_out, (out_elems + 1u) * sizeof(float)) == hipSuccess,
            "s12 ep out");
    Require(hipMemcpy(d_c, h_c.data(), c_elems * sizeof(std::uint16_t),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s12 h2d c");
    Require(hipMemcpy(d_bias, h_bias.data(), kCols * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s12 h2d bias");
    for (int with_bias : {0, 1}) {
      for (int unaligned_off : {0, 1}) {
        float* dst = d_out + unaligned_off;
        Require(hy4_npu_linear_epilogue_f32(
                    d_c, with_bias ? d_bias : nullptr, dst, kRows, kCols,
                    nullptr) == 1,
                "s12 epilogue call");
        Require(hipDeviceSynchronize() == hipSuccess, "s12 epilogue sync");
        std::vector<float> got(out_elems);
        Require(hipMemcpy(got.data(), dst, out_elems * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s12 d2h out");
        float max_err = 0.0f;
        for (std::uint32_t r = 0; r < kRows; ++r) {
          for (std::uint32_t c = 0; c < kCols; ++c) {
            const std::size_t idx = static_cast<std::size_t>(r) * kCols + c;
            const float expected = h_c_f32[idx] + (with_bias ? h_bias[c] : 0.0f);
            max_err = std::max(max_err, std::fabs(got[idx] - expected));
          }
        }
        Require(max_err < 1e-5f, "s12 epilogue max_err");
      }
    }
    (void)hipFree(d_c);
    (void)hipFree(d_bias);
    (void)hipFree(d_out);
  }

  // 2. Test hy4_add_f16_inplace (aligned vec8 path & scalar fallback path).
  {
    constexpr std::uint32_t kN = 3089u;
    std::vector<__half> ha(kN), hb(kN);
    for (std::uint32_t i = 0; i < kN; ++i) {
      ha[i] = __float2half(0.3f * std::sin(0.011f * static_cast<float>(i)));
      hb[i] = __float2half(0.25f * std::cos(0.017f * static_cast<float>(i)));
    }
    __half *d_a = nullptr, *d_b = nullptr;
    Require(hipMalloc(&d_a, kN * sizeof(__half)) == hipSuccess, "s12 add a");
    Require(hipMalloc(&d_b, kN * sizeof(__half)) == hipSuccess, "s12 add b");
    for (int unalign : {0, 1}) {
      const std::uint32_t cnt = unalign ? 17u : 3072u;
      Require(hipMemcpy(d_a, ha.data(), kN * sizeof(__half),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s12 h2d a");
      Require(hipMemcpy(d_b, hb.data(), kN * sizeof(__half),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s12 h2d b");
      Require(hy4_add_f16_inplace(d_a + unalign, d_b + unalign, cnt, nullptr) ==
                  1,
              "s12 add_f16 call");
      Require(hipDeviceSynchronize() == hipSuccess, "s12 add_f16 sync");
      std::vector<__half> got(cnt);
      Require(hipMemcpy(got.data(), d_a + unalign, cnt * sizeof(__half),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s12 d2h add");
      float max_err = 0.0f;
      for (std::uint32_t i = 0; i < cnt; ++i) {
        const float a = __half2float(ha[i + unalign]);
        const float b = __half2float(hb[i + unalign]);
        const float exp_f16 = __half2float(__float2half(a + b));
        max_err = std::max(max_err, std::fabs(__half2float(got[i]) - exp_f16));
      }
      Require(max_err < 2e-3f, "s12 add_f16 max_err");
    }
    (void)hipFree(d_a);
    (void)hipFree(d_b);
  }

  // 3. Test SwaPrefill128Kernel 2-half split [0..T/2) + [T/2..T) exact
  //    0-bit-diff parity against single full-T launch (T = 1536, SWA window 512).
  {
    constexpr std::uint32_t kST = 1536u, kSH = 16u, kRing = 2048u, kWin = 512u;
    constexpr std::uint32_t kKvWidth = 576u, kKvLora = 512u;
    constexpr std::uint32_t kStartPos = 300u;
    const std::uint32_t swa_t0 = (kST / 2u) & ~15u;
    const float sc = 1.0f / std::sqrt(256.0f);
    std::vector<__half> hsq(static_cast<std::size_t>(kST) * kSH * kKvWidth);
    std::vector<__half> hsk(static_cast<std::size_t>(kRing) * kKvWidth);
    std::vector<float> hss(kSH);
    for (std::size_t i = 0; i < hsq.size(); ++i)
      hsq[i] = __float2half(0.18f * std::sin(static_cast<float>(i % 733)));
    for (std::size_t i = 0; i < hsk.size(); ++i)
      hsk[i] = __float2half(0.18f * std::cos(static_cast<float>(i % 619)));
    for (std::uint32_t h = 0; h < kSH; ++h)
      hss[h] = -0.4f + 0.025f * static_cast<float>(h);
    void *dq = nullptr, *dk = nullptr, *ds = nullptr, *dout_ref = nullptr,
         *dout_split = nullptr;
    const std::size_t out_elems = static_cast<std::size_t>(kST) * kSH * kKvLora;
    Require(hipMalloc(&dq, hsq.size() * 2) == hipSuccess, "s12 swa q");
    Require(hipMalloc(&dk, hsk.size() * 2) == hipSuccess, "s12 swa k");
    Require(hipMalloc(&ds, hss.size() * 4) == hipSuccess, "s12 swa s");
    Require(hipMalloc(&dout_ref, out_elems * 2) == hipSuccess, "s12 swa ref");
    Require(hipMalloc(&dout_split, out_elems * 2) == hipSuccess,
            "s12 swa split");
    Require(hipMemcpy(dq, hsq.data(), hsq.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s12 swa cpq");
    Require(hipMemcpy(dk, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s12 swa cpk");
    Require(hipMemcpy(ds, hss.data(), hss.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s12 swa cps");
    Require(hy4_mla_prefill_f16_out_half(
                dq, dk, kRing, 0, static_cast<std::int32_t>(kStartPos), kWin,
                nullptr, 0, static_cast<const float*>(ds), sc, dout_ref, kST,
                kSH, kKvWidth, kKvLora) == 1,
            "s12 swa full");
    Require(hy4_mla_prefill_f16_out_half(
                dq, dk, kRing, 0, static_cast<std::int32_t>(kStartPos), kWin,
                nullptr, 0, static_cast<const float*>(ds), sc, dout_split,
                swa_t0, kSH, kKvWidth, kKvLora) == 1,
            "s12 swa half0");
    Require(
        hy4_mla_prefill_f16_out_half(
            static_cast<const __half*>(dq) +
                static_cast<std::size_t>(swa_t0) * kSH * kKvWidth,
            dk, kRing, 0, static_cast<std::int32_t>(kStartPos + swa_t0), kWin,
            nullptr, 0, static_cast<const float*>(ds), sc,
            static_cast<__half*>(dout_split) +
                static_cast<std::size_t>(swa_t0) * kSH * kKvLora,
            kST - swa_t0, kSH, kKvWidth, kKvLora) == 1,
        "s12 swa half1");
    std::vector<std::uint16_t> href(out_elems), hsplit(out_elems);
    Require(hipMemcpy(href.data(), dout_ref, out_elems * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s12 d2h ref");
    Require(hipMemcpy(hsplit.data(), dout_split, out_elems * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s12 d2h split");
    Require(std::memcmp(href.data(), hsplit.data(), out_elems * 2) == 0,
            "s12 swa128 2-half split 0-bit-diff");
    (void)hipFree(dout_split);
    (void)hipFree(dout_ref);
    (void)hipFree(ds);
    (void)hipFree(dk);
    (void)hipFree(dq);
  }
}

void TestStep13DecodeOps() {
  // 1. Fused DFly2 residual + post_norm + next_norm + FP16 output
  {
    constexpr std::uint32_t kR = 48u, kC = 3072u;
    constexpr float kEps = 1e-5f;
    std::vector<float> hx(kR * kC), hy(kR * kC), hpeer32(kR * kC), hpw(kC),
        hnw(kC);
    std::vector<__half> hpeer16(kR * kC);
    for (std::size_t i = 0; i < hx.size(); ++i) {
      hx[i] = 0.03f * static_cast<float>(static_cast<int>((i * 7) % 31) - 15);
      hy[i] = 0.02f * static_cast<float>(static_cast<int>((i * 11) % 29) - 14);
      const float p =
          0.015f * static_cast<float>(static_cast<int>((i * 13) % 23) - 11);
      hpeer16[i] = __float2half(p);
      hpeer32[i] = __half2float(hpeer16[i]);
    }
    for (std::uint32_t c = 0; c < kC; ++c) {
      hpw[c] = 0.8f + 0.0002f * static_cast<float>(c % 251);
      hnw[c] = 0.9f + 0.0001f * static_cast<float>(c % 197);
    }

    float *dx = nullptr, *dy = nullptr, *dp32 = nullptr, *dpw = nullptr,
          *dnw = nullptr, *dout = nullptr;
    __half *dp16 = nullptr, *dout16 = nullptr;
    Require(hipMalloc(&dx, hx.size() * 4) == hipSuccess, "s13 dx");
    Require(hipMalloc(&dy, hy.size() * 4) == hipSuccess, "s13 dy");
    Require(hipMalloc(&dp32, hpeer32.size() * 4) == hipSuccess, "s13 dp32");
    Require(hipMalloc(&dp16, hpeer16.size() * 2) == hipSuccess, "s13 dp16");
    Require(hipMalloc(&dpw, hpw.size() * 4) == hipSuccess, "s13 dpw");
    Require(hipMalloc(&dnw, hnw.size() * 4) == hipSuccess, "s13 dnw");
    Require(hipMalloc(&dout, hx.size() * 4) == hipSuccess, "s13 dout");
    Require(hipMalloc(&dout16, hx.size() * 2) == hipSuccess, "s13 dout16");
    Require(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpx");
    Require(hipMemcpy(dy, hy.data(), hy.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpy");
    Require(hipMemcpy(dp32, hpeer32.data(), hpeer32.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s13 cpp32");
    Require(hipMemcpy(dp16, hpeer16.data(), hpeer16.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s13 cpp16");
    Require(hipMemcpy(dpw, hpw.data(), hpw.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cppw");
    Require(hipMemcpy(dnw, hnw.data(), hnw.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpnw");

    // Case A: peer_mode=1 (FP16), post_norm + next_norm + out_f16
    Require(hy4_dfly_residual_norm_f16(dx, dy, dp16, 1, dpw, dnw, dout, dout16,
                                       kR, kC, kEps) == 1,
            "s13 dfly norm case A");
    std::vector<float> got_x(hx.size()), got_out(hx.size());
    std::vector<__half> got_out16(hx.size());
    Require(hipMemcpy(got_x.data(), dx, got_x.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 d2h x");
    Require(hipMemcpy(got_out.data(), dout, got_out.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 d2h out");
    Require(hipMemcpy(got_out16.data(), dout16, got_out16.size() * 2,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 d2h out16");

    std::vector<float> ref_x = hx;
    for (std::uint32_t r = 0; r < kR; ++r) {
      float sq_u = 0.0f;
      for (std::uint32_t c = 0; c < kC; ++c) {
        const float u = hy[r * kC + c] + hpeer32[r * kC + c];
        sq_u += u * u;
      }
      const float inv_u = 1.0f / std::sqrt(sq_u / static_cast<float>(kC) + kEps);
      float sq_x = 0.0f;
      for (std::uint32_t c = 0; c < kC; ++c) {
        const float u =
            (hy[r * kC + c] + hpeer32[r * kC + c]) * inv_u * hpw[c];
        ref_x[r * kC + c] += u;
        sq_x += ref_x[r * kC + c] * ref_x[r * kC + c];
      }
      const float inv_x = 1.0f / std::sqrt(sq_x / static_cast<float>(kC) + kEps);
      for (std::uint32_t c = 0; c < kC; ++c) {
        const float n = ref_x[r * kC + c] * inv_x * hnw[c];
        Require(std::fabs(got_x[r * kC + c] - ref_x[r * kC + c]) < 2e-5f,
                "s13 dfly x diff");
        Require(std::fabs(got_out[r * kC + c] - n) < 2e-5f,
                "s13 dfly out diff");
        Require(std::fabs(__half2float(got_out16[r * kC + c]) - n) < 2e-3f,
                "s13 dfly out16 diff");
      }
    }

    // Case B: peer_mode=2 (FP32), post_norm=nullptr, next_norm!=nullptr
    Require(hy4_dfly_residual_norm_f16(dx, dy, dp32, 2, nullptr, dnw, dout,
                                       nullptr, kR, kC, kEps) == 1,
            "s13 dfly norm case B");
    Require(hipMemcpy(got_out.data(), dout, got_out.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 d2h out B");
    for (std::uint32_t r = 0; r < kR; ++r) {
      float sq_x = 0.0f;
      for (std::uint32_t c = 0; c < kC; ++c) {
        ref_x[r * kC + c] += hy[r * kC + c] + hpeer32[r * kC + c];
        sq_x += ref_x[r * kC + c] * ref_x[r * kC + c];
      }
      const float inv_x = 1.0f / std::sqrt(sq_x / static_cast<float>(kC) + kEps);
      for (std::uint32_t c = 0; c < kC; ++c) {
        const float n = ref_x[r * kC + c] * inv_x * hnw[c];
        Require(std::fabs(got_out[r * kC + c] - n) < 2e-5f,
                "s13 dfly out B diff");
      }
    }
    (void)hipFree(dout16);
    (void)hipFree(dout);
    (void)hipFree(dnw);
    (void)hipFree(dpw);
    (void)hipFree(dp16);
    (void)hipFree(dp32);
    (void)hipFree(dy);
    (void)hipFree(dx);
  }

  // 2. Self-resetting arrivals in hy4_stage_partial / hy4_stage_partial_f16
  {
    constexpr std::uint32_t kBig = 30u * 3072u;
    std::vector<float> h_in(kBig, 1.25f);
    float *d_in = nullptr, *d_send = nullptr;
    std::uint32_t *d_sums = nullptr, *d_arr = nullptr;
    std::uint64_t* d_ready = nullptr;
    Require(hipMalloc(&d_in, kBig * 4) == hipSuccess, "s13 stg in");
    Require(hipMalloc(&d_send, kBig * 4) == hipSuccess, "s13 stg send");
    Require(hipMalloc(&d_sums, 256 * 4) == hipSuccess, "s13 stg sums");
    Require(hipMalloc(&d_arr, 4) == hipSuccess, "s13 stg arr");
    Require(hipMalloc(&d_ready, 8) == hipSuccess, "s13 stg rdy");
    Require(hipMemcpy(d_in, h_in.data(), kBig * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 stg cp");
    Require(hipMemset(d_arr, 0, 4) == hipSuccess, "s13 arr init0");
    Require(hipMemset(d_ready, 0, 8) == hipSuccess, "s13 rdy init0");
    for (std::uint64_t v = 1; v <= 4; ++v) {
      const std::uint32_t cnt = (v & 1u) ? kBig : 1024u;
      Require(hy4_stage_partial(d_in, d_send, cnt, d_sums, d_arr, d_ready, v) ==
                  1,
              "s13 stage f32");
      Require(hy4_stage_partial_f16(d_in, d_send, cnt, d_sums, d_arr, d_ready,
                                    v + 10u) == 1,
              "s13 stage f16");
      std::uint32_t h_arr = 99u;
      std::uint64_t h_rdy = 0u;
      Require(hipMemcpy(&h_arr, d_arr, 4, hipMemcpyDeviceToHost) == hipSuccess,
              "s13 arr d2h");
      Require(hipMemcpy(&h_rdy, d_ready, 8, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s13 rdy d2h");
      Require(h_arr == 0u && h_rdy == v + 10u, "s13 self-reset arrivals");
    }
    (void)hipFree(d_ready);
    (void)hipFree(d_arr);
    (void)hipFree(d_sums);
    (void)hipFree(d_send);
    (void)hipFree(d_in);
  }

  // 3. Multi-session Sparse MLA at T=30 (6x5): B62_ON vs HY4_NO_STEP13=1
  {
    constexpr std::uint32_t kStates = 6u, kRows = 5u, kT = kStates * kRows;
    constexpr std::uint32_t kHeads = 16u, kDk = 576u, kDv = 512u;
    constexpr std::uint32_t kRing = 1024u, kNSel = 512u;
    std::vector<__half> hq(kT * kHeads * kDk), hk(kStates * kRing * kDk);
    for (std::size_t i = 0; i < hq.size(); ++i) {
      hq[i] = __float2half(0.02f *
                           static_cast<float>(static_cast<int>(i % 19) - 9));
    }
    for (std::size_t i = 0; i < hk.size(); ++i) {
      hk[i] = __float2half(0.02f *
                           static_cast<float>(static_cast<int>((i * 3) % 23) - 11));
    }
    std::vector<float> hsinks(kHeads, 0.1f);
    std::vector<std::uint32_t> h_tstate(kT);
    std::vector<std::int32_t> h_qpos(kT), h_sel(kT * kNSel);
    for (std::uint32_t t = 0; t < kT; ++t) {
      h_tstate[t] = t / kRows;
      h_qpos[t] = 700 + static_cast<std::int32_t>(t % kRows);
      for (std::uint32_t j = 0; j < kNSel; ++j) {
        h_sel[t * kNSel + j] = static_cast<std::int32_t>(j);
      }
    }
    __half *dq = nullptr, *dk = nullptr;
    const void** d_kptrs = nullptr;
    std::uint32_t* d_ts = nullptr;
    std::int32_t *d_qp = nullptr, *d_sel = nullptr;
    float *d_sinks = nullptr, *d_out_on = nullptr, *d_out_off = nullptr;
    Require(hipMalloc(&dq, hq.size() * 2) == hipSuccess, "s13 mla q");
    Require(hipMalloc(&dk, hk.size() * 2) == hipSuccess, "s13 mla k");
    Require(hipMalloc(&d_kptrs, kStates * sizeof(void*)) == hipSuccess,
            "s13 mla kp");
    Require(hipMalloc(&d_ts, kT * 4) == hipSuccess, "s13 mla ts");
    Require(hipMalloc(&d_qp, kT * 4) == hipSuccess, "s13 mla qp");
    Require(hipMalloc(&d_sel, h_sel.size() * 4) == hipSuccess, "s13 mla sel");
    Require(hipMalloc(&d_sinks, kHeads * 4) == hipSuccess, "s13 mla sinks");
    Require(hipMalloc(&d_out_on, kT * kHeads * kDv * 4) == hipSuccess,
            "s13 mla out on");
    Require(hipMalloc(&d_out_off, kT * kHeads * kDv * 4) == hipSuccess,
            "s13 mla out off");
    std::vector<const void*> h_kptrs(kStates);
    for (std::uint32_t s = 0; s < kStates; ++s) {
      h_kptrs[s] = dk + static_cast<std::size_t>(s) * kRing * kDk;
    }
    Require(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpq");
    Require(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpk");
    Require(hipMemcpy(d_kptrs, h_kptrs.data(), kStates * sizeof(void*),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s13 cpkp");
    Require(hipMemcpy(d_ts, h_tstate.data(), kT * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpts");
    Require(hipMemcpy(d_qp, h_qpos.data(), kT * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s13 cpqp");
    Require(hipMemcpy(d_sel, h_sel.data(), h_sel.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s13 cpsel");
    Require(hipMemcpy(d_sinks, hsinks.data(), kHeads * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s13 cpsinks");
    const float sc = 1.0f / std::sqrt(256.0f);
    Require(hy4_mla_prefill_f16_multi(dq, d_kptrs, d_ts, d_qp, kRing, 0, 0,
                                      d_sel, kNSel, d_sinks, sc, d_out_on, kT,
                                      kHeads, kDk, kDv, kNSel) == 1,
            "s13 mla multi on");
    setenv("HY4_NO_STEP13", "1", 1);
    Require(hy4_mla_prefill_f16_multi(dq, d_kptrs, d_ts, d_qp, kRing, 0, 0,
                                      d_sel, kNSel, d_sinks, sc, d_out_off, kT,
                                      kHeads, kDk, kDv, kNSel) == 1,
            "s13 mla multi off");
    unsetenv("HY4_NO_STEP13");
    std::vector<float> hon(kT * kHeads * kDv), hoff(kT * kHeads * kDv);
    Require(hipMemcpy(hon.data(), d_out_on, hon.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 mla d2h on");
    Require(hipMemcpy(hoff.data(), d_out_off, hoff.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s13 mla d2h off");
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < hon.size(); ++i) {
      Require(std::isfinite(hon[i]), "s13 mla finite");
      max_diff = std::fmax(max_diff, std::fabs(hon[i] - hoff[i]));
    }
    Require(max_diff < 1e-4f, "s13 mla multi split8 parity");
    (void)hipFree(d_out_off);
    (void)hipFree(d_out_on);
    (void)hipFree(d_sinks);
    (void)hipFree(d_sel);
    (void)hipFree(d_qp);
    (void)hipFree(d_ts);
    (void)hipFree(d_kptrs);
    (void)hipFree(dk);
    (void)hipFree(dq);
  }
}

void TestStep14LosslessOps() {
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  std::uint32_t seed = 0x514e63u;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<std::int32_t>(seed >> 8) - 8388608) /
           8388608.0f;
  };

  void* d_scratch = nullptr;
  Require(hipMalloc(&d_scratch, hy4_gemv_scratch_bytes()) == hipSuccess,
          "s14 gemv scratch");
  Require(hipMemset(d_scratch, 0, hy4_gemv_scratch_bytes()) == hipSuccess,
          "s14 gemv scratch zero");

  // 1. hy4_q8_0_to_q4_k + head_q4k_gemv_kernel (argmax & top2 across T=1..6).
  {
    constexpr std::uint32_t kRows = 2112u;  // 33 * 64, even for TP2
    constexpr std::uint32_t kCols = 3072u;
    constexpr std::uint32_t kMaxT = 6u;
    std::vector<Q8Blk> h_q8(static_cast<std::size_t>(kRows) * (kCols / 32u));
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t b = 0; b < kCols / 32u; ++b) {
        Q8Blk& blk = h_q8[static_cast<std::size_t>(r) * (kCols / 32u) + b];
        blk.d = __float2half(0.015f * (0.5f + std::fabs(rnd())));
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(std::lrintf(75.0f * rnd()));
          blk.qs[i] = static_cast<std::int8_t>(std::max(-127, std::min(127, q)));
        }
      }
    }
    std::vector<float> h_x(kMaxT * kCols);
    for (std::size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.6f * rnd();

    void *d_q8 = nullptr, *d_q4k = nullptr;
    float *d_x = nullptr, *d_logits = nullptr;
    float *d_v1 = nullptr, *d_v2 = nullptr, *d_tp0 = nullptr, *d_tp1 = nullptr;
    std::int32_t *d_idx = nullptr, *d_i1 = nullptr, *d_i2 = nullptr;
    const std::size_t q8_bytes = h_q8.size() * sizeof(Q8Blk);
    const std::size_t q4k_bytes =
        static_cast<std::size_t>(kRows) * (kCols / 256u) * 144u;
    Require(hipMalloc(&d_q8, q8_bytes) == hipSuccess, "s14 q8");
    Require(hipMalloc(&d_q4k, q4k_bytes) == hipSuccess, "s14 q4k");
    Require(hipMalloc(&d_x, h_x.size() * 4) == hipSuccess, "s14 x");
    Require(hipMalloc(&d_logits, kMaxT * kRows * 4) == hipSuccess,
            "s14 logits");
    Require(hipMalloc(&d_idx, kMaxT * 4) == hipSuccess, "s14 idx");
    Require(hipMalloc(&d_i1, kMaxT * 4) == hipSuccess, "s14 i1");
    Require(hipMalloc(&d_i2, kMaxT * 4) == hipSuccess, "s14 i2");
    Require(hipMalloc(&d_v1, kMaxT * 4) == hipSuccess, "s14 v1");
    Require(hipMalloc(&d_v2, kMaxT * 4) == hipSuccess, "s14 v2");
    Require(hipMalloc(&d_tp0, kMaxT * 8 * 4) == hipSuccess, "s14 tp0");
    Require(hipMalloc(&d_tp1, kMaxT * 8 * 4) == hipSuccess, "s14 tp1");
    Require(hipMemcpy(d_q8, h_q8.data(), q8_bytes, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s14 cp q8");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s14 cp x");

    Require(hy4_q8_0_to_q4_k(d_q8, d_q4k, kRows, kCols, nullptr) == 1,
            "s14 q8_0_to_q4_k");

    // Verify Q4_K GEMV closely tracks Q8_0 GEMV (high SNR).
    std::vector<float> h_log_q8(kRows), h_log_q4k(kRows);
    Require(hy4_gemv(8, d_q8, d_x, d_logits, kRows, kCols, 1u, d_scratch,
                     nullptr) == 0,
            "s14 q8 ref gemv");
    Require(hipMemcpy(h_log_q8.data(), d_logits, kRows * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s14 d2h q8 log");
    Require(hy4_gemv(12, d_q4k, d_x, d_logits, kRows, kCols, 1u, d_scratch,
                     nullptr) == 0,
            "s14 q4k ref gemv");
    Require(hipMemcpy(h_log_q4k.data(), d_logits, kRows * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s14 d2h q4k log");
    double err2 = 0.0, sig2 = 0.0;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const double diff =
          static_cast<double>(h_log_q4k[r]) - static_cast<double>(h_log_q8[r]);
      err2 += diff * diff;
      sig2 += static_cast<double>(h_log_q8[r]) * h_log_q8[r];
    }
    Require(sig2 > 1.0 && (err2 / sig2) < 0.03, "s14 q8->q4k snr");

    for (std::uint32_t nt : {1u, 2u, 4u, 6u}) {
      Require(hy4_gemv(12, d_q4k, d_x, d_logits, kRows, kCols, nt, d_scratch,
                       nullptr) == 0,
              "s14 q4k gemv nt");
      std::vector<float> ref(nt * kRows);
      Require(hipMemcpy(ref.data(), d_logits, ref.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s14 ref logits");

      Require(hy4_head_argmax(12, d_q4k, d_x, kRows, nt, kCols, d_idx, nullptr,
                              0u, nullptr) == 0,
              "s14 head_argmax q4k");
      Require(hy4_head_top2(12, d_q4k, d_x, kRows, nt, kCols, d_i1, d_v1, d_i2,
                            d_v2, nullptr, 0u, nullptr) == 0,
              "s14 head_top2 q4k");
      std::vector<std::int32_t> got_idx(nt), got_i1(nt), got_i2(nt);
      std::vector<float> got_v1(nt), got_v2(nt);
      Require(hipMemcpy(got_idx.data(), d_idx, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 d2h idx");
      Require(hipMemcpy(got_i1.data(), d_i1, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 d2h i1");
      Require(hipMemcpy(got_i2.data(), d_i2, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 d2h i2");
      Require(hipMemcpy(got_v1.data(), d_v1, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 d2h v1");
      Require(hipMemcpy(got_v2.data(), d_v2, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 d2h v2");
      for (std::uint32_t t = 0; t < nt; ++t) {
        const float* row = ref.data() + t * kRows;
        int w1 = -1, w2 = -1;
        float b1 = -INFINITY, b2 = -INFINITY;
        for (std::uint32_t r = 0; r < kRows; ++r) {
          const float v = row[r];
          if (v > b1) {
            b2 = b1;
            w2 = w1;
            b1 = v;
            w1 = static_cast<int>(r);
          } else if (v > b2) {
            b2 = v;
            w2 = static_cast<int>(r);
          }
        }
        Require(got_idx[t] == w1 && got_i1[t] == w1 && got_i2[t] == w2,
                "s14 q4k top1/top2 indices");
        RequireNear(got_v1[t], b1, 2e-4f, "s14 q4k top1 val");
        RequireNear(got_v2[t], b2, 2e-4f, "s14 q4k top2 val");
      }

      // TP2 split parity on head_top2 (rank 0 + rank 1 + simulated AllReduce).
      const std::uint32_t half_r = kRows / 2u;
      const std::size_t row_b = (kCols / 256u) * 144u;
      Require(hy4_head_top2(12, d_q4k, d_x, half_r, nt, kCols, nullptr, nullptr,
                            nullptr, nullptr, d_tp0, 0u, nullptr) == 0,
              "s14 head_top2 tp r0");
      Require(hy4_head_top2(12, static_cast<const char*>(d_q4k) + half_r * row_b,
                            d_x, half_r, nt, kCols, nullptr, nullptr, nullptr,
                            nullptr, d_tp1, 1u, nullptr) == 0,
              "s14 head_top2 tp r1");
      Require(hy4_add_rows(d_tp0, d_tp1, 8u * nt) == 1, "s14 tp sum");
      Require(hy4_top2_pick_tp2(d_tp0, nt, half_r, d_i1, d_v1, d_i2, d_v2) == 1,
              "s14 top2 pick tp2");
      std::vector<std::int32_t> tp_i1(nt), tp_i2(nt);
      Require(hipMemcpy(tp_i1.data(), d_i1, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 tp i1");
      Require(hipMemcpy(tp_i2.data(), d_i2, nt * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "s14 tp i2");
      for (std::uint32_t t = 0; t < nt; ++t) {
        Require(tp_i1[t] == got_i1[t] && tp_i2[t] == got_i2[t],
                "s14 q4k tp2 top2 parity");
      }
    }

    (void)hipFree(d_tp1);
    (void)hipFree(d_tp0);
    (void)hipFree(d_v2);
    (void)hipFree(d_v1);
    (void)hipFree(d_i2);
    (void)hipFree(d_i1);
    (void)hipFree(d_idx);
    (void)hipFree(d_logits);
    (void)hipFree(d_x);
    (void)hipFree(d_q4k);
    (void)hipFree(d_q8);
  }

  // 2. Bit-exact hy4_gemv_triple & hy4_f16_dense_triple + 80-block sk2 pair.
  {
    constexpr std::uint32_t kM1 = 1536u, kM2 = 576u, kM3 = 128u, kK = 3072u;
    constexpr std::uint32_t kMaxN = 64u;
    auto make_q8 = [&](std::uint32_t rows, std::uint32_t cols) {
      std::vector<Q8Blk> h(static_cast<std::size_t>(rows) * (cols / 32u));
      for (auto& b : h) {
        b.d = __float2half(0.02f * (0.5f + std::fabs(rnd())));
        for (int i = 0; i < 32; ++i) {
          b.qs[i] = static_cast<std::int8_t>(std::lrintf(60.0f * rnd()));
        }
      }
      void* d = nullptr;
      Require(hipMalloc(&d, h.size() * sizeof(Q8Blk)) == hipSuccess,
              "s14 make_q8");
      Require(hipMemcpy(d, h.data(), h.size() * sizeof(Q8Blk),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s14 cp make_q8");
      return d;
    };
    void* w1 = make_q8(kM1, kK);
    void* w2 = make_q8(kM2, kK);
    void* w3 = make_q8(kM3, kK);
    std::vector<float> hx(kMaxN * kK);
    std::vector<__half> hx16(kMaxN * kK);
    for (std::size_t i = 0; i < hx.size(); ++i) {
      hx[i] = 0.5f * rnd();
      hx16[i] = __float2half(hx[i]);
    }
    float *dx = nullptr, *y1 = nullptr, *y2 = nullptr, *y3 = nullptr;
    float *r1 = nullptr, *r2 = nullptr, *r3 = nullptr;
    __half* dx16 = nullptr;
    Require(hipMalloc(&dx, hx.size() * 4) == hipSuccess, "s14 dx");
    Require(hipMalloc(&dx16, hx16.size() * 2) == hipSuccess, "s14 dx16");
    Require(hipMalloc(&y1, kMaxN * kM1 * 4) == hipSuccess, "s14 y1");
    Require(hipMalloc(&y2, kMaxN * kM2 * 4) == hipSuccess, "s14 y2");
    Require(hipMalloc(&y3, kMaxN * kM3 * 4) == hipSuccess, "s14 y3");
    Require(hipMalloc(&r1, kMaxN * kM1 * 4) == hipSuccess, "s14 r1");
    Require(hipMalloc(&r2, kMaxN * kM2 * 4) == hipSuccess, "s14 r2");
    Require(hipMalloc(&r3, kMaxN * kM3 * 4) == hipSuccess, "s14 r3");
    Require(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s14 cp dx");
    Require(hipMemcpy(dx16, hx16.data(), hx16.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s14 cp dx16");

    auto check_exact = [](const float* da, const float* db, std::size_t count,
                          const char* what) {
      std::vector<float> ha(count), hb(count);
      Require(hipMemcpy(ha.data(), da, count * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      Require(hipMemcpy(hb.data(), db, count * 4, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      Require(std::memcmp(ha.data(), hb.data(), count * 4) == 0, what);
    };

    for (std::uint32_t nt : {1u, 4u, 7u, 8u}) {
      Require(hy4_gemv_triple(8, w1, y1, kM1, w2, y2, kM2, w3, y3, kM3, dx, kK,
                              nt, d_scratch, nullptr) == 0,
              "s14 gemv_triple");
      Require(hy4_gemv(8, w1, dx, r1, kM1, kK, nt, d_scratch, nullptr) == 0,
              "s14 gemv r1");
      Require(hy4_gemv(8, w2, dx, r2, kM2, kK, nt, d_scratch, nullptr) == 0,
              "s14 gemv r2");
      Require(hy4_gemv(8, w3, dx, r3, kM3, kK, nt, d_scratch, nullptr) == 0,
              "s14 gemv r3");
      Require(hipDeviceSynchronize() == hipSuccess, "s14 sync gemv_triple");
      check_exact(y1, r1, nt * kM1, "s14 gemv_triple bitexact m1");
      check_exact(y2, r2, nt * kM2, "s14 gemv_triple bitexact m2");
      check_exact(y3, r3, nt * kM3, "s14 gemv_triple bitexact m3");
    }

    for (std::uint32_t nt : {18u, 24u, 48u, 64u}) {
      Require(hy4_f16_dense_triple(8, w1, y1, kM1, w2, y2, kM2, w3, y3, kM3,
                                   dx16, nt, kK, 1u, nullptr) == 0,
              "s14 f16_dense_triple");
      Require(hy4_f16_dense(8, w1, dx16, r1, kM1, nt, kK, 1u, 1u, nullptr) == 0,
              "s14 f16_dense r1");
      Require(hy4_f16_dense(8, w2, dx16, r2, kM2, nt, kK, 1u, 1u, nullptr) == 0,
              "s14 f16_dense r2");
      Require(hy4_f16_dense(8, w3, dx16, r3, kM3, nt, kK, 1u, 1u, nullptr) == 0,
              "s14 f16_dense r3");
      Require(hipDeviceSynchronize() == hipSuccess, "s14 sync f16_triple");
      check_exact(y1, r1, nt * kM1, "s14 f16_dense_triple bitexact m1");
      check_exact(y2, r2, nt * kM2, "s14 f16_dense_triple bitexact m2");
      check_exact(y3, r3, nt * kM3, "s14 f16_dense_triple bitexact m3");
    }

    // Also verify 80-block paired wq_b(4096) + indexer_attn_q_b(1024), k=1536.
    void* wqb = make_q8(4096u, 1536u);
    void* wiq = make_q8(1024u, 1536u);
    float *yqb = nullptr, *yiq = nullptr, *rqb = nullptr, *riq = nullptr;
    Require(hipMalloc(&yqb, 48u * 4096u * 4) == hipSuccess, "s14 yqb");
    Require(hipMalloc(&yiq, 48u * 1024u * 4) == hipSuccess, "s14 yiq");
    Require(hipMalloc(&rqb, 48u * 4096u * 4) == hipSuccess, "s14 rqb");
    Require(hipMalloc(&riq, 48u * 1024u * 4) == hipSuccess, "s14 riq");
    for (std::uint32_t nt : {12u, 24u, 48u}) {
      Require(hy4_f16_dense_pair(8, wqb, yqb, 4096u, wiq, yiq, 1024u, dx16, nt,
                                 1536u, 1u, nullptr) == 0,
              "s14 wqb+iq pair");
      Require(hy4_f16_dense(8, wqb, dx16, rqb, 4096u, nt, 1536u, 1u, 1u,
                            nullptr) == 0,
              "s14 wqb ref");
      Require(hy4_f16_dense(8, wiq, dx16, riq, 1024u, nt, 1536u, 1u, 1u,
                            nullptr) == 0,
              "s14 wiq ref");
      Require(hipDeviceSynchronize() == hipSuccess, "s14 sync wqb+iq");
      check_exact(yqb, rqb, nt * 4096u, "s14 wqb+iq bitexact wqb");
      check_exact(yiq, riq, nt * 1024u, "s14 wqb+iq bitexact wiq");
    }
    (void)hipFree(riq);
    (void)hipFree(rqb);
    (void)hipFree(yiq);
    (void)hipFree(yqb);
    (void)hipFree(wiq);
    (void)hipFree(wqb);

    (void)hipFree(r3);
    (void)hipFree(r2);
    (void)hipFree(r1);
    (void)hipFree(y3);
    (void)hipFree(y2);
    (void)hipFree(y1);
    (void)hipFree(dx16);
    (void)hipFree(dx);
    (void)hipFree(w3);
    (void)hipFree(w2);
    (void)hipFree(w1);
  }
  (void)hipFree(d_scratch);
}

void TestStep15LosslessOps() {
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  static_assert(sizeof(Q8Blk) == 34);

  std::uint32_t rng = 0x51500015u;
  auto rnd = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return static_cast<float>(static_cast<std::int32_t>(rng % 2001u) - 1000) /
           1000.0f;
  };
  auto make_q8 = [&](std::uint32_t rows, std::uint32_t cols) {
    std::vector<Q8Blk> h(static_cast<std::size_t>(rows) * (cols / 32u));
    for (auto& b : h) {
      b.d = __float2half(0.02f * (0.5f + std::fabs(rnd())));
      for (int i = 0; i < 32; ++i) {
        b.qs[i] = static_cast<std::int8_t>(std::lrintf(60.0f * rnd()));
      }
    }
    void* d = nullptr;
    Require(hipMalloc(&d, h.size() * sizeof(Q8Blk)) == hipSuccess,
            "s15 make_q8");
    Require(hipMemcpy(d, h.data(), h.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp make_q8");
    return d;
  };

  void* d_scratch = nullptr;
  Require(hipMalloc(&d_scratch, hy4_gemv_scratch_bytes()) == hipSuccess,
          "s15 gemv scratch");

  // 1. 0-ULP bit-exact narrow-K hy4_gemv & hy4_gemv_pair (k=256,512,1024,1536).
  {
    constexpr std::uint32_t kM1 = 1024u, kM2 = 256u, kMaxK = 3072u, kMaxN = 8u;
    std::vector<float> hx(kMaxN * kMaxK);
    for (float& v : hx) v = 0.5f * rnd();
    float *dx = nullptr, *y_new = nullptr, *y_ref = nullptr;
    float *y2_new = nullptr, *y2_ref = nullptr;
    Require(hipMalloc(&dx, hx.size() * 4) == hipSuccess, "s15 dx");
    Require(hipMalloc(&y_new, kMaxN * kM1 * 4) == hipSuccess, "s15 y_new");
    Require(hipMalloc(&y_ref, kMaxN * kM1 * 4) == hipSuccess, "s15 y_ref");
    Require(hipMalloc(&y2_new, kMaxN * kM2 * 4) == hipSuccess, "s15 y2_new");
    Require(hipMalloc(&y2_ref, kMaxN * kM2 * 4) == hipSuccess, "s15 y2_ref");
    Require(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp dx");

    for (std::uint32_t k : {256u, 512u, 1024u, 1536u, 3072u}) {
      void* w1 = make_q8(kM1, k);
      void* w2 = make_q8(kM2, k);
      for (std::uint32_t nt : {1u, 4u, 8u}) {
        unsetenv("HY4_NO_STEP15_GEMV");
        Require(hy4_gemv(8, w1, dx, y_new, kM1, k, nt, d_scratch, nullptr) == 0,
                "s15 gemv new");
        setenv("HY4_NO_STEP15_GEMV", "1", 1);
        Require(hy4_gemv(8, w1, dx, y_ref, kM1, k, nt, d_scratch, nullptr) == 0,
                "s15 gemv ref");
        unsetenv("HY4_NO_STEP15_GEMV");
        Require(hipDeviceSynchronize() == hipSuccess, "s15 gemv sync");
        std::vector<float> ha(nt * kM1), hb(nt * kM1);
        Require(hipMemcpy(ha.data(), y_new, ha.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 d2h ha");
        Require(hipMemcpy(hb.data(), y_ref, hb.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 d2h hb");
        Require(std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0,
                "s15 gemv narrow-K bitexact");

        Require(hy4_gemv_pair(8, w1, y_new, kM1, w2, y2_new, kM2, dx, k, nt,
                              d_scratch, nullptr) == 0,
                "s15 gemv_pair new");
        setenv("HY4_NO_STEP15_GEMV", "1", 1);
        Require(hy4_gemv_pair(8, w1, y_ref, kM1, w2, y2_ref, kM2, dx, k, nt,
                              d_scratch, nullptr) == 0,
                "s15 gemv_pair ref");
        unsetenv("HY4_NO_STEP15_GEMV");
        Require(hipDeviceSynchronize() == hipSuccess, "s15 gemv_pair sync");
        std::vector<float> p1a(nt * kM1), p1b(nt * kM1);
        std::vector<float> p2a(nt * kM2), p2b(nt * kM2);
        Require(hipMemcpy(p1a.data(), y_new, p1a.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 p1a");
        Require(hipMemcpy(p1b.data(), y_ref, p1b.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 p1b");
        Require(hipMemcpy(p2a.data(), y2_new, p2a.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 p2a");
        Require(hipMemcpy(p2b.data(), y2_ref, p2b.size() * 4,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s15 p2b");
        Require(std::memcmp(p1a.data(), p1b.data(), p1a.size() * 4) == 0 &&
                    std::memcmp(p2a.data(), p2b.data(), p2a.size() * 4) == 0,
                "s15 gemv_pair narrow-K bitexact");
      }
      (void)hipFree(w2);
      (void)hipFree(w1);
    }
    (void)hipFree(y2_ref);
    (void)hipFree(y2_new);
    (void)hipFree(y_ref);
    (void)hipFree(y_new);
    (void)hipFree(dx);
  }

  // 2. Wide 144-block SwiGLU (m=4608, k=3072) & 128-block k=1024 Split-K=2 WMMA
  //    at n=8 (single-stream DFly2) and n=24 (multi-stream).
  {
    constexpr std::uint32_t kMaxN = 24u;
    void* wg = make_q8(4608u, 3072u);
    void* wu = make_q8(4608u, 3072u);
    void* wqb = make_q8(8192u, 1024u);
    std::vector<__half> hx3072(kMaxN * 3072u), hx1024(kMaxN * 1024u);
    for (auto& h : hx3072) h = __float2half(0.4f * rnd());
    for (auto& h : hx1024) h = __float2half(0.4f * rnd());
    __half *dx3 = nullptr, *dx1 = nullptr, *sw_new = nullptr, *sw_ref = nullptr;
    float *qb_new = nullptr, *qb_ref = nullptr;
    Require(hipMalloc(&dx3, hx3072.size() * 2) == hipSuccess, "s15 dx3");
    Require(hipMalloc(&dx1, hx1024.size() * 2) == hipSuccess, "s15 dx1");
    Require(hipMalloc(&sw_new, kMaxN * 4608u * 2) == hipSuccess, "s15 sw_new");
    Require(hipMalloc(&sw_ref, kMaxN * 4608u * 2) == hipSuccess, "s15 sw_ref");
    Require(hipMalloc(&qb_new, kMaxN * 8192u * 4) == hipSuccess, "s15 qb_new");
    Require(hipMalloc(&qb_ref, kMaxN * 8192u * 4) == hipSuccess, "s15 qb_ref");
    Require(hipMemcpy(dx3, hx3072.data(), hx3072.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp dx3");
    Require(hipMemcpy(dx1, hx1024.data(), hx1024.size() * 2,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp dx1");

    for (std::uint32_t nt : {8u, 24u}) {
      unsetenv("HY4_NO_STEP15_MM");
      Require(hy4_f16_dense_swiglu(8, wg, wu, dx3, sw_new, 4608u, nt, 3072u, 3u,
                                   0.0f, nullptr) == 0,
              "s15 swiglu 144blk sk2");
      Require(hy4_f16_dense(8, wqb, dx1, qb_new, 8192u, nt, 1024u, 1u, 1u,
                            nullptr) == 0,
              "s15 wqb 128blk k1024 sk2");
      setenv("HY4_NO_STEP15_MM", "1", 1);
      Require(hy4_f16_dense_swiglu(8, wg, wu, dx3, sw_ref, 4608u, nt, 3072u, 3u,
                                   0.0f, nullptr) == 0,
              "s15 swiglu ref");
      Require(hy4_f16_dense(8, wqb, dx1, qb_ref, 8192u, nt, 1024u, 1u, 1u,
                            nullptr) == 0,
              "s15 wqb ref");
      unsetenv("HY4_NO_STEP15_MM");
      Require(hipDeviceSynchronize() == hipSuccess, "s15 wmma sync");

      std::vector<__half> hsw_a(nt * 4608u), hsw_b(nt * 4608u);
      Require(hipMemcpy(hsw_a.data(), sw_new, hsw_a.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s15 d2h sw_a");
      Require(hipMemcpy(hsw_b.data(), sw_ref, hsw_b.size() * 2,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s15 d2h sw_b");
      for (std::size_t i = 0; i < hsw_a.size(); ++i) {
        const float va = __half2float(hsw_a[i]);
        const float vb = __half2float(hsw_b[i]);
        Require(std::isfinite(va) && std::isfinite(vb), "s15 sw finite");
        RequireNear(va, vb, std::max(5e-3f, 2e-3f * std::fabs(vb)),
                    "s15 swiglu sk2 parity");
      }

      std::vector<float> hqb_a(nt * 8192u), hqb_b(nt * 8192u);
      Require(hipMemcpy(hqb_a.data(), qb_new, hqb_a.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s15 d2h qb_a");
      Require(hipMemcpy(hqb_b.data(), qb_ref, hqb_b.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s15 d2h qb_b");
      for (std::size_t i = 0; i < hqb_a.size(); ++i) {
        Require(std::isfinite(hqb_a[i]) && std::isfinite(hqb_b[i]),
                "s15 qb finite");
        RequireNear(hqb_a[i], hqb_b[i],
                    std::max(2e-3f, 1e-3f * std::fabs(hqb_b[i])),
                    "s15 wqb k1024 sk2 parity");
      }
    }
    (void)hipFree(qb_ref);
    (void)hipFree(qb_new);
    (void)hipFree(sw_ref);
    (void)hipFree(sw_new);
    (void)hipFree(dx1);
    (void)hipFree(dx3);
    (void)hipFree(wqb);
    (void)hipFree(wu);
    (void)hipFree(wg);
  }

  // 3. 0-ULP bit-exact hy4_dfly_fuse_prep_batch & hy4_dfly_fuse_gate_batch.
  {
    constexpr std::uint32_t kNs = 6u, kBlk = 8u, kCols = 3072u;
    std::vector<float> hx(kNs * kBlk * kCols), hspec(kNs * kCols);
    std::vector<float> hew(kCols), hhw(kCols), hgw(kCols), hf(kNs * kCols);
    for (float& v : hx) v = rnd();
    for (float& v : hspec) v = rnd();
    for (float& v : hew) v = 0.5f + 0.5f * std::fabs(rnd());
    for (float& v : hhw) v = 0.5f + 0.5f * std::fabs(rnd());
    for (float& v : hgw) v = 0.3f * rnd();
    for (float& v : hf) v = rnd();

    float *dx_new = nullptr, *dx_ref = nullptr, *dspec = nullptr;
    float *dew = nullptr, *dhw = nullptr, *dgw = nullptr, *df = nullptr;
    float *dcat_new = nullptr, *dcat_ref = nullptr;
    const float** dptrs = nullptr;
    Require(hipMalloc(&dx_new, hx.size() * 4) == hipSuccess, "s15 dx_new");
    Require(hipMalloc(&dx_ref, hx.size() * 4) == hipSuccess, "s15 dx_ref");
    Require(hipMalloc(&dspec, hspec.size() * 4) == hipSuccess, "s15 dspec");
    Require(hipMalloc(&dew, kCols * 4) == hipSuccess, "s15 dew");
    Require(hipMalloc(&dhw, kCols * 4) == hipSuccess, "s15 dhw");
    Require(hipMalloc(&dgw, kCols * 4) == hipSuccess, "s15 dgw");
    Require(hipMalloc(&df, hf.size() * 4) == hipSuccess, "s15 df");
    Require(hipMalloc(&dcat_new, kNs * 2u * kCols * 4) == hipSuccess,
            "s15 dcat_new");
    Require(hipMalloc(&dcat_ref, kNs * 2u * kCols * 4) == hipSuccess,
            "s15 dcat_ref");
    Require(hipMalloc(&dptrs, kNs * sizeof(const float*)) == hipSuccess,
            "s15 dptrs");

    Require(hipMemcpy(dx_new, hx.data(), hx.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp dx_new");
    Require(hipMemcpy(dx_ref, hx.data(), hx.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp dx_ref");
    Require(hipMemcpy(dspec, hspec.data(), hspec.size() * 4,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s15 cp dspec");
    Require(hipMemcpy(dew, hew.data(), kCols * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp dew");
    Require(hipMemcpy(dhw, hhw.data(), kCols * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp dhw");
    Require(hipMemcpy(dgw, hgw.data(), kCols * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp dgw");
    Require(hipMemcpy(df, hf.data(), hf.size() * 4, hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp df");

    const float* hptrs[kNs];
    for (std::uint32_t s = 0u; s < kNs; ++s) hptrs[s] = dspec + s * kCols;
    Require(hipMemcpy(dptrs, hptrs, sizeof(hptrs), hipMemcpyHostToDevice) ==
                hipSuccess,
            "s15 cp dptrs");

    Require(hy4_dfly_fuse_prep_batch(dx_new, dptrs, nullptr, dew, dhw, dcat_new,
                                     kNs, kBlk, kCols, 1e-6f, nullptr) == 1,
            "s15 fuse prep batch");
    Require(hy4_dfly_fuse_gate_batch(dx_new, df, dgw, kNs, kBlk, kCols,
                                     nullptr) == 1,
            "s15 fuse gate batch");
    for (std::uint32_t s = 0u; s < kNs; ++s) {
      Require(hy4_rms_norm(dx_ref + s * kBlk * kCols, dew,
                           dcat_ref + s * 2u * kCols, 1u, kCols, 1e-6f) == 1,
              "s15 ref enorm");
      Require(hy4_rms_norm(hptrs[s], dhw, dcat_ref + s * 2u * kCols + kCols, 1u,
                           kCols, 1e-6f) == 1,
              "s15 ref hnorm");
      Require(hy4_mul_add(dx_ref + s * kBlk * kCols, df + s * kCols, dgw, kCols,
                          kCols) == 1,
              "s15 ref gate");
    }
    Require(hipDeviceSynchronize() == hipSuccess, "s15 sync fuse batch");

    std::vector<float> ca(kNs * 2u * kCols), cb(kNs * 2u * kCols);
    std::vector<float> xa(hx.size()), xb(hx.size());
    Require(hipMemcpy(ca.data(), dcat_new, ca.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s15 d2h ca");
    Require(hipMemcpy(cb.data(), dcat_ref, cb.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s15 d2h cb");
    Require(hipMemcpy(xa.data(), dx_new, xa.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s15 d2h xa");
    Require(hipMemcpy(xb.data(), dx_ref, xb.size() * 4,
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s15 d2h xb");
    for (std::size_t i = 0; i < ca.size(); ++i) {
      RequireNear(ca[i], cb[i], 2e-6f, "s15 dfly_fuse_prep_batch parity");
    }
    for (std::size_t i = 0; i < xa.size(); ++i) {
      RequireNear(xa[i], xb[i], 1e-6f, "s15 dfly_fuse_gate_batch parity");
    }

    (void)hipFree(dptrs);
    (void)hipFree(dcat_ref);
    (void)hipFree(dcat_new);
    (void)hipFree(df);
    (void)hipFree(dgw);
    (void)hipFree(dhw);
    (void)hipFree(dew);
    (void)hipFree(dspec);
    (void)hipFree(dx_ref);
    (void)hipFree(dx_new);
  }

  (void)hipFree(d_scratch);
}

void TestStep16LosslessOps() {
  // 1. hy4_kv_store_ring_f16_multi vs per-session hy4_kv_store_ring_f16 (0-bit-diff).
  {
    constexpr std::uint32_t kNs = 4u, kT = 14u;
    constexpr std::uint32_t kV = 512u, kRot = 64u, kKv = kV + kRot;
    constexpr std::uint32_t kRing = 512u;
    const float theta = 10000.0f, eps = 1e-6f;
    std::vector<float> h_kv(kT * kKv), h_w(kV);
    for (std::size_t i = 0; i < h_kv.size(); ++i) {
      h_kv[i] = 0.35f * std::sin(0.017f * static_cast<float>(i) + 0.1f);
    }
    for (std::size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = 0.8f + 0.3f * std::cos(0.031f * static_cast<float>(i));
    }
    const std::uint32_t run_begin[kNs] = {0u, 3u, 8u, 11u};
    const std::uint32_t run_end[kNs] = {3u, 8u, 11u, 14u};
    const std::uint32_t run_pos0[kNs] = {100u, 510u, 1200u, 48000u};
    const std::uint32_t run_rope0[kNs] = {100u, 520u, 1200u, 48010u};
    std::vector<std::uint32_t> h_tstate(kT), h_rope(kT);
    std::vector<std::int32_t> h_row(kT);
    for (std::uint32_t s = 0; s < kNs; ++s) {
      for (std::uint32_t t = run_begin[s]; t < run_end[s]; ++t) {
        h_tstate[t] = s;
        h_row[t] = static_cast<std::int32_t>(run_pos0[s] + (t - run_begin[s]));
        h_rope[t] = run_rope0[s] + (t - run_begin[s]);
      }
    }
    float *d_kv = nullptr, *d_w = nullptr;
    std::uint32_t *d_tstate = nullptr, *d_rope = nullptr;
    std::int32_t* d_row = nullptr;
    void* d_ref[kNs] = {};
    void* d_got[kNs] = {};
    void** d_ptrs = nullptr;
    Require(hipMalloc(&d_kv, h_kv.size() * sizeof(float)) == hipSuccess, "s16 kv");
    Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, "s16 w");
    Require(hipMalloc(&d_tstate, kT * sizeof(std::uint32_t)) == hipSuccess, "s16 ts");
    Require(hipMalloc(&d_rope, kT * sizeof(std::uint32_t)) == hipSuccess, "s16 rp");
    Require(hipMalloc(&d_row, kT * sizeof(std::int32_t)) == hipSuccess, "s16 row");
    Require(hipMalloc(&d_ptrs, kNs * sizeof(void*)) == hipSuccess, "s16 ptrs");
    Require(hipMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "s16 cp kv");
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "s16 cp w");
    Require(hipMemcpy(d_tstate, h_tstate.data(), kT * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess, "s16 cp ts");
    Require(hipMemcpy(d_rope, h_rope.data(), kT * sizeof(std::uint32_t), hipMemcpyHostToDevice) == hipSuccess, "s16 cp rp");
    Require(hipMemcpy(d_row, h_row.data(), kT * sizeof(std::int32_t), hipMemcpyHostToDevice) == hipSuccess, "s16 cp row");
    const std::size_t cache_bytes = static_cast<std::size_t>(kRing) * kKv * sizeof(__half);
    for (std::uint32_t s = 0; s < kNs; ++s) {
      Require(hipMalloc(&d_ref[s], cache_bytes) == hipSuccess, "s16 ref");
      Require(hipMalloc(&d_got[s], cache_bytes) == hipSuccess, "s16 got");
      Require(hipMemset(d_ref[s], 0, cache_bytes) == hipSuccess, "s16 zref");
      Require(hipMemset(d_got[s], 0, cache_bytes) == hipSuccess, "s16 zgot");
    }
    Require(hipMemcpy(d_ptrs, d_got, kNs * sizeof(void*), hipMemcpyHostToDevice) == hipSuccess, "s16 cp ptrs");
    for (std::uint32_t s = 0; s < kNs; ++s) {
      Require(hy4_kv_store_ring_f16(
                  d_kv + static_cast<std::size_t>(run_begin[s]) * kKv, d_w,
                  d_ref[s], run_end[s] - run_begin[s], kKv, kV, kRot,
                  run_rope0[s], run_pos0[s], kRing, theta, eps) == 1,
              "s16 ref kv_store");
    }
    Require(hy4_kv_store_ring_f16_multi(d_kv, d_w, d_ptrs, d_tstate, d_row,
                                        d_rope, kT, kKv, kV, kRot, kRing, theta,
                                        eps) == 1,
            "s16 multi kv_store");
    Require(hipDeviceSynchronize() == hipSuccess, "s16 kv sync");
    std::vector<std::uint16_t> href(kRing * kKv), hgot(kRing * kKv);
    for (std::uint32_t s = 0; s < kNs; ++s) {
      Require(hipMemcpy(href.data(), d_ref[s], cache_bytes, hipMemcpyDeviceToHost) == hipSuccess, "s16 d2h ref");
      Require(hipMemcpy(hgot.data(), d_got[s], cache_bytes, hipMemcpyDeviceToHost) == hipSuccess, "s16 d2h got");
      Require(std::memcmp(href.data(), hgot.data(), cache_bytes) == 0,
              "s16 kv_store_ring_f16_multi 0-bit-diff");
      (void)hipFree(d_ref[s]);
      (void)hipFree(d_got[s]);
    }
    (void)hipFree(d_ptrs);
    (void)hipFree(d_row);
    (void)hipFree(d_rope);
    (void)hipFree(d_tstate);
    (void)hipFree(d_w);
    (void)hipFree(d_kv);
  }

  // 2. Register-direct MlaPrefillFastKernel on heads=32 SWA + _out_half parity.
  {
    constexpr std::uint32_t kHeads = 32u, kDk = 576u, kDv = 512u, kWin = 512u;
    constexpr std::uint32_t kRing = 512u, kTok = 16u, kRuns = 2u;
    const float scale = 1.0f / std::sqrt(256.0f);
    std::vector<__half> h_q(static_cast<std::size_t>(kTok) * kHeads * kDk);
    std::vector<float> h_sinks(kHeads);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = __float2half(0.2f * std::sin(0.013f * static_cast<float>(i % 7919)));
    }
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      h_sinks[h] = -0.3f + 0.05f * static_cast<float>(h);
    }
    void *d_q = nullptr, *d_sinks = nullptr;
    void* d_keys[kRuns] = {};
    const void* h_kptrs[kRuns] = {};
    for (std::uint32_t r = 0; r < kRuns; ++r) {
      std::vector<__half> hk(static_cast<std::size_t>(kRing) * kDk);
      for (std::size_t i = 0; i < hk.size(); ++i) {
        hk[i] = __float2half(0.22f * std::cos(0.019f * static_cast<float>((i + r * 311) % 6997)));
      }
      Require(hipMalloc(&d_keys[r], hk.size() * sizeof(__half)) == hipSuccess, "s16 sk");
      Require(hipMemcpy(d_keys[r], hk.data(), hk.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "s16 csk");
      h_kptrs[r] = d_keys[r];
    }
    const void** d_kptrs = nullptr;
    std::uint32_t* d_ts = nullptr;
    std::int32_t* d_qp = nullptr;
    std::uint64_t* d_anc = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;
    __half* d_half = nullptr;
    std::uint32_t h_ts[kTok];
    std::int32_t h_qp[kTok];
    std::uint64_t h_anc[kTok];
    for (std::uint32_t t = 0; t < kTok; ++t) {
      h_ts[t] = t / 8u;
      h_qp[t] = 1000 + static_cast<std::int32_t>(t % 8u);
      h_anc[t] = 0ull;
      for (std::uint32_t d = 0; d <= (t % 4u); ++d) {
        h_anc[t] |= (static_cast<std::uint64_t>(d) << (4u * d));
      }
    }
    const std::size_t out_n = static_cast<std::size_t>(kTok) * kHeads * kDv;
    Require(hipMalloc(&d_q, h_q.size() * sizeof(__half)) == hipSuccess, "s16 q");
    Require(hipMalloc(&d_sinks, kHeads * sizeof(float)) == hipSuccess, "s16 snk");
    Require(hipMalloc(&d_kptrs, sizeof(h_kptrs)) == hipSuccess, "s16 kp");
    Require(hipMalloc(&d_ts, sizeof(h_ts)) == hipSuccess, "s16 ts2");
    Require(hipMalloc(&d_qp, sizeof(h_qp)) == hipSuccess, "s16 qp2");
    Require(hipMalloc(&d_anc, sizeof(h_anc)) == hipSuccess, "s16 anc");
    Require(hipMalloc(&d_ref, out_n * sizeof(float)) == hipSuccess, "s16 oref");
    Require(hipMalloc(&d_got, out_n * sizeof(float)) == hipSuccess, "s16 ogot");
    Require(hipMalloc(&d_half, out_n * sizeof(__half)) == hipSuccess, "s16 ohalf");
    Require(hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), hipMemcpyHostToDevice) == hipSuccess, "s16 cpq");
    Require(hipMemcpy(d_sinks, h_sinks.data(), kHeads * sizeof(float), hipMemcpyHostToDevice) == hipSuccess, "s16 cpsnk");
    Require(hipMemcpy(d_kptrs, h_kptrs, sizeof(h_kptrs), hipMemcpyHostToDevice) == hipSuccess, "s16 cpkp");
    Require(hipMemcpy(d_ts, h_ts, sizeof(h_ts), hipMemcpyHostToDevice) == hipSuccess, "s16 cpts2");
    Require(hipMemcpy(d_qp, h_qp, sizeof(h_qp), hipMemcpyHostToDevice) == hipSuccess, "s16 cpqp2");
    Require(hipMemcpy(d_anc, h_anc, sizeof(h_anc), hipMemcpyHostToDevice) == hipSuccess, "s16 cpanc");

    // 2a. heads=32 SWA T=16 (n_splits=1): strict 0-bit-diff vs legacy MlaPrefillKernel!
    setenv("HY4_NO_STEP16_SWA", "1", 1);
    Require(hy4_mla_prefill_f16_multi(d_q, d_kptrs, d_ts, d_qp, kRing, 0, kWin,
                                      nullptr, 0u, static_cast<const float*>(d_sinks),
                                      scale, d_ref, kTok, kHeads, kDk, kDv, kWin) == 1,
            "s16 swa16 ref");
    unsetenv("HY4_NO_STEP16_SWA");
    Require(hy4_mla_prefill_f16_multi(d_q, d_kptrs, d_ts, d_qp, kRing, 0, kWin,
                                      nullptr, 0u, static_cast<const float*>(d_sinks),
                                      scale, d_got, kTok, kHeads, kDk, kDv, kWin) == 1,
            "s16 swa16 got");
    Require(hy4_mla_prefill_f16_multi_out_half(d_q, d_kptrs, d_ts, d_qp, kRing, 0, kWin,
                                               nullptr, 0u, static_cast<const float*>(d_sinks),
                                               scale, d_half, kTok, kHeads, kDk, kDv, kWin) == 1,
            "s16 swa16 half");
    Require(hipDeviceSynchronize() == hipSuccess, "s16 swa16 sync");
    std::vector<float> vref(out_n), vgot(out_n);
    std::vector<__half> vhalf(out_n);
    Require(hipMemcpy(vref.data(), d_ref, out_n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2h1");
    Require(hipMemcpy(vgot.data(), d_got, out_n * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2h2");
    Require(hipMemcpy(vhalf.data(), d_half, out_n * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2h3");
    Require(std::memcmp(vref.data(), vgot.data(), out_n * sizeof(float)) == 0,
            "s16 SWA heads=32 T=16 MlaPrefillFastKernel 0-bit-diff");
    for (std::size_t i = 0; i < out_n; ++i) {
      const __half exp_h = __float2half(vgot[i]);
      Require(std::memcmp(&exp_h, &vhalf[i], sizeof(__half)) == 0,
              "s16 SWA multi_out_half 0-bit-diff");
    }

    // 2b. heads=32 SWA T=1 (grid.y=8, 4 heads/WG) & T=4 (grid.y=4, 8 heads/WG):
    // strict 0-bit-diff (memcmp == 0) vs legacy MlaPrefillKernel!
    for (std::uint32_t nt : {1u, 4u}) {
      const std::size_t cnt = static_cast<std::size_t>(nt) * kHeads * kDv;
      setenv("HY4_NO_STEP16_SWA", "1", 1);
      Require(hy4_mla_prefill_f16(d_q, d_keys[0], kRing, 0, 1000, kWin, nullptr,
                                  0u, static_cast<const float*>(d_sinks), scale,
                                  d_ref, nt, kHeads, kDk, kDv) == 1,
              "s16 swa_hsplit ref");
      unsetenv("HY4_NO_STEP16_SWA");
      Require(hy4_mla_prefill_f16(d_q, d_keys[0], kRing, 0, 1000, kWin, nullptr,
                                  0u, static_cast<const float*>(d_sinks), scale,
                                  d_got, nt, kHeads, kDk, kDv) == 1,
              "s16 swa_hsplit got");
      Require(hipDeviceSynchronize() == hipSuccess, "s16 swa_hsplit sync");
      Require(hipMemcpy(vref.data(), d_ref, cnt * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2hs1");
      Require(hipMemcpy(vgot.data(), d_got, cnt * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2hs2");
      Require(std::memcmp(vref.data(), vgot.data(), cnt * sizeof(float)) == 0,
              "s16 SWA head-split T=1/4 MlaPrefillFastKernel 0-bit-diff");
    }
    Require(hy4_mla_prefill_tree_f16(d_q, d_keys[0], d_qp, d_anc, 1000, kRing,
                                     0, kWin, nullptr, 0u,
                                     static_cast<const float*>(d_sinks), scale,
                                     d_got, 4u, kHeads, kDk, kDv) == 1,
            "s16 tree fp32");
    Require(hy4_mla_prefill_tree_f16_out_half(d_q, d_keys[0], d_qp, d_anc, 1000,
                                              kRing, 0, kWin, nullptr, 0u,
                                              static_cast<const float*>(d_sinks),
                                              scale, d_half, 4u, kHeads, kDk, kDv) == 1,
            "s16 tree f16");
    Require(hipDeviceSynchronize() == hipSuccess, "s16 tree sync");
    const std::size_t tcnt = 4u * kHeads * kDv;
    Require(hipMemcpy(vgot.data(), d_got, tcnt * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2ht1");
    Require(hipMemcpy(vhalf.data(), d_half, tcnt * sizeof(__half), hipMemcpyDeviceToHost) == hipSuccess, "s16 d2ht2");
    for (std::size_t i = 0; i < tcnt; ++i) {
      const __half exp_h = __float2half(vgot[i]);
      Require(std::memcmp(&exp_h, &vhalf[i], sizeof(__half)) == 0,
              "s16 tree_out_half 0-bit-diff");
    }

    for (auto* p : d_keys) (void)hipFree(p);
    (void)hipFree(d_half); (void)hipFree(d_got); (void)hipFree(d_ref);
    (void)hipFree(d_anc); (void)hipFree(d_qp); (void)hipFree(d_ts);
    (void)hipFree(d_kptrs); (void)hipFree(d_sinks); (void)hipFree(d_q);
  }
}

// Step 29 Track 3: the fused multi-session batch-tree ops must be
// bit-identical to the C serial single-session calls they replace.
void TestStep29BatchTreeOps() {
  unsetenv("HY4_MLA_SPLITS");
  unsetenv("HY4_NO_STEP16");
  unsetenv("HY4_NO_STEP16_MLA");
  unsetenv("HY4_NO_STEP16_SWA");
  unsetenv("HY4_NO_STEP13");
  unsetenv("HY4_NO_STEP13_MLA");
  unsetenv("HY4_NO_MLA_SPLIT8");
  unsetenv("HY4_NO_STEP5B");
  unsetenv("HY4_MLA_TILE");

  // -------------------------------------------------------------------------
  // 1. hy4_mla_prefill_tree_multi_f16[_out_half] vs serial
  //    hy4_mla_prefill_tree_f16[_out_half].
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kDk = 576u;
    constexpr std::uint32_t kDv = 512u;
    constexpr std::uint32_t kRing = 2048u;
    constexpr std::uint32_t kMaxTok = 20u;
    constexpr std::uint32_t kMaxHeads = 32u;
    constexpr std::uint32_t kSess = 4u;
    const float scale = 1.0f / 24.0f;

    std::uint32_t seed = 0x51d3a7u;
    auto next = [&seed]() {
      seed = seed * 1664525u + 1013904223u;
      return seed >> 9;
    };
    auto rndh = [&next]() {
      return __float2half(static_cast<float>(next() % 2001u) * 0.001f - 1.0f);
    };

    std::vector<__half> hq(static_cast<std::size_t>(kMaxTok) * kMaxHeads * kDk);
    for (auto& v : hq) v = rndh();
    __half* d_q = nullptr;
    Require(hipMalloc(&d_q, hq.size() * sizeof(__half)) == hipSuccess, "s29 q");
    Require(hipMemcpy(d_q, hq.data(), hq.size() * sizeof(__half),
                      hipMemcpyHostToDevice) == hipSuccess, "s29 cp q");
    std::vector<float> hsinks(kMaxHeads, 0.25f);
    float* d_sinks = nullptr;
    Require(hipMalloc(&d_sinks, kMaxHeads * sizeof(float)) == hipSuccess,
            "s29 sinks");
    Require(hipMemcpy(d_sinks, hsinks.data(), kMaxHeads * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess, "s29 cp sinks");

    // Each session owns a distinct KV ring, so a wrong tok_state ->
    // keys_by_state mapping inside the fused kernel cannot stay hidden.
    std::vector<__half*> d_kv(kSess);
    const std::size_t kv_n = static_cast<std::size_t>(kRing) * kDk;
    for (std::uint32_t s = 0; s < kSess; ++s) {
      std::vector<__half> hkv(kv_n);
      for (auto& v : hkv) v = rndh();
      Require(hipMalloc(&d_kv[s], kv_n * sizeof(__half)) == hipSuccess,
              "s29 kv");
      Require(hipMemcpy(d_kv[s], hkv.data(), kv_n * sizeof(__half),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp kv");
    }
    std::vector<void*> h_kptrs(kSess);
    for (std::uint32_t s = 0; s < kSess; ++s) h_kptrs[s] = d_kv[s];
    void** d_kptrs = nullptr;
    Require(hipMalloc(&d_kptrs, kSess * sizeof(void*)) == hipSuccess, "s29 kp");
    Require(hipMemcpy(d_kptrs, h_kptrs.data(), kSess * sizeof(void*),
                      hipMemcpyHostToDevice) == hipSuccess, "s29 cp kp");

    const std::size_t out_cap =
        static_cast<std::size_t>(kMaxTok) * kMaxHeads * kDv;
    float* d_ref = nullptr;
    float* d_got = nullptr;
    __half* d_ref16 = nullptr;
    __half* d_got16 = nullptr;
    Require(hipMalloc(&d_ref, out_cap * sizeof(float)) == hipSuccess, "s29 ref");
    Require(hipMalloc(&d_got, out_cap * sizeof(float)) == hipSuccess, "s29 got");
    Require(hipMalloc(&d_ref16, out_cap * sizeof(__half)) == hipSuccess,
            "s29 ref16");
    Require(hipMalloc(&d_got16, out_cap * sizeof(__half)) == hipSuccess,
            "s29 got16");
    std::uint32_t* d_ts = nullptr;
    std::int32_t* d_qp = nullptr;
    std::uint64_t* d_anc = nullptr;
    std::int32_t* d_tb = nullptr;
    std::int32_t* d_te = nullptr;
    std::int32_t* d_sel = nullptr;
    Require(hipMalloc(&d_ts, kMaxTok * sizeof(std::uint32_t)) == hipSuccess,
            "s29 ts");
    Require(hipMalloc(&d_qp, kMaxTok * sizeof(std::int32_t)) == hipSuccess,
            "s29 qp");
    Require(hipMalloc(&d_anc, kMaxTok * sizeof(std::uint64_t)) == hipSuccess,
            "s29 anc");
    Require(hipMalloc(&d_tb, kSess * sizeof(std::int32_t)) == hipSuccess,
            "s29 tb");
    Require(hipMalloc(&d_te, kSess * sizeof(std::int32_t)) == hipSuccess,
            "s29 te");
    Require(hipMalloc(&d_sel, static_cast<std::size_t>(kMaxTok) * 64u *
                                  sizeof(std::int32_t)) == hipSuccess,
            "s29 sel");

    std::vector<float> vref(out_cap), vgot(out_cap);
    std::vector<__half> vref16(out_cap), vgot16(out_cap);

    // depth 0..4 per session, `branch` makes the deepest two nodes siblings.
    struct Node {
      std::uint32_t n;
      std::int32_t tree_base;
      bool branch;
    };
    // One phase: C serial calls into d_ref[16] then one fused launch into
    // d_got[16] and a byte compare of both.
    auto run = [&](const char* tag, std::uint32_t heads, std::uint32_t window,
                   std::uint32_t n_sel, int force,
                   const std::vector<Node>& nodes) {
      Require(nodes.size() <= kSess, "s29 too many sessions");
      const std::uint32_t tot =
          [&nodes]() {
            std::uint32_t acc = 0u;
            for (const auto& nd : nodes) acc += nd.n;
            return acc;
          }();
      Require(tot <= kMaxTok, "s29 too many tokens");
      if (force > 0) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%d", force);
        setenv("HY4_MLA_SPLITS", buf, 1);
      } else {
        unsetenv("HY4_MLA_SPLITS");
      }
      std::vector<std::uint32_t> offs(nodes.size());
      std::vector<std::uint32_t> hts(tot);
      std::vector<std::int32_t> hqp(tot), htb(kSess, 0), hte(kSess, 0);
      std::vector<std::uint64_t> hanc(tot, 0ull);
      std::vector<std::int32_t> hsel(n_sel != 0u
                                         ? static_cast<std::size_t>(tot) * n_sel
                                         : 0u,
                                     -1);
      std::uint32_t t0 = 0u;
      for (std::uint32_t s = 0; s < nodes.size(); ++s) {
        offs[s] = t0;
        const auto& nd = nodes[s];
        htb[s] = nd.tree_base;
        hte[s] = nd.tree_base + static_cast<std::int32_t>(nd.n);
        std::vector<std::uint32_t> parent(nd.n);
        for (std::uint32_t i = 0; i < nd.n; ++i) parent[i] = i == 0u ? 0u : i - 1u;
        if (nd.branch && nd.n >= 3u) parent[nd.n - 1u] = parent[nd.n - 2u];
        for (std::uint32_t i = 0; i < nd.n; ++i) {
          std::uint32_t chain[kMaxTok];
          std::uint32_t len = 0u;
          for (std::uint32_t c = i;; c = parent[c]) {
            chain[len++] = c;
            if (c == 0u) break;
          }
          std::uint64_t anc = 0ull;
          for (std::uint32_t d = 0u; d < len; ++d) {
            anc |= static_cast<std::uint64_t>(chain[len - 1u - d]) << (4u * d);
          }
          const std::uint32_t depth = len - 1u;
          hts[t0] = s;
          hqp[t0] = nd.tree_base + static_cast<std::int32_t>(depth);
          hanc[t0] = anc;
          if (n_sel != 0u) {
            std::int32_t* row = &hsel[static_cast<std::size_t>(t0) * n_sel];
            for (std::uint32_t j = 0u; j < n_sel; ++j) {
              if ((j % 11u) == 3u) {
                row[j] = -1;
              } else if (j < 5u) {
                row[j] = nd.tree_base + static_cast<std::int32_t>(j % len);
              } else {
                row[j] = static_cast<std::int32_t>(
                    (j * 37u + t0 * 11u) % static_cast<std::uint32_t>(
                                                nd.tree_base + 1));
              }
            }
          }
          ++t0;
        }
      }
      Require(hipMemcpy(d_ts, hts.data(), tot * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp ts");
      Require(hipMemcpy(d_qp, hqp.data(), tot * sizeof(std::int32_t),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp qp");
      Require(hipMemcpy(d_anc, hanc.data(), tot * sizeof(std::uint64_t),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp anc");
      Require(hipMemcpy(d_tb, htb.data(), kSess * sizeof(std::int32_t),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp tb");
      Require(hipMemcpy(d_te, hte.data(), kSess * sizeof(std::int32_t),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 cp te");
      if (n_sel != 0u) {
        Require(hipMemcpy(d_sel, hsel.data(),
                          hsel.size() * sizeof(std::int32_t),
                          hipMemcpyHostToDevice) == hipSuccess, "s29 cp sel");
      }

      // Serial reference: one launch chain per session.
      for (std::uint32_t s = 0; s < nodes.size(); ++s) {
        const auto& nd = nodes[s];
        const std::uint64_t q_off =
            static_cast<std::uint64_t>(offs[s]) * heads * kDk;
        const std::uint64_t o_off =
            static_cast<std::uint64_t>(offs[s]) * heads * kDv;
        const std::int32_t* sel_s =
            n_sel != 0u
                ? static_cast<const std::int32_t*>(d_sel) +
                      static_cast<std::uint64_t>(offs[s]) * n_sel
                : nullptr;
        Require(hy4_mla_prefill_tree_f16(
                    static_cast<const void*>(d_q + q_off), d_kv[s],
                    d_qp + offs[s], d_anc + offs[s], nd.tree_base, kRing, 0,
                    window, sel_s, n_sel, d_sinks, scale, d_ref + o_off, nd.n,
                    heads, kDk, kDv) == 1,
                "s29 serial tree fp32");
        Require(hy4_mla_prefill_tree_f16_out_half(
                    static_cast<const void*>(d_q + q_off), d_kv[s],
                    d_qp + offs[s], d_anc + offs[s], nd.tree_base, kRing, 0,
                    window, sel_s, n_sel, d_sinks, scale,
                    static_cast<void*>(d_ref16 + o_off), nd.n, heads, kDk,
                    kDv) == 1,
                "s29 serial tree f16");
      }
      // Fused: one launch for the whole batch.
      Require(hy4_mla_prefill_tree_multi_f16(
                  static_cast<const void*>(d_q),
                  reinterpret_cast<const void* const*>(d_kptrs), d_ts, d_qp,
                  d_anc, d_tb, d_te, kRing, 0, window,
                  n_sel != 0u ? static_cast<const std::int32_t*>(d_sel)
                              : nullptr,
                  n_sel, d_sinks, scale, d_got, tot, heads, kDk, kDv, 0u) == 1,
              "s29 fused tree fp32");
      Require(hy4_mla_prefill_tree_multi_f16_out_half(
                  static_cast<const void*>(d_q),
                  reinterpret_cast<const void* const*>(d_kptrs), d_ts, d_qp,
                  d_anc, d_tb, d_te, kRing, 0, window,
                  n_sel != 0u ? static_cast<const std::int32_t*>(d_sel)
                              : nullptr,
                  n_sel, d_sinks, scale, static_cast<void*>(d_got16), tot,
                  heads, kDk, kDv, 0u) == 1,
              "s29 fused tree f16");
      Require(hipDeviceSynchronize() == hipSuccess, "s29 tree sync");

      const std::size_t cnt =
          static_cast<std::size_t>(tot) * heads * kDv;
      Require(hipMemcpy(vref.data(), d_ref, cnt * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "s29 d2h ref");
      Require(hipMemcpy(vgot.data(), d_got, cnt * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess, "s29 d2h got");
      Require(hipMemcpy(vref16.data(), d_ref16, cnt * sizeof(__half),
                        hipMemcpyDeviceToHost) == hipSuccess, "s29 d2h ref16");
      Require(hipMemcpy(vgot16.data(), d_got16, cnt * sizeof(__half),
                        hipMemcpyDeviceToHost) == hipSuccess, "s29 d2h got16");
      if (std::memcmp(vref.data(), vgot.data(), cnt * sizeof(float)) != 0) {
        for (std::size_t i = 0; i < cnt; ++i) {
          if (vref[i] != vgot[i]) {
            std::fprintf(stderr, "%s fp32 mismatch i=%zu got %g want %g\n", tag,
                         i, static_cast<double>(vgot[i]),
                         static_cast<double>(vref[i]));
            break;
          }
        }
        throw std::runtime_error("s29 fused tree fp32 0-bit-diff failed");
      }
      if (std::memcmp(vref16.data(), vgot16.data(),
                      cnt * sizeof(__half)) != 0) {
        throw std::runtime_error("s29 fused tree f16 0-bit-diff failed");
      }
      unsetenv("HY4_MLA_SPLITS");
    };

    // 1a. Dense tree, heads=16: every token walks the per-session tree window.
    run("s29a", 16u, 0u, 0u, 0,
        {{5u, 1000, false}, {4u, 1000, true}, {3u, 1000, false},
         {5u, 1000, true}});
    // 1b. Same batch with heads=32 (grid.y = 2 head groups).
    run("s29b", 32u, 0u, 0u, 0,
        {{5u, 1000, false}, {4u, 1000, true}, {3u, 1000, false},
         {5u, 1000, true}});
    // 1c. heads=32 ring SWA window, tree_base 2000.
    run("s29c", 32u, 512u, 0u, 0,
        {{3u, 2000, false}, {4u, 2000, true}, {2u, 2000, false},
         {3u, 2000, false}});
    // 1d/1e. Mixed batch: sessions 0/1 stay below n_sel and take the dense
    // tree path while sessions 2/3 read their sparse sel rows, in the single
    // launch. A mixed batch cannot share one natural split count (the per
    // session max_keys differ), so the split count is pinned to make the
    // serial reference and the fused launch comparable: 1 = no KV split,
    // 4 = split-KV combine path.
    for (int forced : {1, 4}) {
      run("s29d", 16u, 0u, 40u, forced,
          {{3u, 8, false}, {2u, 8, true}, {3u, 1000, false},
           {2u, 1000, false}});
    }

    // Argument validation.
    Require(hy4_mla_prefill_tree_multi_f16(
                nullptr, reinterpret_cast<const void* const*>(d_kptrs), d_ts,
                d_qp, d_anc, d_tb, d_te, kRing, 0, 0u, nullptr, 0u, d_sinks,
                scale, d_got, 4u, 16u, kDk, kDv, 0u) == 0,
            "s29 fused tree null q");
    Require(hy4_mla_prefill_tree_multi_f16(
                static_cast<const void*>(d_q),
                reinterpret_cast<const void* const*>(d_kptrs), d_ts, d_qp,
                d_anc, d_tb, d_te, 0u, 0, 0u, nullptr, 0u, d_sinks, scale,
                d_got, 4u, 16u, kDk, kDv, 0u) == 0,
            "s29 fused tree ring 0");
    Require(hy4_mla_prefill_tree_multi_f16(
                static_cast<const void*>(d_q),
                reinterpret_cast<const void* const*>(d_kptrs), d_ts, d_qp,
                d_anc, d_tb, d_te, kRing, 0, 0u, nullptr, 0u, d_sinks, scale,
                d_got, 97u, 16u, kDk, kDv, 0u) == 0,
            "s29 fused tree too many tokens");

    for (auto* p : d_kv) (void)hipFree(p);
    (void)hipFree(d_kptrs);
    (void)hipFree(d_got16);
    (void)hipFree(d_ref16);
    (void)hipFree(d_got);
    (void)hipFree(d_ref);
    (void)hipFree(d_sel);
    (void)hipFree(d_te);
    (void)hipFree(d_tb);
    (void)hipFree(d_anc);
    (void)hipFree(d_qp);
    (void)hipFree(d_ts);
    (void)hipFree(d_sinks);
    (void)hipFree(d_q);
  }

  // -------------------------------------------------------------------------
  // 2. hy4_compact_tree_kv_batch_f16 vs serial hy4_compact_tree_kv_f16 over
  //    both the ring and the linear (ring_cap == 0) SWA cache layouts.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kDk = 576u;
    constexpr std::uint32_t kRingC = 64u;
    constexpr std::uint32_t kRows = 96u;
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kBatchSess = 4u;

    auto compact_case = [&](const char* tag, std::uint32_t ring_cap,
                            std::uint32_t start0) {
      std::uint32_t seed = 0x9e37u + ring_cap + start0;
      auto next = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
      };
      std::vector<__half> base(static_cast<std::size_t>(kRows) * kDk);
      for (auto& v : base) {
        v = __float2half(static_cast<float>(next() % 1000u) * 0.001f);
      }
      // 1 skipped session (count == 0) + 3 non-linear accepted paths.
      const std::vector<std::vector<std::uint32_t>> accepted = {
          {0u, 2u, 1u, 3u}, {}, {2u, 0u, 1u}, {4u, 3u, 2u, 1u, 0u}};
      std::vector<std::uint32_t> start(kBatchSess);
      std::vector<std::uint32_t> count(kBatchSess, 0u);
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        start[s] = start0 + s;
        count[s] = static_cast<std::uint32_t>(accepted[s].size());
      }
      // Reference (serial) and fused copies.
      std::vector<std::vector<__half*>> ref(kBatchSess);
      std::vector<std::vector<__half*>> got(kBatchSess);
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        ref[s].resize(kLayers);
        got[s].resize(kLayers);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          Require(hipMalloc(&ref[s][l], base.size() * sizeof(__half)) ==
                      hipSuccess,
                  "s29 compact ref");
          Require(hipMalloc(&got[s][l], base.size() * sizeof(__half)) ==
                      hipSuccess,
                  "s29 compact got");
          Require(hipMemcpy(ref[s][l], base.data(),
                            base.size() * sizeof(__half),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s29 compact cp ref");
          Require(hipMemcpy(got[s][l], base.data(),
                            base.size() * sizeof(__half),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s29 compact cp got");
        }
      }
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        if (count[s] == 0u) continue;
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          Hy4TreeKvCompactMeta m{};
          m.caches[0] = ref[s][l];
          m.ring_cap[0] = ring_cap;
          for (std::uint32_t d = 0; d < count[s]; ++d) {
            m.accepted_nodes[d] = accepted[s][d];
          }
          Require(hy4_compact_tree_kv_f16(&m, 1u, start[s], count[s], kDk) == 1,
                  "s29 serial compact");
        }
      }
      Hy4TreeKvCompactBatchMeta bm{};
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          bm.caches[s][l] = got[s][l];
        }
        bm.start_pos[s] = start[s];
        bm.count[s] = count[s];
        for (std::uint32_t d = 0; d < 16u; ++d) {
          bm.accepted_nodes[s][d] = d < count[s] ? accepted[s][d] : 0u;
        }
      }
      for (std::uint32_t l = 0; l < kLayers; ++l) bm.ring_cap[l] = ring_cap;
      Require(hy4_compact_tree_kv_batch_f16(&bm, kBatchSess, kLayers, kDk) == 1,
              "s29 fused compact");
      Require(hipDeviceSynchronize() == hipSuccess, "s29 compact sync");
      std::vector<__half> h_ref(base.size()), h_got(base.size());
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          Require(hipMemcpy(h_ref.data(), ref[s][l],
                            base.size() * sizeof(__half),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s29 compact d2h ref");
          Require(hipMemcpy(h_got.data(), got[s][l],
                            base.size() * sizeof(__half),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s29 compact d2h got");
          if (std::memcmp(h_ref.data(), h_got.data(),
                          base.size() * sizeof(__half)) != 0) {
            std::fprintf(stderr, "%s compact mismatch s=%u l=%u\n", tag, s, l);
            throw std::runtime_error("s29 fused compact 0-bit-diff failed");
          }
        }
      }
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          (void)hipFree(ref[s][l]);
          (void)hipFree(got[s][l]);
        }
      }
    };

    // Ring cache: session 2 starts at 62 so its accepted rows wrap.
    compact_case("ring", kRingC, 62u);
    // Linear cache (ring_cap == 0): rows are start_pos + slot, no wrap.
    compact_case("linear", 0u, 3u);

    // Argument validation.
    Hy4TreeKvCompactBatchMeta bad{};
    Require(hy4_compact_tree_kv_batch_f16(nullptr, 4u, 2u, kDk) == 0,
            "s29 compact null meta");
    Require(hy4_compact_tree_kv_batch_f16(&bad, 7u, 2u, kDk) == 0,
            "s29 compact too many sessions");
    Require(hy4_compact_tree_kv_batch_f16(&bad, 4u, 65u, kDk) == 0,
            "s29 compact too many layers");
    Require(hy4_compact_tree_kv_batch_f16(&bad, 4u, 2u, 0u) == 0,
            "s29 compact zero width");
    bad.count[2] = 17u;
    Require(hy4_compact_tree_kv_batch_f16(&bad, 4u, 2u, kDk) == 0,
            "s29 compact count > 16");
  }

  // -------------------------------------------------------------------------
  // 3. hy4_indexer_commit_tree_batch vs serial hy4_indexer_commit_tree.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kWidth = 128u;
    constexpr std::uint32_t kKpool = 4u;
    constexpr std::uint32_t kRot = 64u;
    constexpr std::uint32_t kRingRows = 64u;
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kBatchSess = 4u;
    constexpr std::uint32_t kMaxCount = 5u;
    constexpr std::uint32_t kMaxPools = 2u;
    const float kEps = 1e-6f;

    std::uint32_t seed = 0x7f4a1u;
    auto nextf = [&seed]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(seed >> 9) / 4194304.0f - 1.0f;
    };
    const std::vector<std::uint32_t> accepted = {3u, 0u, 4u, 1u, 2u};
    const std::vector<std::uint32_t> start = {60u, 12u, 40u, 0u};
    const std::vector<std::uint32_t> counts = {5u, 3u, 4u, 2u};
    const std::vector<std::uint32_t> new_pools = {1u, 0u, 2u, 1u};
    std::vector<std::uint32_t> fgs(kBatchSess);
    for (std::uint32_t s = 0; s < kBatchSess; ++s) fgs[s] = start[s] + 8u;

    // Shared per-layer inputs.
    std::vector<float*> h_src_iv(kLayers), h_src_ig(kLayers);
    std::vector<float*> h_ape(kLayers), h_nw(kLayers);
    std::vector<std::vector<float>> o_src_iv(kLayers), o_src_ig(kLayers),
        o_ape(kLayers), o_nw(kLayers);
    const std::size_t src_n = 16u * kWidth;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      o_src_iv[l].resize(src_n);
      o_src_ig[l].resize(src_n);
      for (auto& v : o_src_iv[l]) v = nextf();
      for (auto& v : o_src_ig[l]) v = nextf() * 0.5f;
      o_ape[l].resize(kKpool * kWidth);
      for (auto& v : o_ape[l]) v = nextf() * 0.1f;
      o_nw[l].resize(kWidth);
      for (auto& v : o_nw[l]) v = 1.0f + nextf() * 0.1f;
      Require(hipMalloc(&h_src_iv[l], src_n * sizeof(float)) == hipSuccess,
              "s29 ic src iv");
      Require(hipMalloc(&h_src_ig[l], src_n * sizeof(float)) == hipSuccess,
              "s29 ic src ig");
      Require(hipMalloc(&h_ape[l], kKpool * kWidth * sizeof(float)) ==
                  hipSuccess,
              "s29 ic ape");
      Require(hipMalloc(&h_nw[l], kWidth * sizeof(float)) == hipSuccess,
              "s29 ic nw");
      Require(hipMemcpy(h_src_iv[l], o_src_iv[l].data(),
                        src_n * sizeof(float), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "s29 ic cp iv");
      Require(hipMemcpy(h_src_ig[l], o_src_ig[l].data(),
                        src_n * sizeof(float), hipMemcpyHostToDevice) ==
                  hipSuccess,
              "s29 ic cp ig");
      Require(hipMemcpy(h_ape[l], o_ape[l].data(),
                        kKpool * kWidth * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s29 ic cp ape");
      Require(hipMemcpy(h_nw[l], o_nw[l].data(), kWidth * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess, "s29 ic cp nw");
    }
    std::vector<float> theta = {10000.0f, 5000.0f};

    const std::size_t dst_n =
        static_cast<std::size_t>(kRingRows) * kWidth;
    std::vector<float> base_dst(dst_n);
    for (auto& v : base_dst) v = nextf();
    const std::size_t pool_n =
        static_cast<std::size_t>(kMaxPools) * kWidth;
    std::vector<float> base_pool(pool_n, 1234.5f);
    std::vector<__half> base_pool16(
        static_cast<std::size_t>(kMaxPools) * kWidth);
    for (auto& v : base_pool16) v = __float2half(-7.5f);
    std::vector<float> base_pnorm(kMaxPools, -3.25f);

    auto alloc_like = [](const std::vector<float>& src, float** out,
                         const char* what) {
      Require(hipMalloc(out, src.size() * sizeof(float)) == hipSuccess, what);
      Require(hipMemcpy(*out, src.data(), src.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess, what);
    };
    auto alloc_like16 = [](const std::vector<__half>& src, __half** out,
                           const char* what) {
      Require(hipMalloc(out, src.size() * sizeof(__half)) == hipSuccess, what);
      Require(hipMemcpy(*out, src.data(), src.size() * sizeof(__half),
                        hipMemcpyHostToDevice) == hipSuccess, what);
    };

    // [session][layer] destinations: A = serial reference, B = fused.
    std::vector<std::vector<float*>> a_iv(kBatchSess), a_ig(kBatchSess),
        b_iv(kBatchSess), b_ig(kBatchSess);
    std::vector<std::vector<float*>> a_pool(kBatchSess), b_pool(kBatchSess);
    std::vector<std::vector<__half*>> a_p16(kBatchSess), b_p16(kBatchSess);
    std::vector<std::vector<float*>> a_pn(kBatchSess), b_pn(kBatchSess);
    for (std::uint32_t s = 0; s < kBatchSess; ++s) {
      a_iv[s].resize(kLayers);
      a_ig[s].resize(kLayers);
      b_iv[s].resize(kLayers);
      b_ig[s].resize(kLayers);
      a_pool[s].resize(kLayers);
      b_pool[s].resize(kLayers);
      a_p16[s].resize(kLayers);
      b_p16[s].resize(kLayers);
      a_pn[s].resize(kLayers);
      b_pn[s].resize(kLayers);
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        alloc_like(base_dst, &a_iv[s][l], "s29 ic a iv");
        alloc_like(base_dst, &a_ig[s][l], "s29 ic a ig");
        alloc_like(base_dst, &b_iv[s][l], "s29 ic b iv");
        alloc_like(base_dst, &b_ig[s][l], "s29 ic b ig");
        alloc_like(base_pool, &a_pool[s][l], "s29 ic a pool");
        alloc_like(base_pool, &b_pool[s][l], "s29 ic b pool");
        alloc_like16(base_pool16, &a_p16[s][l], "s29 ic a p16");
        alloc_like16(base_pool16, &b_p16[s][l], "s29 ic b p16");
        alloc_like(base_pnorm, &a_pn[s][l], "s29 ic a pn");
        alloc_like(base_pnorm, &b_pn[s][l], "s29 ic b pn");
      }
    }

    // Serial reference: one hy4_indexer_commit_tree over both layers per
    // session, exactly as the engine drives it today.
    for (std::uint32_t s = 0; s < kBatchSess; ++s) {
      Hy4IdxTreeCommitMeta m{};
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        m.src_iv[l] = h_src_iv[l];
        m.src_ig[l] = h_src_ig[l];
        m.ape[l] = h_ape[l];
        m.norm_weight[l] = h_nw[l];
        m.dst_iv[l] = a_iv[s][l];
        m.dst_ig[l] = a_ig[s][l];
        m.pool_out[l] = a_pool[s][l];
        m.pool_f16_out[l] = a_p16[s][l];
        m.pool_norm_out[l] = a_pn[s][l];
        m.theta_base[l] = theta[l];
      }
      for (std::uint32_t d = 0; d < counts[s]; ++d) {
        m.accepted_nodes[d] = accepted[d];
      }
      Require(hy4_indexer_commit_tree(&m, kLayers, counts[s], start[s], fgs[s],
                                      new_pools[s], kKpool, kWidth, kRot, kEps,
                                      kRingRows) == 1,
              "s29 serial indexer commit");
    }

    Hy4IdxTreeCommitBatchMeta bm{};
    for (std::uint32_t s = 0; s < kBatchSess; ++s) {
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        bm.src_iv[s][l] = h_src_iv[l];
        bm.src_ig[s][l] = h_src_ig[l];
        bm.dst_iv[s][l] = b_iv[s][l];
        bm.dst_ig[s][l] = b_ig[s][l];
        bm.pool_out[s][l] = b_pool[s][l];
        bm.pool_f16_out[s][l] = b_p16[s][l];
        bm.pool_norm_out[s][l] = b_pn[s][l];
      }
      bm.start_pos[s] = start[s];
      bm.first_group_start[s] = fgs[s];
      bm.count[s] = counts[s];
      bm.new_pools[s] = new_pools[s];
      for (std::uint32_t d = 0; d < 16u; ++d) {
        bm.accepted_nodes[s][d] = d < counts[s] ? accepted[d] : 0u;
      }
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      bm.ape[l] = h_ape[l];
      bm.norm_weight[l] = h_nw[l];
      bm.theta_base[l] = theta[l];
    }
    Require(hy4_indexer_commit_tree_batch(&bm, kBatchSess, kLayers, kMaxCount,
                                          kMaxPools, kKpool, kWidth, kRot, kEps,
                                          kRingRows) == 1,
            "s29 fused indexer commit");
    Require(hipDeviceSynchronize() == hipSuccess, "s29 ic sync");

    std::vector<float> h_a(dst_n), h_b(dst_n);
    std::vector<float> pa(pool_n), pb(pool_n);
    std::vector<float> na(kMaxPools), nb(kMaxPools);
    std::vector<__half> h16a(base_pool16.size()), h16b(base_pool16.size());
    auto cmp_f32 = [](const std::vector<float>& a, const std::vector<float>& b,
                      const char* what) {
      if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
        std::fprintf(stderr, "mismatch: %s\n", what);
        throw std::runtime_error(what);
      }
    };
    for (std::uint32_t s = 0; s < kBatchSess; ++s) {
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        Require(hipMemcpy(h_a.data(), a_iv[s][l], dst_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        Require(hipMemcpy(h_b.data(), b_iv[s][l], dst_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        cmp_f32(h_a, h_b, "s29 ic dst_iv 0-bit-diff");
        Require(hipMemcpy(h_a.data(), a_ig[s][l], dst_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        Require(hipMemcpy(h_b.data(), b_ig[s][l], dst_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        cmp_f32(h_a, h_b, "s29 ic dst_ig 0-bit-diff");
        Require(hipMemcpy(pa.data(), a_pool[s][l], pool_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        Require(hipMemcpy(pb.data(), b_pool[s][l], pool_n * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        cmp_f32(pa, pb, "s29 ic pool_out 0-bit-diff");
        Require(hipMemcpy(h16a.data(), a_p16[s][l],
                          base_pool16.size() * sizeof(__half),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        Require(hipMemcpy(h16b.data(), b_p16[s][l],
                          base_pool16.size() * sizeof(__half),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        if (std::memcmp(h16a.data(), h16b.data(),
                        base_pool16.size() * sizeof(__half)) != 0) {
          throw std::runtime_error("s29 ic pool_f16_out 0-bit-diff");
        }
        Require(hipMemcpy(na.data(), a_pn[s][l], kMaxPools * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        Require(hipMemcpy(nb.data(), b_pn[s][l], kMaxPools * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h");
        cmp_f32(na, nb, "s29 ic pool_norm_out 0-bit-diff");
      }
    }

    // Ring wrap-around actually moved rows: session 0 starts at 60 of 64.
    Require(hipMemcpy(h_b.data(), b_iv[0][0], dst_n * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess, "s29 ic d2h wrap");
    Require(std::memcmp(h_b.data(), base_dst.data(),
                        dst_n * sizeof(float)) != 0,
            "s29 ic ring wrap moved rows");

    // Argument validation.
    Require(hy4_indexer_commit_tree_batch(nullptr, 4u, 2u, kMaxCount, kMaxPools,
                                          kKpool, kWidth, kRot, kEps,
                                          kRingRows) == 0,
            "s29 ic null meta");
    Require(hy4_indexer_commit_tree_batch(&bm, 7u, 2u, kMaxCount, kMaxPools,
                                          kKpool, kWidth, kRot, kEps,
                                          kRingRows) == 0,
            "s29 ic too many sessions");
    Require(hy4_indexer_commit_tree_batch(&bm, 4u, 33u, kMaxCount, kMaxPools,
                                          kKpool, kWidth, kRot, kEps,
                                          kRingRows) == 0,
            "s29 ic too many layers");
    Require(hy4_indexer_commit_tree_batch(&bm, 4u, 2u, 0u, kMaxPools, kKpool,
                                          kWidth, kRot, kEps, kRingRows) == 0,
            "s29 ic zero max_count");
    Require(hy4_indexer_commit_tree_batch(&bm, 4u, 2u, kMaxCount, kMaxPools,
                                          kKpool, kWidth, kRot + 1u, kEps,
                                          kRingRows) == 0,
            "s29 ic odd rot");
    Require(hy4_indexer_commit_tree_batch(&bm, 4u, 2u, kMaxCount, kMaxPools,
                                          kKpool, kWidth, kRot, kEps, 3u) == 0,
            "s29 ic ring_rows not kpool multiple");

    for (std::uint32_t s = 0; s < kBatchSess; ++s) {
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        (void)hipFree(a_iv[s][l]);
        (void)hipFree(a_ig[s][l]);
        (void)hipFree(b_iv[s][l]);
        (void)hipFree(b_ig[s][l]);
        (void)hipFree(a_pool[s][l]);
        (void)hipFree(b_pool[s][l]);
        (void)hipFree(a_p16[s][l]);
        (void)hipFree(b_p16[s][l]);
        (void)hipFree(a_pn[s][l]);
        (void)hipFree(b_pn[s][l]);
      }
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      (void)hipFree(h_src_iv[l]);
      (void)hipFree(h_src_ig[l]);
      (void)hipFree(h_ape[l]);
      (void)hipFree(h_nw[l]);
    }
  }
}


void TestStep30HeadTop4() {
  // Step 30 Track 2: hy4_head_top4 (Q4_K fast GEMV path + Q8_0 / BF16 / F16
  // WMMA fallback) on single-GPU and TP2 (rank 0 + rank 1 merged on host),
  // checked against brute-force Top-4 over reference logits. Verifies exact
  // descending order, no repeated index, deterministic tie-break toward the
  // smaller vocab index (matching hy4_head_top2 slots 0/1), and the 16 * tokens
  // TP2 slot layout with the empty-rank half zeroed.
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  std::uint32_t seed = 0x5304u;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<std::int32_t>(seed >> 8) - 8388608) /
           8388608.0f;
  };
  void* d_scratch = nullptr;
  Require(hipMalloc(&d_scratch, hy4_gemv_scratch_bytes()) == hipSuccess,
          "s30 gemv scratch");
  Require(hipMemset(d_scratch, 0, hy4_gemv_scratch_bytes()) == hipSuccess,
          "s30 scratch zero");

  constexpr std::uint32_t kRows = 2100u;  // leaves a partial 32/64-row tile
  constexpr std::uint32_t kCols = 512u;
  constexpr std::uint32_t kMaxT = 6u;
  constexpr std::uint32_t kDupA = 2u;     // exact duplicate pair (same parity for WMMA bit-exact tie)
  constexpr std::uint32_t kDupB = 2000u;  // (kDupB is in TP2 rank 1)

  std::vector<std::uint16_t> w_bf16(kRows * kCols);
  std::vector<std::uint16_t> w_f16(kRows * kCols);
  std::vector<float> w_bf16_f(kRows * kCols);
  std::vector<float> w_f16_f(kRows * kCols);
  std::vector<float> w_q8_f(kRows * kCols);
  std::vector<Q8Blk> w_q8(kRows * (kCols / 32u));
  for (std::uint32_t r = 0u; r < kRows; ++r) {
    for (std::uint32_t c = 0u; c < kCols; ++c) {
      const float v = 0.25f * rnd();
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &v, 4);
      const std::uint16_t bf = static_cast<std::uint16_t>(bits >> 16);
      w_bf16[r * kCols + c] = bf;
      const std::uint32_t bf_f = static_cast<std::uint32_t>(bf) << 16;
      std::memcpy(&w_bf16_f[r * kCols + c], &bf_f, 4);
      const __half h = __float2half(v);
      std::uint16_t hb = 0u;
      std::memcpy(&hb, &h, 2);
      w_f16[r * kCols + c] = hb;
      w_f16_f[r * kCols + c] = __half2float(h);
    }
    for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
      Q8Blk& blk = w_q8[r * (kCols / 32u) + b];
      blk.d = __float2half(0.02f * (1.0f + std::fabs(rnd())));
      const float df = __half2float(blk.d);
      for (int i = 0; i < 32; ++i) {
        const int q = static_cast<int>(std::lrintf(55.0f * rnd()));
        blk.qs[i] =
            static_cast<std::int8_t>(std::max(-127, std::min(127, q)));
        w_q8_f[r * kCols + b * 32u + i] = df * static_cast<float>(blk.qs[i]);
      }
    }
  }
  // Second half of the pair is a byte-identical copy, so every head logit of
  // kDupB equals kDupA and the tie-break must order kDupA first.
  for (std::uint32_t c = 0u; c < kCols; ++c) {
    w_bf16[kDupB * kCols + c] = w_bf16[kDupA * kCols + c];
    w_bf16_f[kDupB * kCols + c] = w_bf16_f[kDupA * kCols + c];
    w_f16[kDupB * kCols + c] = w_f16[kDupA * kCols + c];
    w_f16_f[kDupB * kCols + c] = w_f16_f[kDupA * kCols + c];
  }
  for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
    w_q8[kDupB * (kCols / 32u) + b] = w_q8[kDupA * (kCols / 32u) + b];
  }
  for (std::uint32_t c = 0u; c < kCols; ++c) {
    w_q8_f[kDupB * kCols + c] = w_q8_f[kDupA * kCols + c];
  }

  // x is dominated by a couple of weight rows so the ranking is wide apart;
  // token 0 puts the tie pair on slots 0/1, token 1 pushes it to slots 2/3.
  std::vector<float> h_x(kMaxT * kCols);
  for (std::uint32_t t = 0u; t < kMaxT; ++t) {
    const std::uint32_t r1 = t == 0u ? kDupA : (t == 1u ? 1000u : 400u + 97u * t);
    const std::uint32_t r2 = t == 0u ? 900u : (t == 1u ? 1500u : 1200u + 61u * t);
    const std::uint32_t r3 = t == 0u ? kDupB : (t == 1u ? kDupA : 700u + 43u * t);
    const float w1 = 0.9f, w2 = t == 1u ? 0.8f : 0.55f, w3 = t == 1u ? 0.5f : 0.0f;
    for (std::uint32_t c = 0u; c < kCols; ++c) {
      h_x[t * kCols + c] =
          0.2f * rnd() + 0.3f * w_q8_f[r1 * kCols + c] +
          w1 * w_bf16_f[r1 * kCols + c] + w2 * w_bf16_f[r2 * kCols + c] +
          w3 * w_bf16_f[r3 * kCols + c];
    }
  }

  void *d_wbf = nullptr, *d_wf16 = nullptr, *d_wq8 = nullptr, *d_wq4k = nullptr;
  float* d_x = nullptr;
  float* d_logits = nullptr;
  std::int32_t *d_idx = nullptr, *d_i1 = nullptr, *d_i2 = nullptr;
  float *d_val = nullptr, *d_v1 = nullptr, *d_v2 = nullptr;
  float *d_tp0 = nullptr, *d_tp1 = nullptr;
  const std::size_t q8_bytes = w_q8.size() * sizeof(Q8Blk);
  const std::size_t q4k_row_b = (kCols / 256u) * 144u;
  const std::size_t q4k_bytes = static_cast<std::size_t>(kRows) * q4k_row_b;
  Require(hipMalloc(&d_wbf, w_bf16.size() * 2) == hipSuccess, "s30 wbf");
  Require(hipMalloc(&d_wf16, w_f16.size() * 2) == hipSuccess, "s30 wf16");
  Require(hipMalloc(&d_wq8, q8_bytes) == hipSuccess, "s30 wq8");
  Require(hipMalloc(&d_wq4k, q4k_bytes) == hipSuccess, "s30 wq4k");
  Require(hipMalloc(&d_x, h_x.size() * 4) == hipSuccess, "s30 x");
  Require(hipMalloc(&d_logits, kMaxT * kRows * 4) == hipSuccess, "s30 logits");
  Require(hipMalloc(&d_idx, 4u * kMaxT * 4) == hipSuccess, "s30 idx");
  Require(hipMalloc(&d_val, 4u * kMaxT * 4) == hipSuccess, "s30 val");
  Require(hipMalloc(&d_i1, kMaxT * 4) == hipSuccess, "s30 i1");
  Require(hipMalloc(&d_i2, kMaxT * 4) == hipSuccess, "s30 i2");
  Require(hipMalloc(&d_v1, kMaxT * 4) == hipSuccess, "s30 v1");
  Require(hipMalloc(&d_v2, kMaxT * 4) == hipSuccess, "s30 v2");
  Require(hipMalloc(&d_tp0, 16u * kMaxT * 4) == hipSuccess, "s30 tp0");
  Require(hipMalloc(&d_tp1, 16u * kMaxT * 4) == hipSuccess, "s30 tp1");
  Require(hipMemcpy(d_wbf, w_bf16.data(), w_bf16.size() * 2,
                    hipMemcpyHostToDevice) == hipSuccess, "s30 cp wbf");
  Require(hipMemcpy(d_wf16, w_f16.data(), w_f16.size() * 2,
                    hipMemcpyHostToDevice) == hipSuccess, "s30 cp wf16");
  Require(hipMemcpy(d_wq8, w_q8.data(), q8_bytes, hipMemcpyHostToDevice) ==
              hipSuccess, "s30 cp wq8");
  Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4, hipMemcpyHostToDevice) ==
              hipSuccess, "s30 cp x");
  Require(hy4_q8_0_to_q4_k(d_wq8, d_wq4k, kRows, kCols, nullptr) == 1,
          "s30 q8_0_to_q4_k");

  // Reference Top-5 (the 5th value sizes a "well separated" test zone).
  const auto ref_top4 = [](const float* scores, std::uint32_t rows,
                           std::int32_t* idx, float* val) {
    const auto better = [](float av, std::int32_t ai, float bv,
                           std::int32_t bi) {
      if (bi < 0) return ai >= 0;
      if (ai < 0) return false;
      return av > bv || (av == bv && ai < bi);
    };
    for (int s = 0; s < 5; ++s) {
      idx[s] = -1;
      val[s] = -INFINITY;
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
      const float cv = scores[r];
      const std::int32_t ci = static_cast<std::int32_t>(r);
      if (!better(cv, ci, val[4], idx[4])) continue;
      int pos = 4;
      while (pos > 0 && better(cv, ci, val[pos - 1], idx[pos - 1])) --pos;
      for (int s = 4; s > pos; --s) {
        val[s] = val[s - 1];
        idx[s] = idx[s - 1];
      }
      val[pos] = cv;
      idx[pos] = ci;
    }
  };
  const auto merge_host = [](float& v0, std::int32_t& i0, float& v1,
                             std::int32_t& i1, float& v2, std::int32_t& i2,
                             float& v3, std::int32_t& i3, float cv,
                             std::int32_t ci) {
    const auto better = [](float av, std::int32_t ai, float bv,
                           std::int32_t bi) {
      if (bi < 0) return ai >= 0;
      if (ai < 0) return false;
      return av > bv || (av == bv && ai < bi);
    };
    if (ci < 0 || ci == i0 || ci == i1 || ci == i2 || ci == i3) return;
    if (!better(cv, ci, v3, i3)) return;
    if (better(cv, ci, v0, i0)) {
      v3 = v2;
      i3 = i2;
      v2 = v1;
      i2 = i1;
      v1 = v0;
      i1 = i0;
      v0 = cv;
      i0 = ci;
    } else if (better(cv, ci, v1, i1)) {
      v3 = v2;
      i3 = i2;
      v2 = v1;
      i2 = i1;
      v1 = cv;
      i1 = ci;
    } else if (better(cv, ci, v2, i2)) {
      v3 = v2;
      i3 = i2;
      v2 = cv;
      i2 = ci;
    } else {
      v3 = cv;
      i3 = ci;
    }
  };

  struct HeadSpec {
    int type;
    const void* dw;
    std::size_t row_bytes;
    const std::vector<float>* wf;  // nullptr: Q4_K reference comes from hy4_gemv
    const float* hwf;              // dense weights for the CPU reference
    const char* tag;
  };
  std::vector<HeadSpec> specs;
  specs.push_back({30, d_wbf, kCols * 2u, &w_bf16_f, w_bf16_f.data(), "bf16"});
  specs.push_back({1, d_wf16, kCols * 2u, &w_f16_f, w_f16_f.data(), "f16"});
  specs.push_back({8, d_wq8, (kCols / 32u) * sizeof(Q8Blk), &w_q8_f,
                   w_q8_f.data(), "q8_0"});
  specs.push_back({12, d_wq4k, q4k_row_b, nullptr, nullptr, "q4_k"});

  const std::uint32_t cases[][2] = {{30u, 1u}, {30u, 4u}, {1u, 1u}, {8u, 1u},
                                    {12u, 1u}, {12u, 4u}, {12u, 6u}};
  for (const auto& cs : cases) {
    const int wtype = static_cast<int>(cs[0]);
    const std::uint32_t nt = cs[1];
    const HeadSpec& sp = specs[wtype == 30 ? 0 : (wtype == 1 ? 1 : (wtype == 8 ? 2 : 3))];
    Require(sp.type == wtype, "s30 spec lookup");
    // Reference logits: brute-force CPU for the BF16/F16/Q8 heads, the shared
    // Q4_K GEMV logits for Q4_K (same dot product as the head kernel).
    std::vector<float> ref(nt * kRows, 0.0f);
    std::vector<std::int32_t> ri(nt * 5), gi(4u * nt);
    std::vector<float> rv(nt * 5), gv(4u * nt);
    if (sp.wf != nullptr) {
      for (std::uint32_t t = 0u; t < nt; ++t) {
        for (std::uint32_t r = 0u; r < kRows; ++r) {
          float s = 0.0f;
          const float* wr = sp.hwf + static_cast<std::size_t>(r) * kCols;
          for (std::uint32_t c = 0u; c < kCols; ++c) {
            s += wr[c] * __half2float(__float2half(h_x[t * kCols + c]));
          }
          ref[t * kRows + r] = s;
        }
      }
    } else {
      Require(hy4_gemv(12, d_wq4k, d_x, d_logits, kRows, kCols, nt, d_scratch,
                       nullptr) == 0,
              "s30 q4k gemv ref");
      Require(hipMemcpy(ref.data(), d_logits, ref.size() * 4,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s30 d2h ref logits");
    }
    for (std::uint32_t t = 0u; t < nt; ++t) {
      ref_top4(ref.data() + t * kRows, kRows, ri.data() + t * 5,
               rv.data() + t * 5);
      Require(ri[t * 5 + 0] >= 0 && ri[t * 5 + 3] >= 0, "s30 ref top4");
    }
    const float tol = sp.wf != nullptr ? 3e-2f : 2e-4f;

    Require(hy4_head_top4(wtype, sp.dw, d_x, kRows, nt, kCols, d_idx, d_val,
                          nullptr, 0u, nullptr) == 0,
            "s30 head_top4 direct");
    Require(hipMemcpy(gi.data(), d_idx, 4u * nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h idx");
    Require(hipMemcpy(gv.data(), d_val, 4u * nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h val");
    for (std::uint32_t t = 0u; t < nt; ++t) {
      const std::int32_t* r_i = ri.data() + t * 5;
      const float* r_v = rv.data() + t * 5;
      for (std::uint32_t s = 0u; s < 4u; ++s) {
        const std::int32_t gidx = gi[s * nt + t];
        Require(gidx >= 0 && static_cast<std::uint32_t>(gidx) < kRows,
                "s30 idx in range");
        for (std::uint32_t s2 = s + 1u; s2 < 4u; ++s2) {
          Require(gidx != gi[s2 * nt + t], "s30 idx not repeated");
          Require(gv[s * nt + t] >= gv[s2 * nt + t], "s30 descending");
        }
        RequireNear(gv[s * nt + t], r_v[s], tol, "s30 val");
      }
      // Deterministic tie-break: the byte-identical pair must come out in
      // ascending index order, on slots 0/1 for token 0 (x aligned to it).
      if (t == 0u) {
        RequireNear(gv[0u * nt + t], gv[1u * nt + t], 1e-6f, "s30 tie value");
        Require(gi[0u * nt + t] == static_cast<std::int32_t>(kDupA) &&
                    gi[1u * nt + t] == static_cast<std::int32_t>(kDupB),
                "s30 tie-break order");
      }
      // Token 1 pushes the tie pair down to slots 2/3 (same deterministic
      // order, only checked when the reference confirms the pair is a tie).
      if (t == 1u && std::fabs(r_v[2] - r_v[3]) < 1e-6f &&
          (r_v[3] - r_v[4]) > 0.5f) {
        Require(gi[2u * nt + t] == static_cast<std::int32_t>(kDupA) &&
                    gi[3u * nt + t] == static_cast<std::int32_t>(kDupB),
                "s30 tie-break order slots 2/3");
      }
      const bool strict = (r_v[3] - r_v[4]) > 0.25f && (r_v[0] - r_v[1]) > 0.02f &&
                          (r_v[1] - r_v[2]) > 0.02f && (r_v[2] - r_v[3]) > 0.02f;
      if (strict) {
        for (std::uint32_t s = 0u; s < 4u; ++s) {
          Require(gi[s * nt + t] == r_i[s], "s30 idx matches ref");
        }
      }
    }
    // Slots 0/1 must match hy4_head_top2 exactly (shared tie-break).
    Require(hy4_head_top2(wtype, sp.dw, d_x, kRows, nt, kCols, d_i1, d_v1, d_i2,
                          d_v2, nullptr, 0u, nullptr) == 0,
            "s30 head_top2 direct");
    std::vector<std::int32_t> t_i1(nt), t_i2(nt);
    std::vector<float> t_v1(nt), t_v2(nt);
    Require(hipMemcpy(t_i1.data(), d_i1, nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h i1");
    Require(hipMemcpy(t_i2.data(), d_i2, nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h i2");
    Require(hipMemcpy(t_v1.data(), d_v1, nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h v1");
    Require(hipMemcpy(t_v2.data(), d_v2, nt * 4, hipMemcpyDeviceToHost) ==
                hipSuccess, "s30 d2h v2");
    for (std::uint32_t t = 0u; t < nt; ++t) {
      Require(gi[0u * nt + t] == t_i1[t] && gi[1u * nt + t] == t_i2[t],
              "s30 top4 slots 0/1 match top2");
      RequireNear(gv[0u * nt + t], t_v1[t], 1e-6f, "s30 slot0 value vs top2");
      RequireNear(gv[1u * nt + t], t_v2[t], 1e-6f, "s30 slot1 value vs top2");
    }

    // TP2: rank 0 covers rows [0, half), rank 1 the rest; the 16 * tokens
    // staging buffers are summed and the 8 candidates merged on the host.
    const std::uint32_t half_r = kRows / 2u;
    Require(hy4_head_top4(wtype, sp.dw, d_x, half_r, nt, kCols, nullptr,
                          nullptr, d_tp0, 0u, nullptr) == 0,
            "s30 head_top4 tp rank0");
    Require(hy4_head_top4(wtype,
                          static_cast<const char*>(sp.dw) + half_r * sp.row_bytes,
                          d_x, half_r, nt, kCols, nullptr, nullptr, d_tp1, 1u,
                          nullptr) == 0,
            "s30 head_top4 tp rank1");
    std::vector<float> h_tp0(16u * nt), h_tp1(16u * nt);
    Require(hipMemcpy(h_tp0.data(), d_tp0, 16u * nt * 4,
                      hipMemcpyDeviceToHost) == hipSuccess, "s30 d2h tp0");
    Require(hipMemcpy(h_tp1.data(), d_tp1, 16u * nt * 4,
                      hipMemcpyDeviceToHost) == hipSuccess, "s30 d2h tp1");
    for (std::uint32_t i = 0u; i < 8u * nt; ++i) {
      Require(h_tp0[8u * nt + i] == 0.0f, "s30 tp0 empty half zeroed");
      Require(h_tp1[i] == 0.0f, "s30 tp1 empty half zeroed");
    }
    for (std::uint32_t t = 0u; t < nt; ++t) {
      float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
      std::int32_t j0 = -1, j1 = -1, j2 = -1, j3 = -1;
      for (std::uint32_t s = 0u; s < 4u; ++s) {
        const std::uint32_t vat0 = (2u * s) * nt + t;
        const std::uint32_t iat0 = (2u * s + 1u) * nt + t;
        const float rv0 = h_tp0[vat0] + h_tp1[vat0];
        const float ri0 = h_tp0[iat0] + h_tp1[iat0];
        merge_host(v0, j0, v1, j1, v2, j2, v3, j3, rv0,
                   static_cast<std::int32_t>(ri0));
        // Rank-1 indices are rank-local; the host adds `half_r` exactly like
        // hy4_top2_pick_tp2 does for the 8-slot top-2 buffer.
        const std::uint32_t vat1 = (8u + 2u * s) * nt + t;
        const std::uint32_t iat1 = (8u + 2u * s + 1u) * nt + t;
        const float rv1 = h_tp0[vat1] + h_tp1[vat1];
        const float ri1 = h_tp0[iat1] + h_tp1[iat1];
        merge_host(v0, j0, v1, j1, v2, j2, v3, j3, rv1,
                   static_cast<std::int32_t>(ri1) +
                       static_cast<std::int32_t>(half_r));
      }
      Require(j0 == gi[0u * nt + t] && j1 == gi[1u * nt + t] &&
                  j2 == gi[2u * nt + t] && j3 == gi[3u * nt + t],
              "s30 tp2 merged indices match direct");
      RequireNear(v0, gv[0u * nt + t], 1e-5f, "s30 tp2 val0");
      RequireNear(v1, gv[1u * nt + t], 1e-5f, "s30 tp2 val1");
      RequireNear(v2, gv[2u * nt + t], 1e-5f, "s30 tp2 val2");
      RequireNear(v3, gv[3u * nt + t], 1e-5f, "s30 tp2 val3");
    }
  }

  // Argument validation: zero rows, tokens > 6, rank > 1, unaligned cols.
  Require(hy4_head_top4(8, d_wq8, d_x, 0u, 1u, kCols, d_idx, d_val, nullptr, 0u,
                        nullptr) == 1, "s30 zero rows");
  Require(hy4_head_top4(8, d_wq8, d_x, kRows, 7u, kCols, d_idx, d_val, nullptr,
                        0u, nullptr) == 1, "s30 tokens > 6");
  Require(hy4_head_top4(8, d_wq8, d_x, kRows, 1u, kCols, d_idx, d_val, nullptr,
                        2u, nullptr) == 1, "s30 rank > 1");
  Require(hy4_head_top4(8, d_wq8, d_x, kRows, 1u, kCols - 8u, d_idx, d_val,
                        nullptr, 0u, nullptr) == 1, "s30 unaligned cols");
  Require(hy4_head_top4(8, d_wq8, d_x, kRows, 1u, kCols, nullptr, nullptr,
                        nullptr, 0u, nullptr) == 1, "s30 no outputs");

  (void)hipFree(d_tp1);
  (void)hipFree(d_tp0);
  (void)hipFree(d_v2);
  (void)hipFree(d_v1);
  (void)hipFree(d_i2);
  (void)hipFree(d_i1);
  (void)hipFree(d_val);
  (void)hipFree(d_idx);
  (void)hipFree(d_logits);
  (void)hipFree(d_x);
  (void)hipFree(d_wq4k);
  (void)hipFree(d_wq8);
  (void)hipFree(d_wf16);
  (void)hipFree(d_wbf);
  (void)hipFree(d_scratch);
}

void TestStep31HeadAndMidT() {
  // Explicitly opt into the Honesty-Gate default-OFF Step 31 head paths so
  // head_q8_gemv, head_q4k_gemv<8/12>, kTiles=4 Q8, and 48-row chunking stay
  // regression-tested on every CI run.
  struct ScopedStep31HeadEnv {
    const char* prev;
    ScopedStep31HeadEnv() : prev(std::getenv("HY4_STEP31_HEAD")) {
      setenv("HY4_STEP31_HEAD", "1", 1);
    }
    ~ScopedStep31HeadEnv() {
      if (prev != nullptr) setenv("HY4_STEP31_HEAD", prev, 1);
      else unsetenv("HY4_STEP31_HEAD");
    }
  } scoped_head_env;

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
  static_assert(sizeof(Q8Blk) == 34 && sizeof(Q4KBlk) == 144);
  std::uint32_t seed = 0x5310u;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<std::int32_t>(seed >> 8) - 8388608) /
           8388608.0f;
  };

  // 1. Q8_0 head argmax at T = 1..96 (single GPU + TP2 merge): GEMV for 1..8,
  //    48/64-row WMMA chunks, 49..64 kTiles=4, 65..96 two 48-row chunks.
  {
    constexpr std::uint32_t kRows = 4096u;
    constexpr std::uint32_t kCols = 512u;
    constexpr std::uint32_t kMaxT = 96u;
    constexpr std::uint32_t kDupA = 128u;
    constexpr std::uint32_t kDupB = 3000u;
    std::vector<Q8Blk> w_q8(kRows * (kCols / 32u));
    std::vector<float> w_f(kRows * kCols);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
      for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
        Q8Blk& blk = w_q8[r * (kCols / 32u) + b];
        blk.d = __float2half(0.02f * (0.6f + std::fabs(rnd())));
        const float df = __half2float(blk.d);
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(std::lrintf(90.0f * rnd()));
          blk.qs[i] = static_cast<std::int8_t>(
              std::max(-127, std::min(127, q)));
          w_f[r * kCols + b * 32u + i] = df * static_cast<float>(blk.qs[i]);
        }
      }
    }
    for (std::uint32_t b = 0u; b < kCols / 32u; ++b)
      w_q8[kDupB * (kCols / 32u) + b] = w_q8[kDupA * (kCols / 32u) + b];
    for (std::uint32_t c = 0u; c < kCols; ++c)
      w_f[kDupB * kCols + c] = w_f[kDupA * kCols + c];

    std::vector<float> h_x(kMaxT * kCols);
    for (std::uint32_t t = 0u; t < kMaxT; ++t) {
      std::uint32_t win = (t * 61u + 17u) % kRows;
      while (win == kDupA || win == kDupB) win = (win + 1u) % kRows;
      const std::uint32_t target = t == 0u ? kDupA : win;
      const float alpha = t == 0u ? 2.5f : 1.8f;
      for (std::uint32_t c = 0u; c < kCols; ++c) {
        h_x[t * kCols + c] =
            0.15f * rnd() + alpha * w_f[target * kCols + c];
      }
    }
    std::vector<std::int32_t> ref(kMaxT);
    for (std::uint32_t t = 0u; t < kMaxT; ++t) {
      float bv = -INFINITY;
      std::int32_t bi = 0;
      const float* xr = h_x.data() + static_cast<std::size_t>(t) * kCols;
      for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float* wr = w_f.data() + static_cast<std::size_t>(r) * kCols;
        float s = 0.0f;
        for (std::uint32_t c = 0u; c < kCols; ++c) s += wr[c] * xr[c];
        if (s > bv) {
          bv = s;
          bi = static_cast<std::int32_t>(r);
        }
      }
      ref[t] = bi;
    }
    Require(ref[0] == static_cast<std::int32_t>(kDupA),
            "s31 q8 tie ref smallest index");

    void* d_w = nullptr;
    float *d_x = nullptr, *d_tp0 = nullptr, *d_tp1 = nullptr;
    std::int32_t *d_idx = nullptr, *d_pick = nullptr;
    const std::size_t row_b = (kCols / 32u) * sizeof(Q8Blk);
    Require(hipMalloc(&d_w, w_q8.size() * sizeof(Q8Blk)) == hipSuccess,
            "s31 q8 w");
    Require(hipMalloc(&d_x, h_x.size() * 4u) == hipSuccess, "s31 q8 x");
    Require(hipMalloc(&d_idx, kMaxT * 4u) == hipSuccess, "s31 q8 idx");
    Require(hipMalloc(&d_pick, kMaxT * 4u) == hipSuccess, "s31 q8 pick");
    Require(hipMalloc(&d_tp0, 4u * kMaxT * 4u) == hipSuccess, "s31 q8 tp0");
    Require(hipMalloc(&d_tp1, 4u * kMaxT * 4u) == hipSuccess, "s31 q8 tp1");
    Require(hipMemcpy(d_w, w_q8.data(), w_q8.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 q8 cp w");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 q8 cp x");
    const std::uint32_t half_r = kRows / 2u;
    const void* d_wc = d_w;
    const void* d_w_half =
        static_cast<const char*>(d_wc) + static_cast<std::size_t>(half_r) * row_b;
    for (std::uint32_t nt : {1u, 2u, 4u, 6u, 7u, 8u, 48u, 49u, 64u, 65u,
                             96u}) {
      Require(hy4_head_argmax(8, d_w, d_x, kRows, nt, kCols, d_idx, nullptr,
                              0u, nullptr) == 0,
              "s31 q8 head direct");
      std::vector<std::int32_t> got(nt);
      Require(hipMemcpy(got.data(), d_idx, nt * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 q8 d2h");
      for (std::uint32_t t = 0u; t < nt; ++t) {
        Require(got[t] == ref[t], "s31 q8 direct argmax");
        if (t == 0u)
          Require(got[t] == static_cast<std::int32_t>(kDupA),
                  "s31 q8 direct tie index");
      }
      Require(hy4_head_argmax(8, d_w, d_x, half_r, nt, kCols, nullptr, d_tp0,
                              0u, nullptr) == 0,
              "s31 q8 tp r0");
      Require(hy4_head_argmax(8, d_w_half, d_x, half_r, nt, kCols, nullptr,
                              d_tp1, 1u, nullptr) == 0,
              "s31 q8 tp r1");
      Require(hy4_add_rows(d_tp0, d_tp1, 4u * nt) != 0, "s31 q8 tp sum");
      Require(hy4_argmax_pick_tp2(d_tp0, nt, half_r, d_pick) != 0,
              "s31 q8 tp pick");
      std::vector<std::int32_t> got_tp(nt);
      Require(hipMemcpy(got_tp.data(), d_pick, nt * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 q8 d2h tp");
      for (std::uint32_t t = 0u; t < nt; ++t)
        Require(got_tp[t] == ref[t], "s31 q8 tp argmax");
    }
    (void)hipFree(d_tp1);
    (void)hipFree(d_tp0);
    (void)hipFree(d_pick);
    (void)hipFree(d_idx);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
  }

  // 1b. Q8_0 head argmax with every logit strictly negative (positive weights,
  //     negative activations): GEMV and kTiles=4/split paths agree on the
  //     least-negative row.
  {
    constexpr std::uint32_t kRows = 128u;
    constexpr std::uint32_t kCols = 512u;
    constexpr std::uint32_t kT = 64u;
    std::vector<Q8Blk> w_q8(kRows * (kCols / 32u));
    std::vector<float> w_f(kRows * kCols);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
      for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
        Q8Blk& blk = w_q8[r * (kCols / 32u) + b];
        blk.d = __float2half(r == 0u
                                 ? 0.005f
                                 : 0.02f *
                                       static_cast<float>(1u + (r % 7u)));
        const float df = __half2float(blk.d);
        for (int i = 0; i < 32; ++i) {
          const int q = 1 + static_cast<int>((r * 13u + b * 7u +
                                              static_cast<std::uint32_t>(i) * 3u) %
                                             60u);
          blk.qs[i] = static_cast<std::int8_t>(q);
          w_f[r * kCols + b * 32u + i] = df * static_cast<float>(q);
        }
      }
    }
    std::vector<float> h_x(kT * kCols);
    for (std::uint32_t t = 0u; t < kT; ++t)
      for (std::uint32_t c = 0u; c < kCols; ++c)
        h_x[t * kCols + c] =
            -0.02f * (1.0f + 0.05f * static_cast<float>((t + c) % 5u));
    std::vector<std::int32_t> ref(kT);
    for (std::uint32_t t = 0u; t < kT; ++t) {
      float bv = -INFINITY;
      std::int32_t bi = 0;
      const float* xr = h_x.data() + static_cast<std::size_t>(t) * kCols;
      for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float* wr = w_f.data() + static_cast<std::size_t>(r) * kCols;
        float s = 0.0f;
        for (std::uint32_t c = 0u; c < kCols; ++c) s += wr[c] * xr[c];
        if (s > bv) {
          bv = s;
          bi = static_cast<std::int32_t>(r);
        }
      }
      ref[t] = bi;
      Require(bv < 0.0f, "s31 q8 negative logits");
    }
    void* d_w = nullptr;
    float* d_x = nullptr;
    std::int32_t* d_idx = nullptr;
    Require(hipMalloc(&d_w, w_q8.size() * sizeof(Q8Blk)) == hipSuccess,
            "s31 q8n w");
    Require(hipMalloc(&d_x, h_x.size() * 4u) == hipSuccess, "s31 q8n x");
    Require(hipMalloc(&d_idx, kT * 4u) == hipSuccess, "s31 q8n idx");
    Require(hipMemcpy(d_w, w_q8.data(), w_q8.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 q8n cp w");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 q8n cp x");
    for (std::uint32_t nt : {1u, 49u, 64u}) {
      Require(hy4_head_argmax(8, d_w, d_x, kRows, nt, kCols, d_idx, nullptr,
                              0u, nullptr) == 0,
              "s31 q8n head");
      std::vector<std::int32_t> got(nt);
      Require(hipMemcpy(got.data(), d_idx, nt * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 q8n d2h");
      for (std::uint32_t t = 0u; t < nt; ++t)
        Require(got[t] == ref[t], "s31 q8n argmax");
    }
    (void)hipFree(d_idx);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
  }

  // 2. Q4_K head argmax at T = 6..96 against an F32 dequantized CPU reference:
  //    wide kCols=8/12 GEMV at 7/8/12 and 48-row WMMA chunks above 64.
  {
    constexpr std::uint32_t kRows = 1028u;
    constexpr std::uint32_t kCols = 512u;
    constexpr std::uint32_t kMaxT = 96u;
    constexpr std::uint32_t kDupA = 100u;
    constexpr std::uint32_t kDupB = 900u;
    const std::uint32_t nb = kCols / 256u;
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(kRows) * nb * 144u);
    std::vector<float> w_f(kRows * kCols);
    for (std::uint32_t r = 0u; r < kRows; ++r) {
      for (std::uint32_t b = 0u; b < nb; ++b) {
        Q4KBlk blk{};
        const std::uint32_t s = 0x514bu + r * 131u + b * 17u;
        blk.d = __float2half(0.008f * static_cast<float>(1u + (s % 3u)));
        blk.dmin = __float2half(0.004f * static_cast<float>(1u + (s % 2u)));
        for (int i = 0; i < 12; ++i)
          blk.scales[i] =
              static_cast<std::uint8_t>(((s + static_cast<std::uint32_t>(i) *
                                                   5u) %
                                          13u) +
                                         1u);
        for (int i = 0; i < 128; ++i)
          blk.qs[i] = static_cast<std::uint8_t>(
              (s * 7u + static_cast<std::uint32_t>(i) * 19u) & 0xffu);
        std::memcpy(raw.data() + (static_cast<std::size_t>(r) * nb + b) * 144u,
                    &blk, sizeof(blk));
        const float df = __half2float(blk.d);
        const float dmf = __half2float(blk.dmin);
        for (int j = 0; j < 8; ++j) {
          std::uint32_t sc = 0u, mn = 0u;
          if (j < 4) {
            sc = blk.scales[j] & 63u;
            mn = blk.scales[j + 4] & 63u;
          } else {
            sc = (blk.scales[j + 4] & 0xfu) |
                 (static_cast<std::uint32_t>(blk.scales[j - 4] >> 6) << 4);
            mn = (blk.scales[j + 4] >> 4) |
                 (static_cast<std::uint32_t>(blk.scales[j] >> 6) << 4);
          }
          const float scale = df * static_cast<float>(sc);
          const float bias = dmf * static_cast<float>(mn);
          for (int i = 0; i < 32; ++i) {
            const std::uint8_t qbyte = blk.qs[(j / 2) * 32 + i];
            const std::uint32_t q =
                (static_cast<std::uint32_t>(qbyte) >> (4 * (j % 2))) & 0xfu;
            w_f[r * kCols + b * 256u + static_cast<std::uint32_t>(j) * 32u +
                static_cast<std::uint32_t>(i)] =
                scale * static_cast<float>(q) - bias;
          }
        }
      }
    }
    for (std::uint32_t b = 0u; b < nb; ++b)
      std::memcpy(raw.data() +
                      (static_cast<std::size_t>(kDupB) * nb + b) * 144u,
                  raw.data() +
                      (static_cast<std::size_t>(kDupA) * nb + b) * 144u,
                  144u);
    for (std::uint32_t c = 0u; c < kCols; ++c)
      w_f[kDupB * kCols + c] = w_f[kDupA * kCols + c];

    std::vector<float> h_x(kMaxT * kCols);
    for (std::uint32_t t = 0u; t < kMaxT; ++t) {
      std::uint32_t win = (t * 53u + 11u) % kRows;
      while (win == kDupA || win == kDupB) win = (win + 1u) % kRows;
      const std::uint32_t target = t == 0u ? kDupA : win;
      const float alpha = t == 0u ? 2.5f : 1.8f;
      for (std::uint32_t c = 0u; c < kCols; ++c)
        h_x[t * kCols + c] =
            0.1f * rnd() + alpha * w_f[target * kCols + c];
    }
    std::vector<std::int32_t> ref(kMaxT);
    for (std::uint32_t t = 0u; t < kMaxT; ++t) {
      float bv = -INFINITY;
      std::int32_t bi = 0;
      const float* xr = h_x.data() + static_cast<std::size_t>(t) * kCols;
      for (std::uint32_t r = 0u; r < kRows; ++r) {
        const float* wr = w_f.data() + static_cast<std::size_t>(r) * kCols;
        float s = 0.0f;
        for (std::uint32_t c = 0u; c < kCols; ++c) s += wr[c] * xr[c];
        if (s > bv) {
          bv = s;
          bi = static_cast<std::int32_t>(r);
        }
      }
      ref[t] = bi;
    }
    Require(ref[0] == static_cast<std::int32_t>(kDupA),
            "s31 q4k tie ref smallest index");

    void* d_w = nullptr;
    float* d_x = nullptr;
    std::int32_t* d_idx = nullptr;
    Require(hipMalloc(&d_w, raw.size()) == hipSuccess, "s31 q4k w");
    Require(hipMalloc(&d_x, h_x.size() * 4u) == hipSuccess, "s31 q4k x");
    Require(hipMalloc(&d_idx, kMaxT * 4u) == hipSuccess, "s31 q4k idx");
    Require(hipMemcpy(d_w, raw.data(), raw.size(), hipMemcpyHostToDevice) ==
                hipSuccess,
            "s31 q4k cp w");
    Require(hipMemcpy(d_x, h_x.data(), h_x.size() * 4u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 q4k cp x");
    for (std::uint32_t nt : {6u, 7u, 8u, 12u, 65u, 96u}) {
      Require(hy4_head_argmax(12, d_w, d_x, kRows, nt, kCols, d_idx, nullptr,
                              0u, nullptr) == 0,
              "s31 q4k head");
      std::vector<std::int32_t> got(nt);
      Require(hipMemcpy(got.data(), d_idx, nt * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 q4k d2h");
      for (std::uint32_t t = 0u; t < nt; ++t) {
        Require(got[t] == ref[t], "s31 q4k argmax");
        if (t == 0u)
          Require(got[t] == static_cast<std::int32_t>(kDupA),
                  "s31 q4k tie index");
      }
    }
    (void)hipFree(d_idx);
    (void)hipFree(d_x);
    (void)hipFree(d_w);
  }

  // 3. hy4_f16_dense_triple Q8_0 with HY4_F16_X_HALF at T = 65..128 against
  //    three separate hy4_f16_dense calls with exact Hy4 row proportions.
  {
    constexpr std::uint32_t kM1 = 1536u, kM2 = 576u, kM3 = 128u, kK = 512u;
    constexpr std::uint32_t kMaxN = 128u;
    auto make_q8 = [&](std::uint32_t rows, std::uint32_t cols) {
      std::vector<Q8Blk> h(static_cast<std::size_t>(rows) * (cols / 32u));
      for (auto& b : h) {
        b.d = __float2half(0.02f * (0.5f + std::fabs(rnd())));
        for (int i = 0; i < 32; ++i)
          b.qs[i] = static_cast<std::int8_t>(std::lrintf(60.0f * rnd()));
      }
      void* d = nullptr;
      Require(hipMalloc(&d, h.size() * sizeof(Q8Blk)) == hipSuccess,
              "s31 dt make q8");
      Require(hipMemcpy(d, h.data(), h.size() * sizeof(Q8Blk),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 dt cp q8");
      return d;
    };
    void* w1 = make_q8(kM1, kK);
    void* w2 = make_q8(kM2, kK);
    void* w3 = make_q8(kM3, kK);
    std::vector<__half> h_xh(kMaxN * kK);
    for (std::size_t i = 0u; i < h_xh.size(); ++i)
      h_xh[i] = __float2half(
          0.03f * static_cast<float>(static_cast<int>((i * 17u) % 37u) - 18));
    __half* dx = nullptr;
    float *y1 = nullptr, *y2 = nullptr, *y3 = nullptr;
    float *r1 = nullptr, *r2 = nullptr, *r3 = nullptr;
    Require(hipMalloc(&dx, h_xh.size() * 2u) == hipSuccess, "s31 dt dx");
    Require(hipMalloc(&y1, kMaxN * kM1 * 4u) == hipSuccess, "s31 dt y1");
    Require(hipMalloc(&y2, kMaxN * kM2 * 4u) == hipSuccess, "s31 dt y2");
    Require(hipMalloc(&y3, kMaxN * kM3 * 4u) == hipSuccess, "s31 dt y3");
    Require(hipMalloc(&r1, kMaxN * kM1 * 4u) == hipSuccess, "s31 dt r1");
    Require(hipMalloc(&r2, kMaxN * kM2 * 4u) == hipSuccess, "s31 dt r2");
    Require(hipMalloc(&r3, kMaxN * kM3 * 4u) == hipSuccess, "s31 dt r3");
    Require(hipMemcpy(dx, h_xh.data(), h_xh.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 dt cp dx");
    const auto check_diff = [](const float* da, const float* db,
                               std::size_t count, float tol,
                               const char* what) {
      std::vector<float> ha(count), hb(count);
      Require(hipMemcpy(ha.data(), da, count * 4u, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      Require(hipMemcpy(hb.data(), db, count * 4u, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      for (std::size_t i = 0u; i < count; ++i) {
        Require(std::isfinite(ha[i]), what);
        Require(std::fabs(ha[i] - hb[i]) <= tol, what);
      }
    };
    for (std::uint32_t nt : {65u, 72u, 96u, 128u}) {
      Require(hy4_f16_dense_triple(8, w1, y1, kM1, w2, y2, kM2, w3, y3, kM3,
                                   dx, nt, kK, 1u, nullptr) == 0,
              "s31 dense triple");
      Require(hy4_f16_dense(8, w1, dx, r1, kM1, nt, kK, 1u, 1u, nullptr) == 0,
              "s31 dense r1");
      Require(hy4_f16_dense(8, w2, dx, r2, kM2, nt, kK, 1u, 1u, nullptr) == 0,
              "s31 dense r2");
      Require(hy4_f16_dense(8, w3, dx, r3, kM3, nt, kK, 1u, 1u, nullptr) == 0,
              "s31 dense r3");
      Require(hipDeviceSynchronize() == hipSuccess, "s31 dense sync");
      check_diff(y1, r1, nt * kM1, 1e-4f, "s31 dt parity m1");
      check_diff(y2, r2, nt * kM2, 1e-4f, "s31 dt parity m2");
      check_diff(y3, r3, nt * kM3, 1e-4f, "s31 dt parity m3");
    }
    (void)hipFree(r3);
    (void)hipFree(r2);
    (void)hipFree(r1);
    (void)hipFree(y3);
    (void)hipFree(y2);
    (void)hipFree(y1);
    (void)hipFree(dx);
    (void)hipFree(w3);
    (void)hipFree(w2);
    (void)hipFree(w1);
  }

  // 4. MoE prep + routed coalesced 16/32 at T = 72/96 (plus 12 for the 16-slot
  //    variant) with 512-expert bounds, local_ff=256, latent=512.
  {
    constexpr std::uint32_t kE = 512u, kUsed = 16u, kActive = 8u;
    constexpr std::uint32_t kLatent = 512u, kFf = 256u;
    auto fill_q4k = [](std::uint32_t rows, std::uint32_t cols,
                       std::uint32_t seed_base,
                       std::vector<std::uint8_t>* raw) {
      const std::uint32_t nb = cols / 256u;
      raw->resize(static_cast<std::size_t>(rows) * nb * 144u);
      for (std::uint32_t r = 0u; r < rows; ++r) {
        for (std::uint32_t b = 0u; b < nb; ++b) {
          const std::size_t off =
              (static_cast<std::size_t>(r) * nb + b) * 144u;
          const std::uint32_t s = seed_base + r * 131u + b * 17u;
          Q4KBlk blk{};
          blk.d = __float2half(0.008f * static_cast<float>(1u + (s % 3u)));
          blk.dmin = __float2half(0.004f * static_cast<float>(1u + (s % 2u)));
          for (int i = 0; i < 12; ++i)
            blk.scales[i] = static_cast<std::uint8_t>(
                ((s + static_cast<std::uint32_t>(i) * 5u) % 13u) + 1u);
          for (int i = 0; i < 128; ++i)
            blk.qs[i] = static_cast<std::uint8_t>(
                (s * 7u + static_cast<std::uint32_t>(i) * 19u) & 0xffu);
          std::memcpy(raw->data() + off, &blk, sizeof(blk));
        }
      }
    };
    std::vector<std::uint8_t> raw_g, raw_u, raw_d;
    fill_q4k(kActive * kFf, kLatent, 310u, &raw_g);
    fill_q4k(kActive * kFf, kLatent, 620u, &raw_u);
    fill_q4k(kActive * kLatent, kFf, 1240u, &raw_d);
    void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    Require(hipMalloc(&d_wg, raw_g.size()) == hipSuccess, "s31 moe wg");
    Require(hipMalloc(&d_wu, raw_u.size()) == hipSuccess, "s31 moe wu");
    Require(hipMalloc(&d_wd, raw_d.size()) == hipSuccess, "s31 moe wd");
    Require(hipMemcpy(d_wg, raw_g.data(), raw_g.size(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 moe cwg");
    Require(hipMemcpy(d_wu, raw_u.data(), raw_u.size(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 moe cwu");
    Require(hipMemcpy(d_wd, raw_d.data(), raw_d.size(),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s31 moe cwd");
    const std::uint64_t eb_gu =
        static_cast<std::uint64_t>(kLatent / 256u) * 144u * kFf;
    const std::uint64_t eb_dn =
        static_cast<std::uint64_t>(kFf / 256u) * 144u * kLatent;
    for (std::uint32_t T : {12u, 72u, 96u}) {
      const std::uint32_t slots = T * kUsed;
      const std::uint32_t tile_slots = T <= 16u ? 16u : 32u;
      std::vector<std::int32_t> h_ids(slots);
      for (std::uint32_t t = 0u; t < T; ++t)
        for (std::uint32_t u = 0u; u < kUsed; ++u)
          h_ids[t * kUsed + u] =
              static_cast<std::int32_t>((t * 3u + u) % kActive);
      std::vector<float> h_rw(slots);
      for (std::uint32_t i = 0u; i < slots; ++i)
        h_rw[i] = 0.05f + 0.01f * static_cast<float>(i % 7u);
      std::vector<float> h_xf(T * kLatent);
      std::vector<__half> h_xh(T * kLatent);
      for (std::uint32_t i = 0u; i < h_xf.size(); ++i) {
        h_xh[i] = __float2half(
            0.03f * static_cast<float>(static_cast<int>((i * 19u) % 31u) - 15));
        h_xf[i] = __half2float(h_xh[i]);
      }
      std::vector<std::int32_t> h_rows128(slots),
          h_bounds128(kActive + 1u), h_tiles128(kActive + slots);
      const std::uint32_t nt128 = hy4_f16_routed_plan(
          h_ids.data(), slots, kActive, h_rows128.data(),
          h_bounds128.data(), h_tiles128.data());
      const std::uint32_t max_rows_gpu = slots + kE * 16u;
      const std::uint32_t max_tiles_gpu =
          std::min(slots, kE + slots / tile_slots);
      std::int32_t *d_ids = nullptr, *d_rows128 = nullptr,
                   *d_bnd128 = nullptr, *d_t128 = nullptr,
                   *d_rows_gpu = nullptr, *d_bnd_gpu = nullptr,
                   *d_tiles_gpu = nullptr;
      float *d_xf = nullptr, *d_rw = nullptr, *d_dn_ref = nullptr,
            *d_dn_got = nullptr;
      __half *d_xh = nullptr, *d_mid_ref = nullptr, *d_mid_got = nullptr,
             *d_dn_hgot = nullptr;
      Require(hipMalloc(&d_ids, slots * 4u) == hipSuccess, "s31 moe ids");
      Require(hipMalloc(&d_rows128, slots * 4u) == hipSuccess,
              "s31 moe r128");
      Require(hipMalloc(&d_bnd128, (kActive + 1u) * 4u) == hipSuccess,
              "s31 moe b128");
      Require(hipMalloc(&d_t128, nt128 * 4u) == hipSuccess,
              "s31 moe t128");
      Require(hipMalloc(&d_rows_gpu, max_rows_gpu * 4u) == hipSuccess,
              "s31 moe rgpu");
      Require(hipMalloc(&d_bnd_gpu, (kE + 1u) * 4u) == hipSuccess,
              "s31 moe bgpu");
      Require(hipMalloc(&d_tiles_gpu, max_tiles_gpu * 4u) == hipSuccess,
              "s31 moe tgpu");
      Require(hipMalloc(&d_xf, h_xf.size() * 4u) == hipSuccess,
              "s31 moe xf");
      Require(hipMalloc(&d_xh, h_xh.size() * 2u) == hipSuccess,
              "s31 moe xh");
      Require(hipMalloc(&d_rw, slots * 4u) == hipSuccess, "s31 moe rw");
      Require(hipMalloc(&d_mid_ref, slots * kFf * 2u) == hipSuccess,
              "s31 moe mref");
      Require(hipMalloc(&d_mid_got, slots * kFf * 2u) == hipSuccess,
              "s31 moe mgot");
      Require(hipMalloc(&d_dn_ref, slots * kLatent * 4u) == hipSuccess,
              "s31 moe dref");
      Require(hipMalloc(&d_dn_got, slots * kLatent * 4u) == hipSuccess,
              "s31 moe dgot");
      Require(hipMalloc(&d_dn_hgot, slots * kLatent * 2u) == hipSuccess,
              "s31 moe dhgot");
      Require(hipMemcpy(d_ids, h_ids.data(), slots * 4u,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 moe cids");
      Require(hipMemcpy(d_rows128, h_rows128.data(), slots * 4u,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 moe cr128");
      Require(hipMemcpy(d_bnd128, h_bounds128.data(),
                        (kActive + 1u) * 4u, hipMemcpyHostToDevice) ==
                  hipSuccess,
              "s31 moe cb128");
      Require(hipMemcpy(d_t128, h_tiles128.data(), nt128 * 4u,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 moe ct128");
      Require(hipMemcpy(d_xf, h_xf.data(), h_xf.size() * 4u,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 moe cxf");
      Require(hipMemcpy(d_rw, h_rw.data(), slots * 4u,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s31 moe crw");
      Require(hy4_moe_prep_and_narrow_f16(d_ids, slots, kE, tile_slots,
                                          d_bnd_gpu, d_rows_gpu, d_tiles_gpu,
                                          max_tiles_gpu, d_xf, d_xh,
                                          T * kLatent, nullptr) == 0,
              "s31 moe prep");
      const auto step_fn = T <= 16u ? hy4_f16_routed_coalesced_16
                                    : hy4_f16_routed_coalesced_32;
      Require(hy4_f16_routed(12, d_wg, d_wu, eb_gu, d_xh, kUsed, d_rows128,
                             d_bnd128, d_t128, nt128, d_rw, 7.0f, d_mid_ref,
                             kFf, kLatent, nullptr) == 0,
              "s31 moe ref gu");
      Require(step_fn(12, d_wg, d_wu, eb_gu, d_xh, kUsed, d_rows_gpu,
                      d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, d_rw, 7.0f,
                      d_mid_got, kFf, kLatent, 1, nullptr) == 0,
              "s31 moe got gu");
      std::vector<__half> mid_ref(slots * kFf), mid_got(slots * kFf);
      Require(hipMemcpy(mid_ref.data(), d_mid_ref, mid_ref.size() * 2u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 moe dmref");
      Require(hipMemcpy(mid_got.data(), d_mid_got, mid_got.size() * 2u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 moe dmgot");
      for (std::size_t i = 0u; i < mid_ref.size(); ++i) {
        Require(std::isfinite(__half2float(mid_got[i])), "s31 moe gu finite");
        Require(std::memcmp(&mid_ref[i], &mid_got[i], sizeof(__half)) == 0,
                "s31 moe gu exact parity");
      }
      Require(hy4_f16_routed(12, d_wd, nullptr, eb_dn, d_mid_ref, 1u,
                             d_rows128, d_bnd128, d_t128, nt128, nullptr,
                             0.0f, d_dn_ref, kLatent, kFf, nullptr) == 0,
              "s31 moe ref dn");
      Require(step_fn(12, d_wd, nullptr, eb_dn, d_mid_got, 1u, d_rows_gpu,
                      d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, nullptr, 0.0f,
                      d_dn_got, kLatent, kFf, 0, nullptr) == 0,
              "s31 moe got dn f32");
      Require(step_fn(12, d_wd, nullptr, eb_dn, d_mid_got, 1u, d_rows_gpu,
                      d_bnd_gpu, d_tiles_gpu, max_tiles_gpu, nullptr, 0.0f,
                      d_dn_hgot, kLatent, kFf, 1, nullptr) == 0,
              "s31 moe got dn f16");
      std::vector<float> dn_ref(slots * kLatent), dn_got(slots * kLatent);
      std::vector<__half> dn_hgot(slots * kLatent);
      Require(hipMemcpy(dn_ref.data(), d_dn_ref, dn_ref.size() * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 moe dref");
      Require(hipMemcpy(dn_got.data(), d_dn_got, dn_got.size() * 4u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 moe dgot");
      Require(hipMemcpy(dn_hgot.data(), d_dn_hgot, dn_hgot.size() * 2u,
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s31 moe dhgot");
      for (std::size_t i = 0u; i < dn_ref.size(); ++i) {
        Require(std::isfinite(dn_got[i]), "s31 moe dn finite");
        Require(dn_got[i] == dn_ref[i], "s31 moe dn exact f32 parity");
        const __half want_h = __float2half(dn_ref[i]);
        Require(std::memcmp(&dn_hgot[i], &want_h, sizeof(__half)) == 0,
                "s31 moe dn exact f16 parity");
      }
      (void)hipFree(d_dn_hgot);
      (void)hipFree(d_dn_got);
      (void)hipFree(d_dn_ref);
      (void)hipFree(d_mid_got);
      (void)hipFree(d_mid_ref);
      (void)hipFree(d_rw);
      (void)hipFree(d_xh);
      (void)hipFree(d_xf);
      (void)hipFree(d_tiles_gpu);
      (void)hipFree(d_bnd_gpu);
      (void)hipFree(d_rows_gpu);
      (void)hipFree(d_t128);
      (void)hipFree(d_bnd128);
      (void)hipFree(d_rows128);
      (void)hipFree(d_ids);
    }
    (void)hipFree(d_wd);
    (void)hipFree(d_wu);
    (void)hipFree(d_wg);
  }
}

// ---------------------------------------------------------------------------
// Step 32: zero-spill MLA/SWA fast-path coverage.  Every case is checked
// Step32 ON vs OFF (HY4_NO_STEP32=1) and against an independent CPU reference
// on selected (token, head) pairs: 0 NaN, max_abs <= 1e-3, cos >= 0.99999.
// ---------------------------------------------------------------------------
struct Step32EnvReset {
  struct Entry {
    const char* name;
    bool had;
    std::string val;
  };
  explicit Step32EnvReset(std::initializer_list<const char*> names) {
    for (const char* n : names) {
      Entry e{n, false, {}};
      if (const char* v = std::getenv(n)) {
        e.had = true;
        e.val = v;
      }
      entries_.push_back(std::move(e));
    }
  }
  ~Step32EnvReset() {
    for (const Entry& e : entries_) {
      if (e.had) setenv(e.name, e.val.c_str(), 1);
      else unsetenv(e.name);
    }
  }
  void UnsetAll() {
    for (const Entry& e : entries_) unsetenv(e.name);
  }
  std::vector<Entry> entries_;
};

struct Step32Case {
  bool multi = false;
  std::uint32_t heads = 0;
  std::uint32_t n_tokens = 0;
  std::uint32_t ring = 0;
  std::uint32_t n_sessions = 1;
  std::int32_t lo = 0;
  std::int32_t q_pos0 = 0;
  std::uint32_t window = 0;
  std::uint32_t n_sel = 0;
  std::uint32_t max_keys_hint = 0;
  bool use_sel = false;
  bool per_token = false;
  std::vector<std::uint32_t> tok_state;
  std::vector<std::int32_t> q_pos;
  std::vector<std::uint32_t> cpu_tokens;
};

void Step32CheckSlice(const float* got, const float* ref, std::size_t count,
                      const char* tag, const char* phase,
                      std::uint32_t token) {
  double dot = 0.0, ng = 0.0, nr = 0.0;
  float max_abs = 0.0f;
  for (std::size_t i = 0; i < count; ++i) {
    const float a = got[i];
    const float b = ref[i];
    if (!std::isfinite(a) || !std::isfinite(b)) {
      std::fprintf(stderr, "%s %s token=%u non-finite at %zu\n", tag, phase,
                   token, i);
      throw std::runtime_error(tag);
    }
    max_abs = std::max(max_abs, std::fabs(a - b));
    dot += static_cast<double>(a) * static_cast<double>(b);
    ng += static_cast<double>(a) * static_cast<double>(a);
    nr += static_cast<double>(b) * static_cast<double>(b);
  }
  const double denom = std::sqrt(ng) * std::sqrt(nr);
  const double cos = denom > 0.0 ? dot / denom : 1.0;
  if (!(max_abs <= 1e-3f) || !(cos >= 0.99999)) {
    std::fprintf(stderr,
                 "%s %s token=%u max_abs=%.6g cos=%.9f\n", tag, phase,
                 token, static_cast<double>(max_abs), cos);
    throw std::runtime_error(tag);
  }
}

void Step32CpuRefTokenHead(const Step32Case& cs,
                           const std::vector<__half>& hq,
                           const std::vector<std::vector<__half>>& hkeys,
                           const std::vector<std::int32_t>& hsel,
                           const std::vector<float>& hsinks, float scale,
                           std::uint32_t t, std::uint32_t h, float* out512) {
  constexpr std::uint32_t kDk = 576u, kDv = 512u;
  const std::int32_t p =
      cs.multi ? cs.q_pos[t] : (cs.q_pos0 + static_cast<std::int32_t>(t));
  const std::uint32_t st = cs.multi ? cs.tok_state[t] : 0u;
  const std::vector<__half>& keys = hkeys[st];
  const std::int32_t lo_t =
      cs.window ? std::max(cs.lo, p - static_cast<std::int32_t>(cs.window) + 1)
                : cs.lo;
  const std::int32_t* sel_t = nullptr;
  if (cs.use_sel && p >= static_cast<std::int32_t>(cs.n_sel)) {
    sel_t = hsel.data() + static_cast<std::size_t>(t) * cs.n_sel;
  }
  std::vector<std::int32_t> kidx;
  if (sel_t != nullptr) {
    kidx.reserve(cs.n_sel);
    for (std::uint32_t j = 0; j < cs.n_sel; ++j) {
      const std::int32_t k = sel_t[j];
      if (k >= lo_t && k <= p) kidx.push_back(k);
    }
  } else if (p >= lo_t) {
    kidx.reserve(static_cast<std::size_t>(p - lo_t + 1));
    for (std::int32_t k = lo_t; k <= p; ++k) kidx.push_back(k);
  }
  const __half* qr = hq.data() +
      (static_cast<std::size_t>(t) * cs.heads + h) * kDk;
  double mmax = hsinks.empty() ? -1e300 : static_cast<double>(hsinks[h]);
  std::vector<double> scores(kidx.size(), 0.0);
  for (std::size_t i = 0; i < kidx.size(); ++i) {
    const __half* kr =
        keys.data() +
        static_cast<std::size_t>(
            static_cast<std::uint32_t>(kidx[i]) % cs.ring) * kDk;
    double dot = 0.0;
    for (std::uint32_t d = 0; d < kDk; ++d) {
      dot += static_cast<double>(__half2float(qr[d])) *
             static_cast<double>(__half2float(kr[d]));
    }
    scores[i] = dot * static_cast<double>(scale);
    if (scores[i] > mmax) mmax = scores[i];
  }
  double denom = 0.0;
  for (double s : scores) denom += std::exp(s - mmax);
  if (!hsinks.empty()) {
    denom += std::exp(static_cast<double>(hsinks[h]) - mmax);
  }
  if (!(denom > 0.0) || !std::isfinite(mmax)) {
    for (std::uint32_t v = 0; v < kDv; ++v) out512[v] = 0.0f;
    return;
  }
  std::vector<double> w(kidx.size());
  for (std::size_t i = 0; i < kidx.size(); ++i) {
    w[i] = std::exp(scores[i] - mmax) / denom;
  }
  for (std::uint32_t v = 0; v < kDv; ++v) {
    double acc = 0.0;
    for (std::size_t i = 0; i < kidx.size(); ++i) {
      const __half* kr =
          keys.data() +
          static_cast<std::size_t>(
              static_cast<std::uint32_t>(kidx[i]) % cs.ring) * kDk;
      acc += w[i] * static_cast<double>(__half2float(kr[v]));
    }
    out512[v] = static_cast<float>(acc);
  }
}

void Step32RunCase(const Step32Case& cs, const char* tag) {
  constexpr std::uint32_t kDk = 576u, kDv = 512u;
  const float scale = 1.0f / std::sqrt(256.0f);
  const std::uint32_t n_sessions = cs.multi ? cs.n_sessions : 1u;
  Require(cs.n_sessions >= 1u, "s32 n_sessions");

  std::vector<__half> qlut(1024), klut(1024);
  for (std::uint32_t i = 0; i < 1024u; ++i) {
    const float fi = static_cast<float>(i);
    qlut[i] = __float2half(0.40f * std::sin(0.093f * fi) +
                           0.20f * std::cos(0.047f * fi));
    klut[i] = __float2half(0.25f + 0.20f * std::sin(0.137f * fi) +
                           0.08f * std::cos(0.071f * fi));
  }
  auto fill_half = [](std::vector<__half>& v,
                      const std::vector<__half>& lut, std::uint32_t seed) {
    std::uint32_t x = seed != 0u ? seed : 1u;
    for (__half& e : v) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      e = lut[x & 1023u];
    }
  };

  std::vector<__half> hq(static_cast<std::size_t>(cs.n_tokens) * cs.heads *
                         kDk);
  fill_half(hq, qlut, 0x12345678u ^ cs.n_tokens ^ (cs.heads << 8u));
  std::vector<std::vector<__half>> hkeys(n_sessions);
  for (std::uint32_t s = 0; s < n_sessions; ++s) {
    hkeys[s].resize(static_cast<std::size_t>(cs.ring) * kDk);
    fill_half(hkeys[s], klut, 0xabc00000u + s * 0x9e3779b9u + cs.heads);
  }
  std::vector<std::int32_t> hsel;
  if (cs.use_sel) {
    hsel.resize(static_cast<std::size_t>(cs.n_tokens) * cs.n_sel);
    std::uint32_t x = 0x5eed0000u ^ cs.n_tokens;
    for (std::uint32_t t = 0; t < cs.n_tokens; ++t) {
      const std::int32_t p =
          cs.multi ? cs.q_pos[t] : (cs.q_pos0 + static_cast<std::int32_t>(t));
      const std::uint32_t span =
          p >= 0 ? static_cast<std::uint32_t>(p + 1) : 1u;
      for (std::uint32_t j = 0; j < cs.n_sel; ++j) {
        x = x * 1664525u + 1013904223u;
        std::int32_t v = static_cast<std::int32_t>((x >> 8) % span);
        if ((j % 13u) == 0u) v = -1;
        else if ((j % 17u) == 0u) v = p + 3;
        hsel[static_cast<std::size_t>(t) * cs.n_sel + j] = v;
      }
    }
  }
  std::vector<float> hsinks(cs.heads);
  for (std::uint32_t h = 0; h < cs.heads; ++h) {
    hsinks[h] = -0.35f + 0.02f * static_cast<float>(h);
  }

  const std::size_t out_n =
      static_cast<std::size_t>(cs.n_tokens) * cs.heads * kDv;
  __half* d_q = nullptr;
  float* d_sinks = nullptr;
  std::int32_t* d_sel = nullptr;
  std::uint32_t* d_ts = nullptr;
  std::int32_t* d_qp = nullptr;
  const void** d_kptrs = nullptr;
  std::vector<void*> d_keys(n_sessions, nullptr);
  float *d_on_f = nullptr, *d_off_f = nullptr;
  __half *d_on_h = nullptr, *d_off_h = nullptr;
  Require(hipMalloc(&d_q, hq.size() * sizeof(__half)) == hipSuccess, "s32 q");
  Require(hipMalloc(&d_sinks, cs.heads * sizeof(float)) == hipSuccess,
          "s32 sinks");
  Require(hipMalloc(&d_on_f, out_n * sizeof(float)) == hipSuccess,
          "s32 on_f");
  Require(hipMalloc(&d_off_f, out_n * sizeof(float)) == hipSuccess,
          "s32 off_f");
  Require(hipMalloc(&d_on_h, out_n * sizeof(__half)) == hipSuccess,
          "s32 on_h");
  Require(hipMalloc(&d_off_h, out_n * sizeof(__half)) == hipSuccess,
          "s32 off_h");
  Require(hipMemcpy(d_q, hq.data(), hq.size() * sizeof(__half),
                    hipMemcpyHostToDevice) == hipSuccess, "s32 cp q");
  Require(hipMemcpy(d_sinks, hsinks.data(), cs.heads * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess, "s32 cp sinks");
  for (std::uint32_t s = 0; s < n_sessions; ++s) {
    Require(hipMalloc(&d_keys[s], hkeys[s].size() * sizeof(__half)) ==
                hipSuccess,
            "s32 key");
    Require(hipMemcpy(d_keys[s], hkeys[s].data(),
                      hkeys[s].size() * sizeof(__half),
                      hipMemcpyHostToDevice) == hipSuccess, "s32 cp key");
  }
  if (cs.multi) {
    Require(hipMalloc(&d_kptrs, n_sessions * sizeof(void*)) == hipSuccess,
            "s32 kptrs");
    std::vector<const void*> h_kptrs(n_sessions);
    for (std::uint32_t s = 0; s < n_sessions; ++s) h_kptrs[s] = d_keys[s];
    Require(hipMemcpy(d_kptrs, h_kptrs.data(), n_sessions * sizeof(void*),
                      hipMemcpyHostToDevice) == hipSuccess, "s32 cp kptrs");
    Require(hipMalloc(&d_ts, cs.n_tokens * sizeof(std::uint32_t)) ==
                hipSuccess,
            "s32 ts");
    Require(hipMalloc(&d_qp, cs.n_tokens * sizeof(std::int32_t)) ==
                hipSuccess,
            "s32 qp");
    Require(hipMemcpy(d_ts, cs.tok_state.data(),
                      cs.n_tokens * sizeof(std::uint32_t),
                      hipMemcpyHostToDevice) == hipSuccess, "s32 cp ts");
    Require(hipMemcpy(d_qp, cs.q_pos.data(),
                      cs.n_tokens * sizeof(std::int32_t),
                      hipMemcpyHostToDevice) == hipSuccess, "s32 cp qp");
  }
  if (cs.use_sel) {
    Require(hipMalloc(&d_sel, hsel.size() * sizeof(std::int32_t)) ==
                hipSuccess,
            "s32 sel");
    Require(hipMemcpy(d_sel, hsel.data(), hsel.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice) == hipSuccess, "s32 cp sel");
  }

  auto launch = [&](bool step32_on, bool half, void* out) {
    if (step32_on) unsetenv("HY4_NO_STEP32");
    else setenv("HY4_NO_STEP32", "1", 1);
    const std::int32_t* selp = cs.use_sel ? d_sel : nullptr;
    const std::uint32_t nsel = cs.use_sel ? cs.n_sel : 0u;
    if (cs.multi) {
      const void* const* kptrs = reinterpret_cast<const void* const*>(d_kptrs);
      if (half) {
        Require(hy4_mla_prefill_f16_multi_out_half(
                    d_q, kptrs, d_ts, d_qp, cs.ring, cs.lo, cs.window, selp,
                    nsel, d_sinks, scale, out, cs.n_tokens, cs.heads, kDk,
                    kDv, cs.max_keys_hint) == 1, "s32 multi half");
      } else {
        Require(hy4_mla_prefill_f16_multi(
                    d_q, kptrs, d_ts, d_qp, cs.ring, cs.lo, cs.window, selp,
                    nsel, d_sinks, scale, static_cast<float*>(out),
                    cs.n_tokens, cs.heads, kDk, kDv, cs.max_keys_hint) == 1,
                "s32 multi f32");
      }
    } else {
      if (half) {
        Require(hy4_mla_prefill_f16_out_half(
                    d_q, d_keys[0], cs.ring, cs.lo, cs.q_pos0, cs.window,
                    selp, nsel, d_sinks, scale, out, cs.n_tokens, cs.heads,
                    kDk, kDv) == 1, "s32 single half");
      } else {
        Require(hy4_mla_prefill_f16(
                    d_q, d_keys[0], cs.ring, cs.lo, cs.q_pos0, cs.window,
                    selp, nsel, d_sinks, scale, static_cast<float*>(out),
                    cs.n_tokens, cs.heads, kDk, kDv) == 1, "s32 single f32");
      }
    }
    Require(hipDeviceSynchronize() == hipSuccess, "s32 sync");
  };

  launch(true, false, d_on_f);
  launch(false, false, d_off_f);
  launch(true, true, d_on_h);
  launch(false, true, d_off_h);

  std::vector<float> hon_f(out_n), hoff_f(out_n), hon_h(out_n), hoff_h(out_n);
  std::vector<__half> tmp_h(out_n);
  Require(hipMemcpy(hon_f.data(), d_on_f, out_n * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess, "s32 d2h on_f");
  Require(hipMemcpy(hoff_f.data(), d_off_f, out_n * sizeof(float),
                    hipMemcpyDeviceToHost) == hipSuccess, "s32 d2h off_f");
  Require(hipMemcpy(tmp_h.data(), d_on_h, out_n * sizeof(__half),
                    hipMemcpyDeviceToHost) == hipSuccess, "s32 d2h on_h");
  for (std::size_t i = 0; i < out_n; ++i) hon_h[i] = __half2float(tmp_h[i]);
  Require(hipMemcpy(tmp_h.data(), d_off_h, out_n * sizeof(__half),
                    hipMemcpyDeviceToHost) == hipSuccess, "s32 d2h off_h");
  for (std::size_t i = 0; i < out_n; ++i) hoff_h[i] = __half2float(tmp_h[i]);

  Step32CheckSlice(hon_f.data(), hoff_f.data(), out_n, tag, "fp32 on/off");
  Step32CheckSlice(hon_h.data(), hoff_h.data(), out_n, tag, "half on/off");
  if (cs.per_token) {
    const std::size_t per_tok = static_cast<std::size_t>(cs.heads) * kDv;
    for (std::uint32_t t = 0; t < cs.n_tokens; ++t) {
      const std::size_t off = static_cast<std::size_t>(t) * per_tok;
      Step32CheckSlice(hon_f.data() + off, hoff_f.data() + off, per_tok, tag,
                       "per-token fp32", t);
      Step32CheckSlice(hon_h.data() + off, hoff_h.data() + off, per_tok, tag,
                       "per-token half", t);
    }
  }

  std::vector<float> cpu_buf(kDv);
  const std::uint32_t cpu_heads[3] = {0u, cs.heads / 2u, cs.heads - 1u};
  for (std::uint32_t t : cs.cpu_tokens) {
    for (std::uint32_t h : cpu_heads) {
      Step32CpuRefTokenHead(cs, hq, hkeys, hsel, hsinks, scale, t, h,
                            cpu_buf.data());
      const std::size_t off =
          (static_cast<std::size_t>(t) * cs.heads + h) * kDv;
      Step32CheckSlice(hon_f.data() + off, cpu_buf.data(), kDv, tag,
                       "cpu fp32", t);
      Step32CheckSlice(hon_h.data() + off, cpu_buf.data(), kDv, tag,
                       "cpu half", t);
    }
  }

  (void)hipFree(d_off_h);
  (void)hipFree(d_on_h);
  (void)hipFree(d_off_f);
  (void)hipFree(d_on_f);
  for (void* p : d_keys) (void)hipFree(p);
  if (d_kptrs != nullptr) (void)hipFree(d_kptrs);
  if (d_sel != nullptr) (void)hipFree(d_sel);
  if (d_ts != nullptr) (void)hipFree(d_ts);
  if (d_qp != nullptr) (void)hipFree(d_qp);
  (void)hipFree(d_sinks);
  (void)hipFree(d_q);
}

void TestStep32MlaZeroSpillPaths() {
  Step32EnvReset env_guard({
      "HY4_NO_STEP32", "HY4_NO_STEP32_MLA_FAST", "HY4_STEP32_SWA_MULTI",
      "HY4_NO_STEP16", "HY4_NO_STEP16_MLA", "HY4_NO_STEP16_SWA",
      "HY4_NO_STEP13", "HY4_NO_STEP13_MLA", "HY4_NO_MLA_SPLIT8",
      "HY4_NO_STEP5B", "HY4_MLA_SPLITS", "HY4_NO_SWA_128",
      "HY4_NO_SWA_64", "HY4_NO_FLASH_SWA", "HY4_MLA_TILE",
      "HY4_NO_MLA_PF_SPLIT8", "HY4_NO_MLA_S16",
  });
  env_guard.UnsetAll();

  // 1. heads=16 single-stream pf=67: max_keys=420 (<512), max_keys=1024
  //    (>=512), and sparse n_sel=256; FP32 + out_half in every case.
  for (int variant = 0; variant < 3; ++variant) {
    Step32Case cs;
    cs.multi = false;
    cs.heads = 16u;
    cs.n_tokens = 67u;
    cs.ring = 1280u;
    cs.lo = 0;
    cs.window = variant == 0 ? 512u : 0u;
    cs.use_sel = variant == 2;
    if (variant == 0) {
      cs.q_pos0 = 353;  // last_p=419, max_keys=min(512,420)=420
      cs.cpu_tokens = {0u, 33u, 66u};
      Step32RunCase(cs, "s32 h16 T67 max_keys=420 dense");
    } else if (variant == 1) {
      cs.q_pos0 = 957;  // last_p=1023, max_keys=1024 >= 512
      cs.cpu_tokens = {0u, 33u, 66u};
      Step32RunCase(cs, "s32 h16 T67 max_keys=1024 dense");
    } else {
      cs.q_pos0 = 600;
      cs.n_sel = 256u;
      cs.cpu_tokens = {0u, 33u, 66u};
      Step32RunCase(cs, "s32 h16 T67 sparse n_sel=256");
    }
  }

  // 2. heads=16 multi-session T=84 (12 sessions x 7, mixed pos=120/1200),
  //    dense + sparse, FP32 + out_half.
  {
    Step32Case cs;
    cs.multi = true;
    cs.heads = 16u;
    cs.n_tokens = 84u;
    cs.ring = 1536u;
    cs.n_sessions = 12u;
    cs.lo = 0;
    cs.window = 0;
    cs.max_keys_hint = 2048u;
    cs.tok_state.resize(cs.n_tokens);
    cs.q_pos.resize(cs.n_tokens);
    for (std::uint32_t t = 0; t < cs.n_tokens; ++t) {
      const std::uint32_t st = t / 7u;
      cs.tok_state[t] = st;
      cs.q_pos[t] = ((st & 1u) == 0u ? 120 : 1200) +
                    static_cast<std::int32_t>(t % 7u);
    }
    cs.cpu_tokens = {0u, 6u, 7u, 42u, 83u};
    Step32RunCase(cs, "s32 h16 multi T84 dense");
    cs.use_sel = true;
    cs.n_sel = 256u;
    cs.max_keys_hint = 256u;
    Step32RunCase(cs, "s32 h16 multi T84 sparse n_sel=256");
  }

  // 3. heads=32 SWA window=512 single-stream T=67 and T=200.
  for (std::uint32_t nt : {67u, 200u}) {
    Step32Case cs;
    cs.multi = false;
    cs.heads = 32u;
    cs.n_tokens = nt;
    cs.ring = 1280u;
    cs.lo = 0;
    cs.q_pos0 = 700;
    cs.window = 512u;
    cs.cpu_tokens = {0u, nt / 2u, nt - 1u};
    Step32RunCase(cs, nt == 67u ? "s32 h32 T67 SWA w512"
                                : "s32 h32 T200 SWA w512");
  }

  // 4a. heads=32 SWA window=512 multi-session T=84 (12 x 7): hits use_b3
  //     MlaPrefillFastKernel<true>.
  {
    Step32Case cs;
    cs.multi = true;
    cs.heads = 32u;
    cs.n_tokens = 84u;
    cs.ring = 1536u;
    cs.n_sessions = 12u;
    cs.lo = 0;
    cs.window = 512u;
    cs.max_keys_hint = 512u;
    cs.tok_state.resize(cs.n_tokens);
    cs.q_pos.resize(cs.n_tokens);
    for (std::uint32_t t = 0; t < cs.n_tokens; ++t) {
      const std::uint32_t st = t / 7u;
      cs.tok_state[t] = st;
      cs.q_pos[t] = ((st & 1u) == 0u ? 120 : 1200) +
                    static_cast<std::int32_t>(t % 7u);
    }
    cs.cpu_tokens = {0u, 6u, 7u, 42u, 77u, 83u};
    Step32RunCase(cs, "s32 h32 multi T84 SWA w512");
  }

  // 4b. heads=32 SWA window=512 multi-session T=310: test both the default
  //     zero-spill MlaPrefillFastKernel path and the opt-in
  //     SwaPrefill64Kernel<*, true> path (HY4_STEP32_SWA_MULTI=1). 2 long
  //     sessions of non-16-aligned lengths 137 + 165 plus 8 scattered
  //     single-token decode riders. Verifies every token 0..309.
  {
    Step32Case cs;
    cs.multi = true;
    cs.heads = 32u;
    cs.n_tokens = 310u;
    cs.ring = 1536u;
    cs.n_sessions = 10u;
    cs.lo = 0;
    cs.window = 512u;
    cs.max_keys_hint = 512u;
    cs.per_token = true;
    cs.tok_state.resize(cs.n_tokens);
    cs.q_pos.resize(cs.n_tokens);
    for (std::uint32_t i = 0; i < 137u; ++i) {
      cs.tok_state[i] = 0u;
      cs.q_pos[i] = 400 + static_cast<std::int32_t>(i);
    }
    for (std::uint32_t i = 0; i < 165u; ++i) {
      cs.tok_state[137u + i] = 1u;
      cs.q_pos[137u + i] = 700 + static_cast<std::int32_t>(i);
    }
    const std::int32_t rider_pos[8] = {50, 1300, 600, 900, 120, 1400, 700, 1000};
    for (std::uint32_t r = 0; r < 8u; ++r) {
      cs.tok_state[302u + r] = 2u + r;
      cs.q_pos[302u + r] = rider_pos[r];
    }
    cs.cpu_tokens = {0u, 136u, 137u, 301u, 302u, 304u, 309u};
    Step32RunCase(cs, "s32 h32 multi T310 SWA w512 fast");
    setenv("HY4_STEP32_SWA_MULTI", "1", 1);
    Step32RunCase(cs, "s32 h32 multi T310 SWA w512 optin swa64");
    unsetenv("HY4_STEP32_SWA_MULTI");
  }
}

// ---------------------------------------------------------------------------
// Step 33: bit-exact parity of the zero-spill high-occupancy indexer exact
// score kernel (prune_exact_occ_kernel vs prune_exact_kernel) and router
// fallback top-k kernel (router_topk_lds_kernel vs router_topk_kernel).
// ---------------------------------------------------------------------------
struct Step33FileGuard {
  std::string path;
  explicit Step33FileGuard(const char* p) : path(p) { Clear(); }
  ~Step33FileGuard() { Clear(); }
  void Clear() const { (void)std::remove(path.c_str()); }
  void Set(bool on) const {
    if (!on) {
      Clear();
      return;
    }
    if (std::FILE* f = std::fopen(path.c_str(), "w")) std::fclose(f);
  }
};

void TestStep33ZeroSpillIndexerAndRouter() {
  Step32EnvReset env_guard({
      "HY4_NO_STEP33", "HY4_NO_STEP33_PRUNE_OCC",
      "HY4_NO_STEP33_ROUTER_LDS", "HY4_NO_INDEXER_PRUNE",
      "HY4_NO_STEP5B", "HY4_NO_IDX_WMMA", "HY4_NO_STEP7",
      "HY4_NO_STEP7_IDX", "HY4_NO_STEP13", "HY4_NO_STEP13_IDX",
      "HY4_NO_IDX_EXACT_QLDS", "HY4_NO_IDX_F16POOL",
      "HY4_NO_IDX_COMPACT_FB", "HY4_NO_STEP16", "HY4_NO_STEP16_IDX",
      "HY4_NO_INDEXER_TILED", "HY4_NO_INDEXER_ROWS",
  });
  env_guard.UnsetAll();
  // Force the candidate/exact path with the F32 pool rows so prune_exact_kernel
  // and prune_exact_occ_kernel score the same candidates.
  setenv("HY4_NO_IDX_EXACT_QLDS", "1", 1);
  setenv("HY4_NO_IDX_F16POOL", "1", 1);
  // Clear the per-run overflow/norms flags before each pruned call.
  setenv("HY4_NO_STEP16", "1", 1);

  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kWidth = 128u;
  constexpr std::uint32_t kMaxPools = 1024u;
  constexpr std::uint32_t kTopK = 1024u;
  constexpr std::uint32_t kKpool = 4u;
  constexpr std::uint32_t kCellStride = 2048u;
  constexpr std::uint32_t kCandidates = 4096u;
  const float wscale = 1.0f / std::sqrt(static_cast<float>(kHeads * kWidth));
  const std::uint32_t cand_counts[] = {
      0u, 1u, 3u, 4u, 5u, 8u, 31u, 32u, 33u, 63u, 64u, 65u, 257u, 513u,
  };
  constexpr std::size_t kCandCount =
      sizeof(cand_counts) / sizeof(cand_counts[0]);

  Step33FileGuard prune_occ("/tmp/hy4-no-step33-prune-occ");

  struct Capture {
    std::vector<float> exact;
    std::vector<std::int32_t> selected;
    std::vector<std::int32_t> cells;
    std::vector<std::uint32_t> counts;
  };

  auto check_exact_and_selection = [&](const Capture& a, const Capture& b,
                                       const char* tag) {
    Require(a.exact.size() == b.exact.size(), tag);
    Require(a.selected.size() == b.selected.size(), tag);
    Require(a.cells.size() == b.cells.size(), tag);
    Require(a.counts == b.counts, tag);
    Require(std::memcmp(a.exact.data(), b.exact.data(),
                        a.exact.size() * sizeof(float)) == 0,
            tag);
    Require(std::memcmp(a.selected.data(), b.selected.data(),
                        a.selected.size() * sizeof(std::int32_t)) == 0,
            tag);
    Require(std::memcmp(a.cells.data(), b.cells.data(),
                        a.cells.size() * sizeof(std::int32_t)) == 0,
            tag);
  };

  auto run_single = [&](std::uint32_t n_tokens, bool wmma_off,
                        const char* tag) {
    if (wmma_off) setenv("HY4_NO_IDX_WMMA", "1", 1);
    else unsetenv("HY4_NO_IDX_WMMA");
    const std::uint32_t pool_stride = 1536u;
    std::vector<float> h_iq(static_cast<std::size_t>(n_tokens) * kHeads *
                            kWidth);
    std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kHeads);
    std::vector<float> h_pool(static_cast<std::size_t>(pool_stride) * kWidth);
    std::vector<std::uint32_t> h_npool(n_tokens);
    for (std::size_t i = 0; i < h_iq.size(); ++i) {
      h_iq[i] = 0.5f * std::sin(0.017f * static_cast<float>((i % 4093) + 1));
    }
    for (std::size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = 0.6f * std::cos(0.11f * static_cast<float>((i % 97) + 1));
    }
    for (std::size_t i = 0; i < h_pool.size(); ++i) {
      h_pool[i] =
          0.2f * std::sin(0.031f * static_cast<float>((i % 2053) + 1));
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      h_npool[t] = cand_counts[t % kCandCount];
    }
    float *d_iq = nullptr, *d_w = nullptr, *d_pool = nullptr;
    float* d_scores = nullptr;
    std::uint32_t* d_npool = nullptr;
    std::int32_t *d_sel = nullptr, *d_cells = nullptr;
    Require(hipMalloc(&d_iq, h_iq.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_pool, h_pool.size() * sizeof(float)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_scores, static_cast<std::size_t>(n_tokens) *
                                     pool_stride * sizeof(float)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_npool, n_tokens * sizeof(std::uint32_t)) ==
                hipSuccess,
            tag);
    Require(hipMalloc(&d_sel, static_cast<std::size_t>(n_tokens) * kMaxPools *
                                  sizeof(std::int32_t)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_cells, static_cast<std::size_t>(n_tokens) *
                                    kCellStride * sizeof(std::int32_t)) ==
                hipSuccess,
            tag);
    Require(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_npool, h_npool.data(),
                      h_npool.size() * sizeof(std::uint32_t),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    auto capture = [&](Capture& out) {
      Require(hipMemset(d_sel, 0, static_cast<std::size_t>(n_tokens) *
                                      kMaxPools * sizeof(std::int32_t)) ==
                  hipSuccess,
              tag);
      Require(hipMemset(d_cells, 0, static_cast<std::size_t>(n_tokens) *
                                        kCellStride * sizeof(std::int32_t)) ==
                  hipSuccess,
              tag);
      Require(hy4_indexer_select_batch(
                  d_iq, d_w, d_pool, d_npool, n_tokens, pool_stride, kHeads,
                  kWidth, wscale, kMaxPools, kTopK, kKpool, 0u, kCellStride,
                  d_scores, d_sel, d_cells) == 1,
              tag);
      Require(hipDeviceSynchronize() == hipSuccess, tag);
      const std::int32_t* dcand = nullptr;
      const std::uint32_t* dcount = nullptr;
      const float* dexact = nullptr;
      std::uint32_t room = 0u;
      hy4_indexer_prune_debug(&dcand, &dcount, &dexact, &room);
      Require(room == kCandidates, tag);
      out.exact.resize(static_cast<std::size_t>(n_tokens) * room);
      out.selected.resize(static_cast<std::size_t>(n_tokens) * kMaxPools);
      out.cells.resize(static_cast<std::size_t>(n_tokens) * kCellStride);
      out.counts.resize(n_tokens);
      Require(hipMemcpy(out.exact.data(), dexact,
                        out.exact.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.selected.data(), d_sel,
                        out.selected.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.cells.data(), d_cells,
                        out.cells.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.counts.data(), dcount,
                        out.counts.size() * sizeof(std::uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      for (std::uint32_t t = 0; t < n_tokens; ++t) {
        Require(out.counts[t] == h_npool[t], tag);
      }
    };
    prune_occ.Clear();
    Capture on;
    capture(on);
    prune_occ.Set(true);
    Capture off;
    capture(off);
    prune_occ.Clear();
    check_exact_and_selection(on, off, tag);
    unsetenv("HY4_NO_IDX_WMMA");
    (void)hipFree(d_cells);
    (void)hipFree(d_sel);
    (void)hipFree(d_npool);
    (void)hipFree(d_scores);
    (void)hipFree(d_pool);
    (void)hipFree(d_w);
    (void)hipFree(d_iq);
  };

  auto run_multi = [&](std::uint32_t n_tokens, bool wmma_off,
                       const char* tag) {
    if (wmma_off) setenv("HY4_NO_IDX_WMMA", "1", 1);
    else unsetenv("HY4_NO_IDX_WMMA");
    constexpr std::uint32_t kRunPoolCount = 513u;
    constexpr std::uint32_t kMaxPoolCount = 8192u;
    constexpr std::uint32_t kPoolStride = 8192u;
    std::vector<float> h_iq(static_cast<std::size_t>(n_tokens) * kHeads *
                            kWidth);
    std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kHeads);
    std::vector<float> h_pool(static_cast<std::size_t>(kRunPoolCount) *
                              kWidth);
    for (std::size_t i = 0; i < h_iq.size(); ++i) {
      h_iq[i] = 0.5f * std::sin(0.017f * static_cast<float>((i % 4093) + 1));
    }
    for (std::size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = 0.6f * std::cos(0.11f * static_cast<float>((i % 97) + 1));
    }
    for (std::size_t i = 0; i < h_pool.size(); ++i) {
      h_pool[i] =
          0.2f * std::sin(0.031f * static_cast<float>((i % 2053) + 1));
    }
    float *d_iq = nullptr, *d_w = nullptr, *d_pool = nullptr;
    float* d_scores = nullptr;
    std::int32_t *d_sel = nullptr, *d_cells = nullptr;
    Hy4IdxMultiMeta* d_meta = nullptr;
    Require(hipMalloc(&d_iq, h_iq.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_pool, h_pool.size() * sizeof(float)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_scores, static_cast<std::size_t>(n_tokens) *
                                     kPoolStride * sizeof(float)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_sel, static_cast<std::size_t>(n_tokens) * kMaxPools *
                                  sizeof(std::int32_t)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_cells, static_cast<std::size_t>(n_tokens) *
                                    kCellStride * sizeof(std::int32_t)) ==
                hipSuccess,
            tag);
    Require(hipMalloc(&d_meta, sizeof(Hy4IdxMultiMeta)) == hipSuccess, tag);
    Require(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Hy4IdxMultiMeta h_meta{};
    h_meta.run_pools[0] = d_pool;
    h_meta.run_begin[0] = 0u;
    h_meta.run_end[0] = n_tokens;
    h_meta.run_pool_count[0] = kRunPoolCount;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      h_meta.tok_run[t] = 0u;
      h_meta.tok_pos[t] = (t + 1u) * kKpool - 1u;
      h_meta.tok_n_pool[t] = cand_counts[t % kCandCount];
    }
    Require(hipMemcpy(d_meta, &h_meta, sizeof(Hy4IdxMultiMeta),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    auto capture = [&](Capture& out) {
      Require(hipMemset(d_sel, 0, static_cast<std::size_t>(n_tokens) *
                                      kMaxPools * sizeof(std::int32_t)) ==
                  hipSuccess,
              tag);
      Require(hipMemset(d_cells, 0, static_cast<std::size_t>(n_tokens) *
                                        kCellStride * sizeof(std::int32_t)) ==
                  hipSuccess,
              tag);
      Require(hy4_indexer_select_batch_multi(
                  d_iq, d_w, d_meta, 1u, n_tokens, kMaxPoolCount, kPoolStride,
                  kHeads, kWidth, wscale, kMaxPools, kTopK, kKpool,
                  kCellStride, d_scores, d_sel, d_cells) == 1,
              tag);
      Require(hipDeviceSynchronize() == hipSuccess, tag);
      const std::int32_t* dcand = nullptr;
      const std::uint32_t* dcount = nullptr;
      const float* dexact = nullptr;
      std::uint32_t room = 0u;
      hy4_indexer_prune_debug(&dcand, &dcount, &dexact, &room);
      Require(room == kCandidates, tag);
      out.exact.resize(static_cast<std::size_t>(n_tokens) * room);
      out.selected.resize(static_cast<std::size_t>(n_tokens) * kMaxPools);
      out.cells.resize(static_cast<std::size_t>(n_tokens) * kCellStride);
      out.counts.resize(n_tokens);
      Require(hipMemcpy(out.exact.data(), dexact,
                        out.exact.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.selected.data(), d_sel,
                        out.selected.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.cells.data(), d_cells,
                        out.cells.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(out.counts.data(), dcount,
                        out.counts.size() * sizeof(std::uint32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      for (std::uint32_t t = 0; t < n_tokens; ++t) {
        Require(out.counts[t] == h_meta.tok_n_pool[t], tag);
      }
    };
    prune_occ.Clear();
    Capture on;
    capture(on);
    prune_occ.Set(true);
    Capture off;
    capture(off);
    prune_occ.Clear();
    check_exact_and_selection(on, off, tag);
    unsetenv("HY4_NO_IDX_WMMA");
    (void)hipFree(d_meta);
    (void)hipFree(d_cells);
    (void)hipFree(d_sel);
    (void)hipFree(d_scores);
    (void)hipFree(d_pool);
    (void)hipFree(d_w);
    (void)hipFree(d_iq);
  };

  // The single-session pruned exact path needs n_tokens >= 128 (non-thin and
  // min_tokens_cfg=128), so its false specialization runs at T=128/256 while
  // T=1..96 (including every group/split boundary) runs through the multi
  // session kernel's true specialization with n_splits=8, 4, and 1.
  run_single(128u, false, "s33 idx single T128");
  run_single(256u, false, "s33 idx single T256 n_splits1");
  run_single(128u, true, "s33 idx single T128 wmma_off n_splits1");
  for (std::uint32_t nt : {1u, 7u, 17u, 67u, 96u}) {
    const char* tag = nt == 1u    ? "s33 idx multi T1"
                      : nt == 7u  ? "s33 idx multi T7"
                      : nt == 17u ? "s33 idx multi T17"
                      : nt == 67u ? "s33 idx multi T67"
                                  : "s33 idx multi T96";
    run_multi(nt, false, tag);
  }
  run_multi(17u, true, "s33 idx multi T17 wmma_off n_splits1");
  run_multi(7u, true, "s33 idx multi T7 wmma_off n_splits1");

  // Router fallback path: n_experts=6400 makes shared_bytes=51,200 > 48 KiB,
  // dispatching router_topk_lds_kernel when Step 33 is on and
  // router_topk_kernel when the escape file is present.
  {
    constexpr std::uint32_t kExperts = 6400u;
    constexpr std::uint32_t kMaxTokens = 129u;
    constexpr float kScale = 2.5f;
    std::vector<float> h_logits(static_cast<std::size_t>(kMaxTokens) *
                                kExperts);
    std::vector<float> h_bias(kExperts);
    for (std::uint32_t e = 0; e < kExperts; ++e) {
      h_bias[e] = (e % 13u == 0u) ? 0.5f
                  : (e % 17u == 0u) ? -0.5f
                                    : 0.0f;
    }
    for (std::uint32_t t = 0; t < kMaxTokens; ++t) {
      for (std::uint32_t e = 0; e < kExperts; ++e) {
        float v;
        if (t % 4u == 0u) {
          // Exact duplicate logits (ties) across many experts.
          v = -4.0f + 0.5f * static_cast<float>(e % 5u);
        } else if (t % 4u == 1u) {
          v = -8.0f + 0.001f * static_cast<float>(e % 1000u);
        } else if (t % 4u == 2u) {
          // Mostly negative logits with isolated peaks.
          v = (e % 37u == 0u) ? 6.0f
                              : -2.5f - 0.01f * static_cast<float>(e % 11u);
        } else {
          v = 0.75f * std::sin(0.013f * static_cast<float>(
                                   (t * kExperts + e) % 4093u + 1u)) -
              3.0f;
        }
        h_logits[static_cast<std::size_t>(t) * kExperts + e] = v;
      }
    }
    float *d_logits = nullptr, *d_bias = nullptr;
    std::int32_t *d_ids_on = nullptr, *d_ids_off = nullptr;
    float *d_w_on = nullptr, *d_w_off = nullptr;
    Require(hipMalloc(&d_logits, h_logits.size() * sizeof(float)) ==
                hipSuccess,
            "s33 router logits");
    Require(hipMalloc(&d_bias, h_bias.size() * sizeof(float)) == hipSuccess,
            "s33 router bias");
    Require(hipMalloc(&d_ids_on,
                      static_cast<std::size_t>(kMaxTokens) * 32u *
                          sizeof(std::int32_t)) == hipSuccess,
            "s33 router ids on");
    Require(hipMalloc(&d_ids_off,
                      static_cast<std::size_t>(kMaxTokens) * 32u *
                          sizeof(std::int32_t)) == hipSuccess,
            "s33 router ids off");
    Require(hipMalloc(&d_w_on,
                      static_cast<std::size_t>(kMaxTokens) * 32u *
                          sizeof(float)) == hipSuccess,
            "s33 router w on");
    Require(hipMalloc(&d_w_off,
                      static_cast<std::size_t>(kMaxTokens) * 32u *
                          sizeof(float)) == hipSuccess,
            "s33 router w off");
    Require(hipMemcpy(d_logits, h_logits.data(),
                      h_logits.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s33 router cp logits");
    Require(hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s33 router cp bias");
    Step33FileGuard router_lds("/tmp/hy4-no-step33-router-lds");
    for (std::uint32_t nt : {1u, 17u, 65u, 129u}) {
      for (std::uint32_t k : {1u, 8u, 16u, 32u}) {
        for (int variant = 0; variant < 4; ++variant) {
          const bool use_bias = (variant & 1) != 0;
          const float scale = (variant & 2) != 0 ? kScale : 1.0f;
          const std::size_t count = static_cast<std::size_t>(nt) * k;
          std::vector<std::int32_t> ids_on(count), ids_off(count);
          std::vector<float> w_on(count), w_off(count);
          router_lds.Clear();
          Require(hy4_router_topk(d_logits, use_bias ? d_bias : nullptr, nt,
                                  kExperts, k, scale, d_ids_on, d_w_on) ==
                      1,
                  "s33 router lds");
          Require(hipDeviceSynchronize() == hipSuccess, "s33 router sync on");
          Require(hipMemcpy(ids_on.data(), d_ids_on,
                            count * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s33 router ids on d2h");
          Require(hipMemcpy(w_on.data(), d_w_on, count * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s33 router w on d2h");
          router_lds.Set(true);
          Require(hy4_router_topk(d_logits, use_bias ? d_bias : nullptr, nt,
                                  kExperts, k, scale, d_ids_off, d_w_off) ==
                      1,
                  "s33 router fallback");
          Require(hipDeviceSynchronize() == hipSuccess, "s33 router sync off");
          router_lds.Clear();
          Require(hipMemcpy(ids_off.data(), d_ids_off,
                            count * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s33 router ids off d2h");
          Require(hipMemcpy(w_off.data(), d_w_off, count * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s33 router w off d2h");
          Require(std::memcmp(ids_on.data(), ids_off.data(),
                              count * sizeof(std::int32_t)) == 0,
                  "s33 router ids 0-bit-diff");
          Require(std::memcmp(w_on.data(), w_off.data(),
                              count * sizeof(float)) == 0,
                  "s33 router weights 0-bit-diff");
          for (std::uint32_t i = 0; i < nt * k; ++i) {
            Require(ids_on[i] >= 0 &&
                        ids_on[i] < static_cast<std::int32_t>(kExperts),
                    "s33 router id range");
          }
        }
      }
    }
    (void)hipFree(d_w_off);
    (void)hipFree(d_w_on);
    (void)hipFree(d_ids_off);
    (void)hipFree(d_ids_on);
    (void)hipFree(d_bias);
    (void)hipFree(d_logits);
  }
}

void TestStep34Ops() {
  auto fill_values = [](std::size_t n, std::uint32_t seed) {
    std::vector<float> values(n);
    for (std::size_t i = 0; i < n; ++i) {
      seed = seed * 1664525u + 1013904223u;
      values[i] = static_cast<float>(seed >> 9) / 4194304.0f - 1.0f;
    }
    return values;
  };

  // -------------------------------------------------------------------------
  // 1. hy4_gather_rows_f32 / hy4_scatter_rows_f32
  // -------------------------------------------------------------------------
  {
    hipStream_t stream = nullptr;
    Require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) ==
                hipSuccess,
            "s34 stream create");
    auto sync_stream = [&](hipStream_t s) {
      if (s != nullptr) {
        Require(hipStreamSynchronize(s) == hipSuccess, "s34 stream sync");
      } else {
        Require(hipDeviceSynchronize() == hipSuccess, "s34 device sync");
      }
    };
    auto run_gather = [&](const char* tag, std::uint32_t cols,
                          std::uint32_t n_sel, std::uint32_t src_rows,
                          const std::vector<std::uint32_t>& sel,
                          std::uint32_t src_skip, std::uint32_t dst_skip,
                          hipStream_t launch_stream) {
      const std::size_t src_n =
          static_cast<std::size_t>(src_rows) * cols + src_skip;
      const std::size_t dst_n =
          static_cast<std::size_t>(n_sel) * cols + dst_skip;
      const auto src_host =
          fill_values(src_n, 0x1111u + cols + n_sel + src_skip);
      const auto dst_init =
          fill_values(dst_n, 0x2222u + cols + n_sel + dst_skip);
      const std::vector<std::uint32_t> sel_host = sel;
      float* d_src = nullptr;
      float* d_dst = nullptr;
      std::uint32_t* d_sel = nullptr;
      Require(hipMalloc(&d_src, src_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_dst, dst_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_sel, n_sel * sizeof(std::uint32_t)) == hipSuccess,
              tag);
      Require(hipMemcpy(d_src, src_host.data(), src_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_dst, dst_init.data(), dst_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_sel, sel_host.data(),
                        n_sel * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hy4_gather_rows_f32(d_src + src_skip, d_sel,
                                  d_dst + dst_skip, n_sel, cols,
                                  launch_stream) == 1,
              tag);
      sync_stream(launch_stream);
      std::vector<float> got(dst_n);
      Require(hipMemcpy(got.data(), d_dst, dst_n * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      std::vector<float> want = dst_init;
      for (std::uint32_t r = 0; r < n_sel; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
          want[dst_skip + static_cast<std::size_t>(r) * cols + c] =
              src_host[src_skip +
                       static_cast<std::size_t>(sel[r]) * cols + c];
        }
      }
      Require(std::memcmp(got.data(), want.data(),
                          dst_n * sizeof(float)) == 0,
              tag);
      (void)hipFree(d_sel);
      (void)hipFree(d_dst);
      (void)hipFree(d_src);
    };
    auto run_scatter = [&](const char* tag, std::uint32_t cols,
                           std::uint32_t n_sel,
                           const std::vector<std::uint32_t>& sel,
                           std::uint32_t dst_rows, std::uint32_t src_skip,
                           std::uint32_t dst_skip,
                           hipStream_t launch_stream) {
      const std::size_t src_n =
          static_cast<std::size_t>(n_sel) * cols + src_skip;
      const std::size_t dst_n =
          static_cast<std::size_t>(dst_rows) * cols + dst_skip;
      const auto src_init =
          fill_values(src_n, 0x3333u + cols + n_sel + src_skip);
      const auto dst_init =
          fill_values(dst_n, 0x4444u + cols + n_sel + dst_skip);
      const std::vector<std::uint32_t> sel_host = sel;
      float* d_src = nullptr;
      float* d_dst = nullptr;
      std::uint32_t* d_sel = nullptr;
      Require(hipMalloc(&d_src, src_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_dst, dst_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_sel, n_sel * sizeof(std::uint32_t)) == hipSuccess,
              tag);
      Require(hipMemcpy(d_src, src_init.data(), src_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_dst, dst_init.data(), dst_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_sel, sel_host.data(),
                        n_sel * sizeof(std::uint32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hy4_scatter_rows_f32(d_src + src_skip, d_sel,
                                   d_dst + dst_skip, n_sel, cols,
                                   launch_stream) == 1,
              tag);
      sync_stream(launch_stream);
      std::vector<float> got(dst_n);
      Require(hipMemcpy(got.data(), d_dst, dst_n * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      std::vector<float> want = dst_init;
      for (std::uint32_t r = 0; r < n_sel; ++r) {
        for (std::uint32_t c = 0; c < cols; ++c) {
          want[dst_skip +
               static_cast<std::size_t>(sel[r]) * cols + c] =
              src_init[src_skip +
                       static_cast<std::size_t>(r) * cols + c];
        }
      }
      Require(std::memcmp(got.data(), want.data(),
                          dst_n * sizeof(float)) == 0,
              tag);
      (void)hipFree(d_sel);
      (void)hipFree(d_dst);
      (void)hipFree(d_src);
    };

    run_gather("s34 gather aligned 3072", 3072u, 5u, 8u,
               {7u, 0u, 4u, 2u, 6u}, 0u, 0u, stream);
    run_gather("s34 gather unaligned 317", 317u, 3u, 5u, {4u, 1u, 3u}, 0u,
               0u, nullptr);
    run_gather("s34 gather misaligned ptr", 3072u, 2u, 4u, {3u, 1u}, 1u, 1u,
               nullptr);
    run_scatter("s34 scatter aligned 3072", 3072u, 5u,
                {7u, 0u, 4u, 2u, 6u}, 8u, 0u, 0u, stream);
    run_scatter("s34 scatter unaligned 317", 317u, 3u, {4u, 1u, 3u}, 5u,
                0u, 0u, nullptr);
    run_scatter("s34 scatter misaligned ptr", 3072u, 2u, {3u, 1u}, 4u, 1u,
                1u, nullptr);

    Require(hy4_gather_rows_f32(nullptr, nullptr, nullptr, 0u, 3072u,
                                nullptr) == 1,
            "s34 gather zero rows");
    Require(hy4_gather_rows_f32(nullptr, nullptr, nullptr, 1u, 0u,
                                nullptr) == 1,
            "s34 gather zero cols");
    Require(hy4_gather_rows_f32(nullptr, nullptr, nullptr, 1u, 3072u,
                                nullptr) == 0,
            "s34 gather null args");
    Require(hy4_scatter_rows_f32(nullptr, nullptr, nullptr, 0u, 3072u,
                                 nullptr) == 1,
            "s34 scatter zero rows");
    Require(hy4_scatter_rows_f32(nullptr, nullptr, nullptr, 1u, 0u,
                                 nullptr) == 1,
            "s34 scatter zero cols");
    Require(hy4_scatter_rows_f32(nullptr, nullptr, nullptr, 1u, 3072u,
                                 nullptr) == 0,
            "s34 scatter null args");
    (void)hipStreamDestroy(stream);
  }

  // -------------------------------------------------------------------------
  // 2. hy4_stitch_tp2_vocab_f32
  // -------------------------------------------------------------------------
  {
    auto run_stitch = [&](const char* tag, std::uint32_t half_vocab,
                          std::uint32_t rows, std::uint32_t rank,
                          bool scattered) {
      const std::uint32_t dst_rows = scattered ? rows + 3u : rows;
      const std::size_t half_n =
          static_cast<std::size_t>(rows) * half_vocab;
      const std::size_t full_n =
          static_cast<std::size_t>(dst_rows) * 2u * half_vocab;
      const auto local_host =
          fill_values(half_n, 0x5111u + half_vocab + rows + rank);
      const auto peer_host =
          fill_values(half_n, 0x5222u + half_vocab + rows + rank);
      const auto dst_init =
          fill_values(full_n, 0x5333u + half_vocab + rows + rank);
      std::vector<std::uint32_t> sel_host;
      if (scattered) {
        sel_host.resize(rows);
        for (std::uint32_t r = 0; r < rows; ++r)
          sel_host[r] = dst_rows - 1u - r;
      }
      float* d_local = nullptr;
      float* d_peer = nullptr;
      float* d_dst = nullptr;
      std::uint32_t* d_sel = nullptr;
      Require(hipMalloc(&d_local, half_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_peer, half_n * sizeof(float)) == hipSuccess, tag);
      Require(hipMalloc(&d_dst, full_n * sizeof(float)) == hipSuccess, tag);
      if (scattered) {
        Require(hipMalloc(&d_sel, rows * sizeof(std::uint32_t)) == hipSuccess,
                tag);
        Require(hipMemcpy(d_sel, sel_host.data(),
                          rows * sizeof(std::uint32_t),
                          hipMemcpyHostToDevice) == hipSuccess,
                tag);
      }
      Require(hipMemcpy(d_local, local_host.data(), half_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_peer, peer_host.data(), half_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hipMemcpy(d_dst, dst_init.data(), full_n * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              tag);
      Require(hy4_stitch_tp2_vocab_f32(d_local, d_peer,
                                       scattered ? d_sel : nullptr, d_dst,
                                       rows, half_vocab, rank, nullptr) == 1,
              tag);
      Require(hipDeviceSynchronize() == hipSuccess, tag);
      std::vector<float> got(full_n);
      Require(hipMemcpy(got.data(), d_dst, full_n * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      std::vector<float> want = dst_init;
      for (std::uint32_t r = 0; r < rows; ++r) {
        const std::uint32_t out_row = scattered ? sel_host[r] : r;
        const std::size_t out_base =
            static_cast<std::size_t>(out_row) * 2u * half_vocab;
        const std::size_t in_base = static_cast<std::size_t>(r) * half_vocab;
        for (std::uint32_t c = 0; c < half_vocab; ++c) {
          if (rank == 0u) {
            want[out_base + c] = local_host[in_base + c];
            want[out_base + half_vocab + c] = peer_host[in_base + c];
          } else {
            want[out_base + c] = peer_host[in_base + c];
            want[out_base + half_vocab + c] = local_host[in_base + c];
          }
        }
      }
      Require(std::memcmp(got.data(), want.data(),
                          full_n * sizeof(float)) == 0,
              tag);
      (void)hipFree(d_sel);
      (void)hipFree(d_dst);
      (void)hipFree(d_peer);
      (void)hipFree(d_local);
    };

    for (const std::uint32_t half_vocab : {60416u, 1027u}) {
      for (const std::uint32_t rank : {0u, 1u}) {
        for (const std::uint32_t rows : {1u, 4u, 9u}) {
          run_stitch("s34 stitch contiguous", half_vocab, rows, rank, false);
          run_stitch("s34 stitch scattered", half_vocab, rows, rank, true);
        }
      }
    }
    Require(hy4_stitch_tp2_vocab_f32(nullptr, nullptr, nullptr, nullptr, 0u,
                                     4u, 0u, nullptr) == 1,
            "s34 stitch zero rows");
    Require(hy4_stitch_tp2_vocab_f32(nullptr, nullptr, nullptr, nullptr, 1u,
                                     0u, 0u, nullptr) == 1,
            "s34 stitch zero half_vocab");
    Require(hy4_stitch_tp2_vocab_f32(nullptr, nullptr, nullptr, nullptr, 1u,
                                     4u, 2u, nullptr) == 0,
            "s34 stitch bad rank");
    Require(hy4_stitch_tp2_vocab_f32(nullptr, nullptr, nullptr, nullptr, 1u,
                                     4u, 0u, nullptr) == 0,
            "s34 stitch null args");
  }

  // -------------------------------------------------------------------------
  // 3. hy4_indexer_commit_tree[_batch] post-image rope_delta
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kWidth = 128u;
    constexpr std::uint32_t kKpool = 4u;
    constexpr std::uint32_t kRot = 64u;
    constexpr std::uint32_t kRingRows = 64u;
    constexpr std::uint32_t kMaxCount = 5u;
    constexpr std::uint32_t kMaxPools = 2u;
    constexpr float kEps = 1e-6f;
    const std::vector<float> theta = {10000.0f, 5000.0f};
    constexpr std::uint32_t kSourceRows = 16u;
    const std::vector<std::uint32_t> accepted = {3u, 0u, 4u, 1u, 2u};

    std::vector<std::vector<float>> src_iv_host(kLayers),
        src_ig_host(kLayers), ape_host(kLayers), norm_host(kLayers);
    std::vector<float*> src_iv_dev(kLayers), src_ig_dev(kLayers),
        ape_dev(kLayers), norm_dev(kLayers);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
      src_iv_host[l] =
          fill_values(std::size_t(kSourceRows) * kWidth, 0x6100u + l * 97u);
      src_ig_host[l] =
          fill_values(std::size_t(kSourceRows) * kWidth, 0x6200u + l * 97u);
      for (auto& v : src_ig_host[l]) v *= 0.5f;
      ape_host[l] =
          fill_values(std::size_t(kKpool) * kWidth, 0x6300u + l * 97u);
      for (auto& v : ape_host[l]) v *= 0.1f;
      norm_host[l] = fill_values(kWidth, 0x6400u + l * 97u);
      for (auto& v : norm_host[l]) v = 0.75f + 0.25f * v;
      Require(hipMalloc(&src_iv_dev[l],
                        src_iv_host[l].size() * sizeof(float)) == hipSuccess,
              "s34 alloc src iv");
      Require(hipMalloc(&src_ig_dev[l],
                        src_ig_host[l].size() * sizeof(float)) == hipSuccess,
              "s34 alloc src ig");
      Require(hipMalloc(&ape_dev[l],
                        ape_host[l].size() * sizeof(float)) == hipSuccess,
              "s34 alloc ape");
      Require(hipMalloc(&norm_dev[l],
                        norm_host[l].size() * sizeof(float)) == hipSuccess,
              "s34 alloc norm");
      Require(hipMemcpy(src_iv_dev[l], src_iv_host[l].data(),
                        src_iv_host[l].size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s34 cp src iv");
      Require(hipMemcpy(src_ig_dev[l], src_ig_host[l].data(),
                        src_ig_host[l].size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s34 cp src ig");
      Require(hipMemcpy(ape_dev[l], ape_host[l].data(),
                        ape_host[l].size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s34 cp ape");
      Require(hipMemcpy(norm_dev[l], norm_host[l].data(),
                        norm_host[l].size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s34 cp norm");
    }

    auto check_commit_outputs =
        [&](const char* tag, const std::vector<float*>& dst_iv_l,
            const std::vector<float*>& dst_ig_l,
            const std::vector<float*>& pool_out_l,
            const std::vector<void*>& pool_f16_l,
            const std::vector<float*>& pool_norm_l,
            std::uint32_t first_group_start, std::int32_t delta,
            std::uint32_t new_pools) {
          for (std::uint32_t p = 0; p < new_pools; ++p) {
            const std::uint32_t group_start =
                first_group_start + p * kKpool;
            const std::uint32_t r0 = group_start % kRingRows;
            const std::int64_t shifted64 =
                static_cast<std::int64_t>(group_start) + delta;
            const std::uint32_t shifted =
                shifted64 > 0 ? static_cast<std::uint32_t>(shifted64) : 0u;

            std::vector<float*> d_serial(kLayers, nullptr);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              Require(hipMalloc(&d_serial[l], kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 serial alloc");
              Require(hy4_indexer_pool(
                          dst_iv_l[l] +
                              static_cast<std::size_t>(r0) * kWidth,
                          dst_ig_l[l] +
                              static_cast<std::size_t>(r0) * kWidth,
                          ape_dev[l], norm_dev[l], d_serial[l], shifted,
                          kKpool, kWidth, kRot, theta[l], kEps) == 1,
                      tag);
            }
            Require(hipDeviceSynchronize() == hipSuccess, tag);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              std::vector<float> got(kWidth), want(kWidth);
              Require(hipMemcpy(
                          got.data(),
                          pool_out_l[l] +
                              static_cast<std::size_t>(p) * kWidth,
                          kWidth * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(hipMemcpy(want.data(), d_serial[l],
                                kWidth * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(std::memcmp(got.data(), want.data(),
                                  kWidth * sizeof(float)) == 0,
                      tag);
            }

            std::vector<float*> ref_src_iv(kLayers, nullptr),
                ref_src_ig(kLayers, nullptr), ref_dst_iv(kLayers, nullptr),
                ref_dst_ig(kLayers, nullptr), ref_pool(kLayers, nullptr),
                ref_pn(kLayers, nullptr);
            std::vector<void*> ref_p16(kLayers, nullptr);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              Require(hipMalloc(&ref_src_iv[l],
                                kKpool * kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 ref src iv");
              Require(hipMalloc(&ref_src_ig[l],
                                kKpool * kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 ref src ig");
              Require(hipMalloc(&ref_dst_iv[l],
                                kRingRows * kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 ref dst iv");
              Require(hipMalloc(&ref_dst_ig[l],
                                kRingRows * kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 ref dst ig");
              Require(hipMalloc(&ref_pool[l], kWidth * sizeof(float)) ==
                          hipSuccess,
                      "s34 ref pool");
              Require(hipMalloc(&ref_p16[l], kWidth * sizeof(__half)) ==
                          hipSuccess,
                      "s34 ref p16");
              Require(hipMalloc(&ref_pn[l], sizeof(float)) == hipSuccess,
                      "s34 ref pn");
              Require(hipMemcpy(
                          ref_src_iv[l],
                          dst_iv_l[l] +
                              static_cast<std::size_t>(r0) * kWidth,
                          kKpool * kWidth * sizeof(float),
                          hipMemcpyDeviceToDevice) == hipSuccess,
                      "s34 ref cp iv");
              Require(hipMemcpy(
                          ref_src_ig[l],
                          dst_ig_l[l] +
                              static_cast<std::size_t>(r0) * kWidth,
                          kKpool * kWidth * sizeof(float),
                          hipMemcpyDeviceToDevice) == hipSuccess,
                      "s34 ref cp ig");
            }
            Hy4IdxTreeCommitMeta ref_meta{};
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              ref_meta.src_iv[l] = ref_src_iv[l];
              ref_meta.src_ig[l] = ref_src_ig[l];
              ref_meta.ape[l] = ape_dev[l];
              ref_meta.norm_weight[l] = norm_dev[l];
              ref_meta.dst_iv[l] = ref_dst_iv[l];
              ref_meta.dst_ig[l] = ref_dst_ig[l];
              ref_meta.pool_out[l] = ref_pool[l];
              ref_meta.pool_f16_out[l] = ref_p16[l];
              ref_meta.pool_norm_out[l] = ref_pn[l];
              ref_meta.theta_base[l] = theta[l];
            }
            for (std::uint32_t d = 0; d < kKpool; ++d)
              ref_meta.accepted_nodes[d] = d;
            ref_meta.rope_delta = 0;
            Require(hy4_indexer_commit_tree(
                        &ref_meta, kLayers, kKpool,
                        shifted % kRingRows, shifted, 1u, kKpool, kWidth,
                        kRot, kEps, kRingRows) == 1,
                    tag);
            Require(hipDeviceSynchronize() == hipSuccess, tag);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
              std::vector<float> got(kWidth), want(kWidth);
              Require(hipMemcpy(
                          got.data(),
                          pool_out_l[l] +
                              static_cast<std::size_t>(p) * kWidth,
                          kWidth * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(hipMemcpy(want.data(), ref_pool[l],
                                kWidth * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(std::memcmp(got.data(), want.data(),
                                  kWidth * sizeof(float)) == 0,
                      tag);
              std::vector<std::uint16_t> got16(kWidth), want16(kWidth);
              Require(hipMemcpy(
                          got16.data(),
                          static_cast<const __half*>(pool_f16_l[l]) +
                              static_cast<std::size_t>(p) * kWidth,
                          kWidth * sizeof(std::uint16_t),
                          hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(hipMemcpy(
                          want16.data(), static_cast<const __half*>(ref_p16[l]),
                          kWidth * sizeof(std::uint16_t),
                          hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(std::memcmp(got16.data(), want16.data(),
                                  kWidth * sizeof(std::uint16_t)) == 0,
                      tag);
              float gotn = 0.0f, wantn = 0.0f;
              Require(hipMemcpy(&gotn, pool_norm_l[l] + p,
                                sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(hipMemcpy(&wantn, ref_pn[l], sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess,
                      tag);
              Require(std::memcmp(&gotn, &wantn, sizeof(float)) == 0,
                      tag);
              (void)hipFree(ref_pn[l]);
              (void)hipFree(ref_p16[l]);
              (void)hipFree(ref_pool[l]);
              (void)hipFree(ref_dst_ig[l]);
              (void)hipFree(ref_dst_iv[l]);
              (void)hipFree(ref_src_ig[l]);
              (void)hipFree(ref_src_iv[l]);
            }
            for (std::uint32_t l = 0; l < kLayers; ++l)
              (void)hipFree(d_serial[l]);
          }
        };

    // 3a. Single-session hy4_indexer_commit_tree.
    {
      constexpr std::uint32_t kCount = 5u;
      constexpr std::uint32_t kStart = 60u;
      constexpr std::uint32_t kFirstGroup = 2556u;
      constexpr std::uint32_t kNewPools = 2u;
      const std::size_t dst_n =
          static_cast<std::size_t>(kRingRows) * kWidth;
      std::vector<std::vector<float>> base_iv_host(kLayers),
          base_ig_host(kLayers);
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        base_iv_host[l] = fill_values(dst_n, 0x6500u + l * 131u);
        base_ig_host[l] = fill_values(dst_n, 0x6600u + l * 131u);
      }
      for (const std::int32_t delta : {-1020, 0, 512}) {
        std::vector<float*> d_dst_iv(kLayers, nullptr),
            d_dst_ig(kLayers, nullptr), d_pool(kLayers, nullptr),
            d_pn(kLayers, nullptr);
        std::vector<void*> d_p16(kLayers, nullptr);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          Require(hipMalloc(&d_dst_iv[l], dst_n * sizeof(float)) ==
                      hipSuccess,
                  "s34 single dst iv");
          Require(hipMalloc(&d_dst_ig[l], dst_n * sizeof(float)) ==
                      hipSuccess,
                  "s34 single dst ig");
          Require(hipMalloc(&d_pool[l],
                            kNewPools * kWidth * sizeof(float)) ==
                      hipSuccess,
                  "s34 single pool");
          Require(hipMalloc(&d_p16[l],
                            kNewPools * kWidth * sizeof(__half)) ==
                      hipSuccess,
                  "s34 single p16");
          Require(hipMalloc(&d_pn[l], kNewPools * sizeof(float)) ==
                      hipSuccess,
                  "s34 single pn");
          Require(hipMemcpy(d_dst_iv[l], base_iv_host[l].data(),
                            dst_n * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s34 single cp iv");
          Require(hipMemcpy(d_dst_ig[l], base_ig_host[l].data(),
                            dst_n * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s34 single cp ig");
        }
        Hy4IdxTreeCommitMeta meta{};
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          meta.src_iv[l] = src_iv_dev[l];
          meta.src_ig[l] = src_ig_dev[l];
          meta.ape[l] = ape_dev[l];
          meta.norm_weight[l] = norm_dev[l];
          meta.dst_iv[l] = d_dst_iv[l];
          meta.dst_ig[l] = d_dst_ig[l];
          meta.pool_out[l] = d_pool[l];
          meta.pool_f16_out[l] = d_p16[l];
          meta.pool_norm_out[l] = d_pn[l];
          meta.theta_base[l] = theta[l];
        }
        for (std::uint32_t d = 0; d < kCount; ++d)
          meta.accepted_nodes[d] = accepted[d];
        meta.rope_delta = delta;
        Require(hy4_indexer_commit_tree(
                    &meta, kLayers, kCount, kStart, kFirstGroup, kNewPools,
                    kKpool, kWidth, kRot, kEps, kRingRows) == 1,
                "s34 single commit");
        Require(hipDeviceSynchronize() == hipSuccess, "s34 single sync");
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          std::vector<float> want_iv = base_iv_host[l];
          std::vector<float> want_ig = base_ig_host[l];
          for (std::uint32_t d = 0; d < kCount; ++d) {
            const std::uint32_t row = (kStart + d) % kRingRows;
            std::memcpy(
                want_iv.data() + std::size_t(row) * kWidth,
                src_iv_host[l].data() +
                    std::size_t(accepted[d]) * kWidth,
                kWidth * sizeof(float));
            std::memcpy(
                want_ig.data() + std::size_t(row) * kWidth,
                src_ig_host[l].data() +
                    std::size_t(accepted[d]) * kWidth,
                kWidth * sizeof(float));
          }
          std::vector<float> got_iv(dst_n), got_ig(dst_n);
          Require(hipMemcpy(got_iv.data(), d_dst_iv[l],
                            dst_n * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s34 single d2h iv");
          Require(hipMemcpy(got_ig.data(), d_dst_ig[l],
                            dst_n * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s34 single d2h ig");
          Require(std::memcmp(got_iv.data(), want_iv.data(),
                              dst_n * sizeof(float)) == 0,
                  "s34 single store iv 0-bit-diff");
          Require(std::memcmp(got_ig.data(), want_ig.data(),
                              dst_n * sizeof(float)) == 0,
                  "s34 single store ig 0-bit-diff");
        }
        check_commit_outputs("s34 single pool parity", d_dst_iv, d_dst_ig,
                             d_pool, d_p16, d_pn, kFirstGroup, delta,
                             kNewPools);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          (void)hipFree(d_pn[l]);
          (void)hipFree(d_p16[l]);
          (void)hipFree(d_pool[l]);
          (void)hipFree(d_dst_ig[l]);
          (void)hipFree(d_dst_iv[l]);
        }
      }
    }

    // 3b. Batched hy4_indexer_commit_tree_batch, including clamping a
    // negative shifted start to zero.
    {
      constexpr std::uint32_t kBatchSess = 4u;
      const std::int32_t deltas[kBatchSess] = {-1020, 0, 512, -1020};
      const std::uint32_t fgs[kBatchSess] = {2556u, 2564u, 2548u, 100u};
      const std::uint32_t starts[kBatchSess] = {60u, 4u, 52u, 62u};
      const std::uint32_t counts[kBatchSess] = {5u, 3u, 4u, 4u};
      const std::uint32_t newpools[kBatchSess] = {2u, 1u, 2u, 1u};
      const std::size_t dst_n =
          static_cast<std::size_t>(kRingRows) * kWidth;

      std::vector<std::vector<float*>> dst_iv(kBatchSess,
                                              std::vector<float*>(kLayers));
      std::vector<std::vector<float*>> dst_ig(kBatchSess,
                                              std::vector<float*>(kLayers));
      std::vector<std::vector<float*>> pool_out(
          kBatchSess, std::vector<float*>(kLayers));
      std::vector<std::vector<void*>> pool_f16(
          kBatchSess, std::vector<void*>(kLayers));
      std::vector<std::vector<float*>> pool_norm(
          kBatchSess, std::vector<float*>(kLayers));
      std::vector<std::vector<std::vector<float>>> base_iv_host(
          kBatchSess,
          std::vector<std::vector<float>>(kLayers));
      std::vector<std::vector<std::vector<float>>> base_ig_host(
          kBatchSess,
          std::vector<std::vector<float>>(kLayers));
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          base_iv_host[s][l] =
              fill_values(dst_n, 0x6700u + s * 199u + l * 37u);
          base_ig_host[s][l] =
              fill_values(dst_n, 0x6800u + s * 199u + l * 37u);
          Require(hipMalloc(&dst_iv[s][l], dst_n * sizeof(float)) ==
                      hipSuccess,
                  "s34 batch dst iv");
          Require(hipMalloc(&dst_ig[s][l], dst_n * sizeof(float)) ==
                      hipSuccess,
                  "s34 batch dst ig");
          Require(hipMalloc(&pool_out[s][l],
                            newpools[s] * kWidth * sizeof(float)) ==
                      hipSuccess,
                  "s34 batch pool");
          Require(hipMalloc(&pool_f16[s][l],
                            newpools[s] * kWidth * sizeof(__half)) ==
                      hipSuccess,
                  "s34 batch p16");
          Require(hipMalloc(&pool_norm[s][l],
                            newpools[s] * sizeof(float)) == hipSuccess,
                  "s34 batch pn");
          Require(hipMemcpy(dst_iv[s][l], base_iv_host[s][l].data(),
                            dst_n * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s34 batch cp iv");
          Require(hipMemcpy(dst_ig[s][l], base_ig_host[s][l].data(),
                            dst_n * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s34 batch cp ig");
        }
      }
      Hy4IdxTreeCommitBatchMeta bm{};
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          bm.src_iv[s][l] = src_iv_dev[l];
          bm.src_ig[s][l] = src_ig_dev[l];
          bm.dst_iv[s][l] = dst_iv[s][l];
          bm.dst_ig[s][l] = dst_ig[s][l];
          bm.pool_out[s][l] = pool_out[s][l];
          bm.pool_f16_out[s][l] = pool_f16[s][l];
          bm.pool_norm_out[s][l] = pool_norm[s][l];
        }
        bm.start_pos[s] = starts[s];
        bm.first_group_start[s] = fgs[s];
        bm.count[s] = counts[s];
        bm.new_pools[s] = newpools[s];
        bm.rope_delta[s] = deltas[s];
        for (std::uint32_t d = 0; d < 16u; ++d)
          bm.accepted_nodes[s][d] =
              d < counts[s] ? accepted[d] : 0u;
      }
      for (std::uint32_t l = 0; l < kLayers; ++l) {
        bm.ape[l] = ape_dev[l];
        bm.norm_weight[l] = norm_dev[l];
        bm.theta_base[l] = theta[l];
      }
      Require(hy4_indexer_commit_tree_batch(
                  &bm, kBatchSess, kLayers, kMaxCount, kMaxPools, kKpool,
                  kWidth, kRot, kEps, kRingRows) == 1,
              "s34 batch commit");
      Require(hipDeviceSynchronize() == hipSuccess, "s34 batch sync");
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          std::vector<float> want_iv = base_iv_host[s][l];
          std::vector<float> want_ig = base_ig_host[s][l];
          for (std::uint32_t d = 0; d < counts[s]; ++d) {
            const std::uint32_t row = (starts[s] + d) % kRingRows;
            std::memcpy(
                want_iv.data() + std::size_t(row) * kWidth,
                src_iv_host[l].data() +
                    std::size_t(accepted[d]) * kWidth,
                kWidth * sizeof(float));
            std::memcpy(
                want_ig.data() + std::size_t(row) * kWidth,
                src_ig_host[l].data() +
                    std::size_t(accepted[d]) * kWidth,
                kWidth * sizeof(float));
          }
          std::vector<float> got_iv(dst_n), got_ig(dst_n);
          Require(hipMemcpy(got_iv.data(), dst_iv[s][l],
                            dst_n * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s34 batch d2h iv");
          Require(hipMemcpy(got_ig.data(), dst_ig[s][l],
                            dst_n * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s34 batch d2h ig");
          Require(std::memcmp(got_iv.data(), want_iv.data(),
                              dst_n * sizeof(float)) == 0,
                  "s34 batch store iv 0-bit-diff");
          Require(std::memcmp(got_ig.data(), want_ig.data(),
                              dst_n * sizeof(float)) == 0,
                  "s34 batch store ig 0-bit-diff");
        }
        std::vector<float*> s_iv(kLayers), s_ig(kLayers), s_pool(kLayers),
            s_pn(kLayers);
        std::vector<void*> s_p16(kLayers);
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          s_iv[l] = dst_iv[s][l];
          s_ig[l] = dst_ig[s][l];
          s_pool[l] = pool_out[s][l];
          s_p16[l] = pool_f16[s][l];
          s_pn[l] = pool_norm[s][l];
        }
        check_commit_outputs("s34 batch pool parity", s_iv, s_ig, s_pool,
                             s_p16, s_pn, fgs[s], deltas[s], newpools[s]);
      }
      for (std::uint32_t s = 0; s < kBatchSess; ++s) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
          (void)hipFree(pool_norm[s][l]);
          (void)hipFree(pool_f16[s][l]);
          (void)hipFree(pool_out[s][l]);
          (void)hipFree(dst_ig[s][l]);
          (void)hipFree(dst_iv[s][l]);
        }
      }
    }

    for (std::uint32_t l = 0; l < kLayers; ++l) {
      (void)hipFree(norm_dev[l]);
      (void)hipFree(ape_dev[l]);
      (void)hipFree(src_ig_dev[l]);
      (void)hipFree(src_iv_dev[l]);
    }
  }
}

void TestStep36DflyGraphCaptureParity() {
  constexpr std::uint32_t kNa = 3u;
  constexpr std::uint32_t kHidden = 256u;
  constexpr std::uint32_t kVocab = 64u;
  constexpr std::uint32_t kRows = 512u;
  constexpr std::uint32_t kBlock = 8u;
  constexpr std::uint32_t kKvWidth = 576u;
  constexpr std::uint32_t kVWidth = 512u;
  constexpr std::uint32_t kRot = 64u;
  constexpr std::uint32_t kRmsRows = 2u * kNa;
  constexpr std::uint32_t kResRows = kNa;
  constexpr float kTheta = 10000.0f;
  constexpr float kEps = 1e-6f;

  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  static_assert(sizeof(Q8Blk) == 34u, "Q8Blk layout");

  std::uint32_t seed = 0x36a10f00u;
  auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return static_cast<float>(static_cast<std::int32_t>(seed >> 8)) /
           8388608.0f;
  };

  const std::size_t dfly_x_n =
      static_cast<std::size_t>(kNa) * kBlock * kHidden;
  const std::size_t emb_table_n =
      static_cast<std::size_t>(kVocab) * kHidden;
  const std::size_t q8_rows_b = (kHidden / 32u) * sizeof(Q8Blk);
  const std::size_t q8_bytes = static_cast<std::size_t>(kRows) * q8_rows_b;
  const std::size_t q4k_bytes =
      static_cast<std::size_t>(kRows) * (kHidden / 256u) * 144u;

  std::vector<float> h_emb_table(emb_table_n);
  for (float& v : h_emb_table) v = 0.3f * rnd();
  std::vector<Q8Blk> h_q8(static_cast<std::size_t>(kRows) * (kHidden / 32u));
  for (std::size_t i = 0; i < h_q8.size(); ++i) {
    h_q8[i].d = __float2half(0.02f + 0.03f * std::fabs(rnd()));
    for (int b = 0; b < 32; ++b) {
      const int q = static_cast<int>(std::lrint(55.0f * rnd()));
      h_q8[i].qs[b] = static_cast<std::int8_t>(
          std::max(-120, std::min(120, q)));
    }
  }

  std::vector<float> h_enorm(kHidden), h_hnorm(kHidden), h_rms_w(kHidden);
  std::vector<float> h_kv_norm(kVWidth), h_gate_w(kHidden);
  std::vector<float> h_post_norm(kHidden), h_next_norm(kHidden);
  for (std::uint32_t i = 0; i < kHidden; ++i) {
    h_enorm[i] = 0.8f + 0.2f * std::fabs(rnd());
    h_hnorm[i] = 0.9f + 0.2f * std::fabs(rnd());
    h_rms_w[i] = 0.7f + 0.3f * std::fabs(rnd());
    h_gate_w[i] = 0.5f * rnd();
    h_post_norm[i] = 0.8f + 0.2f * std::fabs(rnd());
    h_next_norm[i] = 0.8f + 0.2f * std::fabs(rnd());
  }
  for (std::uint32_t i = 0; i < kVWidth; ++i) {
    h_kv_norm[i] = 0.8f + 0.2f * std::fabs(rnd());
  }

  float* d_emb_table = nullptr;
  void* d_q8 = nullptr;
  void* d_q4k = nullptr;
  float *d_enorm = nullptr, *d_hnorm = nullptr, *d_rms_w = nullptr;
  float *d_kv_norm = nullptr, *d_gate_w = nullptr;
  float *d_post_norm = nullptr, *d_next_norm = nullptr;
  Require(hipMalloc(&d_emb_table, emb_table_n * sizeof(float)) == hipSuccess,
          "s36 emb table");
  Require(hipMalloc(&d_q8, q8_bytes) == hipSuccess, "s36 q8");
  Require(hipMalloc(&d_q4k, q4k_bytes) == hipSuccess, "s36 q4k");
  Require(hipMalloc(&d_enorm, kHidden * sizeof(float)) == hipSuccess,
          "s36 enorm");
  Require(hipMalloc(&d_hnorm, kHidden * sizeof(float)) == hipSuccess,
          "s36 hnorm");
  Require(hipMalloc(&d_rms_w, kHidden * sizeof(float)) == hipSuccess,
          "s36 rms w");
  Require(hipMalloc(&d_kv_norm, kVWidth * sizeof(float)) == hipSuccess,
          "s36 kv norm");
  Require(hipMalloc(&d_gate_w, kHidden * sizeof(float)) == hipSuccess,
          "s36 gate w");
  Require(hipMalloc(&d_post_norm, kHidden * sizeof(float)) == hipSuccess,
          "s36 post norm");
  Require(hipMalloc(&d_next_norm, kHidden * sizeof(float)) == hipSuccess,
          "s36 next norm");
  Require(hipMemcpy(d_emb_table, h_emb_table.data(),
                    emb_table_n * sizeof(float), hipMemcpyHostToDevice) ==
              hipSuccess,
          "s36 cp emb table");
  Require(hipMemcpy(d_q8, h_q8.data(), q8_bytes, hipMemcpyHostToDevice) ==
              hipSuccess,
          "s36 cp q8");
  Require(hipMemcpy(d_enorm, h_enorm.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp enorm");
  Require(hipMemcpy(d_hnorm, h_hnorm.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp hnorm");
  Require(hipMemcpy(d_rms_w, h_rms_w.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp rms w");
  Require(hipMemcpy(d_kv_norm, h_kv_norm.data(), kVWidth * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp kv norm");
  Require(hipMemcpy(d_gate_w, h_gate_w.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp gate w");
  Require(hipMemcpy(d_post_norm, h_post_norm.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp post norm");
  Require(hipMemcpy(d_next_norm, h_next_norm.data(), kHidden * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp next norm");
  Require(hy4_q8_0_to_q4_k(d_q8, d_q4k, kRows, kHidden, nullptr) == 1,
          "s36 convert q4k");

  int32_t *d_tokens = nullptr, *d_prev_tokens = nullptr;
  uint32_t* d_rope_pos = nullptr;
  float *d_dfly_x = nullptr, *d_dfly_f = nullptr, *d_spec_h = nullptr;
  float *d_fuse_cat = nullptr, *d_emb_out = nullptr;
  float *d_norm_f32 = nullptr, *d_norm2_f32 = nullptr;
  void* d_norm_f16 = nullptr;
  float* d_kv = nullptr;
  void* d_bkv_f16 = nullptr;
  float *d_res_x = nullptr, *d_res_y = nullptr;
  void* d_res_peer = nullptr;
  float* d_res_norm_f32 = nullptr;
  void* d_res_norm_f16 = nullptr;
  float *d_hs = nullptr, *d_slot_cat = nullptr;
  int32_t *d_i1 = nullptr, *d_i2 = nullptr, *d_top4_i = nullptr;
  float *d_v1 = nullptr, *d_v2 = nullptr, *d_top4_v = nullptr;
  float *d_tp2 = nullptr, *d_tp4 = nullptr;
  float** d_spec_ptrs = nullptr;

  Require(hipMalloc(&d_tokens, kNa * sizeof(int32_t)) == hipSuccess,
          "s36 d tokens");
  Require(hipMalloc(&d_prev_tokens, kNa * sizeof(int32_t)) == hipSuccess,
          "s36 d prev tokens");
  Require(hipMalloc(&d_rope_pos, kNa * sizeof(uint32_t)) == hipSuccess,
          "s36 d rope pos");
  Require(hipMalloc(&d_dfly_x, dfly_x_n * sizeof(float)) == hipSuccess,
          "s36 d dfly_x");
  Require(hipMalloc(&d_dfly_f, kNa * kHidden * sizeof(float)) == hipSuccess,
          "s36 d dfly_f");
  Require(hipMalloc(&d_spec_h, kNa * kHidden * sizeof(float)) == hipSuccess,
          "s36 d spec_h");
  Require(hipMalloc(&d_fuse_cat,
                    kNa * 2u * kHidden * sizeof(float)) == hipSuccess,
          "s36 d fuse_cat");
  Require(hipMalloc(&d_emb_out, kNa * kHidden * sizeof(float)) == hipSuccess,
          "s36 d emb_out");
  Require(hipMalloc(&d_norm_f32, kRmsRows * kHidden * sizeof(float)) ==
              hipSuccess,
          "s36 d norm_f32");
  Require(hipMalloc(&d_norm2_f32, kRmsRows * kHidden * sizeof(float)) ==
              hipSuccess,
          "s36 d norm2_f32");
  Require(hipMalloc(&d_norm_f16,
                    kRmsRows * kHidden * sizeof(__half)) == hipSuccess,
          "s36 d norm_f16");
  Require(hipMalloc(&d_kv, kNa * kKvWidth * sizeof(float)) == hipSuccess,
          "s36 d kv");
  Require(hipMalloc(&d_bkv_f16,
                    kNa * kKvWidth * sizeof(__half)) == hipSuccess,
          "s36 d bkv_f16");
  Require(hipMalloc(&d_res_x, kResRows * kHidden * sizeof(float)) ==
              hipSuccess,
          "s36 d res_x");
  Require(hipMalloc(&d_res_y, kResRows * kHidden * sizeof(float)) ==
              hipSuccess,
          "s36 d res_y");
  Require(hipMalloc(&d_res_peer,
                    kResRows * kHidden * sizeof(__half)) == hipSuccess,
          "s36 d res_peer");
  Require(hipMalloc(&d_res_norm_f32,
                    kResRows * kHidden * sizeof(float)) == hipSuccess,
          "s36 d res_norm_f32");
  Require(hipMalloc(&d_res_norm_f16,
                    kResRows * kHidden * sizeof(__half)) == hipSuccess,
          "s36 d res_norm_f16");
  Require(hipMalloc(&d_hs, kNa * kHidden * sizeof(float)) == hipSuccess,
          "s36 d hs");
  Require(hipMalloc(&d_slot_cat,
                    kNa * 2u * kHidden * sizeof(float)) == hipSuccess,
          "s36 d slot_cat");
  Require(hipMalloc(&d_i1, kNa * sizeof(int32_t)) == hipSuccess,
          "s36 d i1");
  Require(hipMalloc(&d_i2, kNa * sizeof(int32_t)) == hipSuccess,
          "s36 d i2");
  Require(hipMalloc(&d_v1, kNa * sizeof(float)) == hipSuccess,
          "s36 d v1");
  Require(hipMalloc(&d_v2, kNa * sizeof(float)) == hipSuccess,
          "s36 d v2");
  Require(hipMalloc(&d_top4_i, 4u * kNa * sizeof(int32_t)) == hipSuccess,
          "s36 d top4_i");
  Require(hipMalloc(&d_top4_v, 4u * kNa * sizeof(float)) == hipSuccess,
          "s36 d top4_v");
  Require(hipMalloc(&d_tp2, 8u * kNa * sizeof(float)) == hipSuccess,
          "s36 d tp2");
  Require(hipMalloc(&d_tp4, 16u * kNa * sizeof(float)) == hipSuccess,
          "s36 d tp4");
  Require(hipMalloc(&d_spec_ptrs, kNa * sizeof(float*)) == hipSuccess,
          "s36 d spec_ptrs");

  int32_t* h_tokens = nullptr;
  int32_t* h_prev_tokens = nullptr;
  uint32_t* h_rope_pos = nullptr;
  float *h_dfly_x = nullptr, *h_dfly_f = nullptr, *h_spec_h = nullptr;
  float* h_kv = nullptr;
  float *h_res_x = nullptr, *h_res_y = nullptr;
  __half* h_res_peer = nullptr;
  void* h_stage = nullptr;
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_tokens),
                        kNa * sizeof(int32_t), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h tokens");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_prev_tokens),
                        kNa * sizeof(int32_t), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h prev tokens");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_rope_pos),
                        kNa * sizeof(uint32_t), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h rope_pos");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_dfly_x),
                        dfly_x_n * sizeof(float), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h dfly_x");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_dfly_f),
                        kNa * kHidden * sizeof(float), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h dfly_f");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_spec_h),
                        kNa * kHidden * sizeof(float), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h spec_h");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_kv),
                        kNa * kKvWidth * sizeof(float), hipHostMallocDefault) ==
              hipSuccess,
          "s36 h kv");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_res_x),
                        kResRows * kHidden * sizeof(float),
                        hipHostMallocDefault) == hipSuccess,
          "s36 h res_x");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_res_y),
                        kResRows * kHidden * sizeof(float),
                        hipHostMallocDefault) == hipSuccess,
          "s36 h res_y");
  Require(hipHostMalloc(reinterpret_cast<void**>(&h_res_peer),
                        kResRows * kHidden * sizeof(__half),
                        hipHostMallocDefault) == hipSuccess,
          "s36 h res_peer");
  Require(hipHostMalloc(&h_stage, dfly_x_n * sizeof(float),
                        hipHostMallocDefault) == hipSuccess,
          "s36 h stage");

  const float* h_ptrs[kNa];
  for (std::uint32_t s = 0; s < kNa; ++s) h_ptrs[s] = d_spec_h + s * kHidden;
  Require(hipMemcpy(d_spec_ptrs, h_ptrs, sizeof(h_ptrs),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s36 cp spec ptrs");

  auto fill_inputs = [&](std::uint32_t iter) {
    for (std::uint32_t j = 0; j < kNa; ++j) {
      h_tokens[j] =
          static_cast<std::int32_t>((iter * 7u + j * 11u + 1u) % kVocab);
      h_prev_tokens[j] =
          static_cast<std::int32_t>((iter * 5u + j * 13u + 23u) % kVocab);
      h_rope_pos[j] = iter * 37u + j * 5u;
    }
    for (std::size_t i = 0; i < dfly_x_n; ++i) h_dfly_x[i] = 0.4f * rnd();
    for (std::size_t i = 0; i < kNa * kHidden; ++i) {
      h_dfly_f[i] = 0.35f * rnd();
      h_spec_h[i] = 0.5f * rnd();
    }
    for (std::size_t i = 0; i < kNa * kKvWidth; ++i) h_kv[i] = 0.3f * rnd();
    for (std::size_t i = 0; i < kResRows * kHidden; ++i) {
      h_res_x[i] = 0.45f * rnd();
      h_res_y[i] = 0.25f * rnd();
      h_res_peer[i] = __float2half(0.2f * rnd());
    }
  };

  auto enqueue_chain = [&](hipStream_t stream) {
    Require(hipMemcpyAsync(d_tokens, h_tokens, kNa * sizeof(int32_t),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d tokens");
    Require(hipMemcpyAsync(d_prev_tokens, h_prev_tokens,
                           kNa * sizeof(int32_t), hipMemcpyHostToDevice,
                           stream) == hipSuccess,
            "s36 h2d prev_tokens");
    Require(hipMemcpyAsync(d_rope_pos, h_rope_pos, kNa * sizeof(uint32_t),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d rope_pos");
    Require(hipMemcpyAsync(d_dfly_x, h_dfly_x, dfly_x_n * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d dfly_x");
    Require(hipMemcpyAsync(d_dfly_f, h_dfly_f,
                           kNa * kHidden * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d dfly_f");
    Require(hipMemcpyAsync(d_spec_h, h_spec_h,
                           kNa * kHidden * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d spec_h");
    Require(hipMemcpyAsync(d_kv, h_kv, kNa * kKvWidth * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d kv");
    Require(hipMemcpyAsync(d_res_x, h_res_x,
                           kResRows * kHidden * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d res_x");
    Require(hipMemcpyAsync(d_res_y, h_res_y,
                           kResRows * kHidden * sizeof(float),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d res_y");
    Require(hipMemcpyAsync(d_res_peer, h_res_peer,
                           kResRows * kHidden * sizeof(__half),
                           hipMemcpyHostToDevice, stream) == hipSuccess,
            "s36 h2d res_peer");

    Require(hy4_embedding_batch(d_emb_table, 0u, d_tokens, kNa, kVocab,
                                kHidden, 1u, d_emb_out, stream) == 1,
            "s36 embedding_batch");
    Require(hy4_dfly_fuse_prep_batch(
                d_dfly_x, d_spec_ptrs, nullptr, d_enorm, d_hnorm, d_fuse_cat,
                kNa, kBlock, kHidden, kEps, stream) == 1,
            "s36 fuse_prep_batch");
    Require(hy4_dfly_fuse_gate_batch(d_dfly_x, d_dfly_f, d_gate_w, kNa,
                                     kBlock, kHidden, stream) == 1,
            "s36 fuse_gate_batch");
    Require(hy4_rms_norm(d_fuse_cat, d_rms_w, d_norm_f32, kRmsRows, kHidden,
                         kEps, stream) == 1,
            "s36 rms_norm");
    Require(hy4_rms_norm_f16(d_norm_f32, d_rms_w, d_norm2_f32, d_norm_f16,
                             kRmsRows, kHidden, kEps, stream) == 1,
            "s36 rms_norm_f16");
    Require(hy4_dfly_kv_store_f16(d_kv, d_kv_norm, d_rope_pos, d_bkv_f16,
                                  kNa, kKvWidth, kVWidth, kRot, kTheta, kEps,
                                  stream) == 1,
            "s36 dfly_kv_store_f16");
    Require(hy4_dfly_residual_norm_f16(
                d_res_x, d_res_y, d_res_peer, 1, d_post_norm, d_next_norm,
                d_res_norm_f32, d_res_norm_f16, kResRows, kHidden, kEps,
                stream) == 1,
            "s36 dfly_residual_norm_f16");
    Require(hy4_dfly_slot_prep_batch(
                d_dfly_x, d_emb_table, 0u, kVocab, d_hnorm, d_enorm,
                d_prev_tokens, nullptr, kNa, kBlock, 0u, kHidden, kEps, d_hs,
                d_slot_cat, stream) == 1,
            "s36 dfly_slot_prep_batch");
    Require(hy4_head_top2(12, d_q4k, d_hs, kRows, kNa, kHidden, d_i1, d_v1,
                          d_i2, d_v2, d_tp2, 0u, stream) == 0,
            "s36 head_top2");
    Require(hy4_head_top4(12, d_q4k, d_hs, kRows, kNa, kHidden, d_top4_i,
                          d_top4_v, d_tp4, 0u, stream) == 0,
            "s36 head_top4");
  };

  struct OutBuf {
    void* dev;
    std::size_t bytes;
    const char* name;
  };
  const OutBuf outs[] = {
      {d_emb_out, kNa * kHidden * sizeof(float), "emb_out"},
      {d_fuse_cat, kNa * 2u * kHidden * sizeof(float), "fuse_cat"},
      {d_dfly_x, dfly_x_n * sizeof(float), "dfly_x"},
      {d_norm_f32, kRmsRows * kHidden * sizeof(float), "norm_f32"},
      {d_norm2_f32, kRmsRows * kHidden * sizeof(float), "norm2_f32"},
      {d_norm_f16, kRmsRows * kHidden * sizeof(__half), "norm_f16"},
      {d_bkv_f16, kNa * kKvWidth * sizeof(__half), "bkv_f16"},
      {d_res_x, kResRows * kHidden * sizeof(float), "res_x"},
      {d_res_norm_f32, kResRows * kHidden * sizeof(float), "res_norm_f32"},
      {d_res_norm_f16, kResRows * kHidden * sizeof(__half), "res_norm_f16"},
      {d_hs, kNa * kHidden * sizeof(float), "hs_out"},
      {d_slot_cat, kNa * 2u * kHidden * sizeof(float), "cat_out"},
      {d_tp2, 8u * kNa * sizeof(float), "top2_tp"},
      {d_tp4, 16u * kNa * sizeof(float), "top4_tp"},
  };
  auto read_outs = [&](std::vector<std::vector<unsigned char>>& dst,
                       bool use_default_stream) {
    dst.resize(sizeof(outs) / sizeof(outs[0]));
    for (std::size_t i = 0; i < dst.size(); ++i) {
      dst[i].resize(outs[i].bytes);
      if (use_default_stream) {
        Require(hipMemcpyAsync(h_stage, outs[i].dev, outs[i].bytes,
                               hipMemcpyDeviceToHost, nullptr) == hipSuccess,
                "s36 d2h async");
        Require(hipStreamSynchronize(nullptr) == hipSuccess,
                "s36 sync default");
        std::memcpy(dst[i].data(), h_stage, outs[i].bytes);
      } else {
        Require(hipMemcpy(dst[i].data(), outs[i].dev, outs[i].bytes,
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s36 d2h");
      }
    }
  };

  // Warm the shared head scratch once before capturing the graph.
  fill_inputs(0u);
  enqueue_chain(nullptr);
  Require(hipStreamSynchronize(nullptr) == hipSuccess, "s36 warm sync");

  hipStream_t gs = nullptr;
  Require(hipStreamCreate(&gs) == hipSuccess, "s36 stream create");
  hipGraph_t graph = nullptr;
  hipGraphExec_t exec = nullptr;
  Require(hipStreamBeginCapture(gs, hipStreamCaptureModeRelaxed) ==
              hipSuccess,
          "s36 begin capture");
  enqueue_chain(gs);
  Require(hipStreamEndCapture(gs, &graph) == hipSuccess,
          "s36 end capture");
  Require(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
              hipSuccess,
          "s36 graph instantiate");

  std::vector<std::vector<unsigned char>> ref;
  std::vector<std::vector<unsigned char>> got;
  for (std::uint32_t iter = 0; iter < 6u; ++iter) {
    fill_inputs(iter + 1u);
    // Eager default-stream reference on the same pinned inputs.
    enqueue_chain(nullptr);
    Require(hipStreamSynchronize(nullptr) == hipSuccess, "s36 eager sync");
    read_outs(ref, false);

    // Clobber the output buffers so a missing default-stream dependency is
    // caught instead of comparing against the eager values left behind.
    for (const OutBuf& o : outs) {
      Require(hipMemsetAsync(o.dev, 0xA5, o.bytes, nullptr) == hipSuccess,
              "s36 clobber out");
    }
    Require(hipGraphLaunch(exec, gs) == hipSuccess, "s36 graph launch");
    // Default-stream read must observe the graph launched on gs (blocking
    // stream ordering) without any explicit hipStreamSynchronize(gs).
    read_outs(got, true);
    for (std::size_t i = 0; i < ref.size(); ++i) {
      if (std::memcmp(ref[i].data(), got[i].data(), ref[i].size()) != 0) {
        std::fprintf(stderr, "s36 graph parity failed: %s iter=%u\n",
                     outs[i].name, iter);
        throw std::runtime_error("s36 graph parity");
      }
    }
  }

  Require(hipGraphExecDestroy(exec) == hipSuccess, "s36 exec destroy");
  Require(hipGraphDestroy(graph) == hipSuccess, "s36 graph destroy");
  Require(hipStreamDestroy(gs) == hipSuccess, "s36 stream destroy");

  (void)hipHostFree(h_tokens);
  (void)hipHostFree(h_prev_tokens);
  (void)hipHostFree(h_rope_pos);
  (void)hipHostFree(h_dfly_x);
  (void)hipHostFree(h_dfly_f);
  (void)hipHostFree(h_spec_h);
  (void)hipHostFree(h_kv);
  (void)hipHostFree(h_res_x);
  (void)hipHostFree(h_res_y);
  (void)hipHostFree(h_res_peer);
  (void)hipHostFree(h_stage);
  (void)hipFree(d_tokens);
  (void)hipFree(d_prev_tokens);
  (void)hipFree(d_rope_pos);
  (void)hipFree(d_dfly_x);
  (void)hipFree(d_dfly_f);
  (void)hipFree(d_spec_h);
  (void)hipFree(d_spec_ptrs);
  (void)hipFree(d_fuse_cat);
  (void)hipFree(d_emb_out);
  (void)hipFree(d_norm_f32);
  (void)hipFree(d_norm2_f32);
  (void)hipFree(d_norm_f16);
  (void)hipFree(d_kv);
  (void)hipFree(d_bkv_f16);
  (void)hipFree(d_res_x);
  (void)hipFree(d_res_y);
  (void)hipFree(d_res_peer);
  (void)hipFree(d_res_norm_f32);
  (void)hipFree(d_res_norm_f16);
  (void)hipFree(d_hs);
  (void)hipFree(d_slot_cat);
  (void)hipFree(d_i1);
  (void)hipFree(d_i2);
  (void)hipFree(d_v1);
  (void)hipFree(d_v2);
  (void)hipFree(d_top4_i);
  (void)hipFree(d_top4_v);
  (void)hipFree(d_tp2);
  (void)hipFree(d_tp4);
  (void)hipFree(d_emb_table);
  (void)hipFree(d_q8);
  (void)hipFree(d_q4k);
  (void)hipFree(d_enorm);
  (void)hipFree(d_hnorm);
  (void)hipFree(d_rms_w);
  (void)hipFree(d_kv_norm);
  (void)hipFree(d_gate_w);
  (void)hipFree(d_post_norm);
  (void)hipFree(d_next_norm);
}

void TestStep37Dfly21Kernels() {
  // -------------------------------------------------------------------------
  // 1. hy4_dfly_fuse012_gate_batch: fused 3-slot MTP residual.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kCols = 3072u;
    constexpr std::uint32_t kBlock = 8u;
    std::uint32_t seed = 0x3701u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(seed >> 9) / 4194304.0f - 1.0f;
    };
    auto run_fuse = [&](std::uint32_t ns, std::uint32_t block_len,
                        bool use_g1, bool use_g2, bool use_stream) {
      const std::size_t xn =
          static_cast<std::size_t>(ns) * block_len * kCols;
      std::vector<float> x_host(xn), f_host(ns * kCols);
      std::vector<float> g0(kCols), g1(kCols), g2(kCols);
      for (auto& v : x_host) v = rnd();
      for (auto& v : f_host) v = rnd();
      for (auto& v : g0) v = rnd();
      for (auto& v : g1) v = rnd();
      for (auto& v : g2) v = rnd();
      float* d_x = nullptr;
      float* d_f = nullptr;
      float *d_g0 = nullptr, *d_g1 = nullptr, *d_g2 = nullptr;
      Require(hipMalloc(&d_x, xn * sizeof(float)) == hipSuccess, "s37 fuse x");
      Require(hipMalloc(&d_f, f_host.size() * sizeof(float)) == hipSuccess,
              "s37 fuse f");
      Require(hipMalloc(&d_g0, kCols * sizeof(float)) == hipSuccess,
              "s37 fuse g0");
      Require(hipMalloc(&d_g1, kCols * sizeof(float)) == hipSuccess,
              "s37 fuse g1");
      Require(hipMalloc(&d_g2, kCols * sizeof(float)) == hipSuccess,
              "s37 fuse g2");
      Require(hipMemcpy(d_x, x_host.data(), xn * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 fuse cp x");
      Require(hipMemcpy(d_f, f_host.data(), f_host.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 fuse cp f");
      Require(hipMemcpy(d_g0, g0.data(), kCols * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 fuse cp g0");
      Require(hipMemcpy(d_g1, g1.data(), kCols * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 fuse cp g1");
      Require(hipMemcpy(d_g2, g2.data(), kCols * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 fuse cp g2");
      hipStream_t stream = nullptr;
      if (use_stream) {
        Require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) ==
                    hipSuccess,
                "s37 stream create");
      }
      Require(hy4_dfly_fuse012_gate_batch(
                  d_x, d_f, d_g0, use_g1 ? d_g1 : nullptr,
                  use_g2 ? d_g2 : nullptr, ns, block_len, kCols, stream) == 1,
              "s37 fuse012 rc");
      if (stream != nullptr) {
        Require(hipStreamSynchronize(stream) == hipSuccess,
                "s37 stream sync");
        (void)hipStreamDestroy(stream);
      } else {
        Require(hipDeviceSynchronize() == hipSuccess, "s37 fuse sync");
      }
      std::vector<float> got(xn);
      Require(hipMemcpy(got.data(), d_x, xn * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 fuse d2h");
      std::vector<float> want = x_host;
      for (std::uint32_t s = 0u; s < ns; ++s) {
        const std::size_t base =
            static_cast<std::size_t>(s) * block_len * kCols;
        for (std::uint32_t c = 0u; c < kCols; ++c) {
          const float f = f_host[static_cast<std::size_t>(s) * kCols + c];
          want[base + c] += f * g0[c];
          if (use_g1 && block_len >= 2u)
            want[base + kCols + c] += f * g1[c];
          if (use_g2 && block_len >= 3u)
            want[base + 2u * kCols + c] += f * g2[c];
        }
      }
      for (std::size_t i = 0u; i < xn; ++i)
        RequireNear(got[i], want[i], 1e-5f, "s37 fuse012 value");
      if (block_len == 8u) {
        for (std::uint32_t s = 0u; s < ns; ++s) {
          for (std::uint32_t slot = 3u; slot < block_len; ++slot) {
            const std::size_t off =
                (static_cast<std::size_t>(s) * block_len + slot) * kCols;
            Require(std::memcmp(got.data() + off, x_host.data() + off,
                                kCols * sizeof(float)) == 0,
                    "s37 fuse012 slot 3..7 untouched");
          }
        }
      }
      (void)hipFree(d_g2);
      (void)hipFree(d_g1);
      (void)hipFree(d_g0);
      (void)hipFree(d_f);
      (void)hipFree(d_x);
    };
    for (std::uint32_t ns : {1u, 6u, 12u}) {
      run_fuse(ns, kBlock, false, false, false);
      run_fuse(ns, kBlock, true, false, false);
      run_fuse(ns, kBlock, true, true, ns == 6u);
    }
    run_fuse(1u, 1u, true, true, false);
    run_fuse(2u, 2u, true, true, false);
    run_fuse(3u, 3u, false, true, false);
    Require(hy4_dfly_fuse012_gate_batch(nullptr, nullptr, nullptr, nullptr,
                                        nullptr, 1u, 8u, kCols) == 0,
            "s37 fuse null");
    float* d_probe = nullptr;
    Require(hipMalloc(&d_probe, 16u) == hipSuccess, "s37 fuse probe");
    Require(hy4_dfly_fuse012_gate_batch(d_probe, d_probe, d_probe, nullptr,
                                        nullptr, 0u, 8u, kCols) == 0,
            "s37 fuse ns0");
    Require(hy4_dfly_fuse012_gate_batch(d_probe, d_probe, d_probe, nullptr,
                                        nullptr, 1u, 0u, kCols) == 0,
            "s37 fuse bl0");
    Require(hy4_dfly_fuse012_gate_batch(d_probe, d_probe, d_probe, nullptr,
                                        nullptr, 1u, 8u, 0u) == 0,
            "s37 fuse cols0");
    (void)hipFree(d_probe);
  }

  // -------------------------------------------------------------------------
  // 2. hy4_dfly21_scale_and_conf: in-place lc_low scaling + optional 3200-dim
  //    confidence dot (mode 1) / TP2 rank-1 clear (mode 2).
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kHidden = 3072u;
    constexpr std::uint32_t kRank = 128u;
    std::uint32_t seed = 0x3702u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(seed >> 9) / 4194304.0f - 1.0f;
    };
    for (std::uint32_t na : {1u, 6u, 12u}) {
      std::vector<float> lc0(na * kRank), hs(na * kHidden);
      std::vector<float> cw(kHidden + kRank);
      for (auto& v : lc0) v = rnd();
      for (auto& v : hs) v = rnd();
      for (auto& v : cw) v = rnd();
      const float scale = 0.37f;
      float *d_lc = nullptr, *d_hs = nullptr;
      float *d_cw = nullptr, *d_out = nullptr;
      Require(hipMalloc(&d_lc, lc0.size() * sizeof(float)) == hipSuccess,
              "s37 conf lc");
      Require(hipMalloc(&d_hs, hs.size() * sizeof(float)) == hipSuccess,
              "s37 conf hs");
      Require(hipMalloc(&d_cw, cw.size() * sizeof(float)) == hipSuccess,
              "s37 conf cw");
      Require(hipMalloc(&d_out, na * sizeof(float)) == hipSuccess,
              "s37 conf out");
      Require(hipMemcpy(d_hs, hs.data(), hs.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 conf cp hs");
      Require(hipMemcpy(d_cw, cw.data(), cw.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 conf cp cw");
      for (int mode = 0; mode <= 2; ++mode) {
        std::vector<float> out_init(na, -999.0f);
        Require(hipMemcpy(d_lc, lc0.data(), lc0.size() * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s37 conf cp lc");
        Require(hipMemcpy(d_out, out_init.data(), na * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s37 conf cp out");
        Require(hy4_dfly21_scale_and_conf(d_lc, scale, d_hs, d_cw, d_out,
                                          mode, na, kHidden, kRank,
                                          nullptr) == 0,
                "s37 conf rc");
        Require(hipDeviceSynchronize() == hipSuccess, "s37 conf sync");
        std::vector<float> lc_got(na * kRank), out_got(na);
        Require(hipMemcpy(lc_got.data(), d_lc,
                          lc_got.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 conf d2h lc");
        Require(hipMemcpy(out_got.data(), d_out,
                          out_got.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 conf d2h out");
        std::vector<float> lc_scaled(lc0.size());
        for (std::size_t i = 0u; i < lc0.size(); ++i) {
          lc_scaled[i] = lc0[i] * scale;
          RequireNear(lc_got[i], lc_scaled[i], 1e-6f,
                      "s37 conf lc scale");
        }
        if (mode == 0) {
          for (float v : out_got)
            Require(v == -999.0f, "s37 conf mode0 untouched");
        } else if (mode == 2) {
          for (float v : out_got)
            Require(v == 0.0f, "s37 conf mode2 zero");
        } else {
          for (std::uint32_t j = 0u; j < na; ++j) {
            double ref = 0.0;
            for (std::uint32_t i = 0u; i < kHidden; ++i)
              ref += static_cast<double>(cw[i]) *
                     static_cast<double>(hs[j * kHidden + i]);
            for (std::uint32_t i = 0u; i < kRank; ++i)
              ref += static_cast<double>(cw[kHidden + i]) *
                     static_cast<double>(lc_scaled[j * kRank + i]);
            const double diff =
                std::fabs(static_cast<double>(out_got[j]) - ref);
            Require(diff <= 1e-4 * std::max(1.0, std::fabs(ref)),
                    "s37 conf dot");
          }
        }
      }
      Require(hy4_dfly21_scale_and_conf(nullptr, 1.0f, nullptr, nullptr,
                                        nullptr, 0, 1u, 1u, kRank) == 1,
              "s37 conf null lc");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 0, 0u, 1u, kRank) == 1,
              "s37 conf na0");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 0, 17u, 1u, kRank) == 1,
              "s37 conf na17");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 0, 1u, 1u, 0u) == 1,
              "s37 conf rank0");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 0, 1u, 1u, 257u) == 1,
              "s37 conf rank257");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, -1, 1u, 1u, kRank) == 1,
              "s37 conf mode-1");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 3, 1u, 1u, kRank) == 1,
              "s37 conf mode3");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr,
                                        nullptr, 1, 1u, 1u, kRank) == 1,
              "s37 conf mode1 nulls");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, d_hs, d_cw, d_out, 1, 1u,
                                        0u, kRank) == 1,
              "s37 conf mode1 hidden0");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, d_hs, d_cw, nullptr, 2,
                                        1u, 1u, kRank) == 1,
              "s37 conf mode2 null out");
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr, nullptr,
                                        0, na, 0u, kRank) == 0,
              "s37 conf mode0 optional nulls");
      Require(hipDeviceSynchronize() == hipSuccess, "s37 conf sync2");
      (void)hipFree(d_out);
      (void)hipFree(d_cw);
      (void)hipFree(d_hs);
      (void)hipFree(d_lc);
    }
  }

  // -------------------------------------------------------------------------
  // 3. hy4_dfly21_lc_argmax / top2 / top4: BF16 and Q8_0, full and tail rows,
  //    uniform and base-mapped rows, single-GPU and TP2 rank0/rank1 merge.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kRank = 128u;
    constexpr std::uint32_t kBaseRows = 16u;
    constexpr std::uint32_t kMaxTok = 12u;
    const std::uint32_t kRowsCases[2] = {60416u, 4131u};
    const std::uint32_t kTokCases[6] = {1u, 2u, 4u, 6u, 8u, 12u};
    const std::uint32_t kTok4Cases[4] = {1u, 2u, 4u, 6u};
    const std::uint32_t kDup0 = 17u;
    const std::uint32_t kDup1 = 4130u;
    const std::uint32_t kHi0 = 5u;
    const std::uint32_t kHi1 = 6u;

    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    Require(sizeof(Q8Blk) == 34u, "s37 q8blk size");

    std::vector<float> lc_low_host(static_cast<std::size_t>(kMaxTok) * kRank);
    std::uint32_t lseed = 0x3704u;
    for (auto& v : lc_low_host) {
      lseed = lseed * 1664525u + 1013904223u;
      v = static_cast<float>(static_cast<std::int32_t>(lseed >> 8) - 8388608) /
          8388608.0f * 0.5f;
    }

    float* d_lc = nullptr;
    Require(hipMalloc(&d_lc, lc_low_host.size() * sizeof(float)) == hipSuccess,
            "s37 lc d_lc");
    Require(hipMemcpy(d_lc, lc_low_host.data(),
                      lc_low_host.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 lc cp lc");

    std::int32_t* d_idx = nullptr;
    float* d_val = nullptr;
    std::int32_t *d_i1 = nullptr, *d_i2 = nullptr;
    float *d_v1 = nullptr, *d_v2 = nullptr;
    float *d_tp0 = nullptr, *d_tp1 = nullptr;
    Require(hipMalloc(&d_idx, 24u * sizeof(std::int32_t)) == hipSuccess,
            "s37 lc d_idx");
    Require(hipMalloc(&d_val, 24u * sizeof(float)) == hipSuccess,
            "s37 lc d_val");
    Require(hipMalloc(&d_i1, kMaxTok * sizeof(std::int32_t)) == hipSuccess,
            "s37 lc d_i1");
    Require(hipMalloc(&d_i2, kMaxTok * sizeof(std::int32_t)) == hipSuccess,
            "s37 lc d_i2");
    Require(hipMalloc(&d_v1, kMaxTok * sizeof(float)) == hipSuccess,
            "s37 lc d_v1");
    Require(hipMalloc(&d_v2, kMaxTok * sizeof(float)) == hipSuccess,
            "s37 lc d_v2");
    Require(hipMalloc(&d_tp0, 96u * sizeof(float)) == hipSuccess,
            "s37 lc d_tp0");
    Require(hipMalloc(&d_tp1, 96u * sizeof(float)) == hipSuccess,
            "s37 lc d_tp1");

    auto near_rel = [](float got, float want, float tol) {
      return std::fabs(got - want) <= tol * std::max(1.0f, std::fabs(want));
    };
    auto better = [](float av, std::int32_t ai, float bv, std::int32_t bi) {
      if (bi < 0) return ai >= 0;
      if (ai < 0) return false;
      return av > bv || (av == bv && ai < bi);
    };
    auto dec_idx = [](float f, std::int32_t off) -> std::int32_t {
      if (!(f >= 0.0f)) return -1;
      return static_cast<std::int32_t>(f + 0.5f) + off;
    };

    for (int ti = 0; ti < 2; ++ti) {
      const int type = ti == 0 ? 30 : 8;
      for (int ri = 0; ri < 2; ++ri) {
        const std::uint32_t rows = kRowsCases[ri];
        const std::uint32_t full_rows = 2u * rows;
        const std::size_t row_bytes =
            (type == 30) ? (kRank * 2u) : (4u * sizeof(Q8Blk));

        std::uint32_t wseed =
            0x3703u + static_cast<std::uint32_t>(type) * 131u + rows;
        auto wrnd = [&]() {
          wseed = wseed * 1664525u + 1013904223u;
          return static_cast<float>(static_cast<std::int32_t>(wseed >> 8) -
                                    8388608) /
                 8388608.0f;
        };
        std::vector<std::uint16_t> w_bf;
        std::vector<Q8Blk> w_q8;
        if (type == 30) {
          w_bf.resize(static_cast<std::size_t>(full_rows) * kRank);
          for (std::uint32_t r = 0u; r < full_rows; ++r) {
            for (std::uint32_t c = 0u; c < kRank; ++c) {
              const float v = 0.0625f * wrnd();
              std::uint32_t bits = 0u;
              std::memcpy(&bits, &v, 4u);
              w_bf[static_cast<std::size_t>(r) * kRank + c] =
                  static_cast<std::uint16_t>(bits >> 16);
            }
          }
          for (std::uint32_t c = 0u; c < kRank; ++c) {
            const std::uint16_t v =
                w_bf[static_cast<std::size_t>(kDup0) * kRank + c];
            w_bf[static_cast<std::size_t>(kDup1) * kRank + c] = v;
            w_bf[static_cast<std::size_t>(rows + kDup0) * kRank + c] = v;
            w_bf[static_cast<std::size_t>(rows + kDup1) * kRank + c] = v;
          }
        } else {
          w_q8.resize(static_cast<std::size_t>(full_rows) * 4u);
          for (std::uint32_t r = 0u; r < full_rows; ++r) {
            for (std::uint32_t b = 0u; b < 4u; ++b) {
              Q8Blk& blk = w_q8[static_cast<std::size_t>(r) * 4u + b];
              const float d = 0.001f * (1.0f + std::fabs(wrnd()));
              blk.d = __float2half(d);
              for (int i = 0; i < 32; ++i) {
                const int q =
                    static_cast<int>(std::lrintf(55.0f * wrnd()));
                blk.qs[i] = static_cast<std::int8_t>(
                    std::max(-127, std::min(127, q)));
              }
            }
          }
          for (std::uint32_t b = 0u; b < 4u; ++b) {
            const Q8Blk v =
                w_q8[static_cast<std::size_t>(kDup0) * 4u + b];
            w_q8[static_cast<std::size_t>(kDup1) * 4u + b] = v;
            w_q8[static_cast<std::size_t>(rows + kDup0) * 4u + b] = v;
            w_q8[static_cast<std::size_t>(rows + kDup1) * 4u + b] = v;
          }
        }

        // Host reference dots in the exact kernel float order (4 lanes of 32
        // sequential fmaf, then (l0+l2)+(l1+l3), then base logits).
        std::vector<float> dots(static_cast<std::size_t>(kMaxTok) *
                                full_rows);
        if (type == 30) {
          for (std::uint32_t r = 0u; r < full_rows; ++r) {
            float wf[kRank];
            for (std::uint32_t c = 0u; c < kRank; ++c) {
              const std::uint32_t bits =
                  static_cast<std::uint32_t>(
                      w_bf[static_cast<std::size_t>(r) * kRank + c])
                  << 16;
              std::memcpy(&wf[c], &bits, 4u);
            }
            for (std::uint32_t j = 0u; j < kMaxTok; ++j) {
              const float* lc =
                  lc_low_host.data() + static_cast<std::size_t>(j) * kRank;
              float la[4];
              for (int t = 0; t < 4; ++t) {
                float a = 0.0f;
                for (int k = 0; k < 32; ++k)
                  a = std::fmaf(wf[t * 32 + k], lc[t * 32 + k], a);
                la[t] = a;
              }
              dots[static_cast<std::size_t>(j) * full_rows + r] =
                  (la[0] + la[2]) + (la[1] + la[3]);
            }
          }
        } else {
          for (std::uint32_t r = 0u; r < full_rows; ++r) {
            float wf[kRank];
            float d[4];
            for (int t = 0; t < 4; ++t) {
              const Q8Blk& blk =
                  w_q8[static_cast<std::size_t>(r) * 4u +
                       static_cast<std::uint32_t>(t)];
              d[t] = __half2float(blk.d);
              for (int k = 0; k < 32; ++k)
                wf[t * 32 + k] = static_cast<float>(blk.qs[k]);
            }
            for (std::uint32_t j = 0u; j < kMaxTok; ++j) {
              const float* lc =
                  lc_low_host.data() + static_cast<std::size_t>(j) * kRank;
              float la[4];
              for (int t = 0; t < 4; ++t) {
                float sum = 0.0f;
                for (int k = 0; k < 32; ++k)
                  sum = std::fmaf(wf[t * 32 + k], lc[t * 32 + k], sum);
                la[t] = d[t] * sum;
              }
              dots[static_cast<std::size_t>(j) * full_rows + r] =
                  (la[0] + la[2]) + (la[1] + la[3]);
            }
          }
        }

        std::vector<float> base_host(static_cast<std::size_t>(kBaseRows) *
                                     rows);
        std::uint32_t bseed =
            0x3705u + rows + static_cast<std::uint32_t>(type);
        for (auto& v : base_host) {
          bseed = bseed * 1664525u + 1013904223u;
          v = static_cast<float>(static_cast<std::int32_t>(bseed >> 8) -
                                8388608) /
              8388608.0f;
        }
        for (std::uint32_t b = 0u; b < kBaseRows; ++b) {
          base_host[static_cast<std::size_t>(b) * rows + kDup0] = 10.0f;
          base_host[static_cast<std::size_t>(b) * rows + kDup1] = 10.0f;
          base_host[static_cast<std::size_t>(b) * rows + kHi0] = 6.0f;
          base_host[static_cast<std::size_t>(b) * rows + kHi1] = 4.0f;
        }

        void* d_w = nullptr;
        float* d_base = nullptr;
        Require(hipMalloc(&d_w,
                          static_cast<std::size_t>(full_rows) * row_bytes) ==
                    hipSuccess,
                "s37 lc d_w");
        Require(hipMalloc(&d_base, base_host.size() * sizeof(float)) ==
                    hipSuccess,
                "s37 lc d_base");
        if (type == 30) {
          Require(hipMemcpy(d_w, w_bf.data(), w_bf.size() * 2u,
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s37 lc cp wbf");
        } else {
          Require(hipMemcpy(d_w, w_q8.data(),
                            w_q8.size() * sizeof(Q8Blk),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s37 lc cp wq8");
        }
        Require(hipMemcpy(d_base, base_host.data(),
                          base_host.size() * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s37 lc cp base");
        const void* d_w1 =
            static_cast<const char*>(d_w) +
            static_cast<std::size_t>(rows) * row_bytes;

        for (int map_case = 0; map_case < 2; ++map_case) {
          const bool use_map = map_case == 1;
          Hy4Dfly21BaseMap bmap_host{};
          Hy4Dfly21BaseMap* bmap_ptr = nullptr;
          std::uint32_t uniform_row = 5u;
          if (use_map) {
            for (std::uint32_t j = 0u; j < kMaxTok; ++j)
              bmap_host.row[j] = (j * 5u + 1u) % kBaseRows;
            bmap_ptr = &bmap_host;
            uniform_row = 0u;
          }

          float ref_s_val[kMaxTok][4], ref_f_val[kMaxTok][4];
          std::int32_t ref_s_idx[kMaxTok][4], ref_f_idx[kMaxTok][4];
          for (std::uint32_t j = 0u; j < kMaxTok; ++j) {
            const std::uint32_t brow =
                use_map ? bmap_host.row[j] : uniform_row;
            for (int fm = 0; fm < 2; ++fm) {
              const std::uint32_t range = fm == 0 ? rows : full_rows;
              float tv[4];
              std::int32_t ti[4];
              for (int s = 0; s < 4; ++s) {
                tv[s] = -INFINITY;
                ti[s] = -1;
              }
              for (std::uint32_t r = 0u; r < range; ++r) {
                const std::uint32_t local = r % rows;
                float logit =
                    dots[static_cast<std::size_t>(j) * full_rows + r] +
                    base_host[static_cast<std::size_t>(brow) * rows + local];
                if (!std::isfinite(logit)) logit = 0.0f;
                const std::int32_t idx = static_cast<std::int32_t>(r);
                if (!better(logit, idx, tv[3], ti[3])) continue;
                int pos = 3;
                while (pos > 0 &&
                       better(logit, idx, tv[pos - 1], ti[pos - 1]))
                  --pos;
                for (int s = 3; s > pos; --s) {
                  tv[s] = tv[s - 1];
                  ti[s] = ti[s - 1];
                }
                tv[pos] = logit;
                ti[pos] = idx;
              }
              for (int s = 0; s < 4; ++s) {
                if (fm == 0) {
                  ref_s_val[j][s] = tv[s];
                  ref_s_idx[j][s] = ti[s];
                } else {
                  ref_f_val[j][s] = tv[s];
                  ref_f_idx[j][s] = ti[s];
                }
              }
            }
          }

          // Single-GPU outputs, cross-checked Top-2[0] == argmax,
          // Top-4[0..1] == Top-2[0..1].
          std::int32_t arg_got[kMaxTok + 1] = {};
          std::int32_t s2_i1[kMaxTok + 1] = {}, s2_i2[kMaxTok + 1] = {};
          float s2_v1[kMaxTok + 1] = {}, s2_v2[kMaxTok + 1] = {};
          for (std::uint32_t nti = 0u; nti < 6u; ++nti) {
            const std::uint32_t nt = kTokCases[nti];
            Require(hy4_dfly21_lc_argmax(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, d_idx, nullptr, 0u, nullptr) == 0,
                    "s37 lc argmax rc");
            std::vector<std::int32_t> got(nt);
            Require(hipMemcpy(got.data(), d_idx,
                              nt * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc argmax d2h");
            for (std::uint32_t t = 0u; t < nt; ++t) {
              Require(got[t] == ref_s_idx[t][0], "s37 lc argmax idx");
              Require(got[t] == static_cast<std::int32_t>(kDup0),
                      "s37 lc argmax tie dup0");
              arg_got[t] = got[t];
            }
          }
          for (std::uint32_t nti = 0u; nti < 6u; ++nti) {
            const std::uint32_t nt = kTokCases[nti];
            Require(hy4_dfly21_lc_top2(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, d_i1, d_v1, d_i2, d_v2, nullptr, 0u,
                        nullptr) == 0,
                    "s37 lc top2 rc");
            std::vector<std::int32_t> gi1(nt), gi2(nt);
            std::vector<float> gv1(nt), gv2(nt);
            Require(hipMemcpy(gi1.data(), d_i1,
                              nt * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top2 d2h i1");
            Require(hipMemcpy(gi2.data(), d_i2,
                              nt * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top2 d2h i2");
            Require(hipMemcpy(gv1.data(), d_v1, nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top2 d2h v1");
            Require(hipMemcpy(gv2.data(), d_v2, nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top2 d2h v2");
            for (std::uint32_t t = 0u; t < nt; ++t) {
              Require(gi1[t] == ref_s_idx[t][0] &&
                          gi2[t] == ref_s_idx[t][1],
                      "s37 lc top2 idx");
              Require(gi1[t] != gi2[t], "s37 lc top2 distinct");
              Require(gi1[t] == arg_got[t],
                      "s37 lc top2[0] == argmax");
              Require(gi1[t] == static_cast<std::int32_t>(kDup0) &&
                          gi2[t] == static_cast<std::int32_t>(kDup1),
                      "s37 lc top2 tie order");
              Require(near_rel(gv1[t], ref_s_val[t][0], 1e-4f),
                      "s37 lc top2 val1");
              Require(near_rel(gv2[t], ref_s_val[t][1], 1e-4f),
                      "s37 lc top2 val2");
              s2_i1[t] = gi1[t];
              s2_i2[t] = gi2[t];
              s2_v1[t] = gv1[t];
              s2_v2[t] = gv2[t];
            }
          }
          for (std::uint32_t nti = 0u; nti < 4u; ++nti) {
            const std::uint32_t nt = kTok4Cases[nti];
            Require(hy4_dfly21_lc_top4(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, d_idx, d_val, nullptr, 0u, nullptr) == 0,
                    "s37 lc top4 rc");
            std::vector<std::int32_t> gi(4u * nt);
            std::vector<float> gv(4u * nt);
            Require(hipMemcpy(gi.data(), d_idx,
                              4u * nt * sizeof(std::int32_t),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top4 d2h idx");
            Require(hipMemcpy(gv.data(), d_val, 4u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc top4 d2h val");
            for (std::uint32_t t = 0u; t < nt; ++t) {
              for (int s = 0; s < 4; ++s) {
                Require(gi[s * nt + t] == ref_s_idx[t][s],
                        "s37 lc top4 idx");
                Require(near_rel(gv[s * nt + t], ref_s_val[t][s], 1e-4f),
                        "s37 lc top4 val");
              }
              for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                  Require(gi[a * nt + t] != gi[b * nt + t],
                          "s37 lc top4 distinct");
              Require(gi[0u * nt + t] == static_cast<std::int32_t>(kDup0) &&
                          gi[1u * nt + t] == static_cast<std::int32_t>(kDup1) &&
                          gi[2u * nt + t] == static_cast<std::int32_t>(kHi0) &&
                          gi[3u * nt + t] == static_cast<std::int32_t>(kHi1),
                      "s37 lc top4 tie order");
              Require(gi[0u * nt + t] == s2_i1[t] &&
                          gi[1u * nt + t] == s2_i2[t],
                      "s37 lc top4[0..1] == top2");
              Require(near_rel(gv[0u * nt + t], s2_v1[t], 1e-4f) &&
                          near_rel(gv[1u * nt + t], s2_v2[t], 1e-4f),
                      "s37 lc top4 vals == top2");
            }
          }

          // TP2: rank 0 owns rows [0, rows), rank 1 the next `rows` rows.
          // Host sums the rank staging buffers and merges the candidates.
          std::int32_t farg[kMaxTok + 1] = {};
          std::int32_t f2_i1[kMaxTok + 1] = {}, f2_i2[kMaxTok + 1] = {};
          float f2_v1[kMaxTok + 1] = {}, f2_v2[kMaxTok + 1] = {};
          for (std::uint32_t nti = 0u; nti < 6u; ++nti) {
            const std::uint32_t nt = kTokCases[nti];
            Require(hy4_dfly21_lc_argmax(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, d_tp0, 0u, nullptr) == 0,
                    "s37 lc tp arg r0");
            Require(hy4_dfly21_lc_argmax(
                        type, d_w1, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, d_tp1, 1u, nullptr) == 0,
                    "s37 lc tp arg r1");
            std::vector<float> h0(4u * nt), h1(4u * nt);
            Require(hipMemcpy(h0.data(), d_tp0, 4u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp arg d2h r0");
            Require(hipMemcpy(h1.data(), d_tp1, 4u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp arg d2h r1");
            for (std::uint32_t i = 0u; i < 2u * nt; ++i) {
              Require(h0[2u * nt + i] == 0.0f && h1[i] == 0.0f,
                      "s37 lc tp arg empty half zero");
            }
            for (std::uint32_t t = 0u; t < nt; ++t) {
              const float v0 = h0[t] + h1[t];
              const std::int32_t i0 = static_cast<std::int32_t>(
                  h0[nt + t] + h1[nt + t] + 0.5f);
              const float v1 = h0[2u * nt + t] + h1[2u * nt + t];
              const std::int32_t i1 = static_cast<std::int32_t>(
                                          h0[3u * nt + t] +
                                          h1[3u * nt + t] + 0.5f) +
                                      static_cast<std::int32_t>(rows);
              const std::int32_t pick = (v1 > v0) ? i1 : i0;
              Require(pick == ref_f_idx[t][0], "s37 lc tp arg idx");
              Require(pick == static_cast<std::int32_t>(kDup0),
                      "s37 lc tp arg tie");
              farg[t] = pick;
            }
          }
          for (std::uint32_t nti = 0u; nti < 6u; ++nti) {
            const std::uint32_t nt = kTokCases[nti];
            Require(hy4_dfly21_lc_top2(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, nullptr, nullptr, nullptr, d_tp0,
                        0u, nullptr) == 0,
                    "s37 lc tp top2 r0");
            Require(hy4_dfly21_lc_top2(
                        type, d_w1, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, nullptr, nullptr, nullptr, d_tp1,
                        1u, nullptr) == 0,
                    "s37 lc tp top2 r1");
            std::vector<float> h0(8u * nt), h1(8u * nt), sum(8u * nt);
            Require(hipMemcpy(h0.data(), d_tp0, 8u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp top2 d2h r0");
            Require(hipMemcpy(h1.data(), d_tp1, 8u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp top2 d2h r1");
            for (std::uint32_t i = 0u; i < 4u * nt; ++i) {
              Require(h0[4u * nt + i] == 0.0f && h1[i] == 0.0f,
                      "s37 lc tp top2 empty half zero");
            }
            for (std::size_t i = 0u; i < sum.size(); ++i)
              sum[i] = h0[i] + h1[i];
            for (std::uint32_t t = 0u; t < nt; ++t) {
              float v1 = -INFINITY, v2 = -INFINITY;
              std::int32_t i1 = -1, i2 = -1;
              auto merge2 = [&](float cv, std::int32_t ci) {
                if (ci < 0 || ci == i1) return;
                if (better(cv, ci, v1, i1)) {
                  v2 = v1;
                  i2 = i1;
                  v1 = cv;
                  i1 = ci;
                } else if (ci != i2 && better(cv, ci, v2, i2)) {
                  v2 = cv;
                  i2 = ci;
                }
              };
              merge2(sum[0u * nt + t], dec_idx(sum[1u * nt + t], 0));
              merge2(sum[2u * nt + t], dec_idx(sum[3u * nt + t], 0));
              merge2(sum[4u * nt + t],
                     dec_idx(sum[5u * nt + t],
                             static_cast<std::int32_t>(rows)));
              merge2(sum[6u * nt + t],
                     dec_idx(sum[7u * nt + t],
                             static_cast<std::int32_t>(rows)));
              Require(i1 == ref_f_idx[t][0] && i2 == ref_f_idx[t][1],
                      "s37 lc tp top2 idx");
              Require(i1 != i2, "s37 lc tp top2 distinct");
              Require(i1 == farg[t], "s37 lc tp top2[0] == argmax");
              Require(i1 == static_cast<std::int32_t>(kDup0) &&
                          i2 == static_cast<std::int32_t>(kDup1),
                      "s37 lc tp top2 tie order");
              Require(near_rel(v1, ref_f_val[t][0], 1e-4f),
                      "s37 lc tp top2 val1");
              Require(near_rel(v2, ref_f_val[t][1], 1e-4f),
                      "s37 lc tp top2 val2");
              f2_i1[t] = i1;
              f2_i2[t] = i2;
              f2_v1[t] = v1;
              f2_v2[t] = v2;
            }
          }
          for (std::uint32_t nti = 0u; nti < 4u; ++nti) {
            const std::uint32_t nt = kTok4Cases[nti];
            Require(hy4_dfly21_lc_top4(
                        type, d_w, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, nullptr, d_tp0, 0u, nullptr) == 0,
                    "s37 lc tp top4 r0");
            Require(hy4_dfly21_lc_top4(
                        type, d_w1, d_lc, d_base, uniform_row, bmap_ptr, rows,
                        nt, kRank, nullptr, nullptr, d_tp1, 1u, nullptr) == 0,
                    "s37 lc tp top4 r1");
            std::vector<float> h0(16u * nt), h1(16u * nt), sum(16u * nt);
            Require(hipMemcpy(h0.data(), d_tp0, 16u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp top4 d2h r0");
            Require(hipMemcpy(h1.data(), d_tp1, 16u * nt * sizeof(float),
                              hipMemcpyDeviceToHost) == hipSuccess,
                    "s37 lc tp top4 d2h r1");
            for (std::uint32_t i = 0u; i < 8u * nt; ++i) {
              Require(h0[8u * nt + i] == 0.0f && h1[i] == 0.0f,
                      "s37 lc tp top4 empty half zero");
            }
            for (std::size_t i = 0u; i < sum.size(); ++i)
              sum[i] = h0[i] + h1[i];
            for (std::uint32_t t = 0u; t < nt; ++t) {
              float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
              std::int32_t ti[4] = {-1, -1, -1, -1};
              auto merge4 = [&](float cv, std::int32_t ci) {
                if (ci < 0 || ci == ti[0] || ci == ti[1] || ci == ti[2] ||
                    ci == ti[3])
                  return;
                if (!better(cv, ci, tv[3], ti[3])) return;
                if (better(cv, ci, tv[0], ti[0])) {
                  tv[3] = tv[2];
                  ti[3] = ti[2];
                  tv[2] = tv[1];
                  ti[2] = ti[1];
                  tv[1] = tv[0];
                  ti[1] = ti[0];
                  tv[0] = cv;
                  ti[0] = ci;
                } else if (better(cv, ci, tv[1], ti[1])) {
                  tv[3] = tv[2];
                  ti[3] = ti[2];
                  tv[2] = tv[1];
                  ti[2] = ti[1];
                  tv[1] = cv;
                  ti[1] = ci;
                } else if (better(cv, ci, tv[2], ti[2])) {
                  tv[3] = tv[2];
                  ti[3] = ti[2];
                  tv[2] = cv;
                  ti[2] = ci;
                } else {
                  tv[3] = cv;
                  ti[3] = ci;
                }
              };
              for (std::uint32_t s = 0u; s < 4u; ++s) {
                const std::uint32_t vat0 = (2u * s) * nt + t;
                const std::uint32_t iat0 = (2u * s + 1u) * nt + t;
                merge4(sum[vat0], dec_idx(sum[iat0], 0));
                const std::uint32_t vat1 = (8u + 2u * s) * nt + t;
                const std::uint32_t iat1 = (8u + 2u * s + 1u) * nt + t;
                merge4(sum[vat1],
                       dec_idx(sum[iat1], static_cast<std::int32_t>(rows)));
              }
              for (int s = 0; s < 4; ++s) {
                Require(ti[s] == ref_f_idx[t][s], "s37 lc tp top4 idx");
                Require(near_rel(tv[s], ref_f_val[t][s], 1e-4f),
                        "s37 lc tp top4 val");
              }
              Require(ti[0] == static_cast<std::int32_t>(kDup0) &&
                          ti[1] == static_cast<std::int32_t>(kDup1) &&
                          ti[2] == static_cast<std::int32_t>(rows + kDup0) &&
                          ti[3] == static_cast<std::int32_t>(rows + kDup1),
                      "s37 lc tp top4 tie order");
              for (int a = 0; a < 4; ++a)
                for (int b = a + 1; b < 4; ++b)
                  Require(ti[a] != ti[b], "s37 lc tp top4 distinct");
              Require(ti[0] == f2_i1[t] && ti[1] == f2_i2[t],
                      "s37 lc tp top4[0..1] == top2");
              Require(near_rel(tv[0], f2_v1[t], 1e-4f) &&
                          near_rel(tv[1], f2_v2[t], 1e-4f),
                      "s37 lc tp top4 vals == top2");
            }
          }
        }

        (void)hipFree(d_base);
        (void)hipFree(d_w);
      }
    }

    // Argument validation: null pointers, bad rows/rank_cols/tokens/type/rank,
    // and a block count over the scratch limit.
    float* d_probe = nullptr;
    Require(hipMalloc(&d_probe, 16u) == hipSuccess, "s37 lc probe");
    Require(hy4_dfly21_lc_argmax(30, nullptr, d_lc, d_lc, 0u, nullptr,
                                 60416u, 1u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg null w");
    Require(hy4_dfly21_lc_argmax(30, d_probe, nullptr, d_lc, 0u, nullptr,
                                 60416u, 1u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg null lc");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, nullptr, 0u, nullptr,
                                 60416u, 1u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg null base");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr, 0u,
                                 1u, kRank, d_idx, nullptr, 0u, nullptr) ==
                1,
            "s37 lc arg zero rows");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 60416u, 1u, 127u, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg bad rank_cols");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 60416u, 1u, kRank, d_idx, nullptr, 2u,
                                 nullptr) == 1,
            "s37 lc arg bad rank");
    Require(hy4_dfly21_lc_argmax(1, d_probe, d_lc, d_lc, 0u, nullptr, 60416u,
                                 1u, kRank, d_idx, nullptr, 0u, nullptr) == 1,
            "s37 lc arg bad type");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 60416u, 0u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg zero tokens");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 60416u, 17u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg tokens 17");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 60416u, 1u, kRank, nullptr, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg no output");
    Require(hy4_dfly21_lc_argmax(30, d_probe, d_lc, d_lc, 0u, nullptr,
                                 262145u, 1u, kRank, d_idx, nullptr, 0u,
                                 nullptr) == 1,
            "s37 lc arg too many blocks");
    Require(hy4_dfly21_lc_top2(30, d_probe, d_lc, d_lc, 0u, nullptr, 60416u,
                               17u, kRank, d_i1, d_v1, d_i2, d_v2, nullptr, 0u,
                               nullptr) == 1,
            "s37 lc top2 tokens 17");
    Require(hy4_dfly21_lc_top2(30, d_probe, d_lc, d_lc, 0u, nullptr, 60416u,
                               1u, kRank, nullptr, nullptr, nullptr, nullptr,
                               nullptr, 0u, nullptr) == 1,
            "s37 lc top2 no output");
    Require(hy4_dfly21_lc_top4(30, d_probe, d_lc, d_lc, 0u, nullptr, 60416u,
                               7u, kRank, d_idx, d_val, nullptr, 0u, nullptr) ==
                1,
            "s37 lc top4 tokens 7");
    Require(hy4_dfly21_lc_top4(30, d_probe, d_lc, d_lc, 0u, nullptr, 60416u,
                               1u, kRank, nullptr, nullptr, nullptr, 0u,
                               nullptr) == 1,
            "s37 lc top4 no output");
    (void)hipFree(d_probe);
    (void)hipFree(d_tp1);
    (void)hipFree(d_tp0);
    (void)hipFree(d_v2);
    (void)hipFree(d_v1);
    (void)hipFree(d_i2);
    (void)hipFree(d_i1);
    (void)hipFree(d_val);
    (void)hipFree(d_idx);
    (void)hipFree(d_lc);
  }

  // -------------------------------------------------------------------------
  // 4. Intra-block causal DFly MLA + dfly_cells_causal: single/multi split,
  //    masked (-1) and all-valid selections, future-mask invariance.
  // -------------------------------------------------------------------------
  {
    struct alignas(16) Hy4Q8KvRow {
      std::int8_t qs[512];
      __half scales[16];
      __half kpe[64];
    };
    static_assert(sizeof(Hy4Q8KvRow) == 672u, "s37 q8 kv row size");
    static_assert(offsetof(Hy4Q8KvRow, scales) == 512u,
                  "s37 q8 kv scales offset");
    static_assert(offsetof(Hy4Q8KvRow, kpe) == 544u,
                  "s37 q8 kv kpe offset");

    constexpr std::uint32_t kNs = 3u, kBlk = 8u, kHeads = 16u;
    constexpr std::uint32_t kDk = 576u, kDv = 512u, kRing = 512u;
    constexpr std::uint32_t kRot = 64u;
    constexpr std::uint32_t kMaxSel = 300u;
    const float scale = 1.0f / std::sqrt(256.0f);
    const float theta = 10000.0f, eps = 1e-6f;
    std::uint32_t seed = 0x3740u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return 0.2f * (static_cast<float>(seed & 0xffffu) / 32768.0f - 1.0f);
    };

    const std::size_t q_elems =
        static_cast<std::size_t>(kNs) * kBlk * kHeads * kDk;
    const std::size_t out_elems =
        static_cast<std::size_t>(kNs) * kBlk * kHeads * kDv;
    const std::size_t bkv_elems =
        static_cast<std::size_t>(kNs) * kBlk * kDk;
    std::vector<float> h_sinks(kHeads);
    for (auto& v : h_sinks) v = rnd();
    std::vector<__half> h_qh(q_elems);
    std::vector<float> h_qf(q_elems);
    for (std::size_t i = 0; i < q_elems; ++i) {
      h_qh[i] = __float2half(rnd());
      h_qf[i] = __half2float(h_qh[i]);
    }
    std::vector<__half> h_bkv_base(bkv_elems);
    for (auto& v : h_bkv_base) v = __float2half(rnd());
    std::vector<float> h_norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i)
      h_norm[i] = 0.8f + 0.4f * static_cast<float>(i % 17u) / 16.0f;

    __half *d_qh = nullptr, *d_bkv = nullptr, *d_bkv_pert = nullptr;
    float *d_qf = nullptr, *d_sinks = nullptr;
    std::int32_t* d_cells = nullptr;
    __half* d_keys_pack = nullptr;
    float* d_scores = nullptr;
    float *d_out_f16 = nullptr, *d_out_q8 = nullptr;
    float *d_out_f16_nc = nullptr, *d_out_pert_f16 = nullptr;
    float *d_out_pert_q8 = nullptr;
    float *d_ref_f16 = nullptr, *d_ref_q8 = nullptr;
    float* d_latent = nullptr;
    float* d_norm = nullptr;
    __half* d_kv_state[kNs] = {};
    Hy4Q8KvRow* d_q8_state[kNs] = {};
    std::int32_t* d_sel_state[kNs] = {};

    Require(hipMalloc(&d_qh, h_qh.size() * sizeof(__half)) == hipSuccess,
            "s37 causal qh");
    Require(hipMalloc(&d_qf, h_qf.size() * sizeof(float)) == hipSuccess,
            "s37 causal qf");
    Require(hipMalloc(&d_bkv, h_bkv_base.size() * sizeof(__half)) ==
                hipSuccess,
            "s37 causal bkv");
    Require(hipMalloc(&d_bkv_pert, h_bkv_base.size() * sizeof(__half)) ==
                hipSuccess,
            "s37 causal bkv pert");
    Require(hipMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == hipSuccess,
            "s37 causal sinks");
    Require(hipMalloc(&d_cells,
                      static_cast<std::size_t>(kBlk) * (kMaxSel + kBlk) *
                          sizeof(std::int32_t)) == hipSuccess,
            "s37 causal cells");
    Require(hipMalloc(&d_keys_pack,
                      static_cast<std::size_t>(kMaxSel + kBlk) * kDk *
                          sizeof(__half)) == hipSuccess,
            "s37 causal kpack");
    Require(hipMalloc(&d_scores,
                      static_cast<std::size_t>(kBlk) * kHeads *
                          (kMaxSel + kBlk) * sizeof(float)) == hipSuccess,
            "s37 causal scores");
    Require(hipMalloc(&d_out_f16, out_elems * sizeof(float)) == hipSuccess,
            "s37 causal out f16");
    Require(hipMalloc(&d_out_q8, out_elems * sizeof(float)) == hipSuccess,
            "s37 causal out q8");
    Require(hipMalloc(&d_out_f16_nc, out_elems * sizeof(float)) == hipSuccess,
            "s37 causal out nc");
    Require(hipMalloc(&d_out_pert_f16, out_elems * sizeof(float)) ==
                hipSuccess,
            "s37 causal out pert f16");
    Require(hipMalloc(&d_out_pert_q8, out_elems * sizeof(float)) ==
                hipSuccess,
            "s37 causal out pert q8");
    Require(hipMalloc(&d_ref_f16, out_elems * sizeof(float)) == hipSuccess,
            "s37 causal ref f16");
    Require(hipMalloc(&d_ref_q8, out_elems * sizeof(float)) == hipSuccess,
            "s37 causal ref q8");
    Require(hipMalloc(&d_latent,
                      static_cast<std::size_t>(kRing) * kDk *
                          sizeof(float)) == hipSuccess,
            "s37 causal latent");
    Require(hipMalloc(&d_norm, kDv * sizeof(float)) == hipSuccess,
            "s37 causal norm");
    Require(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * sizeof(__half),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 causal cp qh");
    Require(hipMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 causal cp qf");
    Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 causal cp sinks");
    Require(hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 causal cp norm");

    for (std::uint32_t s = 0; s < kNs; ++s) {
      std::vector<float> h_latent(
          static_cast<std::size_t>(kRing) * kDk);
      for (auto& v : h_latent) v = rnd();
      Require(hipMemcpy(d_latent, h_latent.data(),
                        h_latent.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 causal cp latent");
      Require(hipMalloc(&d_kv_state[s],
                        static_cast<std::size_t>(kRing) * kDk *
                            sizeof(__half)) == hipSuccess,
              "s37 causal kv state");
      Require(hipMalloc(&d_q8_state[s],
                        static_cast<std::size_t>(kRing) *
                            sizeof(Hy4Q8KvRow)) == hipSuccess,
              "s37 causal q8 state");
      Require(hy4_kv_store_ring_f16(
                  d_latent, d_norm, d_kv_state[s], kRing, kDk, kDv, kRot, 0u,
                  0u, kRing, theta, eps) == 1,
              "s37 causal f16 store");
      Require(hy4_kv_store_q8kv(
                  d_latent, d_norm, d_q8_state[s], kRing, kDk, kDv, kRot, 0u,
                  0u, kRing, theta, eps) == 1,
              "s37 causal q8 store");
      Require(hipMalloc(&d_sel_state[s], kMaxSel * sizeof(std::int32_t)) ==
                  hipSuccess,
              "s37 causal sel state");
    }
    Require(hipDeviceSynchronize() == hipSuccess, "s37 causal store sync");

    Hy4DflyMlaMeta meta{};
    Hy4DflyMlaMeta12 meta12{};
    for (std::uint32_t s = 0; s < kNs; ++s) {
      meta.kv_by_session[s] = d_kv_state[s];
      meta.sel_by_session[s] = d_sel_state[s];
      meta12.kv_by_session[s] = d_q8_state[s];
      meta12.sel_by_session[s] = d_sel_state[s];
    }

    // Direct dfly_cells_causal test with -1 selected entries, padded stride,
    // and error validation.
    {
      constexpr std::uint32_t kSelD = 10u, kBlkD = 8u;
      constexpr std::uint32_t kStrideD = kSelD + kBlkD + 4u;
      std::vector<std::int32_t> h_sel_d(kSelD);
      for (std::uint32_t j = 0; j < kSelD; ++j)
        h_sel_d[j] = (j % 4u == 1u) ? -1
                                    : static_cast<std::int32_t>(j * 3u + 7u);
      std::vector<std::int32_t> h_cells_d(kBlkD * kStrideD, 0x5a5a5a5a);
      std::int32_t *d_sel_d = nullptr, *d_cells_d = nullptr;
      Require(hipMalloc(&d_sel_d, kSelD * sizeof(std::int32_t)) == hipSuccess,
              "s37 causal cells direct sel");
      Require(hipMalloc(&d_cells_d, h_cells_d.size() * sizeof(std::int32_t)) ==
                  hipSuccess,
              "s37 causal cells direct buf");
      Require(hipMemcpy(d_sel_d, h_sel_d.data(),
                        kSelD * sizeof(std::int32_t),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 causal cells direct cp sel");
      Require(hy4_dfly_cells_causal(d_sel_d, kSelD, kBlkD, d_cells_d,
                                     kStrideD) == 1,
              "s37 causal cells direct rc");
      Require(hipMemcpy(h_cells_d.data(), d_cells_d,
                        h_cells_d.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 causal cells direct d2h");
      for (std::uint32_t q = 0; q < kBlkD; ++q) {
        for (std::uint32_t col = 0; col < kStrideD; ++col) {
          std::int32_t want = -1;
          if (col < kSelD) {
            want = (h_sel_d[col] < 0) ? -1
                                      : static_cast<std::int32_t>(col);
          } else if (col < kSelD + kBlkD) {
            want = ((col - kSelD) <= q)
                       ? static_cast<std::int32_t>(col)
                       : -1;
          } else {
            want = -1;
          }
          Require(h_cells_d[q * kStrideD + col] == want,
                  "s37 causal cells direct value");
        }
      }
      Require(hy4_dfly_cells_causal(d_sel_d, kSelD, kBlkD, nullptr,
                                     kStrideD) == 0,
              "s37 causal cells direct null");
      Require(hy4_dfly_cells_causal(d_sel_d, kSelD, 0u, d_cells_d, kSelD) ==
                  0,
              "s37 causal cells direct block0");
      Require(hy4_dfly_cells_causal(d_sel_d, kSelD, kBlkD, d_cells_d,
                                     kSelD + kBlkD - 1u) == 0,
              "s37 causal cells direct stride");
      (void)hipFree(d_cells_d);
      (void)hipFree(d_sel_d);
    }

    std::vector<float> got_f16(out_elems), got_q8(out_elems);
    std::vector<float> got_nc(out_elems), ref_f16(out_elems);
    std::vector<float> ref_q8(out_elems);
    std::vector<float> pert_f16(out_elems), pert_q8(out_elems);
    for (std::uint32_t kSel : {64u, 300u}) {
      for (int cv = 0; cv < 2; ++cv) {
        const bool all_valid = (cv == 1);
        for (std::uint32_t s = 0; s < kNs; ++s) {
          std::vector<std::int32_t> h_sel(kSel);
          for (std::uint32_t j = 0; j < kSel; ++j) {
            bool masked = false;
            if (!all_valid) {
              if (s == 0u)
                masked = (j == 3u) || (j == kSel / 2u);
              else if (s == 1u)
                masked = (j == 1u) || (j == kSel - 2u);
              else
                masked = (j == 0u) || (j == kSel / 3u);
            }
            h_sel[j] = masked
                           ? -1
                           : static_cast<std::int32_t>(
                                 (j * 7u + s * 13u) % kRing);
          }
          Require(hipMemcpy(d_sel_state[s], h_sel.data(),
                            kSel * sizeof(std::int32_t),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s37 causal cp sel");
          meta.n_sel[s] = kSel;
          meta12.n_sel[s] = kSel;
        }
        Require(hipMemcpy(d_bkv, h_bkv_base.data(),
                          h_bkv_base.size() * sizeof(__half),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s37 causal cp bkv base");
        Require(hy4_dfly_mla_f16_causal(
                    d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                    d_out_f16, kHeads, kDk, kDv) == 1,
                "s37 causal f16 mla rc");
        Require(hy4_dfly_mla_q8kv_causal(
                    d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                    d_out_q8, kHeads, kDk, kDv) == 1,
                "s37 causal q8 mla rc");
        Require(hy4_dfly_mla_f16(
                    d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                    d_out_f16_nc, kHeads, kDk, kDv) == 1,
                "s37 noncausal f16 mla rc");

        const std::uint32_t stride = kSel + kBlk;
        for (std::uint32_t s = 0; s < kNs; ++s) {
          Require(hy4_dfly_cells_causal(d_sel_state[s], kSel, kBlk,
                                         d_cells, stride) == 1,
                  "s37 causal ref cells");
          Require(hy4_dfly_gather_half(d_kv_state[s], d_sel_state[s], kSel,
                                        kDk, kRing, d_keys_pack) == 1,
                  "s37 causal ref gather f16");
          Require(hipMemcpy(
                      d_keys_pack + static_cast<std::size_t>(kSel) * kDk,
                      d_bkv + static_cast<std::size_t>(s) * kBlk * kDk,
                      static_cast<std::size_t>(kBlk) * kDk *
                          sizeof(__half),
                      hipMemcpyDeviceToDevice) == hipSuccess,
                  "s37 causal ref cp bkv f16");
          for (std::uint32_t q = 0; q < kBlk; ++q) {
            const float* q_row =
                d_qf + (static_cast<std::size_t>(s) * kBlk + q) * kHeads *
                            kDk;
            float* ref_row =
                d_ref_f16 + (static_cast<std::size_t>(s) * kBlk + q) *
                                kHeads * kDv;
            Require(hy4_mla_attention_cells_f16_buf(
                        q_row, d_keys_pack, d_sinks, 1u, stride,
                        d_cells + static_cast<std::size_t>(q) * stride,
                        kHeads, kDk, kDv, scale, ref_row,
                        d_scores) == 1,
                    "s37 causal ref attn f16");
          }
          Require(hy4_dfly_gather_q8kv_to_half(
                      d_q8_state[s], d_sel_state[s], kSel, kDk, kRing,
                      d_keys_pack) == 1,
                  "s37 causal ref gather q8");
          Require(hipMemcpy(
                      d_keys_pack + static_cast<std::size_t>(kSel) * kDk,
                      d_bkv + static_cast<std::size_t>(s) * kBlk * kDk,
                      static_cast<std::size_t>(kBlk) * kDk *
                          sizeof(__half),
                      hipMemcpyDeviceToDevice) == hipSuccess,
                  "s37 causal ref cp bkv q8");
          for (std::uint32_t q = 0; q < kBlk; ++q) {
            const float* q_row =
                d_qf + (static_cast<std::size_t>(s) * kBlk + q) * kHeads *
                            kDk;
            float* ref_row =
                d_ref_q8 + (static_cast<std::size_t>(s) * kBlk + q) *
                               kHeads * kDv;
            Require(hy4_mla_attention_cells_f16_buf(
                        q_row, d_keys_pack, d_sinks, 1u, stride,
                        d_cells + static_cast<std::size_t>(q) * stride,
                        kHeads, kDk, kDv, scale, ref_row,
                        d_scores) == 1,
                    "s37 causal ref attn q8");
          }
        }
        Require(hipDeviceSynchronize() == hipSuccess,
                "s37 causal sync ref");
        Require(hipMemcpy(got_f16.data(), d_out_f16,
                          got_f16.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 causal d2h f16");
        Require(hipMemcpy(got_q8.data(), d_out_q8,
                          got_q8.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 causal d2h q8");
        Require(hipMemcpy(got_nc.data(), d_out_f16_nc,
                          got_nc.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 causal d2h nc");
        Require(hipMemcpy(ref_f16.data(), d_ref_f16,
                          ref_f16.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 causal d2h ref f16");
        Require(hipMemcpy(ref_q8.data(), d_ref_q8,
                          ref_q8.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s37 causal d2h ref q8");

        float max_err_f16 = 0.0f, max_err_q8 = 0.0f;
        for (std::size_t i = 0; i < out_elems; ++i) {
          Require(std::isfinite(got_f16[i]), "s37 causal f16 finite");
          Require(std::isfinite(got_q8[i]), "s37 causal q8 finite");
          max_err_f16 =
              std::fmax(max_err_f16, std::fabs(got_f16[i] - ref_f16[i]));
          max_err_q8 =
              std::fmax(max_err_q8, std::fabs(got_q8[i] - ref_q8[i]));
        }
        Require(max_err_f16 < 2e-3f, "s37 causal f16 max_err");
        Require(max_err_q8 < 1.5e-2f, "s37 causal q8 max_err");

        // Slot 7 attends to the whole block, so the all-valid case must match
        // the non-causal kernel.
        if (all_valid) {
          for (std::uint32_t s = 0; s < kNs; ++s) {
            const std::size_t off =
                (static_cast<std::size_t>(s) * kBlk + (kBlk - 1u)) * kHeads *
                kDv;
            for (std::size_t i = 0; i < kHeads * kDv; ++i) {
              RequireNear(got_f16[off + i], got_nc[off + i], 1e-6f,
                          "s37 causal slot7 == noncausal");
            }
          }
        }

        // Future-mask invariance: perturb block slots q+1..7 for each q in 0..6.
        // Because block-shared WMMA shares KV tiles across all 8 queries,
        // RDNA3.5 v_wmma_f32_16x16x16_f16 aligns exponents within paired K rows
        // (2k, 2k+1), so 0.0h * (val + 5.0f) can perturb even q by 1-2 ULPs
        // (~1.2e-7 at magnitude 0.84; odd q stays 0-bit identical).
        // Require finiteness and <= 1e-6f (matching slot7 == noncausal above).
        for (std::uint32_t q = 0; q + 1u < kBlk; ++q) {
          std::vector<__half> h_bkv_pert = h_bkv_base;
          for (std::uint32_t s = 0; s < kNs; ++s) {
            for (std::uint32_t b = q + 1u; b < kBlk; ++b) {
              const std::size_t row =
                  (static_cast<std::size_t>(s) * kBlk + b) * kDk;
              for (std::uint32_t d = 0; d < kDk; ++d) {
                h_bkv_pert[row + d] = __float2half(
                    __half2float(h_bkv_base[row + d]) + 5.0f);
              }
            }
          }
          Require(hipMemcpy(d_bkv_pert, h_bkv_pert.data(),
                            h_bkv_pert.size() * sizeof(__half),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "s37 causal cp bkv pert");
          Require(hy4_dfly_mla_f16_causal(
                      d_qh, d_bkv_pert, &meta, kNs, kBlk, kRing, d_sinks,
                      scale, d_out_pert_f16, kHeads, kDk, kDv) == 1,
                  "s37 causal pert f16 rc");
          Require(hy4_dfly_mla_q8kv_causal(
                      d_qh, d_bkv_pert, &meta12, kNs, kBlk, kRing, d_sinks,
                      scale, d_out_pert_q8, kHeads, kDk, kDv) == 1,
                  "s37 causal pert q8 rc");
          Require(hipDeviceSynchronize() == hipSuccess,
                  "s37 causal pert sync");
          Require(hipMemcpy(pert_f16.data(), d_out_pert_f16,
                            pert_f16.size() * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s37 causal pert d2h f16");
          Require(hipMemcpy(pert_q8.data(), d_out_pert_q8,
                            pert_q8.size() * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "s37 causal pert d2h q8");
          const std::size_t slice_elems =
              static_cast<std::size_t>(kHeads) * kDv;
          for (std::uint32_t s = 0; s < kNs; ++s) {
            const std::size_t off =
                (static_cast<std::size_t>(s) * kBlk + q) * kHeads * kDv;
            for (std::size_t i = 0; i < slice_elems; ++i) {
              Require(std::isfinite(pert_f16[off + i]),
                      "s37 causal future-mask finite f16");
              Require(std::isfinite(pert_q8[off + i]),
                      "s37 causal future-mask finite q8");
              RequireNear(pert_f16[off + i], got_f16[off + i], 1e-6f,
                          "s37 causal future-mask invariance f16");
              RequireNear(pert_q8[off + i], got_q8[off + i], 1e-6f,
                          "s37 causal future-mask invariance q8");
            }
          }
        }
      }
    }

    // Error validation for the causal MLA entry points.
    Require(hy4_dfly_mla_f16_causal(
                nullptr, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 null q");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, nullptr, &meta, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 null bkv");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, nullptr, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 null meta");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                nullptr, kHeads, kDk, kDv) == 0,
            "s37 causal f16 null out");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, 0u, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 ns0");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, 17u, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 ns17");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, 7u, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 block7");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, 9u, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 block9");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, kBlk, 0u, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s37 causal f16 ring0");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, 512u, kDv) == 0,
            "s37 causal f16 dk");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, 256u) == 0,
            "s37 causal f16 dv");
    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                d_out_f16, 8u, kDk, kDv) == 0,
            "s37 causal f16 heads");
    Require(hy4_dfly_mla_q8kv_causal(
                nullptr, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 null q");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, nullptr, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 null bkv");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, nullptr, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 null meta");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                nullptr, kHeads, kDk, kDv) == 0,
            "s37 causal q8 null out");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, 0u, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 ns0");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, 17u, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 ns17");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, 7u, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 block7");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, 9u, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 block9");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, kBlk, 0u, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s37 causal q8 ring0");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, 512u, kDv) == 0,
            "s37 causal q8 dk");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, 256u) == 0,
            "s37 causal q8 dv");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                d_out_q8, 8u, kDk, kDv) == 0,
            "s37 causal q8 heads");

    for (std::uint32_t s = 0; s < kNs; ++s) {
      (void)hipFree(d_sel_state[s]);
      (void)hipFree(d_q8_state[s]);
      (void)hipFree(d_kv_state[s]);
    }
    (void)hipFree(d_norm);
    (void)hipFree(d_latent);
    (void)hipFree(d_ref_q8);
    (void)hipFree(d_ref_f16);
    (void)hipFree(d_out_pert_q8);
    (void)hipFree(d_out_pert_f16);
    (void)hipFree(d_out_f16_nc);
    (void)hipFree(d_out_q8);
    (void)hipFree(d_out_f16);
    (void)hipFree(d_scores);
    (void)hipFree(d_keys_pack);
    (void)hipFree(d_cells);
    (void)hipFree(d_sinks);
    (void)hipFree(d_qf);
    (void)hipFree(d_bkv_pert);
    (void)hipFree(d_bkv);
    (void)hipFree(d_qh);
  }

  // -------------------------------------------------------------------------
  // 5. hipGraph capture + 4 replays of Step 37 DFly2.1 ops: Sequence A
  //    (na=1, fuse012 -> scale_and_conf -> lc_top4 BF16) and Sequence B
  //    (na=4, scale_and_conf -> lc_top2 Q8_0 with base_map).
  // -------------------------------------------------------------------------
  {
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    static_assert(sizeof(Q8Blk) == 34u, "s37 graph q8blk layout");

    constexpr std::uint32_t kHidden = 3072u, kRank = 128u;
    constexpr std::uint32_t kCols = 3072u, kRows = 4131u;
    constexpr std::uint32_t kBaseRows = 16u, kBlock = 8u;
    constexpr std::uint32_t kNsA = 1u, kNaA = 1u, kNaB = 4u;

    std::uint32_t seed = 0x3750u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
             8388608.0f;
    };

    std::vector<std::uint16_t> h_w_bf(
        static_cast<std::size_t>(kRows) * kRank);
    for (auto& v : h_w_bf) {
      const float w = 0.0625f * rnd();
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &w, 4u);
      v = static_cast<std::uint16_t>(bits >> 16);
    }
    std::vector<Q8Blk> h_w_q8(static_cast<std::size_t>(kRows) * 4u);
    for (std::uint32_t r = 0; r < kRows; ++r) {
      for (std::uint32_t b = 0; b < 4u; ++b) {
        Q8Blk& blk = h_w_q8[static_cast<std::size_t>(r) * 4u + b];
        const float d = 0.001f * (1.0f + std::fabs(rnd()));
        blk.d = __float2half(d);
        for (int i = 0; i < 32; ++i) {
          const int q = static_cast<int>(std::lrintf(55.0f * rnd()));
          blk.qs[i] = static_cast<std::int8_t>(
              std::max(-127, std::min(127, q)));
        }
      }
    }

    const std::size_t x_a_n =
        static_cast<std::size_t>(kNsA) * kBlock * kCols;
    std::vector<float> h_x_a(x_a_n), h_f_a(kNsA * kCols);
    std::vector<float> h_g0_a(kCols), h_g1_a(kCols), h_g2_a(kCols);
    std::vector<float> h_lc_a(kNaA * kRank),
        h_hs_a(kNaA * kHidden), h_cw_a(kHidden + kRank);
    std::vector<float> h_base_a(kBaseRows * kRows);
    std::vector<float> h_lc_b(kNaB * kRank),
        h_hs_b(kNaB * kHidden), h_cw_b(kHidden + kRank);
    std::vector<float> h_base_b(kBaseRows * kRows);

    float *d_x_a = nullptr, *d_f_a = nullptr;
    float *d_g0_a = nullptr, *d_g1_a = nullptr, *d_g2_a = nullptr;
    float *d_lc_a = nullptr, *d_hs_a = nullptr, *d_cw_a = nullptr;
    float *d_conf_a = nullptr, *d_tp_a = nullptr, *d_base_a = nullptr;
    void* d_w_a = nullptr;
    float *d_lc_b = nullptr, *d_hs_b = nullptr, *d_cw_b = nullptr;
    float *d_conf_b = nullptr, *d_tp_b = nullptr, *d_base_b = nullptr;
    void* d_w_b = nullptr;
    Require(hipMalloc(&d_x_a, h_x_a.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_x_a");
    Require(hipMalloc(&d_f_a, h_f_a.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_f_a");
    Require(hipMalloc(&d_g0_a, kCols * sizeof(float)) == hipSuccess,
            "s37 graph d_g0");
    Require(hipMalloc(&d_g1_a, kCols * sizeof(float)) == hipSuccess,
            "s37 graph d_g1");
    Require(hipMalloc(&d_g2_a, kCols * sizeof(float)) == hipSuccess,
            "s37 graph d_g2");
    Require(hipMalloc(&d_lc_a, h_lc_a.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_lc_a");
    Require(hipMalloc(&d_hs_a, h_hs_a.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_hs_a");
    Require(hipMalloc(&d_cw_a, h_cw_a.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_cw_a");
    Require(hipMalloc(&d_conf_a, kNaA * sizeof(float)) == hipSuccess,
            "s37 graph d_conf_a");
    Require(hipMalloc(&d_tp_a, 16u * kNaA * sizeof(float)) == hipSuccess,
            "s37 graph d_tp_a");
    Require(hipMalloc(&d_base_a, h_base_a.size() * sizeof(float)) ==
                hipSuccess,
            "s37 graph d_base_a");
    Require(hipMalloc(&d_w_a,
                      static_cast<std::size_t>(kRows) * kRank * 2u) ==
                hipSuccess,
            "s37 graph d_w_a");
    Require(hipMalloc(&d_lc_b, h_lc_b.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_lc_b");
    Require(hipMalloc(&d_hs_b, h_hs_b.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_hs_b");
    Require(hipMalloc(&d_cw_b, h_cw_b.size() * sizeof(float)) == hipSuccess,
            "s37 graph d_cw_b");
    Require(hipMalloc(&d_conf_b, kNaB * sizeof(float)) == hipSuccess,
            "s37 graph d_conf_b");
    Require(hipMalloc(&d_tp_b, 16u * kNaB * sizeof(float)) == hipSuccess,
            "s37 graph d_tp_b");
    Require(hipMalloc(&d_base_b, h_base_b.size() * sizeof(float)) ==
                hipSuccess,
            "s37 graph d_base_b");
    Require(hipMalloc(&d_w_b, h_w_q8.size() * sizeof(Q8Blk)) == hipSuccess,
            "s37 graph d_w_b");
    Require(hipMemcpy(d_w_a, h_w_bf.data(), h_w_bf.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 graph cp w_a");
    Require(hipMemcpy(d_w_b, h_w_q8.data(),
                      h_w_q8.size() * sizeof(Q8Blk),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s37 graph cp w_b");

    Hy4Dfly21BaseMap bmap_host{};
    for (std::uint32_t j = 0; j < 12u; ++j)
      bmap_host.row[j] = (j * 3u + 1u) % kBaseRows;
    const float slot_scale = 0.37f;

    auto fill_payload = [&](std::uint32_t iter) {
      const float boost = 1.0f + 0.1f * static_cast<float>(iter);
      for (auto& v : h_x_a) v = boost * 0.4f * rnd();
      for (auto& v : h_f_a) v = 0.35f * rnd();
      for (auto& v : h_g0_a) v = 0.5f * rnd();
      for (auto& v : h_g1_a) v = 0.45f * rnd();
      for (auto& v : h_g2_a) v = 0.4f * rnd();
      for (auto& v : h_lc_a) v = 0.5f * rnd();
      for (auto& v : h_hs_a) v = 0.25f * rnd();
      for (auto& v : h_cw_a) v = 0.3f * rnd();
      for (auto& v : h_base_a) v = 2.0f * rnd();
      for (auto& v : h_lc_b) v = 0.5f * rnd();
      for (auto& v : h_hs_b) v = 0.25f * rnd();
      for (auto& v : h_cw_b) v = 0.3f * rnd();
      for (auto& v : h_base_b) v = 2.0f * rnd();
    };

    auto copy_inputs_a = [&]() {
      Require(hipMemcpy(d_x_a, h_x_a.data(), h_x_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp x_a");
      Require(hipMemcpy(d_f_a, h_f_a.data(), h_f_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp f_a");
      Require(hipMemcpy(d_g0_a, h_g0_a.data(),
                        h_g0_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp g0");
      Require(hipMemcpy(d_g1_a, h_g1_a.data(),
                        h_g1_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp g1");
      Require(hipMemcpy(d_g2_a, h_g2_a.data(),
                        h_g2_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp g2");
      Require(hipMemcpy(d_lc_a, h_lc_a.data(),
                        h_lc_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp lc_a");
      Require(hipMemcpy(d_hs_a, h_hs_a.data(),
                        h_hs_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp hs_a");
      Require(hipMemcpy(d_cw_a, h_cw_a.data(),
                        h_cw_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp cw_a");
      Require(hipMemcpy(d_base_a, h_base_a.data(),
                        h_base_a.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp base_a");
    };
    auto clobber_outputs_a = [&]() {
      Require(hipMemset(d_conf_a, 0xA5, kNaA * sizeof(float)) == hipSuccess,
              "s37 graph clobber conf_a");
      Require(hipMemset(d_tp_a, 0xA5, 16u * kNaA * sizeof(float)) ==
                  hipSuccess,
              "s37 graph clobber tp_a");
    };
    auto copy_inputs_b = [&]() {
      Require(hipMemcpy(d_lc_b, h_lc_b.data(),
                        h_lc_b.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp lc_b");
      Require(hipMemcpy(d_hs_b, h_hs_b.data(),
                        h_hs_b.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp hs_b");
      Require(hipMemcpy(d_cw_b, h_cw_b.data(),
                        h_cw_b.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp cw_b");
      Require(hipMemcpy(d_base_b, h_base_b.data(),
                        h_base_b.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s37 graph cp base_b");
    };
    auto clobber_outputs_b = [&]() {
      Require(hipMemset(d_conf_b, 0xA5, kNaB * sizeof(float)) == hipSuccess,
              "s37 graph clobber conf_b");
      Require(hipMemset(d_tp_b, 0xA5, 16u * kNaB * sizeof(float)) ==
                  hipSuccess,
              "s37 graph clobber tp_b");
    };

    auto enqueue_a = [&](hipStream_t stream) {
      Require(hy4_dfly_fuse012_gate_batch(
                  d_x_a, d_f_a, d_g0_a, d_g1_a, d_g2_a, kNsA, kBlock,
                  kCols, stream) == 1,
              "s37 graph fuse012 rc");
      Require(hy4_dfly21_scale_and_conf(
                  d_lc_a, slot_scale, d_hs_a, d_cw_a, d_conf_a, 1, kNaA,
                  kHidden, kRank, stream) == 0,
              "s37 graph scale_and_conf A rc");
      Require(hy4_dfly21_lc_top4(
                  30, d_w_a, d_lc_a, d_base_a, 5u, nullptr, kRows, kNaA,
                  kRank, nullptr, nullptr, d_tp_a, 0u, stream) == 0,
              "s37 graph lc_top4 rc");
    };
    auto enqueue_b = [&](hipStream_t stream) {
      Require(hy4_dfly21_scale_and_conf(
                  d_lc_b, slot_scale, d_hs_b, d_cw_b, d_conf_b, 1, kNaB,
                  kHidden, kRank, stream) == 0,
              "s37 graph scale_and_conf B rc");
      Require(hy4_dfly21_lc_top2(
                  8, d_w_b, d_lc_b, d_base_b, 0u, &bmap_host, kRows, kNaB,
                  kRank, nullptr, nullptr, nullptr, nullptr, d_tp_b, 1u,
                  stream) == 0,
              "s37 graph lc_top2 rc");
    };

    auto read_a = [&](std::vector<float>& out_x,
                      std::vector<float>& out_lc,
                      std::vector<float>& out_conf,
                      std::vector<float>& out_tp) {
      out_x.resize(x_a_n);
      out_lc.resize(h_lc_a.size());
      out_conf.resize(kNaA);
      out_tp.resize(16u * kNaA);
      Require(hipMemcpy(out_x.data(), d_x_a,
                        out_x.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h x_a");
      Require(hipMemcpy(out_lc.data(), d_lc_a,
                        out_lc.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h lc_a");
      Require(hipMemcpy(out_conf.data(), d_conf_a,
                        out_conf.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h conf_a");
      Require(hipMemcpy(out_tp.data(), d_tp_a,
                        out_tp.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h tp_a");
    };
    auto read_b = [&](std::vector<float>& out_lc,
                      std::vector<float>& out_conf,
                      std::vector<float>& out_tp) {
      out_lc.resize(h_lc_b.size());
      out_conf.resize(kNaB);
      out_tp.resize(8u * kNaB);
      Require(hipMemcpy(out_lc.data(), d_lc_b,
                        out_lc.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h lc_b");
      Require(hipMemcpy(out_conf.data(), d_conf_b,
                        out_conf.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h conf_b");
      Require(hipMemcpy(out_tp.data(), d_tp_b,
                        out_tp.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s37 graph d2h tp_b");
    };

    // Warm both sequences (and the shared head scratch) before capture.
    fill_payload(0u);
    copy_inputs_a();
    clobber_outputs_a();
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph warm sync A0");
    enqueue_a(nullptr);
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph warm sync A");
    copy_inputs_b();
    clobber_outputs_b();
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph warm sync B0");
    enqueue_b(nullptr);
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph warm sync B");

    hipStream_t stream = nullptr;
    Require(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) ==
                hipSuccess,
            "s37 graph stream create");
    hipGraph_t graph_a = nullptr, graph_b = nullptr;
    hipGraphExec_t exec_a = nullptr, exec_b = nullptr;
    Require(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) ==
                hipSuccess,
            "s37 graph begin capture A");
    enqueue_a(stream);
    Require(hipStreamEndCapture(stream, &graph_a) == hipSuccess,
            "s37 graph end capture A");
    Require(hipGraphInstantiate(&exec_a, graph_a, nullptr, nullptr, 0) ==
                hipSuccess,
            "s37 graph instantiate A");
    Require(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) ==
                hipSuccess,
            "s37 graph begin capture B");
    enqueue_b(stream);
    Require(hipStreamEndCapture(stream, &graph_b) == hipSuccess,
            "s37 graph end capture B");
    Require(hipGraphInstantiate(&exec_b, graph_b, nullptr, nullptr, 0) ==
                hipSuccess,
            "s37 graph instantiate B");

    for (std::uint32_t iter = 0; iter < 4u; ++iter) {
      fill_payload(iter);

      // Sequence A: eager reference, then captured graph on the same payload.
      copy_inputs_a();
      clobber_outputs_a();
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync eager A0");
      enqueue_a(nullptr);
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync eager A");
      std::vector<float> eager_x, eager_lc, eager_conf, eager_tp;
      read_a(eager_x, eager_lc, eager_conf, eager_tp);
      copy_inputs_a();
      clobber_outputs_a();
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync launch A0");
      Require(hipGraphLaunch(exec_a, stream) == hipSuccess,
              "s37 graph launch A");
      Require(hipStreamSynchronize(stream) == hipSuccess,
              "s37 graph stream sync A");
      std::vector<float> graph_x, graph_lc, graph_conf, graph_tp;
      read_a(graph_x, graph_lc, graph_conf, graph_tp);
      Require(std::memcmp(eager_x.data(), graph_x.data(),
                          eager_x.size() * sizeof(float)) == 0,
              "s37 graph A x parity");
      Require(std::memcmp(eager_lc.data(), graph_lc.data(),
                          eager_lc.size() * sizeof(float)) == 0,
              "s37 graph A lc parity");
      Require(std::memcmp(eager_conf.data(), graph_conf.data(),
                          eager_conf.size() * sizeof(float)) == 0,
              "s37 graph A conf parity");
      Require(std::memcmp(eager_tp.data(), graph_tp.data(),
                          eager_tp.size() * sizeof(float)) == 0,
              "s37 graph A tp parity");

      // Sequence B: eager reference, then captured graph on the same payload.
      copy_inputs_b();
      clobber_outputs_b();
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync eager B0");
      enqueue_b(nullptr);
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync eager B");
      std::vector<float> eager_lc_b, eager_conf_b, eager_tp_b;
      read_b(eager_lc_b, eager_conf_b, eager_tp_b);
      copy_inputs_b();
      clobber_outputs_b();
      Require(hipDeviceSynchronize() == hipSuccess, "s37 graph sync launch B0");
      Require(hipGraphLaunch(exec_b, stream) == hipSuccess,
              "s37 graph launch B");
      Require(hipStreamSynchronize(stream) == hipSuccess,
              "s37 graph stream sync B");
      std::vector<float> graph_lc_b, graph_conf_b, graph_tp_b;
      read_b(graph_lc_b, graph_conf_b, graph_tp_b);
      Require(std::memcmp(eager_lc_b.data(), graph_lc_b.data(),
                          eager_lc_b.size() * sizeof(float)) == 0,
              "s37 graph B lc parity");
      Require(std::memcmp(eager_conf_b.data(), graph_conf_b.data(),
                          eager_conf_b.size() * sizeof(float)) == 0,
              "s37 graph B conf parity");
      Require(std::memcmp(eager_tp_b.data(), graph_tp_b.data(),
                          eager_tp_b.size() * sizeof(float)) == 0,
              "s37 graph B tp parity");
    }

    // Return-code checks again after verifying all graph replays.
    fill_payload(4u);
    copy_inputs_a();
    clobber_outputs_a();
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph final sync A0");
    enqueue_a(nullptr);
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph final sync A");
    copy_inputs_b();
    clobber_outputs_b();
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph final sync B0");
    enqueue_b(nullptr);
    Require(hipDeviceSynchronize() == hipSuccess, "s37 graph final sync B");

    Require(hipGraphExecDestroy(exec_a) == hipSuccess,
            "s37 graph destroy exec A");
    Require(hipGraphDestroy(graph_a) == hipSuccess,
            "s37 graph destroy graph A");
    Require(hipGraphExecDestroy(exec_b) == hipSuccess,
            "s37 graph destroy exec B");
    Require(hipGraphDestroy(graph_b) == hipSuccess,
            "s37 graph destroy graph B");
    Require(hipStreamDestroy(stream) == hipSuccess,
            "s37 graph destroy stream");

    (void)hipFree(d_w_b);
    (void)hipFree(d_base_b);
    (void)hipFree(d_tp_b);
    (void)hipFree(d_conf_b);
    (void)hipFree(d_cw_b);
    (void)hipFree(d_hs_b);
    (void)hipFree(d_lc_b);
    (void)hipFree(d_w_a);
    (void)hipFree(d_base_a);
    (void)hipFree(d_tp_a);
    (void)hipFree(d_conf_a);
    (void)hipFree(d_cw_a);
    (void)hipFree(d_hs_a);
    (void)hipFree(d_lc_a);
    (void)hipFree(d_g2_a);
    (void)hipFree(d_g1_a);
    (void)hipFree(d_g0_a);
    (void)hipFree(d_f_a);
    (void)hipFree(d_x_a);
  }
}

void TestStep38BatchGraphOps() {
  constexpr std::uint32_t kHidden = 3072u;
  constexpr std::uint32_t kRank = 128u;
  constexpr std::uint32_t kRows = 4131u;
  constexpr std::uint32_t kBaseRows = 16u;
  constexpr std::uint32_t kVocab = 64u;
  constexpr std::uint32_t kBlock = 8u;
  constexpr std::uint32_t kSlotK = 2u;
  constexpr std::uint32_t kNaMax = 12u;
  constexpr float kEps = 1e-6f;

  // -------------------------------------------------------------------------
  // 1. hy4_f32_to_f16_flat_stream: non-zero stream 0-bit parity vs flat.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint64_t kN = 16384u + 37u;
    std::vector<float> h_src(kN);
    std::uint32_t seed = 0x3801u;
    for (auto& v : h_src) {
      seed = seed * 1664525u + 1013904223u;
      v = static_cast<float>(static_cast<std::int32_t>(seed)) / 2147483648.0f;
    }
    float* d_src = nullptr;
    __half* d_ref = nullptr;
    __half* d_stream = nullptr;
    Require(hipMalloc(&d_src, kN * sizeof(float)) == hipSuccess,
            "s38 f32 d_src");
    Require(hipMalloc(&d_ref, kN * sizeof(__half)) == hipSuccess,
            "s38 f32 d_ref");
    Require(hipMalloc(&d_stream, kN * sizeof(__half)) == hipSuccess,
            "s38 f32 d_stream");
    Require(hipMemcpy(d_src, h_src.data(), kN * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 f32 cp src");
    hipStream_t stream = nullptr;
    Require(hipStreamCreate(&stream) == hipSuccess, "s38 f32 stream");
    Require(hy4_f32_to_f16_flat(d_src, d_ref, kN) == 1,
            "s38 f32 flat rc");
    Require(hy4_f32_to_f16_flat_stream(d_src, d_stream, kN, stream) == 1,
            "s38 f32 stream rc");
    Require(hipStreamSynchronize(stream) == hipSuccess, "s38 f32 sync");
    Require(hipDeviceSynchronize() == hipSuccess, "s38 f32 device sync");
    std::vector<__half> h_ref(kN), h_got(kN);
    Require(hipMemcpy(h_ref.data(), d_ref, kN * sizeof(__half),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s38 f32 d2h ref");
    Require(hipMemcpy(h_got.data(), d_stream, kN * sizeof(__half),
                      hipMemcpyDeviceToHost) == hipSuccess,
            "s38 f32 d2h stream");
    Require(std::memcmp(h_ref.data(), h_got.data(), kN * sizeof(__half)) == 0,
            "s38 f32 stream parity");
    Require(hy4_f32_to_f16_flat_stream(nullptr, d_stream, kN, stream) == 0,
            "s38 f32 null src");
    Require(hy4_f32_to_f16_flat_stream(d_src, nullptr, kN, stream) == 0,
            "s38 f32 null dst");
    Require(hy4_f32_to_f16_flat_stream(d_src, d_stream, 0u, stream) == 0,
            "s38 f32 count zero");
    Require(hipStreamDestroy(stream) == hipSuccess, "s38 f32 destroy");
    (void)hipFree(d_stream);
    (void)hipFree(d_ref);
    (void)hipFree(d_src);
  }

  // -------------------------------------------------------------------------
  // 2. hy4_dfly_slot_prep_batch_dev: mapped meta eager 0-bit parity for
  //    na = 1, 6, 12, checking both hs_out and cat_out.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kSess = 12u;
    std::uint32_t seed = 0x3810u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
                 8388608.0f *
             2.0f;
    };
    std::vector<float> h_xn(static_cast<std::size_t>(kSess) * kBlock *
                            kHidden);
    std::vector<float> h_emb(static_cast<std::size_t>(kVocab) * kHidden);
    std::vector<float> h_hn(kHidden), h_en(kHidden);
    for (auto& v : h_xn) v = 0.5f * rnd();
    for (auto& v : h_emb) v = 0.3f * rnd();
    for (std::uint32_t i = 0; i < kHidden; ++i) {
      h_hn[i] = 0.9f + 0.001f * static_cast<float>(i % 17u);
      h_en[i] = 1.1f - 0.001f * static_cast<float>(i % 13u);
    }
    float *d_xn = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_en = nullptr;
    float *d_hs_ref = nullptr, *d_hs_dev = nullptr;
    float *d_cat_ref = nullptr, *d_cat_dev = nullptr;
    Require(hipMalloc(&d_xn, h_xn.size() * sizeof(float)) == hipSuccess,
            "s38 slot d_xn");
    Require(hipMalloc(&d_emb, h_emb.size() * sizeof(float)) == hipSuccess,
            "s38 slot d_emb");
    Require(hipMalloc(&d_hn, kHidden * sizeof(float)) == hipSuccess,
            "s38 slot d_hn");
    Require(hipMalloc(&d_en, kHidden * sizeof(float)) == hipSuccess,
            "s38 slot d_en");
    Require(hipMalloc(&d_hs_ref,
                      static_cast<std::size_t>(kNaMax) * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 slot d_hs_ref");
    Require(hipMalloc(&d_hs_dev,
                      static_cast<std::size_t>(kNaMax) * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 slot d_hs_dev");
    Require(hipMalloc(&d_cat_ref,
                      static_cast<std::size_t>(kNaMax) * 2u * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 slot d_cat_ref");
    Require(hipMalloc(&d_cat_dev,
                      static_cast<std::size_t>(kNaMax) * 2u * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 slot d_cat_dev");
    Require(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 slot cp xn");
    Require(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 slot cp emb");
    Require(hipMemcpy(d_hn, h_hn.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 slot cp hn");
    Require(hipMemcpy(d_en, h_en.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 slot cp en");

    Hy4DflySlotMeta* h_meta = nullptr;
    void* d_meta_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_meta),
                          sizeof(Hy4DflySlotMeta),
                          hipHostMallocMapped) == hipSuccess,
            "s38 slot mapped meta");
    Require(hipHostGetDevicePointer(&d_meta_void, h_meta, 0) == hipSuccess,
            "s38 slot mapped meta dev ptr");
    const Hy4DflySlotMeta* d_meta =
        static_cast<const Hy4DflySlotMeta*>(d_meta_void);
    auto read_bytes = [&](const void* dev, std::size_t bytes,
                          const char* what) {
      std::vector<unsigned char> out(bytes);
      Require(hipMemcpy(out.data(), dev, bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      return out;
    };
    for (std::uint32_t na : {1u, 6u, 12u}) {
      for (std::uint32_t j = 0; j < kNaMax; ++j) {
        h_meta->active[j] = (j * 5u + na) % kSess;
        h_meta->prev_tokens[j] = static_cast<std::int32_t>(
                                     (j * 11u + na * 3u) % (kVocab + 2u)) -
                                 1;
      }
      const Hy4DflySlotMeta meta_copy = *h_meta;
      const std::size_t hs_bytes =
          static_cast<std::size_t>(na) * kHidden * sizeof(float);
      const std::size_t cat_bytes =
          static_cast<std::size_t>(na) * 2u * kHidden * sizeof(float);
      Require(hipMemset(d_hs_ref, 0xA5, hs_bytes) == hipSuccess,
              "s38 slot clobber hs_ref");
      Require(hipMemset(d_hs_dev, 0xA5, hs_bytes) == hipSuccess,
              "s38 slot clobber hs_dev");
      Require(hipMemset(d_cat_ref, 0xA5, cat_bytes) == hipSuccess,
              "s38 slot clobber cat_ref");
      Require(hipMemset(d_cat_dev, 0xA5, cat_bytes) == hipSuccess,
              "s38 slot clobber cat_dev");
      Require(hy4_dfly_slot_prep_batch(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, &meta_copy,
                  na, kBlock, kSlotK, kHidden, kEps, d_hs_ref, d_cat_ref,
                  nullptr) == 1,
              "s38 slot ref rc");
      Require(hy4_dfly_slot_prep_batch_dev(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta, na, kBlock,
                  kSlotK, kHidden, kEps, d_hs_dev, d_cat_dev, nullptr) == 1,
              "s38 slot dev rc");
      Require(hipDeviceSynchronize() == hipSuccess, "s38 slot sync");
      const auto hs_ref = read_bytes(d_hs_ref, hs_bytes, "s38 slot d2h hs_ref");
      const auto hs_dev = read_bytes(d_hs_dev, hs_bytes, "s38 slot d2h hs_dev");
      const auto cat_ref =
          read_bytes(d_cat_ref, cat_bytes, "s38 slot d2h cat_ref");
      const auto cat_dev =
          read_bytes(d_cat_dev, cat_bytes, "s38 slot d2h cat_dev");
      Require(std::memcmp(hs_ref.data(), hs_dev.data(), hs_bytes) == 0,
              "s38 slot hs parity");
      Require(std::memcmp(cat_ref.data(), cat_dev.data(), cat_bytes) == 0,
              "s38 slot cat parity");
    }
    Require(hy4_dfly_slot_prep_batch_dev(
                d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, 1u, kBlock,
                kSlotK, kHidden, kEps, d_hs_dev, d_cat_dev, nullptr) == 0,
            "s38 slot dev null meta");
    (void)hipHostFree(h_meta);
    (void)hipFree(d_cat_dev);
    (void)hipFree(d_cat_ref);
    (void)hipFree(d_hs_dev);
    (void)hipFree(d_hs_ref);
    (void)hipFree(d_en);
    (void)hipFree(d_hn);
    (void)hipFree(d_emb);
    (void)hipFree(d_xn);
  }

  // -------------------------------------------------------------------------
  // 3. hy4_dfly21_lc_{argmax,top2}_dev: BF16 and Q8_0, na = 1, 6, 12,
  //    single-GPU and TP2 tp_buf rank 0/1 eager 0-bit parity.
  // -------------------------------------------------------------------------
  {
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    static_assert(sizeof(Q8Blk) == 34u, "s38 q8blk layout");
    const std::uint32_t full_rows = 2u * kRows;
    std::uint32_t seed = 0x3820u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
             8388608.0f;
    };
    std::vector<float> h_lc(static_cast<std::size_t>(kNaMax) * kRank);
    for (auto& v : h_lc) v = 0.5f * rnd();
    std::vector<float> h_base(static_cast<std::size_t>(kBaseRows) * kRows);
    for (auto& v : h_base) v = 2.0f * rnd();
    float* d_lc = nullptr;
    float* d_base = nullptr;
    Require(hipMalloc(&d_lc, h_lc.size() * sizeof(float)) == hipSuccess,
            "s38 lc d_lc");
    Require(hipMalloc(&d_base, h_base.size() * sizeof(float)) == hipSuccess,
            "s38 lc d_base");
    Require(hipMemcpy(d_lc, h_lc.data(), h_lc.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 lc cp lc");
    Require(hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 lc cp base");

    std::uint32_t* h_base_rows = nullptr;
    void* d_base_rows_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_base_rows),
                          kNaMax * sizeof(std::uint32_t),
                          hipHostMallocMapped) == hipSuccess,
            "s38 lc mapped base rows");
    Require(hipHostGetDevicePointer(&d_base_rows_void, h_base_rows, 0) ==
                hipSuccess,
            "s38 lc mapped base rows dev ptr");
    const std::uint32_t* d_base_rows =
        static_cast<const std::uint32_t*>(d_base_rows_void);

    std::int32_t *d_arg_ref = nullptr, *d_arg_dev = nullptr;
    std::int32_t *d_i1_ref = nullptr, *d_i2_ref = nullptr;
    std::int32_t *d_i1_dev = nullptr, *d_i2_dev = nullptr;
    float *d_v1_ref = nullptr, *d_v2_ref = nullptr;
    float *d_v1_dev = nullptr, *d_v2_dev = nullptr;
    float *d_tpa_ref0 = nullptr, *d_tpa_ref1 = nullptr;
    float *d_tpa_dev0 = nullptr, *d_tpa_dev1 = nullptr;
    float *d_tp2_ref0 = nullptr, *d_tp2_ref1 = nullptr;
    float *d_tp2_dev0 = nullptr, *d_tp2_dev1 = nullptr;
    const std::size_t idx_bytes =
        static_cast<std::size_t>(kNaMax) * sizeof(std::int32_t);
    const std::size_t val_bytes =
        static_cast<std::size_t>(kNaMax) * sizeof(float);
    const std::size_t tpa_alloc =
        static_cast<std::size_t>(4u * kNaMax) * sizeof(float);
    const std::size_t tp2_alloc =
        static_cast<std::size_t>(8u * kNaMax) * sizeof(float);
    Require(hipMalloc(&d_arg_ref, idx_bytes) == hipSuccess,
            "s38 lc d_arg_ref");
    Require(hipMalloc(&d_arg_dev, idx_bytes) == hipSuccess,
            "s38 lc d_arg_dev");
    Require(hipMalloc(&d_i1_ref, idx_bytes) == hipSuccess,
            "s38 lc d_i1_ref");
    Require(hipMalloc(&d_i2_ref, idx_bytes) == hipSuccess,
            "s38 lc d_i2_ref");
    Require(hipMalloc(&d_i1_dev, idx_bytes) == hipSuccess,
            "s38 lc d_i1_dev");
    Require(hipMalloc(&d_i2_dev, idx_bytes) == hipSuccess,
            "s38 lc d_i2_dev");
    Require(hipMalloc(&d_v1_ref, val_bytes) == hipSuccess,
            "s38 lc d_v1_ref");
    Require(hipMalloc(&d_v2_ref, val_bytes) == hipSuccess,
            "s38 lc d_v2_ref");
    Require(hipMalloc(&d_v1_dev, val_bytes) == hipSuccess,
            "s38 lc d_v1_dev");
    Require(hipMalloc(&d_v2_dev, val_bytes) == hipSuccess,
            "s38 lc d_v2_dev");
    Require(hipMalloc(&d_tpa_ref0, tpa_alloc) == hipSuccess,
            "s38 lc d_tpa_ref0");
    Require(hipMalloc(&d_tpa_ref1, tpa_alloc) == hipSuccess,
            "s38 lc d_tpa_ref1");
    Require(hipMalloc(&d_tpa_dev0, tpa_alloc) == hipSuccess,
            "s38 lc d_tpa_dev0");
    Require(hipMalloc(&d_tpa_dev1, tpa_alloc) == hipSuccess,
            "s38 lc d_tpa_dev1");
    Require(hipMalloc(&d_tp2_ref0, tp2_alloc) == hipSuccess,
            "s38 lc d_tp2_ref0");
    Require(hipMalloc(&d_tp2_ref1, tp2_alloc) == hipSuccess,
            "s38 lc d_tp2_ref1");
    Require(hipMalloc(&d_tp2_dev0, tp2_alloc) == hipSuccess,
            "s38 lc d_tp2_dev0");
    Require(hipMalloc(&d_tp2_dev1, tp2_alloc) == hipSuccess,
            "s38 lc d_tp2_dev1");

    auto read_bytes = [&](const void* dev, std::size_t bytes,
                          const char* what) {
      std::vector<unsigned char> out(bytes);
      Require(hipMemcpy(out.data(), dev, bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      return out;
    };
    auto require_same = [](const std::vector<unsigned char>& a,
                           const std::vector<unsigned char>& b,
                           const char* what) {
      Require(a.size() == b.size() &&
                  std::memcmp(a.data(), b.data(), a.size()) == 0,
              what);
    };

    for (int type : {30, 8}) {
      const std::size_t row_bytes =
          (type == 30) ? static_cast<std::size_t>(kRank) * 2u
                       : 4u * sizeof(Q8Blk);
      std::uint32_t wseed = 0x3821u + static_cast<std::uint32_t>(type) * 131u;
      auto wrnd = [&]() {
        wseed = wseed * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<std::int32_t>(wseed >> 8) -
                                  8388608) /
               8388608.0f;
      };
      std::vector<std::uint16_t> h_bf;
      std::vector<Q8Blk> h_q8;
      if (type == 30) {
        h_bf.resize(static_cast<std::size_t>(full_rows) * kRank);
        for (auto& v : h_bf) {
          const float w = 0.0625f * wrnd();
          std::uint32_t bits = 0u;
          std::memcpy(&bits, &w, sizeof(bits));
          v = static_cast<std::uint16_t>(bits >> 16);
        }
      } else {
        h_q8.resize(static_cast<std::size_t>(full_rows) * 4u);
        for (Q8Blk& blk : h_q8) {
          blk.d = __float2half(0.001f * (1.0f + std::fabs(wrnd())));
          for (int i = 0; i < 32; ++i) {
            const int q = static_cast<int>(std::lrintf(55.0f * wrnd()));
            blk.qs[i] = static_cast<std::int8_t>(
                std::max(-127, std::min(127, q)));
          }
        }
      }
      void* d_w = nullptr;
      Require(hipMalloc(&d_w,
                        static_cast<std::size_t>(full_rows) * row_bytes) ==
                    hipSuccess,
                "s38 lc d_w");
      if (type == 30) {
        Require(hipMemcpy(d_w, h_bf.data(), h_bf.size() * 2u,
                          hipMemcpyHostToDevice) == hipSuccess,
                "s38 lc cp bf");
      } else {
        Require(hipMemcpy(d_w, h_q8.data(),
                          h_q8.size() * sizeof(Q8Blk),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s38 lc cp q8");
      }
      const void* d_w1 = static_cast<const char*>(d_w) +
                         static_cast<std::size_t>(kRows) * row_bytes;

      for (std::uint32_t na : {1u, 6u, 12u}) {
        Hy4Dfly21BaseMap bmap{};
        for (std::uint32_t j = 0; j < kNaMax; ++j) {
          const std::uint32_t row =
              (j * 5u + na * 3u + static_cast<std::uint32_t>(type)) %
              kBaseRows;
          h_base_rows[j] = row;
          bmap.row[j] = row;
        }
        const std::size_t out_idx_bytes =
            static_cast<std::size_t>(na) * sizeof(std::int32_t);
        const std::size_t out_val_bytes =
            static_cast<std::size_t>(na) * sizeof(float);
        const std::size_t tpa_bytes =
            static_cast<std::size_t>(4u * na) * sizeof(float);
        const std::size_t tp2_bytes =
            static_cast<std::size_t>(8u * na) * sizeof(float);

        // argmax single-GPU
        Require(hipMemset(d_arg_ref, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber arg_ref");
        Require(hipMemset(d_arg_dev, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber arg_dev");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    d_arg_ref, nullptr, 0u, nullptr) == 0,
                "s38 lc arg ref");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    d_arg_dev, nullptr, 0u, nullptr) == 0,
                "s38 lc arg dev");
        Require(hipDeviceSynchronize() == hipSuccess, "s38 lc arg sync");
        require_same(read_bytes(d_arg_ref, out_idx_bytes, "s38 lc arg d2h ref"),
                     read_bytes(d_arg_dev, out_idx_bytes, "s38 lc arg d2h dev"),
                     "s38 lc arg parity");

        // top2 single-GPU
        Require(hipMemset(d_i1_ref, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber i1_ref");
        Require(hipMemset(d_i2_ref, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber i2_ref");
        Require(hipMemset(d_i1_dev, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber i1_dev");
        Require(hipMemset(d_i2_dev, 0xA5, out_idx_bytes) == hipSuccess,
                "s38 lc clobber i2_dev");
        Require(hipMemset(d_v1_ref, 0xA5, out_val_bytes) == hipSuccess,
                "s38 lc clobber v1_ref");
        Require(hipMemset(d_v2_ref, 0xA5, out_val_bytes) == hipSuccess,
                "s38 lc clobber v2_ref");
        Require(hipMemset(d_v1_dev, 0xA5, out_val_bytes) == hipSuccess,
                "s38 lc clobber v1_dev");
        Require(hipMemset(d_v2_dev, 0xA5, out_val_bytes) == hipSuccess,
                "s38 lc clobber v2_dev");
        Require(hy4_dfly21_lc_top2(
                    type, d_w, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    d_i1_ref, d_v1_ref, d_i2_ref, d_v2_ref, nullptr, 0u,
                    nullptr) == 0,
                "s38 lc top2 ref");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    d_i1_dev, d_v1_dev, d_i2_dev, d_v2_dev, nullptr, 0u,
                    nullptr) == 0,
                "s38 lc top2 dev");
        Require(hipDeviceSynchronize() == hipSuccess, "s38 lc top2 sync");
        require_same(read_bytes(d_i1_ref, out_idx_bytes, "s38 lc d2h i1r"),
                     read_bytes(d_i1_dev, out_idx_bytes, "s38 lc d2h i1d"),
                     "s38 lc top2 i1 parity");
        require_same(read_bytes(d_i2_ref, out_idx_bytes, "s38 lc d2h i2r"),
                     read_bytes(d_i2_dev, out_idx_bytes, "s38 lc d2h i2d"),
                     "s38 lc top2 i2 parity");
        require_same(read_bytes(d_v1_ref, out_val_bytes, "s38 lc d2h v1r"),
                     read_bytes(d_v1_dev, out_val_bytes, "s38 lc d2h v1d"),
                     "s38 lc top2 v1 parity");
        require_same(read_bytes(d_v2_ref, out_val_bytes, "s38 lc d2h v2r"),
                     read_bytes(d_v2_dev, out_val_bytes, "s38 lc d2h v2d"),
                     "s38 lc top2 v2 parity");

        // TP2 argmax rank 0 and rank 1
        Require(hipMemset(d_tpa_ref0, 0xA5, tpa_bytes) == hipSuccess,
                "s38 lc clobber tpa_ref0");
        Require(hipMemset(d_tpa_ref1, 0xA5, tpa_bytes) == hipSuccess,
                "s38 lc clobber tpa_ref1");
        Require(hipMemset(d_tpa_dev0, 0xA5, tpa_bytes) == hipSuccess,
                "s38 lc clobber tpa_dev0");
        Require(hipMemset(d_tpa_dev1, 0xA5, tpa_bytes) == hipSuccess,
                "s38 lc clobber tpa_dev1");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    nullptr, d_tpa_ref0, 0u, nullptr) == 0,
                "s38 lc tp arg ref0");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w1, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    nullptr, d_tpa_ref1, 1u, nullptr) == 0,
                "s38 lc tp arg ref1");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    nullptr, d_tpa_dev0, 0u, nullptr) == 0,
                "s38 lc tp arg dev0");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w1, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    nullptr, d_tpa_dev1, 1u, nullptr) == 0,
                "s38 lc tp arg dev1");
        Require(hipDeviceSynchronize() == hipSuccess,
                "s38 lc tp arg sync");
        require_same(read_bytes(d_tpa_ref0, tpa_bytes, "s38 lc tp arg r0"),
                     read_bytes(d_tpa_dev0, tpa_bytes, "s38 lc tp arg d0"),
                     "s38 lc tp arg rank0 parity");
        require_same(read_bytes(d_tpa_ref1, tpa_bytes, "s38 lc tp arg r1"),
                     read_bytes(d_tpa_dev1, tpa_bytes, "s38 lc tp arg d1"),
                     "s38 lc tp arg rank1 parity");

        // TP2 top2 rank 0 and rank 1
        Require(hipMemset(d_tp2_ref0, 0xA5, tp2_bytes) == hipSuccess,
                "s38 lc clobber tp2_ref0");
        Require(hipMemset(d_tp2_ref1, 0xA5, tp2_bytes) == hipSuccess,
                "s38 lc clobber tp2_ref1");
        Require(hipMemset(d_tp2_dev0, 0xA5, tp2_bytes) == hipSuccess,
                "s38 lc clobber tp2_dev0");
        Require(hipMemset(d_tp2_dev1, 0xA5, tp2_bytes) == hipSuccess,
                "s38 lc clobber tp2_dev1");
        Require(hy4_dfly21_lc_top2(
                    type, d_w, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_ref0, 0u,
                    nullptr) == 0,
                "s38 lc tp top2 ref0");
        Require(hy4_dfly21_lc_top2(
                    type, d_w1, d_lc, d_base, 0u, &bmap, kRows, na, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_ref1, 1u,
                    nullptr) == 0,
                "s38 lc tp top2 ref1");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_dev0, 0u,
                    nullptr) == 0,
                "s38 lc tp top2 dev0");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w1, d_lc, d_base, d_base_rows, kRows, na, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_dev1, 1u,
                    nullptr) == 0,
                "s38 lc tp top2 dev1");
        Require(hipDeviceSynchronize() == hipSuccess,
                "s38 lc tp top2 sync");
        require_same(read_bytes(d_tp2_ref0, tp2_bytes, "s38 lc tp top2 r0"),
                     read_bytes(d_tp2_dev0, tp2_bytes, "s38 lc tp top2 d0"),
                     "s38 lc tp top2 rank0 parity");
        require_same(read_bytes(d_tp2_ref1, tp2_bytes, "s38 lc tp top2 r1"),
                     read_bytes(d_tp2_dev1, tp2_bytes, "s38 lc tp top2 d1"),
                     "s38 lc tp top2 rank1 parity");
      }
      (void)hipFree(d_w);
    }

    Require(hy4_dfly21_lc_argmax_dev(
                30, d_base, d_lc, d_base, nullptr, kRows, 1u, kRank,
                d_arg_dev, nullptr, 0u, nullptr) == 1,
            "s38 lc arg dev null base rows");
    Require(hy4_dfly21_lc_top2_dev(
                30, d_base, d_lc, d_base, nullptr, kRows, 1u, kRank,
                d_i1_dev, d_v1_dev, d_i2_dev, d_v2_dev, nullptr, 0u,
                nullptr) == 1,
            "s38 lc top2 dev null base rows");
    (void)hipHostFree(h_base_rows);
    (void)hipFree(d_tp2_dev1);
    (void)hipFree(d_tp2_dev0);
    (void)hipFree(d_tp2_ref1);
    (void)hipFree(d_tp2_ref0);
    (void)hipFree(d_tpa_dev1);
    (void)hipFree(d_tpa_dev0);
    (void)hipFree(d_tpa_ref1);
    (void)hipFree(d_tpa_ref0);
    (void)hipFree(d_v2_dev);
    (void)hipFree(d_v1_dev);
    (void)hipFree(d_v2_ref);
    (void)hipFree(d_v1_ref);
    (void)hipFree(d_i2_dev);
    (void)hipFree(d_i1_dev);
    (void)hipFree(d_i2_ref);
    (void)hipFree(d_i1_ref);
    (void)hipFree(d_arg_dev);
    (void)hipFree(d_arg_ref);
    (void)hipFree(d_base);
    (void)hipFree(d_lc);
  }

  // -------------------------------------------------------------------------
  // 4. hipGraph capture + 4 mutated replays of the chained DFly2.1 pipeline:
  //    slot_prep_dev -> scale_and_conf -> lc_{top2,argmax}_dev.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kNaG = 6u;
    constexpr std::uint32_t kSessG = 12u;
    std::uint32_t seed = 0x3830u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
             8388608.0f;
    };
    std::vector<float> h_xn(static_cast<std::size_t>(kSessG) * kBlock *
                            kHidden);
    std::vector<float> h_emb(static_cast<std::size_t>(kVocab) * kHidden);
    std::vector<float> h_hn(kHidden), h_en(kHidden);
    std::vector<float> h_lc0(static_cast<std::size_t>(kNaG) * kRank);
    std::vector<float> h_cw(kHidden + kRank);
    std::vector<float> h_base(static_cast<std::size_t>(kBaseRows) * kRows);
    std::vector<std::uint16_t> h_w(static_cast<std::size_t>(kRows) * kRank);
    for (auto& v : h_xn) v = 0.5f * rnd();
    for (auto& v : h_emb) v = 0.3f * rnd();
    for (std::uint32_t i = 0; i < kHidden; ++i) {
      h_hn[i] = 0.9f + 0.0005f * static_cast<float>(i % 23u);
      h_en[i] = 1.05f - 0.0005f * static_cast<float>(i % 19u);
    }
    for (auto& v : h_lc0) v = 0.4f * rnd();
    for (auto& v : h_cw) v = 0.2f * rnd();
    for (auto& v : h_base) v = 1.5f * rnd();
    for (auto& v : h_w) {
      const float w = 0.0625f * rnd();
      std::uint32_t bits = 0u;
      std::memcpy(&bits, &w, sizeof(bits));
      v = static_cast<std::uint16_t>(bits >> 16);
    }

    float *d_xn = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_en = nullptr;
    float *d_lc = nullptr, *d_cw = nullptr, *d_base = nullptr;
    void* d_w = nullptr;
    float *d_hs = nullptr, *d_cat = nullptr, *d_conf = nullptr;
    std::int32_t *d_arg = nullptr, *d_i1 = nullptr, *d_i2 = nullptr;
    float *d_v1 = nullptr, *d_v2 = nullptr;
    Require(hipMalloc(&d_xn, h_xn.size() * sizeof(float)) == hipSuccess,
            "s38 graph d_xn");
    Require(hipMalloc(&d_emb, h_emb.size() * sizeof(float)) == hipSuccess,
            "s38 graph d_emb");
    Require(hipMalloc(&d_hn, kHidden * sizeof(float)) == hipSuccess,
            "s38 graph d_hn");
    Require(hipMalloc(&d_en, kHidden * sizeof(float)) == hipSuccess,
            "s38 graph d_en");
    Require(hipMalloc(&d_lc, h_lc0.size() * sizeof(float)) == hipSuccess,
            "s38 graph d_lc");
    Require(hipMalloc(&d_cw, h_cw.size() * sizeof(float)) == hipSuccess,
            "s38 graph d_cw");
    Require(hipMalloc(&d_base, h_base.size() * sizeof(float)) == hipSuccess,
            "s38 graph d_base");
    Require(hipMalloc(&d_w,
                      static_cast<std::size_t>(kRows) * kRank * 2u) ==
                hipSuccess,
            "s38 graph d_w");
    Require(hipMalloc(&d_hs,
                      static_cast<std::size_t>(kNaG) * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 graph d_hs");
    Require(hipMalloc(&d_cat,
                      static_cast<std::size_t>(kNaG) * 2u * kHidden *
                          sizeof(float)) == hipSuccess,
            "s38 graph d_cat");
    Require(hipMalloc(&d_conf, kNaG * sizeof(float)) == hipSuccess,
            "s38 graph d_conf");
    Require(hipMalloc(&d_arg, kNaG * sizeof(std::int32_t)) == hipSuccess,
            "s38 graph d_arg");
    Require(hipMalloc(&d_i1, kNaG * sizeof(std::int32_t)) == hipSuccess,
            "s38 graph d_i1");
    Require(hipMalloc(&d_i2, kNaG * sizeof(std::int32_t)) == hipSuccess,
            "s38 graph d_i2");
    Require(hipMalloc(&d_v1, kNaG * sizeof(float)) == hipSuccess,
            "s38 graph d_v1");
    Require(hipMalloc(&d_v2, kNaG * sizeof(float)) == hipSuccess,
            "s38 graph d_v2");
    Require(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp xn");
    Require(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp emb");
    Require(hipMemcpy(d_hn, h_hn.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp hn");
    Require(hipMemcpy(d_en, h_en.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp en");
    Require(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp cw");
    Require(hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp base");
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * 2u,
                      hipMemcpyHostToDevice) == hipSuccess,
            "s38 graph cp w");

    Hy4DflySlotMeta* h_meta = nullptr;
    void* d_meta_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_meta),
                          sizeof(Hy4DflySlotMeta),
                          hipHostMallocMapped) == hipSuccess,
            "s38 graph mapped meta");
    Require(hipHostGetDevicePointer(&d_meta_void, h_meta, 0) == hipSuccess,
            "s38 graph mapped meta dev ptr");
    const Hy4DflySlotMeta* d_meta =
        static_cast<const Hy4DflySlotMeta*>(d_meta_void);
    std::uint32_t* h_base_rows = nullptr;
    void* d_base_rows_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_base_rows),
                          kNaMax * sizeof(std::uint32_t),
                          hipHostMallocMapped) == hipSuccess,
            "s38 graph mapped base rows");
    Require(hipHostGetDevicePointer(&d_base_rows_void, h_base_rows, 0) ==
                hipSuccess,
            "s38 graph mapped base rows dev ptr");
    const std::uint32_t* d_base_rows =
        static_cast<const std::uint32_t*>(d_base_rows_void);

    constexpr float kSlotScale = 0.37f;
    const std::size_t hs_bytes =
        static_cast<std::size_t>(kNaG) * kHidden * sizeof(float);
    const std::size_t cat_bytes =
        static_cast<std::size_t>(kNaG) * 2u * kHidden * sizeof(float);
    const std::size_t conf_bytes =
        static_cast<std::size_t>(kNaG) * sizeof(float);
    const std::size_t val_bytes =
        static_cast<std::size_t>(kNaG) * sizeof(float);
    const std::size_t lc_bytes = h_lc0.size() * sizeof(float);
    const std::size_t idx_bytes =
        static_cast<std::size_t>(kNaG) * sizeof(std::int32_t);

    auto mutate = [&](std::uint32_t iter) {
      for (std::uint32_t j = 0; j < kNaMax; ++j) {
        h_meta->active[j] = (iter * 5u + j * 7u + 1u) % kSessG;
        h_meta->prev_tokens[j] = static_cast<std::int32_t>(
                                     (iter * 13u + j * 7u + 3u) %
                                     (kVocab + 2u)) -
                                 1;
        h_base_rows[j] = (iter * 3u + j * 5u + 1u) % kBaseRows;
      }
    };
    auto reset_outputs = [&]() {
      Require(hipMemcpy(d_lc, h_lc0.data(), lc_bytes,
                        hipMemcpyHostToDevice) == hipSuccess,
              "s38 graph reset lc");
      Require(hipMemset(d_hs, 0xA5, hs_bytes) == hipSuccess,
              "s38 graph clobber hs");
      Require(hipMemset(d_cat, 0xA5, cat_bytes) == hipSuccess,
              "s38 graph clobber cat");
      Require(hipMemset(d_conf, 0xA5, conf_bytes) == hipSuccess,
              "s38 graph clobber conf");
      Require(hipMemset(d_arg, 0xA5, idx_bytes) == hipSuccess,
              "s38 graph clobber arg");
      Require(hipMemset(d_i1, 0xA5, idx_bytes) == hipSuccess,
              "s38 graph clobber i1");
      Require(hipMemset(d_i2, 0xA5, idx_bytes) == hipSuccess,
              "s38 graph clobber i2");
      Require(hipMemset(d_v1, 0xA5, val_bytes) == hipSuccess,
              "s38 graph clobber v1");
      Require(hipMemset(d_v2, 0xA5, val_bytes) == hipSuccess,
              "s38 graph clobber v2");
    };
    auto enqueue_eager_top2 = [&]() {
      const Hy4DflySlotMeta meta_copy = *h_meta;
      Require(hy4_dfly_slot_prep_batch(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, &meta_copy,
                  kNaG, kBlock, kSlotK, kHidden, kEps, d_hs, d_cat,
                  nullptr) == 1,
              "s38 graph eager slot");
      Require(hy4_dfly21_scale_and_conf(
                  d_lc, kSlotScale, d_hs, d_cw, d_conf, 1, kNaG, kHidden,
                  kRank, nullptr) == 0,
              "s38 graph eager conf");
      Hy4Dfly21BaseMap bmap{};
      for (std::uint32_t j = 0; j < kNaMax; ++j)
        bmap.row[j] = h_base_rows[j];
      Require(hy4_dfly21_lc_top2(
                  30, d_w, d_lc, d_base, 0u, &bmap, kRows, kNaG, kRank,
                  d_i1, d_v1, d_i2, d_v2, nullptr, 0u, nullptr) == 0,
              "s38 graph eager top2");
    };
    auto enqueue_eager_argmax = [&]() {
      const Hy4DflySlotMeta meta_copy = *h_meta;
      Require(hy4_dfly_slot_prep_batch(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, &meta_copy,
                  kNaG, kBlock, kSlotK, kHidden, kEps, d_hs, d_cat,
                  nullptr) == 1,
              "s38 graph eager slot arg");
      Require(hy4_dfly21_scale_and_conf(
                  d_lc, kSlotScale, d_hs, d_cw, d_conf, 1, kNaG, kHidden,
                  kRank, nullptr) == 0,
              "s38 graph eager conf arg");
      Hy4Dfly21BaseMap bmap{};
      for (std::uint32_t j = 0; j < kNaMax; ++j)
        bmap.row[j] = h_base_rows[j];
      Require(hy4_dfly21_lc_argmax(
                  30, d_w, d_lc, d_base, 0u, &bmap, kRows, kNaG, kRank,
                  d_arg, nullptr, 0u, nullptr) == 0,
              "s38 graph eager argmax");
    };
    auto enqueue_graph_top2 = [&](hipStream_t stream) {
      Require(hy4_dfly_slot_prep_batch_dev(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta, kNaG,
                  kBlock, kSlotK, kHidden, kEps, d_hs, d_cat, stream) == 1,
              "s38 graph slot dev");
      Require(hy4_dfly21_scale_and_conf(
                  d_lc, kSlotScale, d_hs, d_cw, d_conf, 1, kNaG, kHidden,
                  kRank, stream) == 0,
              "s38 graph conf dev");
      Require(hy4_dfly21_lc_top2_dev(
                  30, d_w, d_lc, d_base, d_base_rows, kRows, kNaG, kRank,
                  d_i1, d_v1, d_i2, d_v2, nullptr, 0u, stream) == 0,
              "s38 graph top2 dev");
    };
    auto enqueue_graph_argmax = [&](hipStream_t stream) {
      Require(hy4_dfly_slot_prep_batch_dev(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta, kNaG,
                  kBlock, kSlotK, kHidden, kEps, d_hs, d_cat, stream) == 1,
              "s38 graph slot dev arg");
      Require(hy4_dfly21_scale_and_conf(
                  d_lc, kSlotScale, d_hs, d_cw, d_conf, 1, kNaG, kHidden,
                  kRank, stream) == 0,
              "s38 graph conf dev arg");
      Require(hy4_dfly21_lc_argmax_dev(
                  30, d_w, d_lc, d_base, d_base_rows, kRows, kNaG, kRank,
                  d_arg, nullptr, 0u, stream) == 0,
              "s38 graph argmax dev");
    };
    auto read_bytes = [&](const void* dev, std::size_t bytes,
                          const char* what) {
      std::vector<unsigned char> out(bytes);
      Require(hipMemcpy(out.data(), dev, bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      return out;
    };
    auto require_same = [](const std::vector<unsigned char>& a,
                           const std::vector<unsigned char>& b,
                           const char* what) {
      Require(a.size() == b.size() &&
                  std::memcmp(a.data(), b.data(), a.size()) == 0,
              what);
    };

    // Warm the shared head scratch before capture.
    mutate(0u);
    reset_outputs();
    Require(hipDeviceSynchronize() == hipSuccess, "s38 graph warm sync 0");
    enqueue_eager_top2();
    Require(hipDeviceSynchronize() == hipSuccess, "s38 graph warm sync 1");
    reset_outputs();
    enqueue_eager_argmax();
    Require(hipDeviceSynchronize() == hipSuccess, "s38 graph warm sync 2");

    hipStream_t stream = nullptr;
    Require(hipStreamCreate(&stream) == hipSuccess,
            "s38 graph stream create");
    hipGraph_t graph_top2 = nullptr, graph_arg = nullptr;
    hipGraphExec_t exec_top2 = nullptr, exec_arg = nullptr;
    Require(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) ==
                hipSuccess,
            "s38 graph begin capture top2");
    enqueue_graph_top2(stream);
    Require(hipStreamEndCapture(stream, &graph_top2) == hipSuccess,
            "s38 graph end capture top2");
    Require(hipGraphInstantiate(&exec_top2, graph_top2, nullptr, nullptr, 0) ==
                hipSuccess,
            "s38 graph instantiate top2");
    Require(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) ==
                hipSuccess,
            "s38 graph begin capture arg");
    enqueue_graph_argmax(stream);
    Require(hipStreamEndCapture(stream, &graph_arg) == hipSuccess,
            "s38 graph end capture arg");
    Require(hipGraphInstantiate(&exec_arg, graph_arg, nullptr, nullptr, 0) ==
                hipSuccess,
            "s38 graph instantiate arg");

    for (std::uint32_t iter = 0; iter < 4u; ++iter) {
      mutate(iter + 1u);

      // Top-2 sequence: fresh eager reference on the mutated metadata.
      reset_outputs();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph eager pre top2");
      enqueue_eager_top2();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph eager top2 sync");
      const auto e_hs = read_bytes(d_hs, hs_bytes, "s38 graph d2h e_hs");
      const auto e_cat = read_bytes(d_cat, cat_bytes, "s38 graph d2h e_cat");
      const auto e_conf =
          read_bytes(d_conf, conf_bytes, "s38 graph d2h e_conf");
      const auto e_lc = read_bytes(d_lc, lc_bytes, "s38 graph d2h e_lc");
      const auto e_i1 = read_bytes(d_i1, idx_bytes, "s38 graph d2h e_i1");
      const auto e_i2 = read_bytes(d_i2, idx_bytes, "s38 graph d2h e_i2");
      const auto e_v1 = read_bytes(d_v1, val_bytes, "s38 graph d2h e_v1");
      const auto e_v2 = read_bytes(d_v2, val_bytes, "s38 graph d2h e_v2");

      // Captured top-2 chain replay after mutating mapped metadata again.
      mutate(iter + 1u);
      reset_outputs();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph pre top2 launch");
      Require(hipGraphLaunch(exec_top2, stream) == hipSuccess,
              "s38 graph launch top2");
      Require(hipStreamSynchronize(stream) == hipSuccess,
              "s38 graph stream sync top2");
      require_same(e_hs, read_bytes(d_hs, hs_bytes, "s38 graph d2h g_hs"),
                   "s38 graph top2 hs parity");
      require_same(e_cat, read_bytes(d_cat, cat_bytes, "s38 graph d2h g_cat"),
                   "s38 graph top2 cat parity");
      require_same(e_conf,
                   read_bytes(d_conf, conf_bytes, "s38 graph d2h g_conf"),
                   "s38 graph top2 conf parity");
      require_same(e_lc, read_bytes(d_lc, lc_bytes, "s38 graph d2h g_lc"),
                   "s38 graph top2 lc parity");
      require_same(e_i1, read_bytes(d_i1, idx_bytes, "s38 graph d2h g_i1"),
                   "s38 graph top2 i1 parity");
      require_same(e_i2, read_bytes(d_i2, idx_bytes, "s38 graph d2h g_i2"),
                   "s38 graph top2 i2 parity");
      require_same(e_v1, read_bytes(d_v1, val_bytes, "s38 graph d2h g_v1"),
                   "s38 graph top2 v1 parity");
      require_same(e_v2, read_bytes(d_v2, val_bytes, "s38 graph d2h g_v2"),
                   "s38 graph top2 v2 parity");

      // Argmax sequence: fresh eager reference on the mutated metadata.
      mutate(iter + 1u);
      reset_outputs();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph eager pre arg");
      enqueue_eager_argmax();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph eager arg sync");
      const auto ea_hs = read_bytes(d_hs, hs_bytes, "s38 graph d2h ea_hs");
      const auto ea_cat =
          read_bytes(d_cat, cat_bytes, "s38 graph d2h ea_cat");
      const auto ea_conf =
          read_bytes(d_conf, conf_bytes, "s38 graph d2h ea_conf");
      const auto ea_lc = read_bytes(d_lc, lc_bytes, "s38 graph d2h ea_lc");
      const auto ea_arg =
          read_bytes(d_arg, idx_bytes, "s38 graph d2h ea_arg");

      mutate(iter + 1u);
      reset_outputs();
      Require(hipDeviceSynchronize() == hipSuccess,
              "s38 graph pre arg launch");
      Require(hipGraphLaunch(exec_arg, stream) == hipSuccess,
              "s38 graph launch arg");
      Require(hipStreamSynchronize(stream) == hipSuccess,
              "s38 graph stream sync arg");
      require_same(ea_hs, read_bytes(d_hs, hs_bytes, "s38 graph d2h ga_hs"),
                   "s38 graph arg hs parity");
      require_same(ea_cat,
                   read_bytes(d_cat, cat_bytes, "s38 graph d2h ga_cat"),
                   "s38 graph arg cat parity");
      require_same(ea_conf,
                   read_bytes(d_conf, conf_bytes, "s38 graph d2h ga_conf"),
                   "s38 graph arg conf parity");
      require_same(ea_lc, read_bytes(d_lc, lc_bytes, "s38 graph d2h ga_lc"),
                   "s38 graph arg lc parity");
      require_same(ea_arg,
                   read_bytes(d_arg, idx_bytes, "s38 graph d2h ga_arg"),
                   "s38 graph arg out_idx parity");
    }

    Require(hipGraphExecDestroy(exec_arg) == hipSuccess,
            "s38 graph destroy exec arg");
    Require(hipGraphDestroy(graph_arg) == hipSuccess,
            "s38 graph destroy graph arg");
    Require(hipGraphExecDestroy(exec_top2) == hipSuccess,
            "s38 graph destroy exec top2");
    Require(hipGraphDestroy(graph_top2) == hipSuccess,
            "s38 graph destroy graph top2");
    Require(hipStreamDestroy(stream) == hipSuccess,
            "s38 graph destroy stream");
    (void)hipHostFree(h_base_rows);
    (void)hipHostFree(h_meta);
    (void)hipFree(d_v2);
    (void)hipFree(d_v1);
    (void)hipFree(d_i2);
    (void)hipFree(d_i1);
    (void)hipFree(d_arg);
    (void)hipFree(d_conf);
    (void)hipFree(d_cat);
    (void)hipFree(d_hs);
    (void)hipFree(d_w);
    (void)hipFree(d_base);
    (void)hipFree(d_cw);
    (void)hipFree(d_lc);
    (void)hipFree(d_en);
    (void)hipFree(d_hn);
    (void)hipFree(d_emb);
    (void)hipFree(d_xn);
  }
}

void TestStep41HeadScreenAndF16Swizzle() {
  Step33FileGuard guard_all("/tmp/hy4-no-step41");
  Step33FileGuard guard_sw("/tmp/hy4-no-step41-f16-swizzle");
  Step33FileGuard guard_hs("/tmp/hy4-no-step41-head-screen");
  constexpr std::uint32_t kXHalf = 1u, kOutHalf = 2u;
  struct Q8Blk {
    __half d;
    std::int8_t qs[32];
  };
  static_assert(sizeof(Q8Blk) == 34u);
  std::uint32_t seed = 0x41b41c9du;
  auto next_u = [&]() -> std::uint32_t {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  auto rnd = [&]() -> float {
    return static_cast<float>(next_u() >> 8) * (2.0f / 16777216.0f) - 1.0f;
  };
  auto rnd_gauss = [&]() -> float {
    const float u1 = std::fmax(1e-6f, static_cast<float>(next_u() >> 8) / 16777216.0f);
    const float u2 = static_cast<float>(next_u() >> 8) / 16777216.0f;
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
  };
  auto row_bytes_of = [](int type, std::uint32_t cols) -> std::size_t {
    if (type == 8) return static_cast<std::size_t>(cols / 32u) * 34u;
    if (type == 12) return static_cast<std::size_t>(cols / 256u) * 144u;
    return static_cast<std::size_t>(cols / 256u) * 210u;
  };
  auto fill_quant = [&](int type, std::uint32_t rows, std::uint32_t cols) {
    const std::size_t rb = row_bytes_of(type, cols);
    std::vector<std::uint8_t> raw(static_cast<std::size_t>(rows) * rb, 0u);
    if (type == 8) {
      for (std::size_t i = 0; i < raw.size(); i += 34u) {
        Q8Blk b{};
        b.d = __float2half(0.015f * (0.4f + std::fabs(rnd())));
        for (int j = 0; j < 32; ++j)
          b.qs[j] = static_cast<std::int8_t>(std::lrintf(80.0f * rnd()));
        std::memcpy(raw.data() + i, &b, sizeof(b));
      }
    } else if (type == 12) {
      for (std::size_t i = 0; i < raw.size(); i += 144u) {
        const __half d = __float2half(0.008f * (0.4f + std::fabs(rnd())));
        const __half dm = __float2half(0.004f * (0.4f + std::fabs(rnd())));
        std::memcpy(raw.data() + i, &d, 2u);
        std::memcpy(raw.data() + i + 2u, &dm, 2u);
        for (int j = 0; j < 12; ++j) raw[i + 4u + j] = static_cast<std::uint8_t>(1u + (next_u() % 13u));
        for (int j = 0; j < 128; ++j) raw[i + 16u + j] = static_cast<std::uint8_t>(next_u() & 0xffu);
      }
    } else {
      for (std::size_t i = 0; i < raw.size(); i += 210u) {
        for (int j = 0; j < 192; ++j) raw[i + j] = static_cast<std::uint8_t>(next_u() & 0xffu);
        for (int j = 0; j < 16; ++j) raw[i + 192u + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>((next_u() % 9u) - 4));
        const __half d = __float2half(0.01f * (0.4f + std::fabs(rnd())));
        std::memcpy(raw.data() + i + 208u, &d, 2u);
      }
    }
    return raw;
  };
  auto upload = [&](const void* src, std::size_t bytes, const char* tag) {
    void* d = nullptr;
    Require(hipMalloc(&d, bytes) == hipSuccess, tag);
    Require(hipMemcpy(d, src, bytes, hipMemcpyHostToDevice) == hipSuccess, tag);
    return d;
  };

  // Track 41C: 0-bit parity between swizzle OFF and ON across dense and routed kernels.
  {
    constexpr std::size_t kOutCap = 2u << 20;
    void* d_out_a = nullptr;
    void* d_out_b = nullptr;
    Require(hipMalloc(&d_out_a, kOutCap) == hipSuccess, "s41 out_a");
    Require(hipMalloc(&d_out_b, kOutCap) == hipSuccess, "s41 out_b");
    std::vector<std::uint8_t> ha(kOutCap), hb(kOutCap);
    auto check_parity = [&](std::size_t bytes, const char* tag, auto&& fn) {
      Require(bytes <= kOutCap, tag);
      Require(hipMemset(d_out_a, 0x5a, bytes) == hipSuccess, tag);
      Require(hipMemset(d_out_b, 0x5a, bytes) == hipSuccess, tag);
      guard_sw.Set(true);
      Require(fn(d_out_a) == 0, tag);
      guard_sw.Set(false);
      Require(fn(d_out_b) == 0, tag);
      Require(hipDeviceSynchronize() == hipSuccess, tag);
      Require(hipMemcpy(ha.data(), d_out_a, bytes, hipMemcpyDeviceToHost) == hipSuccess, tag);
      Require(hipMemcpy(hb.data(), d_out_b, bytes, hipMemcpyDeviceToHost) == hipSuccess, tag);
      Require(std::memcmp(ha.data(), hb.data(), bytes) == 0, tag);
    };

    constexpr std::uint32_t kM = 256u, kK = 256u, kMaxN = 96u, kSlots = 192u;
    std::vector<float> h_xf(static_cast<std::size_t>(kSlots) * kK);
    std::vector<__half> h_xh(h_xf.size());
    for (std::size_t i = 0; i < h_xf.size(); ++i) {
      h_xf[i] = 0.25f * rnd();
      h_xh[i] = __float2half(h_xf[i]);
    }
    void* d_xf = upload(h_xf.data(), h_xf.size() * 4u, "s41 xf");
    void* d_xh = upload(h_xh.data(), h_xh.size() * 2u, "s41 xh");
    std::vector<std::int32_t> h_rows(kSlots), h_bounds{0, 112, 192};
    for (std::uint32_t i = 0; i < kSlots; ++i) h_rows[i] = static_cast<std::int32_t>(i);
    std::vector<float> h_rw(kSlots, 0.375f);
    void* d_rows = upload(h_rows.data(), h_rows.size() * 4u, "s41 rows");
    void* d_bounds = upload(h_bounds.data(), h_bounds.size() * 4u, "s41 bounds");
    void* d_rw = upload(h_rw.data(), h_rw.size() * 4u, "s41 rw");
    auto make_tiles = [&](std::uint32_t cap) {
      std::vector<std::int32_t> t;
      for (std::uint32_t e = 0u; e < 2u; ++e) {
        const std::uint32_t cnt = static_cast<std::uint32_t>(h_bounds[e + 1] - h_bounds[e]);
        for (std::uint32_t j = 0u; j * cap < cnt; ++j)
          t.push_back(static_cast<std::int32_t>(e | (j << 16)));
      }
      return t;
    };
    const auto ht16 = make_tiles(16u), ht32 = make_tiles(32u), ht64 = make_tiles(64u);
    const auto ht128 = make_tiles(128u), ht160 = make_tiles(160u), ht192 = make_tiles(192u);
    void* d_t16 = upload(ht16.data(), ht16.size() * 4u, "s41 t16");
    void* d_t32 = upload(ht32.data(), ht32.size() * 4u, "s41 t32");
    void* d_t64 = upload(ht64.data(), ht64.size() * 4u, "s41 t64");
    void* d_t128 = upload(ht128.data(), ht128.size() * 4u, "s41 t128");
    void* d_t160 = upload(ht160.data(), ht160.size() * 4u, "s41 t160");
    void* d_t192 = upload(ht192.data(), ht192.size() * 4u, "s41 t192");

    for (int type : {8, 12, 14}) {
      const auto w1 = fill_quant(type, kM, kK);
      const auto w2 = fill_quant(type, kM, kK);
      const auto w_exp_g = fill_quant(type, 2u * kM, kK);
      const auto w_exp_u = fill_quant(type, 2u * kM, kK);
      const std::uint64_t eb = static_cast<std::uint64_t>(kM) * row_bytes_of(type, kK);
      void* d_w1 = upload(w1.data(), w1.size(), "s41 w1");
      void* d_w2 = upload(w2.data(), w2.size(), "s41 w2");
      void* d_eg = upload(w_exp_g.data(), w_exp_g.size(), "s41 eg");
      void* d_eu = upload(w_exp_u.data(), w_exp_u.size(), "s41 eu");
      void* d_w2_64 = static_cast<std::uint8_t*>(d_w1) + static_cast<std::size_t>(64u) * row_bytes_of(type, kK);
      void* d_w3_64 = static_cast<std::uint8_t*>(d_w1) + static_cast<std::size_t>(128u) * row_bytes_of(type, kK);
      for (std::uint32_t n : {1u, 7u, 16u, 33u, 48u, 64u, 96u}) {
        for (std::uint32_t io = 0u; io < 4u; ++io) {
          const void* xin = (io & kXHalf) ? d_xh : d_xf;
          const std::size_t esz = (io & kOutHalf) ? 2u : 4u;
          check_parity(static_cast<std::size_t>(n) * kM * esz, "s41 dense",
                       [&](void* o) { return hy4_f16_dense(type, d_w1, xin, o, kM, n, kK, 1u, io, nullptr); });
        }
      }
      for (std::uint32_t n : {16u, 48u, 96u}) {
        const std::size_t o1 = static_cast<std::size_t>(n) * 64u * 4u;
        check_parity(2u * o1, "s41 dense_pair", [&](void* o) {
          return hy4_f16_dense_pair(type, d_w1, o, 64u, d_w2_64, static_cast<std::uint8_t*>(o) + o1, 64u, d_xf, n, kK, 0u, nullptr);
        });
        check_parity(3u * o1, "s41 dense_triple", [&](void* o) {
          return hy4_f16_dense_triple(type, d_w1, o, 64u, d_w2_64, static_cast<std::uint8_t*>(o) + o1, 64u,
                                      d_w3_64, static_cast<std::uint8_t*>(o) + 2u * o1, 64u, d_xf, n, kK, 0u, nullptr);
        });
      }
      for (std::uint32_t n : {16u, 48u, 64u}) {
        for (std::uint32_t io = 0u; io < 4u; ++io) {
          const void* xin = (io & kXHalf) ? d_xh : d_xf;
          const std::size_t esz = (io & kOutHalf) ? 2u : 4u;
          check_parity(static_cast<std::size_t>(n) * 64u * esz, "s41 dense_swiglu",
                       [&](void* o) { return hy4_f16_dense_swiglu(type, d_w1, d_w2, xin, o, 64u, n, kK, io, 7.0f, nullptr); });
        }
      }
      const std::size_t rf_bytes = static_cast<std::size_t>(kSlots) * kM * 4u;
      const std::size_t rh_bytes = static_cast<std::size_t>(kSlots) * kM * 2u;
      check_parity(rf_bytes, "s41 routed", [&](void* o) {
        return hy4_f16_routed(type, d_eg, nullptr, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                              static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t128),
                              static_cast<std::uint32_t>(ht128.size()), nullptr, 0.0f, o, kM, kK, nullptr);
      });
      check_parity(rh_bytes, "s41 routed pair", [&](void* o) {
        return hy4_f16_routed(type, d_eg, d_eu, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                              static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t128),
                              static_cast<std::uint32_t>(ht128.size()), static_cast<const float*>(d_rw), 7.0f, o, kM, kK, nullptr);
      });
      check_parity(rf_bytes, "s41 routed_small", [&](void* o) {
        return hy4_f16_routed_small(type, d_eg, nullptr, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                                    static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t16),
                                    static_cast<std::uint32_t>(ht16.size()), nullptr, 0.0f, o, kM, kK, nullptr);
      });
      check_parity(rh_bytes, "s41 routed_small pair", [&](void* o) {
        return hy4_f16_routed_small(type, d_eg, d_eu, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                                    static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t16),
                                    static_cast<std::uint32_t>(ht16.size()), static_cast<const float*>(d_rw), 7.0f, o, kM, kK, nullptr);
      });
      check_parity(rf_bytes, "s41 routed_wide f32", [&](void* o) {
        return hy4_f16_routed_wide(type, d_eg, nullptr, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                                   static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t192),
                                   static_cast<std::uint32_t>(ht192.size()), nullptr, 0.0f, o, kM, kK, 0, nullptr);
      });
      check_parity(rh_bytes, "s41 routed_wide pair", [&](void* o) {
        return hy4_f16_routed_wide(type, d_eg, d_eu, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                                   static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(d_t192),
                                   static_cast<std::uint32_t>(ht192.size()), static_cast<const float*>(d_rw), 7.0f, o, kM, kK, 1, nullptr);
      });
      auto check_coal = [&](auto fn, void* dt, std::uint32_t nt, const char* tag) {
        for (int oh : {0, 1}) {
          check_parity(oh ? rh_bytes : rf_bytes, tag, [&](void* o) {
            return fn(type, d_eg, nullptr, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                      static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(dt), nt, nullptr, 0.0f, o, kM, kK, oh, nullptr);
          });
        }
        check_parity(rh_bytes, tag, [&](void* o) {
          return fn(type, d_eg, d_eu, eb, d_xh, 1u, static_cast<const std::int32_t*>(d_rows),
                    static_cast<const std::int32_t*>(d_bounds), static_cast<const std::int32_t*>(dt), nt,
                    static_cast<const float*>(d_rw), 7.0f, o, kM, kK, 1, nullptr);
        });
      };
      check_coal(hy4_f16_routed_coalesced_16, d_t16, static_cast<std::uint32_t>(ht16.size()), "s41 coal16");
      check_coal(hy4_f16_routed_coalesced_32, d_t32, static_cast<std::uint32_t>(ht32.size()), "s41 coal32");
      check_coal(hy4_f16_routed_coalesced_64, d_t64, static_cast<std::uint32_t>(ht64.size()), "s41 coal64");
      check_coal(hy4_f16_routed_coalesced, d_t128, static_cast<std::uint32_t>(ht128.size()), "s41 coal128");
      check_coal(hy4_f16_routed_coalesced_wide1024, d_t160, static_cast<std::uint32_t>(ht160.size()), "s41 coal160");
      (void)hipFree(d_eu);
      (void)hipFree(d_eg);
      (void)hipFree(d_w2);
      (void)hipFree(d_w1);
    }
    (void)hipFree(d_t192); (void)hipFree(d_t160); (void)hipFree(d_t128);
    (void)hipFree(d_t64); (void)hipFree(d_t32); (void)hipFree(d_t16);
    (void)hipFree(d_rw); (void)hipFree(d_bounds); (void)hipFree(d_rows);
    (void)hipFree(d_xh); (void)hipFree(d_xf);
    (void)hipFree(d_out_b); (void)hipFree(d_out_a);
    (void)kMaxN;
  }

  // Track 41B: 2-bit dithered sketch screened Q8_0 head exactness & rescore rate.
  {
    auto exact_ref = [&](const std::vector<std::uint8_t>& raw, std::uint32_t rows,
                         std::uint32_t cols, const float* x_tok) -> std::pair<float, std::int32_t> {
      const std::uint32_t nb = cols / 32u;
      const std::size_t rb = static_cast<std::size_t>(nb) * 34u;
      float bv = -INFINITY;
      std::int32_t bi = 0x7fffffff;
      for (std::uint32_t r = 0u; r < rows; ++r) {
        const std::uint8_t* rp = raw.data() + static_cast<std::size_t>(r) * rb;
        float acc = 0.0f;
        for (std::uint32_t b = 0u; b < nb; ++b) {
          Q8Blk blk{};
          std::memcpy(&blk, rp + static_cast<std::size_t>(b) * 34u, 34u);
          const float d = __half2float(blk.d);
          float sum = 0.0f;
          for (int i = 0; i < 32; ++i)
            sum = std::fmaf(static_cast<float>(blk.qs[i]), x_tok[b * 32u + i], sum);
          acc = std::fmaf(d, sum, acc);
        }
        if (!std::isfinite(acc)) acc = 0.0f;
        if (acc > bv || (acc == bv && static_cast<std::int32_t>(r) < bi)) {
          bv = acc;
          bi = static_cast<std::int32_t>(r);
        }
      }
      return {bv, bi};
    };
    auto make_gauss_q8 = [&](std::uint32_t rows, std::uint32_t cols) {
      const std::uint32_t nb = cols / 32u;
      std::vector<std::uint8_t> raw(static_cast<std::size_t>(rows) * nb * 34u);
      for (std::size_t i = 0; i < raw.size(); i += 34u) {
        Q8Blk b{};
        b.d = __float2half(0.008f * (0.5f + 0.5f * std::fabs(rnd_gauss())));
        for (int j = 0; j < 32; ++j) {
          int q = static_cast<int>(std::lrintf(36.0f * rnd_gauss()));
          if (q < -127) q = -127;
          if (q > 127) q = 127;
          b.qs[j] = static_cast<std::int8_t>(q);
        }
        std::memcpy(raw.data() + i, &b, 34u);
      }
      return raw;
    };
    for (std::uint32_t cols : {256u, 3072u, 3200u}) {
      constexpr std::uint32_t kRows = 4131u;
      const std::uint32_t num_groups = (kRows + 31u) / 32u;
      auto raw = make_gauss_q8(kRows, cols);
      const std::size_t sb = hy4_head_sketch_bytes(8, kRows, cols);
      const std::size_t scb = hy4_head_screen_scratch_bytes(kRows, cols);
      Require(sb > 0u && scb > 0u, "s41 sketch bytes");
      void* d_w = upload(raw.data(), raw.size(), "s41 hs w");
      void* d_sk = nullptr;
      void* d_sc = nullptr;
      std::uint32_t* d_rc = nullptr;
      Require(hipMalloc(&d_sk, sb) == hipSuccess, "s41 hs sk");
      Require(hipMalloc(&d_sc, scb) == hipSuccess, "s41 hs sc");
      Require(hipMalloc(&d_rc, 4u) == hipSuccess, "s41 hs rc");
      Require(hy4_head_sketch_build(8, d_w, kRows, cols, d_sk, nullptr) == 0, "s41 sketch build");
      auto run_hs_batch = [&](const std::vector<float>& hx, std::uint32_t nt,
                              const char* dist_tag, bool check_prune) {
        float* d_x = static_cast<float*>(upload(hx.data(), hx.size() * 4u, "s41 hs x"));
        std::int32_t* d_idx = nullptr;
        Require(hipMalloc(&d_idx, static_cast<std::size_t>(nt) * 4u) == hipSuccess, "s41 hs idx");
        Require(hy4_head_argmax_screened(8, d_w, d_sk, d_sc, scb, d_x, kRows, nt, cols, d_idx,
                                         nullptr, 0u, nullptr, d_rc) == 0,
                "s41 head screen");
        std::vector<std::int32_t> got(nt);
        std::uint32_t rescored = 0u;
        Require(hipMemcpy(got.data(), d_idx, static_cast<std::size_t>(nt) * 4u, hipMemcpyDeviceToHost) == hipSuccess,
                "s41 hs d2h");
        Require(hipMemcpy(&rescored, d_rc, 4u, hipMemcpyDeviceToHost) == hipSuccess, "s41 hs rc d2h");
        for (std::uint32_t t = 0u; t < nt; ++t) {
          const auto ref = exact_ref(raw, kRows, cols, hx.data() + static_cast<std::size_t>(t) * cols);
          Require(got[t] == ref.second, "s41 head screen exact match");
        }
        const std::uint64_t total_g = static_cast<std::uint64_t>(num_groups) * nt;
        std::printf("[step41-test] head_screen(%s) cols=%u rows=%u nt=%u rescored=%u/%llu (%.2f%%)\n",
                    dist_tag, cols, kRows, nt, rescored, static_cast<unsigned long long>(total_g),
                    100.0 * static_cast<double>(rescored) / static_cast<double>(total_g));
        if (check_prune)
          Require(static_cast<std::uint64_t>(rescored) * 4u < total_g, "s41 head screen rescore rate < 25%");
        (void)hipFree(d_idx);
        (void)hipFree(d_x);
      };
      const std::size_t rb = static_cast<std::size_t>(cols / 32u) * 34u;
      for (std::uint32_t nt : {1u, 5u, 8u, 12u}) {
        // Isotropic Gaussian: verify exact argmax match (note Hoeffding 8.33-sigma
        // bound mathematically exceeds max_r(dot) ~ 3.7*std on unpeaked Gaussian).
        std::vector<float> hx_gauss(static_cast<std::size_t>(nt) * cols);
        for (float& v : hx_gauss) v = rnd_gauss();
        run_hs_batch(hx_gauss, nt, "gauss", false);

        // Peaked LLM-like logits: mix unit winner row with background noise so
        // top-1 margin clears the 8.33-sigma bound; verify exactness AND <25% rescore.
        std::vector<float> hx_peak(static_cast<std::size_t>(nt) * cols);
        const float w_mix = (cols < 1024u) ? 0.65f : 0.22f;
        const float n_mix = std::sqrt(1.0f - w_mix * w_mix);
        for (std::uint32_t t = 0u; t < nt; ++t) {
          const std::uint32_t win_r = next_u() % kRows;
          std::vector<float> wf(cols), nf(cols);
          double wn2 = 0.0, nn2 = 0.0;
          const std::uint8_t* rp = raw.data() + static_cast<std::size_t>(win_r) * rb;
          for (std::uint32_t b = 0u; b < cols / 32u; ++b) {
            Q8Blk blk{};
            std::memcpy(&blk, rp + static_cast<std::size_t>(b) * 34u, 34u);
            const float d = __half2float(blk.d);
            for (int i = 0; i < 32; ++i) {
              const float wv = d * static_cast<float>(blk.qs[i]);
              const float nv = rnd_gauss();
              wf[b * 32u + i] = wv;
              nf[b * 32u + i] = nv;
              wn2 += static_cast<double>(wv) * wv;
              nn2 += static_cast<double>(nv) * nv;
            }
          }
          const float iw = static_cast<float>(1.0 / std::sqrt(std::fmax(1e-12, wn2)));
          const float in = static_cast<float>(1.0 / std::sqrt(std::fmax(1e-12, nn2)));
          const float scale = std::sqrt(static_cast<float>(cols));
          for (std::uint32_t c = 0u; c < cols; ++c)
            hx_peak[static_cast<std::size_t>(t) * cols + c] =
                scale * (w_mix * wf[c] * iw + n_mix * nf[c] * in);
        }
        run_hs_batch(hx_peak, nt, "peaked", true);
      }
      (void)hipFree(d_rc); (void)hipFree(d_sc); (void)hipFree(d_sk); (void)hipFree(d_w);
    }

    // Special cases: exact tie, all-negative, near-tie, and TP2 cross-rank tie.
    {
      constexpr std::uint32_t kCols = 3072u, kRows = 4131u;
      const std::size_t rb = static_cast<std::size_t>(kCols / 32u) * 34u;
      auto raw = make_gauss_q8(kRows, kCols);
      std::memcpy(raw.data() + static_cast<std::size_t>(3901u) * rb,
                  raw.data() + static_cast<std::size_t>(17u) * rb, rb);
      std::vector<float> hx(3u * kCols, 0.0f);
      // t=0: exact tie targeting row 17 / 3901 -> 17 must win.
      for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
        Q8Blk blk{};
        std::memcpy(&blk, raw.data() + static_cast<std::size_t>(17u) * rb + b * 34u, 34u);
        for (int i = 0; i < 32; ++i) hx[b * 32u + i] = static_cast<float>(blk.qs[i]) * 0.05f;
      }
      // t=1: all-negative logits (positive weights, negative x).
      auto raw_neg = make_gauss_q8(kRows, kCols);
      for (std::size_t i = 0; i < raw_neg.size(); i += 34u) {
        Q8Blk blk{};
        blk.d = __float2half(0.01f);
        for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<std::int8_t>(20 + (next_u() % 80u));
        std::memcpy(raw_neg.data() + i, &blk, 34u);
      }
      for (std::uint32_t c = 0u; c < kCols; ++c) hx[kCols + c] = -1.0f;
      // t=2: near-tie pair (~1e-4 apart).
      auto raw_nt = raw;
      for (std::uint32_t c = 0u; c < kCols; ++c) hx[2u * kCols + c] = hx[c];
      {
        Q8Blk b0{};
        std::memcpy(&b0, raw_nt.data() + static_cast<std::size_t>(3901u) * rb, 34u);
        b0.d = __float2half(__half2float(b0.d) + 1e-4f);
        std::memcpy(raw_nt.data() + static_cast<std::size_t>(3901u) * rb, &b0, 34u);
      }
      auto run_one = [&](const std::vector<std::uint8_t>& wraw, std::uint32_t rcnt,
                         const float* xp, std::uint32_t nt, const char* tag) {
        const std::size_t sb = hy4_head_sketch_bytes(8, rcnt, kCols);
        const std::size_t scb = hy4_head_screen_scratch_bytes(rcnt, kCols);
        void* dw = upload(wraw.data(), wraw.size(), tag);
        void* dx = upload(xp, static_cast<std::size_t>(nt) * kCols * 4u, tag);
        void* dsk = nullptr; void* dsc = nullptr; std::int32_t* di = nullptr;
        Require(hipMalloc(&dsk, sb) == hipSuccess && hipMalloc(&dsc, scb) == hipSuccess &&
                hipMalloc(&di, static_cast<std::size_t>(nt) * 4u) == hipSuccess, tag);
        Require(hy4_head_sketch_build(8, dw, rcnt, kCols, dsk, nullptr) == 0, tag);
        Require(hy4_head_argmax_screened(8, dw, dsk, dsc, scb, static_cast<const float*>(dx),
                                         rcnt, nt, kCols, di, nullptr, 0u, nullptr, nullptr) == 0, tag);
        std::vector<std::int32_t> out(nt);
        Require(hipMemcpy(out.data(), di, static_cast<std::size_t>(nt) * 4u, hipMemcpyDeviceToHost) == hipSuccess, tag);
        (void)hipFree(di); (void)hipFree(dsc); (void)hipFree(dsk); (void)hipFree(dx); (void)hipFree(dw);
        return out;
      };
      const auto g0 = run_one(raw, kRows, hx.data(), 1u, "s41 tie");
      Require(g0[0] == 17, "s41 exact tie lowest index");
      const auto g1 = run_one(raw_neg, kRows, hx.data() + kCols, 1u, "s41 neg");
      Require(g1[0] == exact_ref(raw_neg, kRows, kCols, hx.data() + kCols).second, "s41 all-negative");
      const auto g2 = run_one(raw_nt, kRows, hx.data() + 2u * kCols, 1u, "s41 near-tie");
      Require(g2[0] == exact_ref(raw_nt, kRows, kCols, hx.data() + 2u * kCols).second, "s41 near-tie");

      // TP2 split with cross-rank exact tie.
      constexpr std::uint32_t kTpHalf = 2048u, kTpT = 10u;
      std::vector<std::uint8_t> r0(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(kTpHalf * rb));
      std::vector<std::uint8_t> r1(raw.begin() + static_cast<std::ptrdiff_t>(kTpHalf * rb),
                                   raw.begin() + static_cast<std::ptrdiff_t>(2u * kTpHalf * rb));
      std::memcpy(r1.data() + static_cast<std::size_t>(19u) * rb,
                  r0.data() + static_cast<std::size_t>(19u) * rb, rb);
      std::vector<std::uint8_t> rfull = r0;
      rfull.insert(rfull.end(), r1.begin(), r1.end());
      std::vector<float> htx(static_cast<std::size_t>(kTpT) * kCols);
      for (float& v : htx) v = rnd_gauss();
      for (std::uint32_t b = 0u; b < kCols / 32u; ++b) {
        Q8Blk blk{};
        std::memcpy(&blk, r0.data() + static_cast<std::size_t>(19u) * rb + b * 34u, 34u);
        for (int i = 0; i < 32; ++i) htx[b * 32u + i] = static_cast<float>(blk.qs[i]) * 0.05f;
      }
      const std::size_t sb = hy4_head_sketch_bytes(8, kTpHalf, kCols);
      const std::size_t scb = hy4_head_screen_scratch_bytes(kTpHalf, kCols);
      void* d_r0 = upload(r0.data(), r0.size(), "s41 tp r0");
      void* d_r1 = upload(r1.data(), r1.size(), "s41 tp r1");
      void* d_tx = upload(htx.data(), htx.size() * 4u, "s41 tp x");
      void* d_sk0 = nullptr; void* d_sk1 = nullptr; void* d_sc = nullptr;
      float* d_tp0 = nullptr; float* d_tp1 = nullptr; std::int32_t* d_pick = nullptr;
      Require(hipMalloc(&d_sk0, sb) == hipSuccess && hipMalloc(&d_sk1, sb) == hipSuccess &&
              hipMalloc(&d_sc, scb) == hipSuccess &&
              hipMalloc(&d_tp0, 4u * kTpT * 4u) == hipSuccess &&
              hipMalloc(&d_tp1, 4u * kTpT * 4u) == hipSuccess &&
              hipMalloc(&d_pick, kTpT * 4u) == hipSuccess, "s41 tp alloc");
      Require(hy4_head_sketch_build(8, d_r0, kTpHalf, kCols, d_sk0, nullptr) == 0 &&
              hy4_head_sketch_build(8, d_r1, kTpHalf, kCols, d_sk1, nullptr) == 0, "s41 tp build");
      Require(hy4_head_argmax_screened(8, d_r0, d_sk0, d_sc, scb, static_cast<const float*>(d_tx),
                                       kTpHalf, kTpT, kCols, nullptr, d_tp0, 0u, nullptr, nullptr) == 0 &&
              hy4_head_argmax_screened(8, d_r1, d_sk1, d_sc, scb, static_cast<const float*>(d_tx),
                                       kTpHalf, kTpT, kCols, nullptr, d_tp1, 1u, nullptr, nullptr) == 0, "s41 tp run");
      Require(hy4_add_rows(d_tp0, d_tp1, 4u * kTpT) != 0, "s41 tp add");
      Require(hy4_argmax_pick_tp2(d_tp0, kTpT, kTpHalf, d_pick) != 0, "s41 tp pick");
      std::vector<std::int32_t> picked(kTpT);
      Require(hipMemcpy(picked.data(), d_pick, kTpT * 4u, hipMemcpyDeviceToHost) == hipSuccess, "s41 tp d2h");
      Require(picked[0] == 19, "s41 tp cross-rank tie rank 0 wins");
      for (std::uint32_t t = 0u; t < kTpT; ++t) {
        const auto ref = exact_ref(rfull, 2u * kTpHalf, kCols, htx.data() + static_cast<std::size_t>(t) * kCols);
        Require(picked[t] == ref.second, "s41 tp match full ref");
      }
      (void)hipFree(d_pick); (void)hipFree(d_tp1); (void)hipFree(d_tp0);
      (void)hipFree(d_sc); (void)hipFree(d_sk1); (void)hipFree(d_sk0);
      (void)hipFree(d_tx); (void)hipFree(d_r1); (void)hipFree(d_r0);
    }
  }
}

// ---------------------------------------------------------------------------
// Step 43 Track 43D: fused indexer_topk_batch_kernel + prune_map_kernel parity.
// ---------------------------------------------------------------------------
void TestStep43IndexerFusedTopkMap() {
  Step32EnvReset env_guard({
      "HY4_NO_STEP43", "HY4_NO_STEP43_LONGCTX", "HY4_NO_STEP43_RDMA",
      "HY4_NO_STEP43_HOST_AR", "HY4_NO_INDEXER_PRUNE", "HY4_NO_STEP33",
      "HY4_NO_STEP33_PRUNE_OCC", "HY4_NO_STEP5B", "HY4_NO_IDX_WMMA",
      "HY4_NO_STEP7", "HY4_NO_STEP7_IDX", "HY4_NO_STEP13",
      "HY4_NO_STEP13_IDX", "HY4_NO_STEP16", "HY4_NO_STEP16_IDX",
      "HY4_NO_IDX_EXACT_QLDS", "HY4_NO_IDX_F16POOL",
      "HY4_NO_IDX_COMPACT_FB", "HY4_NO_INDEXER_TILED",
      "HY4_NO_INDEXER_ROWS",
  });
  env_guard.UnsetAll();
  Step33FileGuard guard_all("/tmp/hy4-no-step43");
  Step33FileGuard guard_legacy("/tmp/hy4-no-step43-longctx");
  Step33FileGuard guard_prune("/tmp/hy4-no-indexer-prune");
  guard_all.Clear();
  guard_legacy.Clear();
  guard_prune.Clear();

  constexpr std::uint32_t kHeads = 16u;
  constexpr std::uint32_t kWidth = 128u;
  constexpr std::uint32_t kMaxPools = 512u;
  constexpr std::uint32_t kTopK = 2048u;
  constexpr std::uint32_t kKpool = 4u;
  constexpr std::uint32_t kCellStride = 2048u;
  constexpr std::uint32_t kPoolStride = 8192u;
  const float wscale =
      1.0f / std::sqrt(static_cast<float>(kHeads * kWidth));

  std::vector<float> h_pool(static_cast<std::size_t>(kPoolStride) * kWidth);
  for (std::size_t i = 0; i < h_pool.size(); ++i) {
    h_pool[i] = 0.2f * std::sin(0.031f * static_cast<float>((i % 2053) + 1));
  }
  float* d_pool = nullptr;
  void* d_p16 = nullptr;
  float* d_pnorm = nullptr;
  Require(hipMalloc(&d_pool, h_pool.size() * sizeof(float)) == hipSuccess,
          "s43 idx pool");
  Require(hipMalloc(&d_p16,
                    static_cast<std::size_t>(kPoolStride) * kWidth *
                        sizeof(__half)) == hipSuccess,
          "s43 idx p16");
  Require(hipMalloc(&d_pnorm,
                    static_cast<std::size_t>(kPoolStride) * sizeof(float)) ==
              hipSuccess,
          "s43 idx pnorm");
  Require(hipMemcpy(d_pool, h_pool.data(), h_pool.size() * sizeof(float),
                    hipMemcpyHostToDevice) == hipSuccess,
          "s43 idx pool copy");
  Require(hy4_indexer_sync_pool_f16(d_pool, d_p16, d_pnorm, 0u, kPoolStride,
                                    kWidth) == 1,
          "s43 idx sync pool");

  for (const std::uint32_t n_tokens : {1u, 7u, 17u, 128u}) {
    const char* tag = n_tokens == 1u    ? "s43 idx fused T1"
                      : n_tokens == 7u  ? "s43 idx fused T7"
                      : n_tokens == 17u ? "s43 idx fused T17"
                                         : "s43 idx fused T128";
    std::vector<float> h_iq(static_cast<std::size_t>(n_tokens) * kHeads *
                            kWidth);
    std::vector<float> h_w(static_cast<std::size_t>(n_tokens) * kHeads);
    std::vector<std::uint32_t> h_npool(n_tokens);
    for (std::size_t i = 0; i < h_iq.size(); ++i) {
      h_iq[i] = 0.5f * std::sin(0.017f * static_cast<float>((i % 4093) + 1));
    }
    for (std::size_t i = 0; i < h_w.size(); ++i) {
      h_w[i] = 0.6f * std::cos(0.11f * static_cast<float>((i % 97) + 1));
    }
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      h_npool[t] = 2048u + ((t * 997u) % (kPoolStride - 2048u + 1u));
    }
    float* d_iq = nullptr;
    float* d_w = nullptr;
    std::uint32_t* d_npool = nullptr;
    float* d_scores = nullptr;
    std::int32_t* d_sel = nullptr;
    std::int32_t* d_cells = nullptr;
    Require(hipMalloc(&d_iq, h_iq.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_w, h_w.size() * sizeof(float)) == hipSuccess, tag);
    Require(hipMalloc(&d_npool, h_npool.size() * sizeof(std::uint32_t)) ==
                hipSuccess,
            tag);
    Require(hipMalloc(&d_scores,
                      static_cast<std::size_t>(n_tokens) * kPoolStride *
                          sizeof(float)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_sel, static_cast<std::size_t>(n_tokens) * kMaxPools *
                                  sizeof(std::int32_t)) == hipSuccess,
            tag);
    Require(hipMalloc(&d_cells, static_cast<std::size_t>(n_tokens) *
                                    kCellStride * sizeof(std::int32_t)) ==
                hipSuccess,
            tag);
    Require(hipMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    Require(hipMemcpy(d_npool, h_npool.data(),
                      h_npool.size() * sizeof(std::uint32_t),
                      hipMemcpyHostToDevice) == hipSuccess,
            tag);
    auto capture = [&](std::vector<std::int32_t>& selected,
                       std::vector<std::int32_t>& cells) {
      Require(hipMemset(d_sel, 0,
                        static_cast<std::size_t>(n_tokens) * kMaxPools *
                            sizeof(std::int32_t)) == hipSuccess,
              tag);
      Require(hipMemset(d_cells, 0,
                        static_cast<std::size_t>(n_tokens) * kCellStride *
                            sizeof(std::int32_t)) == hipSuccess,
              tag);
      Require(hy4_indexer_select_batch_f16pool(
                  d_iq, d_w, d_pool, d_p16, d_pnorm, d_npool, n_tokens,
                  kPoolStride, kHeads, kWidth, wscale, kMaxPools, kTopK,
                  kKpool, 0u, kCellStride, d_scores, d_sel, d_cells) == 1,
              tag);
      Require(hipDeviceSynchronize() == hipSuccess, tag);
      selected.resize(static_cast<std::size_t>(n_tokens) * kMaxPools);
      cells.resize(static_cast<std::size_t>(n_tokens) * kCellStride);
      Require(hipMemcpy(selected.data(), d_sel,
                        selected.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
      Require(hipMemcpy(cells.data(), d_cells,
                        cells.size() * sizeof(std::int32_t),
                        hipMemcpyDeviceToHost) == hipSuccess,
              tag);
    };
    std::vector<std::int32_t> legacy_selected, legacy_cells;
    std::vector<std::int32_t> fused_selected, fused_cells;
    setenv("HY4_NO_STEP43_LONGCTX", "1", 1);
    capture(legacy_selected, legacy_cells);
    unsetenv("HY4_NO_STEP43_LONGCTX");
    guard_legacy.Clear();
    capture(fused_selected, fused_cells);
    Require(legacy_selected.size() == fused_selected.size(), tag);
    Require(legacy_cells.size() == fused_cells.size(), tag);
    Require(std::memcmp(legacy_selected.data(), fused_selected.data(),
                        legacy_selected.size() * sizeof(std::int32_t)) == 0,
            tag);
    Require(std::memcmp(legacy_cells.data(), fused_cells.data(),
                        legacy_cells.size() * sizeof(std::int32_t)) == 0,
            tag);
    std::printf("[step43-test] %s parity ok (tokens=%u pools=%u)\n", tag,
                n_tokens, kPoolStride);
    (void)hipFree(d_cells);
    (void)hipFree(d_sel);
    (void)hipFree(d_scores);
    (void)hipFree(d_npool);
    (void)hipFree(d_w);
    (void)hipFree(d_iq);
  }
  (void)hipFree(d_pnorm);
  (void)hipFree(d_p16);
  (void)hipFree(d_pool);
}

// ---------------------------------------------------------------------------
// Step 44 Track 44C: 12 -> 16 session batched DFly2.1 & block MLA kernels.
// Exercises na = n_sessions = 16 (N = 128) across slot prep, confidence scale,
// low-rank logit-correction top-1/top-2 (BF16 + Q8_0), and block MLA (F16 +
// Q8_0), specifically covering sessions 12..15.
// ---------------------------------------------------------------------------
void TestStep44Batch16Ops() {
  constexpr std::uint32_t kHidden = 3072u;
  constexpr std::uint32_t kRank = 128u;
  constexpr std::uint32_t kRows = 4131u;
  constexpr std::uint32_t kBaseRows = 16u;
  constexpr std::uint32_t kVocab = 64u;
  constexpr std::uint32_t kBlock = 8u;
  constexpr std::uint32_t kSlotK = 2u;
  constexpr std::uint32_t kNaMax = 16u;
  constexpr float kEps = 1e-6f;

  Require(kHy4MaxBatchSessions == 16u, "s44 max batch sessions");
  {
    const Hy4DflyMlaMeta meta{};
    const Hy4DflyMlaMeta12 meta12{};
    const Hy4DflySlotMeta slot{};
    const Hy4Dfly21BaseMap bmap{};
    Require(sizeof(meta.kv_by_session) == 16u * sizeof(void*),
            "s44 meta kv_by_session[16]");
    Require(sizeof(meta.sel_by_session) == 16u * sizeof(void*),
            "s44 meta sel_by_session[16]");
    Require(sizeof(meta.n_sel) == 16u * sizeof(std::uint32_t),
            "s44 meta n_sel[16]");
    Require(sizeof(slot.active) == 16u * sizeof(std::uint32_t),
            "s44 slot active[16]");
    Require(sizeof(slot.prev_tokens) == 16u * sizeof(std::int32_t),
            "s44 slot prev_tokens[16]");
    Require(sizeof(meta12.kv_by_session) == 16u * sizeof(void*),
            "s44 meta12 kv_by_session[16]");
    Require(sizeof(meta12.sel_by_session) == 16u * sizeof(void*),
            "s44 meta12 sel_by_session[16]");
    Require(sizeof(meta12.n_sel) == 16u * sizeof(std::uint32_t),
            "s44 meta12 n_sel[16]");
    Require(sizeof(bmap.row) == 16u * sizeof(std::uint32_t),
            "s44 bmap row[16]");
  }

  // -------------------------------------------------------------------------
  // 1. hy4_dfly_slot_prep_batch / _dev: na = 16, 0-bit parity against 16
  //    individual na = 1 per-session reference launches.
  // -------------------------------------------------------------------------
  {
    constexpr std::uint32_t kSess = 16u;
    std::uint32_t seed = 0x4401u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(seed >> 8) -
                                8388608) /
                 8388608.0f *
             2.0f;
    };
    std::vector<float> h_xn(static_cast<std::size_t>(kSess) * kBlock * kHidden);
    std::vector<float> h_emb(static_cast<std::size_t>(kVocab) * kHidden);
    std::vector<float> h_hn(kHidden), h_en(kHidden);
    for (auto& v : h_xn) v = 0.5f * rnd();
    for (auto& v : h_emb) v = 0.3f * rnd();
    for (std::uint32_t i = 0; i < kHidden; ++i) {
      h_hn[i] = 0.9f + 0.001f * static_cast<float>(i % 17u);
      h_en[i] = 1.1f - 0.001f * static_cast<float>(i % 13u);
    }
    float *d_xn = nullptr, *d_emb = nullptr, *d_hn = nullptr, *d_en = nullptr;
    float *d_hs_bat = nullptr, *d_cat_bat = nullptr;
    float *d_hs_map = nullptr, *d_cat_map = nullptr;
    float *d_hs_ref = nullptr, *d_cat_ref = nullptr;
    const std::size_t hs_bytes =
        static_cast<std::size_t>(kNaMax) * kHidden * sizeof(float);
    const std::size_t cat_bytes =
        static_cast<std::size_t>(kNaMax) * 2u * kHidden * sizeof(float);
    Require(hipMalloc(&d_xn, h_xn.size() * sizeof(float)) == hipSuccess,
            "s44 slot d_xn");
    Require(hipMalloc(&d_emb, h_emb.size() * sizeof(float)) == hipSuccess,
            "s44 slot d_emb");
    Require(hipMalloc(&d_hn, kHidden * sizeof(float)) == hipSuccess,
            "s44 slot d_hn");
    Require(hipMalloc(&d_en, kHidden * sizeof(float)) == hipSuccess,
            "s44 slot d_en");
    Require(hipMalloc(&d_hs_bat, hs_bytes) == hipSuccess, "s44 slot d_hs_bat");
    Require(hipMalloc(&d_cat_bat, cat_bytes) == hipSuccess,
            "s44 slot d_cat_bat");
    Require(hipMalloc(&d_hs_map, hs_bytes) == hipSuccess, "s44 slot d_hs_map");
    Require(hipMalloc(&d_cat_map, cat_bytes) == hipSuccess,
            "s44 slot d_cat_map");
    Require(hipMalloc(&d_hs_ref, hs_bytes) == hipSuccess, "s44 slot d_hs_ref");
    Require(hipMalloc(&d_cat_ref, cat_bytes) == hipSuccess,
            "s44 slot d_cat_ref");
    Require(hipMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 slot cp xn");
    Require(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 slot cp emb");
    Require(hipMemcpy(d_hn, h_hn.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 slot cp hn");
    Require(hipMemcpy(d_en, h_en.data(), kHidden * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 slot cp en");

    Hy4DflySlotMeta* h_meta = nullptr;
    void* d_meta_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_meta),
                          sizeof(Hy4DflySlotMeta),
                          hipHostMallocMapped) == hipSuccess,
            "s44 slot mapped meta");
    Require(hipHostGetDevicePointer(&d_meta_void, h_meta, 0) == hipSuccess,
            "s44 slot mapped meta dev ptr");
    const Hy4DflySlotMeta* d_meta =
        static_cast<const Hy4DflySlotMeta*>(d_meta_void);
    Hy4DflySlotMeta* h_meta1 = nullptr;
    void* d_meta1_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_meta1),
                          sizeof(Hy4DflySlotMeta),
                          hipHostMallocMapped) == hipSuccess,
            "s44 slot mapped meta1");
    Require(hipHostGetDevicePointer(&d_meta1_void, h_meta1, 0) == hipSuccess,
            "s44 slot mapped meta1 dev ptr");
    const Hy4DflySlotMeta* d_meta1 =
        static_cast<const Hy4DflySlotMeta*>(d_meta1_void);

    for (std::uint32_t j = 0; j < kNaMax; ++j) {
      h_meta->active[j] = j;
      // Mix valid and out-of-range prev tokens to exercise the fallback path.
      h_meta->prev_tokens[j] = static_cast<std::int32_t>(
                                   (j * 11u + 3u) % (kVocab + 2u)) -
                               1;
    }
    const Hy4DflySlotMeta meta_copy = *h_meta;
    Require(hipMemset(d_hs_bat, 0xA5, hs_bytes) == hipSuccess,
            "s44 slot clobber hs_bat");
    Require(hipMemset(d_cat_bat, 0xA5, cat_bytes) == hipSuccess,
            "s44 slot clobber cat_bat");
    Require(hipMemset(d_hs_map, 0xA5, hs_bytes) == hipSuccess,
            "s44 slot clobber hs_map");
    Require(hipMemset(d_cat_map, 0xA5, cat_bytes) == hipSuccess,
            "s44 slot clobber cat_map");
    Require(hipMemset(d_hs_ref, 0xA5, hs_bytes) == hipSuccess,
            "s44 slot clobber hs_ref");
    Require(hipMemset(d_cat_ref, 0xA5, cat_bytes) == hipSuccess,
            "s44 slot clobber cat_ref");
    Require(hy4_dfly_slot_prep_batch_dev(
                d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta, kNaMax, kBlock,
                kSlotK, kHidden, kEps, d_hs_bat, d_cat_bat, nullptr) == 1,
            "s44 slot dev na16 rc");
    Require(hy4_dfly_slot_prep_batch(
                d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, &meta_copy,
                kNaMax, kBlock, kSlotK, kHidden, kEps, d_hs_map, d_cat_map,
                nullptr) == 1,
            "s44 slot map na16 rc");
    Require(hipDeviceSynchronize() == hipSuccess, "s44 slot batch sync");

    for (std::uint32_t j = 0; j < kNaMax; ++j) {
      h_meta1->active[0] = meta_copy.active[j];
      h_meta1->prev_tokens[0] = meta_copy.prev_tokens[j];
      Require(hy4_dfly_slot_prep_batch_dev(
                  d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta1, 1u, kBlock,
                  kSlotK, kHidden, kEps,
                  d_hs_ref + static_cast<std::size_t>(j) * kHidden,
                  d_cat_ref + static_cast<std::size_t>(j) * 2u * kHidden,
                  nullptr) == 1,
              "s44 slot per-session rc");
      Require(hipDeviceSynchronize() == hipSuccess,
              "s44 slot per-session sync");
    }
    auto read_bytes = [&](const void* dev, std::size_t bytes,
                          const char* what) {
      std::vector<unsigned char> out(bytes);
      Require(hipMemcpy(out.data(), dev, bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      return out;
    };
    const auto hs_bat = read_bytes(d_hs_bat, hs_bytes, "s44 slot d2h hs_bat");
    const auto cat_bat =
        read_bytes(d_cat_bat, cat_bytes, "s44 slot d2h cat_bat");
    const auto hs_map = read_bytes(d_hs_map, hs_bytes, "s44 slot d2h hs_map");
    const auto cat_map =
        read_bytes(d_cat_map, cat_bytes, "s44 slot d2h cat_map");
    const auto hs_ref = read_bytes(d_hs_ref, hs_bytes, "s44 slot d2h hs_ref");
    const auto cat_ref =
        read_bytes(d_cat_ref, cat_bytes, "s44 slot d2h cat_ref");
    Require(hs_bat == hs_ref, "s44 slot dev hs 16-session 0-bit parity");
    Require(cat_bat == cat_ref, "s44 slot dev cat 16-session 0-bit parity");
    Require(hs_map == hs_ref, "s44 slot map hs 16-session 0-bit parity");
    Require(cat_map == cat_ref, "s44 slot map cat 16-session 0-bit parity");
    for (std::uint32_t j = 12u; j < 16u; ++j) {
      const std::size_t off = static_cast<std::size_t>(j) * kHidden;
      const std::size_t xn_off =
          (static_cast<std::size_t>(meta_copy.active[j]) * kBlock + kSlotK) *
          kHidden;
      for (std::uint32_t i = 0; i < 32u; ++i) {
        float got = 0.0f;
        std::memcpy(&got, &hs_bat[(off + i) * sizeof(float)], sizeof(float));
        Require(got == h_xn[xn_off + i], "s44 slot col12..15 hs value");
      }
    }
    Require(hy4_dfly_slot_prep_batch_dev(
                d_xn, d_emb, 0u, kVocab, d_hn, d_en, d_meta, 17u, kBlock,
                kSlotK, kHidden, kEps, d_hs_bat, d_cat_bat, nullptr) == 0,
            "s44 slot dev na17 rejected");
    Require(hy4_dfly_slot_prep_batch(
                d_xn, d_emb, 0u, kVocab, d_hn, d_en, nullptr, &meta_copy, 17u,
                kBlock, kSlotK, kHidden, kEps, d_hs_map, d_cat_map,
                nullptr) == 0,
            "s44 slot map na17 rejected");
    std::printf("[step44-test] slot_prep na=16 0-bit parity ok\n");
    (void)hipHostFree(h_meta1);
    (void)hipHostFree(h_meta);
    (void)hipFree(d_cat_ref);
    (void)hipFree(d_hs_ref);
    (void)hipFree(d_cat_map);
    (void)hipFree(d_hs_map);
    (void)hipFree(d_cat_bat);
    (void)hipFree(d_hs_bat);
    (void)hipFree(d_en);
    (void)hipFree(d_hn);
    (void)hipFree(d_emb);
    (void)hipFree(d_xn);
  }

  // -------------------------------------------------------------------------
  // 2. hy4_dfly21_scale_and_conf: na = 16 in-place lc_low scaling + optional
  //    3200-dim confidence dot (mode 1) / TP2 rank-1 clear (mode 2).
  // -------------------------------------------------------------------------
  {
    std::uint32_t seed = 0x4402u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return static_cast<float>(seed >> 9) / 4194304.0f - 1.0f;
    };
    for (std::uint32_t na : {1u, 12u, 16u}) {
      std::vector<float> lc0(na * kRank), hs(na * kHidden);
      std::vector<float> cw(kHidden + kRank);
      for (auto& v : lc0) v = rnd();
      for (auto& v : hs) v = rnd();
      for (auto& v : cw) v = rnd();
      const float scale = 0.37f;
      float *d_lc = nullptr, *d_hs = nullptr;
      float *d_cw = nullptr, *d_out = nullptr;
      Require(hipMalloc(&d_lc, lc0.size() * sizeof(float)) == hipSuccess,
              "s44 conf lc");
      Require(hipMalloc(&d_hs, hs.size() * sizeof(float)) == hipSuccess,
              "s44 conf hs");
      Require(hipMalloc(&d_cw, cw.size() * sizeof(float)) == hipSuccess,
              "s44 conf cw");
      Require(hipMalloc(&d_out, na * sizeof(float)) == hipSuccess,
              "s44 conf out");
      Require(hipMemcpy(d_hs, hs.data(), hs.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s44 conf cp hs");
      Require(hipMemcpy(d_cw, cw.data(), cw.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s44 conf cp cw");
      for (int mode = 0; mode <= 2; ++mode) {
        std::vector<float> out_init(na, -999.0f);
        Require(hipMemcpy(d_lc, lc0.data(), lc0.size() * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s44 conf cp lc");
        Require(hipMemcpy(d_out, out_init.data(), na * sizeof(float),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s44 conf cp out");
        Require(hy4_dfly21_scale_and_conf(d_lc, scale, d_hs, d_cw, d_out,
                                          mode, na, kHidden, kRank,
                                          nullptr) == 0,
                "s44 conf rc");
        Require(hipDeviceSynchronize() == hipSuccess, "s44 conf sync");
        std::vector<float> lc_got(na * kRank), out_got(na);
        Require(hipMemcpy(lc_got.data(), d_lc,
                          lc_got.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s44 conf d2h lc");
        Require(hipMemcpy(out_got.data(), d_out, out_got.size() * sizeof(float),
                          hipMemcpyDeviceToHost) == hipSuccess,
                "s44 conf d2h out");
        std::vector<float> lc_scaled(lc0.size());
        for (std::size_t i = 0u; i < lc0.size(); ++i) {
          lc_scaled[i] = lc0[i] * scale;
          RequireNear(lc_got[i], lc_scaled[i], 1e-6f, "s44 conf lc scale");
        }
        if (mode == 0) {
          for (float v : out_got)
            Require(v == -999.0f, "s44 conf mode0 untouched");
        } else if (mode == 2) {
          for (float v : out_got) Require(v == 0.0f, "s44 conf mode2 zero");
        } else {
          for (std::uint32_t j = 0u; j < na; ++j) {
            double ref = 0.0;
            for (std::uint32_t i = 0u; i < kHidden; ++i)
              ref += static_cast<double>(cw[i]) *
                     static_cast<double>(hs[j * kHidden + i]);
            for (std::uint32_t i = 0u; i < kRank; ++i)
              ref += static_cast<double>(cw[kHidden + i]) *
                     static_cast<double>(lc_scaled[j * kRank + i]);
            const double diff = std::fabs(static_cast<double>(out_got[j]) - ref);
            Require(diff <= 1e-4 * std::max(1.0, std::fabs(ref)),
                    "s44 conf dot");
          }
        }
      }
      Require(hy4_dfly21_scale_and_conf(d_lc, 1.0f, nullptr, nullptr, nullptr,
                                        0, 17u, 1u, kRank) == 1,
              "s44 conf na17 rejected");
      (void)hipFree(d_out);
      (void)hipFree(d_cw);
      (void)hipFree(d_hs);
      (void)hipFree(d_lc);
    }
    std::printf("[step44-test] scale_and_conf na=16 parity ok\n");
  }

  // -------------------------------------------------------------------------
  // 3. hy4_dfly21_lc_{argmax,top2}_dev: BF16 and Q8_0, tokens = 16 (columns
  //    0..15, exercising sessions 12..15), 0-bit parity vs the base-map path
  //    and host reference, single-GPU and TP2 staging.
  // -------------------------------------------------------------------------
  {
    struct Q8Blk {
      __half d;
      std::int8_t qs[32];
    };
    static_assert(sizeof(Q8Blk) == 34u, "s44 q8blk layout");
    constexpr std::uint32_t kTok = 16u;
    const std::uint32_t full_rows = 2u * kRows;
    std::uint32_t lseed = 0x4403u;
    auto lrnd = [&]() {
      lseed = lseed * 1664525u + 1013904223u;
      return static_cast<float>(static_cast<std::int32_t>(lseed >> 8) -
                                8388608) /
             8388608.0f;
    };
    std::vector<float> h_lc(static_cast<std::size_t>(kTok) * kRank);
    for (auto& v : h_lc) v = 0.5f * lrnd();
    std::vector<float> h_base(static_cast<std::size_t>(kBaseRows) * kRows);
    for (auto& v : h_base) v = 2.0f * lrnd();
    float* d_lc = nullptr;
    float* d_base = nullptr;
    Require(hipMalloc(&d_lc, h_lc.size() * sizeof(float)) == hipSuccess,
            "s44 lc d_lc");
    Require(hipMalloc(&d_base, h_base.size() * sizeof(float)) == hipSuccess,
            "s44 lc d_base");
    Require(hipMemcpy(d_lc, h_lc.data(), h_lc.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 lc cp lc");
    Require(hipMemcpy(d_base, h_base.data(), h_base.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 lc cp base");

    std::uint32_t* h_base_rows = nullptr;
    void* d_base_rows_void = nullptr;
    Require(hipHostMalloc(reinterpret_cast<void**>(&h_base_rows),
                          kTok * sizeof(std::uint32_t),
                          hipHostMallocMapped) == hipSuccess,
            "s44 lc mapped base rows");
    Require(hipHostGetDevicePointer(&d_base_rows_void, h_base_rows, 0) ==
                hipSuccess,
            "s44 lc mapped base rows dev ptr");
    const std::uint32_t* d_base_rows =
        static_cast<const std::uint32_t*>(d_base_rows_void);

    std::int32_t *d_arg_ref = nullptr, *d_arg_dev = nullptr;
    std::int32_t *d_i1_ref = nullptr, *d_i2_ref = nullptr;
    std::int32_t *d_i1_dev = nullptr, *d_i2_dev = nullptr;
    float *d_v1_ref = nullptr, *d_v2_ref = nullptr;
    float *d_v1_dev = nullptr, *d_v2_dev = nullptr;
    float *d_tpa_ref0 = nullptr, *d_tpa_ref1 = nullptr;
    float *d_tpa_dev0 = nullptr, *d_tpa_dev1 = nullptr;
    float *d_tp2_ref0 = nullptr, *d_tp2_ref1 = nullptr;
    float *d_tp2_dev0 = nullptr, *d_tp2_dev1 = nullptr;
    const std::size_t idx_bytes =
        static_cast<std::size_t>(kTok) * sizeof(std::int32_t);
    const std::size_t val_bytes =
        static_cast<std::size_t>(kTok) * sizeof(float);
    const std::size_t tpa_alloc =
        static_cast<std::size_t>(4u * kTok) * sizeof(float);
    const std::size_t tp2_alloc =
        static_cast<std::size_t>(8u * kTok) * sizeof(float);
    Require(hipMalloc(&d_arg_ref, idx_bytes) == hipSuccess,
            "s44 lc d_arg_ref");
    Require(hipMalloc(&d_arg_dev, idx_bytes) == hipSuccess,
            "s44 lc d_arg_dev");
    Require(hipMalloc(&d_i1_ref, idx_bytes) == hipSuccess, "s44 lc d_i1_ref");
    Require(hipMalloc(&d_i2_ref, idx_bytes) == hipSuccess, "s44 lc d_i2_ref");
    Require(hipMalloc(&d_i1_dev, idx_bytes) == hipSuccess, "s44 lc d_i1_dev");
    Require(hipMalloc(&d_i2_dev, idx_bytes) == hipSuccess, "s44 lc d_i2_dev");
    Require(hipMalloc(&d_v1_ref, val_bytes) == hipSuccess, "s44 lc d_v1_ref");
    Require(hipMalloc(&d_v2_ref, val_bytes) == hipSuccess, "s44 lc d_v2_ref");
    Require(hipMalloc(&d_v1_dev, val_bytes) == hipSuccess, "s44 lc d_v1_dev");
    Require(hipMalloc(&d_v2_dev, val_bytes) == hipSuccess, "s44 lc d_v2_dev");
    Require(hipMalloc(&d_tpa_ref0, tpa_alloc) == hipSuccess,
            "s44 lc d_tpa_ref0");
    Require(hipMalloc(&d_tpa_ref1, tpa_alloc) == hipSuccess,
            "s44 lc d_tpa_ref1");
    Require(hipMalloc(&d_tpa_dev0, tpa_alloc) == hipSuccess,
            "s44 lc d_tpa_dev0");
    Require(hipMalloc(&d_tpa_dev1, tpa_alloc) == hipSuccess,
            "s44 lc d_tpa_dev1");
    Require(hipMalloc(&d_tp2_ref0, tp2_alloc) == hipSuccess,
            "s44 lc d_tp2_ref0");
    Require(hipMalloc(&d_tp2_ref1, tp2_alloc) == hipSuccess,
            "s44 lc d_tp2_ref1");
    Require(hipMalloc(&d_tp2_dev0, tp2_alloc) == hipSuccess,
            "s44 lc d_tp2_dev0");
    Require(hipMalloc(&d_tp2_dev1, tp2_alloc) == hipSuccess,
            "s44 lc d_tp2_dev1");

    auto read_bytes = [&](const void* dev, std::size_t bytes,
                          const char* what) {
      std::vector<unsigned char> out(bytes);
      Require(hipMemcpy(out.data(), dev, bytes, hipMemcpyDeviceToHost) ==
                  hipSuccess,
              what);
      return out;
    };
    auto near_rel = [](float got, float want, float tol) {
      return std::fabs(got - want) <= tol * std::max(1.0f, std::fabs(want));
    };
    auto better = [](float av, std::int32_t ai, float bv, std::int32_t bi) {
      if (bi < 0) return ai >= 0;
      if (ai < 0) return false;
      return av > bv || (av == bv && ai < bi);
    };

    for (int type : {30, 8}) {
      const std::size_t row_bytes =
          (type == 30) ? static_cast<std::size_t>(kRank) * 2u
                       : 4u * sizeof(Q8Blk);
      std::uint32_t wseed = 0x4404u + static_cast<std::uint32_t>(type) * 131u;
      auto wrnd = [&]() {
        wseed = wseed * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<std::int32_t>(wseed >> 8) -
                                  8388608) /
               8388608.0f;
      };
      std::vector<std::uint16_t> h_bf;
      std::vector<Q8Blk> h_q8;
      if (type == 30) {
        h_bf.resize(static_cast<std::size_t>(full_rows) * kRank);
        for (auto& v : h_bf) {
          const float w = 0.0625f * wrnd();
          std::uint32_t bits = 0u;
          std::memcpy(&bits, &w, sizeof(bits));
          v = static_cast<std::uint16_t>(bits >> 16);
        }
      } else {
        h_q8.resize(static_cast<std::size_t>(full_rows) * 4u);
        for (Q8Blk& blk : h_q8) {
          blk.d = __float2half(0.001f * (1.0f + std::fabs(wrnd())));
          for (int i = 0; i < 32; ++i) {
            const int q = static_cast<int>(std::lrintf(55.0f * wrnd()));
            blk.qs[i] = static_cast<std::int8_t>(
                std::max(-127, std::min(127, q)));
          }
        }
      }
      // Host reference dots in the exact kernel float order (4 lanes of 32
      // sequential fmaf, then (l0+l2)+(l1+l3)).
      std::vector<float> dots(static_cast<std::size_t>(kTok) * full_rows);
      if (type == 30) {
        for (std::uint32_t r = 0u; r < full_rows; ++r) {
          float wf[kRank];
          for (std::uint32_t c = 0u; c < kRank; ++c) {
            const std::uint32_t bits =
                static_cast<std::uint32_t>(
                    h_bf[static_cast<std::size_t>(r) * kRank + c])
                << 16;
            std::memcpy(&wf[c], &bits, 4u);
          }
          for (std::uint32_t j = 0u; j < kTok; ++j) {
            const float* lc =
                h_lc.data() + static_cast<std::size_t>(j) * kRank;
            float la[4];
            for (int t = 0; t < 4; ++t) {
              float a = 0.0f;
              for (int k = 0; k < 32; ++k)
                a = std::fmaf(wf[t * 32 + k], lc[t * 32 + k], a);
              la[t] = a;
            }
            dots[static_cast<std::size_t>(j) * full_rows + r] =
                (la[0] + la[2]) + (la[1] + la[3]);
          }
        }
      } else {
        for (std::uint32_t r = 0u; r < full_rows; ++r) {
          float wf[kRank];
          float d[4];
          for (int t = 0; t < 4; ++t) {
            const Q8Blk& blk =
                h_q8[static_cast<std::size_t>(r) * 4u +
                     static_cast<std::uint32_t>(t)];
            d[t] = __half2float(blk.d);
            for (int k = 0; k < 32; ++k)
              wf[t * 32 + k] = static_cast<float>(blk.qs[k]);
          }
          for (std::uint32_t j = 0u; j < kTok; ++j) {
            const float* lc =
                h_lc.data() + static_cast<std::size_t>(j) * kRank;
            float la[4];
            for (int t = 0; t < 4; ++t) {
              float sum = 0.0f;
              for (int k = 0; k < 32; ++k)
                sum = std::fmaf(wf[t * 32 + k], lc[t * 32 + k], sum);
              la[t] = d[t] * sum;
            }
            dots[static_cast<std::size_t>(j) * full_rows + r] =
                (la[0] + la[2]) + (la[1] + la[3]);
          }
        }
      }
      void* d_w = nullptr;
      Require(hipMalloc(&d_w,
                        static_cast<std::size_t>(full_rows) * row_bytes) ==
                    hipSuccess,
                "s44 lc d_w");
      if (type == 30) {
        Require(hipMemcpy(d_w, h_bf.data(), h_bf.size() * 2u,
                          hipMemcpyHostToDevice) == hipSuccess,
                "s44 lc cp bf");
      } else {
        Require(hipMemcpy(d_w, h_q8.data(), h_q8.size() * sizeof(Q8Blk),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s44 lc cp q8");
      }
      const void* d_w1 = static_cast<const char*>(d_w) +
                         static_cast<std::size_t>(kRows) * row_bytes;

      for (int map_case = 0; map_case < 2; ++map_case) {
        const bool use_map = map_case == 1;
        Hy4Dfly21BaseMap bmap{};
        Hy4Dfly21BaseMap* bmap_ptr = nullptr;
        std::uint32_t uniform_row = 5u;
        if (use_map) {
          for (std::uint32_t j = 0u; j < kTok; ++j) {
            bmap.row[j] = (j * 5u + 3u) % kBaseRows;
            h_base_rows[j] = bmap.row[j];
          }
          bmap_ptr = &bmap;
          uniform_row = 0u;
        } else {
          for (std::uint32_t j = 0u; j < kTok; ++j)
            h_base_rows[j] = uniform_row;
        }
        float ref_val[kTok][2];
        std::int32_t ref_idx[kTok][2];
        for (std::uint32_t j = 0u; j < kTok; ++j) {
          const std::uint32_t brow = use_map ? bmap.row[j] : uniform_row;
          float tv[2] = {-INFINITY, -INFINITY};
          std::int32_t ti[2] = {-1, -1};
          for (std::uint32_t r = 0u; r < kRows; ++r) {
            const std::uint32_t local = r;
            float logit =
                dots[static_cast<std::size_t>(j) * full_rows + r] +
                h_base[static_cast<std::size_t>(brow) * kRows + local];
            if (!std::isfinite(logit)) logit = 0.0f;
            const std::int32_t idx = static_cast<std::int32_t>(r);
            if (!better(logit, idx, tv[1], ti[1])) continue;
            if (better(logit, idx, tv[0], ti[0])) {
              tv[1] = tv[0];
              ti[1] = ti[0];
              tv[0] = logit;
              ti[0] = idx;
            } else {
              tv[1] = logit;
              ti[1] = idx;
            }
          }
          ref_val[j][0] = tv[0];
          ref_val[j][1] = tv[1];
          ref_idx[j][0] = ti[0];
          ref_idx[j][1] = ti[1];
        }

        // argmax single-GPU: dev vs base-map 0-bit parity + host reference.
        Require(hipMemset(d_arg_ref, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber arg_ref");
        Require(hipMemset(d_arg_dev, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber arg_dev");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, d_arg_ref, nullptr, 0u, nullptr) == 0,
                "s44 lc arg ref");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    d_arg_dev, nullptr, 0u, nullptr) == 0,
                "s44 lc arg dev");
        Require(hipDeviceSynchronize() == hipSuccess, "s44 lc arg sync");
        const auto arg_ref_b =
            read_bytes(d_arg_ref, idx_bytes, "s44 lc arg d2h ref");
        const auto arg_dev_b =
            read_bytes(d_arg_dev, idx_bytes, "s44 lc arg d2h dev");
        Require(arg_ref_b == arg_dev_b, "s44 lc argmax 16-col 0-bit parity");
        std::vector<std::int32_t> arg_got(kTok);
        std::memcpy(arg_got.data(), arg_dev_b.data(), idx_bytes);
        for (std::uint32_t j = 0u; j < kTok; ++j) {
          Require(arg_got[j] == ref_idx[j][0], "s44 lc argmax idx");
        }
        for (std::uint32_t j = 12u; j < kTok; ++j) {
          Require(arg_got[j] == ref_idx[j][0], "s44 lc argmax col12..15");
        }

        // top2 single-GPU: dev vs base-map 0-bit parity + host reference.
        Require(hipMemset(d_i1_ref, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber i1_ref");
        Require(hipMemset(d_i2_ref, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber i2_ref");
        Require(hipMemset(d_i1_dev, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber i1_dev");
        Require(hipMemset(d_i2_dev, 0xA5, idx_bytes) == hipSuccess,
                "s44 lc clobber i2_dev");
        Require(hipMemset(d_v1_ref, 0xA5, val_bytes) == hipSuccess,
                "s44 lc clobber v1_ref");
        Require(hipMemset(d_v2_ref, 0xA5, val_bytes) == hipSuccess,
                "s44 lc clobber v2_ref");
        Require(hipMemset(d_v1_dev, 0xA5, val_bytes) == hipSuccess,
                "s44 lc clobber v1_dev");
        Require(hipMemset(d_v2_dev, 0xA5, val_bytes) == hipSuccess,
                "s44 lc clobber v2_dev");
        Require(hy4_dfly21_lc_top2(
                    type, d_w, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, d_i1_ref, d_v1_ref, d_i2_ref, d_v2_ref,
                    nullptr, 0u, nullptr) == 0,
                "s44 lc top2 ref");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    d_i1_dev, d_v1_dev, d_i2_dev, d_v2_dev, nullptr, 0u,
                    nullptr) == 0,
                "s44 lc top2 dev");
        Require(hipDeviceSynchronize() == hipSuccess, "s44 lc top2 sync");
        const auto i1_ref_b =
            read_bytes(d_i1_ref, idx_bytes, "s44 lc d2h i1r");
        const auto i1_dev_b =
            read_bytes(d_i1_dev, idx_bytes, "s44 lc d2h i1d");
        const auto i2_ref_b =
            read_bytes(d_i2_ref, idx_bytes, "s44 lc d2h i2r");
        const auto i2_dev_b =
            read_bytes(d_i2_dev, idx_bytes, "s44 lc d2h i2d");
        const auto v1_ref_b =
            read_bytes(d_v1_ref, val_bytes, "s44 lc d2h v1r");
        const auto v1_dev_b =
            read_bytes(d_v1_dev, val_bytes, "s44 lc d2h v1d");
        const auto v2_ref_b =
            read_bytes(d_v2_ref, val_bytes, "s44 lc d2h v2r");
        const auto v2_dev_b =
            read_bytes(d_v2_dev, val_bytes, "s44 lc d2h v2d");
        Require(i1_ref_b == i1_dev_b, "s44 lc top2 i1 16-col parity");
        Require(i2_ref_b == i2_dev_b, "s44 lc top2 i2 16-col parity");
        Require(v1_ref_b == v1_dev_b, "s44 lc top2 v1 16-col parity");
        Require(v2_ref_b == v2_dev_b, "s44 lc top2 v2 16-col parity");
        std::vector<std::int32_t> gi1(kTok), gi2(kTok);
        std::vector<float> gv1(kTok), gv2(kTok);
        std::memcpy(gi1.data(), i1_dev_b.data(), idx_bytes);
        std::memcpy(gi2.data(), i2_dev_b.data(), idx_bytes);
        std::memcpy(gv1.data(), v1_dev_b.data(), val_bytes);
        std::memcpy(gv2.data(), v2_dev_b.data(), val_bytes);
        for (std::uint32_t j = 0u; j < kTok; ++j) {
          Require(gi1[j] == ref_idx[j][0] && gi2[j] == ref_idx[j][1],
                  "s44 lc top2 idx");
          Require(gi1[j] != gi2[j], "s44 lc top2 distinct");
          Require(gi1[j] == arg_got[j], "s44 lc top2[0] == argmax");
          Require(near_rel(gv1[j], ref_val[j][0], 1e-4f),
                  "s44 lc top2 val1");
          Require(near_rel(gv2[j], ref_val[j][1], 1e-4f),
                  "s44 lc top2 val2");
        }
        for (std::uint32_t j = 12u; j < kTok; ++j) {
          Require(gi1[j] == ref_idx[j][0] && gi2[j] == ref_idx[j][1],
                  "s44 lc top2 col12..15 idx");
          Require(near_rel(gv1[j], ref_val[j][0], 1e-4f) &&
                      near_rel(gv2[j], ref_val[j][1], 1e-4f),
                  "s44 lc top2 col12..15 val");
        }

        // TP2 staging parity (dev vs base-map) for tokens = 16, rank 0/1.
        Require(hipMemset(d_tpa_ref0, 0xA5, tpa_alloc) == hipSuccess,
                "s44 lc clobber tpa_ref0");
        Require(hipMemset(d_tpa_ref1, 0xA5, tpa_alloc) == hipSuccess,
                "s44 lc clobber tpa_ref1");
        Require(hipMemset(d_tpa_dev0, 0xA5, tpa_alloc) == hipSuccess,
                "s44 lc clobber tpa_dev0");
        Require(hipMemset(d_tpa_dev1, 0xA5, tpa_alloc) == hipSuccess,
                "s44 lc clobber tpa_dev1");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, nullptr, d_tpa_ref0, 0u, nullptr) == 0,
                "s44 lc tp arg ref0");
        Require(hy4_dfly21_lc_argmax(
                    type, d_w1, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, nullptr, d_tpa_ref1, 1u, nullptr) == 0,
                "s44 lc tp arg ref1");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    nullptr, d_tpa_dev0, 0u, nullptr) == 0,
                "s44 lc tp arg dev0");
        Require(hy4_dfly21_lc_argmax_dev(
                    type, d_w1, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    nullptr, d_tpa_dev1, 1u, nullptr) == 0,
                "s44 lc tp arg dev1");
        Require(hipDeviceSynchronize() == hipSuccess,
                "s44 lc tp arg sync");
        Require(read_bytes(d_tpa_ref0, tpa_alloc, "s44 lc tp arg r0") ==
                    read_bytes(d_tpa_dev0, tpa_alloc, "s44 lc tp arg d0"),
                "s44 lc tp arg rank0 16-col parity");
        Require(read_bytes(d_tpa_ref1, tpa_alloc, "s44 lc tp arg r1") ==
                    read_bytes(d_tpa_dev1, tpa_alloc, "s44 lc tp arg d1"),
                "s44 lc tp arg rank1 16-col parity");

        Require(hipMemset(d_tp2_ref0, 0xA5, tp2_alloc) == hipSuccess,
                "s44 lc clobber tp2_ref0");
        Require(hipMemset(d_tp2_ref1, 0xA5, tp2_alloc) == hipSuccess,
                "s44 lc clobber tp2_ref1");
        Require(hipMemset(d_tp2_dev0, 0xA5, tp2_alloc) == hipSuccess,
                "s44 lc clobber tp2_dev0");
        Require(hipMemset(d_tp2_dev1, 0xA5, tp2_alloc) == hipSuccess,
                "s44 lc clobber tp2_dev1");
        Require(hy4_dfly21_lc_top2(
                    type, d_w, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, nullptr, nullptr, nullptr, nullptr,
                    d_tp2_ref0, 0u, nullptr) == 0,
                "s44 lc tp top2 ref0");
        Require(hy4_dfly21_lc_top2(
                    type, d_w1, d_lc, d_base, uniform_row, bmap_ptr, kRows,
                    kTok, kRank, nullptr, nullptr, nullptr, nullptr,
                    d_tp2_ref1, 1u, nullptr) == 0,
                "s44 lc tp top2 ref1");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_dev0, 0u,
                    nullptr) == 0,
                "s44 lc tp top2 dev0");
        Require(hy4_dfly21_lc_top2_dev(
                    type, d_w1, d_lc, d_base, d_base_rows, kRows, kTok, kRank,
                    nullptr, nullptr, nullptr, nullptr, d_tp2_dev1, 1u,
                    nullptr) == 0,
                "s44 lc tp top2 dev1");
        Require(hipDeviceSynchronize() == hipSuccess,
                "s44 lc tp top2 sync");
        Require(read_bytes(d_tp2_ref0, tp2_alloc, "s44 lc tp top2 r0") ==
                    read_bytes(d_tp2_dev0, tp2_alloc, "s44 lc tp top2 d0"),
                "s44 lc tp top2 rank0 16-col parity");
        Require(read_bytes(d_tp2_ref1, tp2_alloc, "s44 lc tp top2 r1") ==
                    read_bytes(d_tp2_dev1, tp2_alloc, "s44 lc tp top2 d1"),
                "s44 lc tp top2 rank1 16-col parity");
        std::printf(
            "[step44-test] lc type=%d %s tokens=16 cols0..15 0-bit ok\n",
            type, use_map ? "base-map" : "uniform-row");
      }

      Require(hy4_dfly21_lc_argmax_dev(
                  type, d_w, d_lc, d_base, d_base_rows, kRows, 17u, kRank,
                  d_arg_dev, nullptr, 0u, nullptr) == 1,
              "s44 lc argmax dev tokens17 rejected");
      Require(hy4_dfly21_lc_top2_dev(
                  type, d_w, d_lc, d_base, d_base_rows, kRows, 17u, kRank,
                  d_i1_dev, d_v1_dev, d_i2_dev, d_v2_dev, nullptr, 0u,
                  nullptr) == 1,
              "s44 lc top2 dev tokens17 rejected");
      (void)hipFree(d_w);
    }

    (void)hipHostFree(h_base_rows);
    (void)hipFree(d_tp2_dev1);
    (void)hipFree(d_tp2_dev0);
    (void)hipFree(d_tp2_ref1);
    (void)hipFree(d_tp2_ref0);
    (void)hipFree(d_tpa_dev1);
    (void)hipFree(d_tpa_dev0);
    (void)hipFree(d_tpa_ref1);
    (void)hipFree(d_tpa_ref0);
    (void)hipFree(d_v2_dev);
    (void)hipFree(d_v1_dev);
    (void)hipFree(d_v2_ref);
    (void)hipFree(d_v1_ref);
    (void)hipFree(d_i2_dev);
    (void)hipFree(d_i1_dev);
    (void)hipFree(d_i2_ref);
    (void)hipFree(d_i1_ref);
    (void)hipFree(d_arg_dev);
    (void)hipFree(d_arg_ref);
    (void)hipFree(d_base);
    (void)hipFree(d_lc);
  }

  // -------------------------------------------------------------------------
  // 4. hy4_dfly_mla_f16_causal / hy4_dfly_mla_q8kv_causal: n_sessions = 16
  //    (n_tokens = 128, split cap 512/128 = 4), n_sel = 64 (no split) and
  //    n_sel = 300 (4-way split), per-session reference parity.
  // -------------------------------------------------------------------------
  {
    struct alignas(16) Hy4Q8KvRow {
      std::int8_t qs[512];
      __half scales[16];
      __half kpe[64];
    };
    static_assert(sizeof(Hy4Q8KvRow) == 672u, "s44 q8 kv row size");
    static_assert(offsetof(Hy4Q8KvRow, scales) == 512u,
                  "s44 q8 kv scales offset");
    static_assert(offsetof(Hy4Q8KvRow, kpe) == 544u,
                  "s44 q8 kv kpe offset");

    constexpr std::uint32_t kNs = 16u, kBlk = 8u, kHeads = 16u;
    constexpr std::uint32_t kDk = 576u, kDv = 512u, kRing = 512u;
    constexpr std::uint32_t kRot = 64u;
    constexpr std::uint32_t kMaxSel = 300u;
    const float scale = 1.0f / std::sqrt(256.0f);
    const float theta = 10000.0f, eps = 1e-6f;
    std::uint32_t seed = 0x4440u;
    auto rnd = [&]() {
      seed = seed * 1664525u + 1013904223u;
      return 0.2f * (static_cast<float>(seed & 0xffffu) / 32768.0f - 1.0f);
    };
    const std::size_t q_elems =
        static_cast<std::size_t>(kNs) * kBlk * kHeads * kDk;
    const std::size_t out_elems =
        static_cast<std::size_t>(kNs) * kBlk * kHeads * kDv;
    const std::size_t bkv_elems = static_cast<std::size_t>(kNs) * kBlk * kDk;
    std::vector<float> h_sinks(kHeads);
    for (auto& v : h_sinks) v = rnd();
    std::vector<__half> h_qh(q_elems);
    std::vector<float> h_qf(q_elems);
    for (std::size_t i = 0; i < q_elems; ++i) {
      h_qh[i] = __float2half(rnd());
      h_qf[i] = __half2float(h_qh[i]);
    }
    std::vector<__half> h_bkv(bkv_elems);
    for (auto& v : h_bkv) v = __float2half(rnd());
    std::vector<float> h_norm(kDv);
    for (std::uint32_t i = 0; i < kDv; ++i)
      h_norm[i] = 0.8f + 0.4f * static_cast<float>(i % 17u) / 16.0f;

    __half *d_qh = nullptr, *d_bkv = nullptr;
    float *d_qf = nullptr, *d_sinks = nullptr;
    std::int32_t* d_cells = nullptr;
    __half* d_keys_pack = nullptr;
    float* d_scores = nullptr;
    float *d_out_f16 = nullptr, *d_out_q8 = nullptr;
    float *d_ref_f16 = nullptr, *d_ref_q8 = nullptr;
    float* d_latent = nullptr;
    float* d_norm = nullptr;
    __half* d_kv_state[kNs] = {};
    Hy4Q8KvRow* d_q8_state[kNs] = {};
    std::int32_t* d_sel_state[kNs] = {};

    Require(hipMalloc(&d_qh, h_qh.size() * sizeof(__half)) == hipSuccess,
            "s44 mla qh");
    Require(hipMalloc(&d_qf, h_qf.size() * sizeof(float)) == hipSuccess,
            "s44 mla qf");
    Require(hipMalloc(&d_bkv, h_bkv.size() * sizeof(__half)) == hipSuccess,
            "s44 mla bkv");
    Require(hipMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == hipSuccess,
            "s44 mla sinks");
    Require(hipMalloc(&d_cells,
                      static_cast<std::size_t>(kBlk) * (kMaxSel + kBlk) *
                          sizeof(std::int32_t)) == hipSuccess,
            "s44 mla cells");
    Require(hipMalloc(&d_keys_pack,
                      static_cast<std::size_t>(kMaxSel + kBlk) * kDk *
                          sizeof(__half)) == hipSuccess,
            "s44 mla kpack");
    Require(hipMalloc(&d_scores,
                      static_cast<std::size_t>(kBlk) * kHeads *
                          (kMaxSel + kBlk) * sizeof(float)) == hipSuccess,
            "s44 mla scores");
    Require(hipMalloc(&d_out_f16, out_elems * sizeof(float)) == hipSuccess,
            "s44 mla out f16");
    Require(hipMalloc(&d_out_q8, out_elems * sizeof(float)) == hipSuccess,
            "s44 mla out q8");
    Require(hipMalloc(&d_ref_f16, out_elems * sizeof(float)) == hipSuccess,
            "s44 mla ref f16");
    Require(hipMalloc(&d_ref_q8, out_elems * sizeof(float)) == hipSuccess,
            "s44 mla ref q8");
    Require(hipMalloc(&d_latent,
                      static_cast<std::size_t>(kRing) * kDk *
                          sizeof(float)) == hipSuccess,
            "s44 mla latent");
    Require(hipMalloc(&d_norm, kDv * sizeof(float)) == hipSuccess,
            "s44 mla norm");
    Require(hipMemcpy(d_qh, h_qh.data(), h_qh.size() * sizeof(__half),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 mla cp qh");
    Require(hipMemcpy(d_qf, h_qf.data(), h_qf.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 mla cp qf");
    Require(hipMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 mla cp sinks");
    Require(hipMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(float),
                      hipMemcpyHostToDevice) == hipSuccess,
            "s44 mla cp norm");

    for (std::uint32_t s = 0; s < kNs; ++s) {
      std::vector<float> h_latent(static_cast<std::size_t>(kRing) * kDk);
      for (auto& v : h_latent) v = rnd();
      Require(hipMemcpy(d_latent, h_latent.data(),
                        h_latent.size() * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s44 mla cp latent");
      Require(hipMalloc(&d_kv_state[s],
                        static_cast<std::size_t>(kRing) * kDk *
                            sizeof(__half)) == hipSuccess,
              "s44 mla kv state");
      Require(hipMalloc(&d_q8_state[s],
                        static_cast<std::size_t>(kRing) *
                            sizeof(Hy4Q8KvRow)) == hipSuccess,
              "s44 mla q8 state");
      Require(hy4_kv_store_ring_f16(
                  d_latent, d_norm, d_kv_state[s], kRing, kDk, kDv, kRot, 0u,
                  0u, kRing, theta, eps) == 1,
              "s44 mla f16 store");
      Require(hy4_kv_store_q8kv(
                  d_latent, d_norm, d_q8_state[s], kRing, kDk, kDv, kRot, 0u,
                  0u, kRing, theta, eps) == 1,
              "s44 mla q8 store");
      Require(hipMalloc(&d_sel_state[s], kMaxSel * sizeof(std::int32_t)) ==
                  hipSuccess,
              "s44 mla sel state");
    }
    Require(hipDeviceSynchronize() == hipSuccess, "s44 mla store sync");

    Hy4DflyMlaMeta meta{};
    Hy4DflyMlaMeta12 meta12{};
    for (std::uint32_t s = 0; s < kNs; ++s) {
      meta.kv_by_session[s] = d_kv_state[s];
      meta.sel_by_session[s] = d_sel_state[s];
      meta12.kv_by_session[s] = d_q8_state[s];
      meta12.sel_by_session[s] = d_sel_state[s];
    }

    std::vector<float> got_f16(out_elems), got_q8(out_elems);
    std::vector<float> ref_f16(out_elems), ref_q8(out_elems);
    for (std::uint32_t kSel : {64u, 300u}) {
      for (std::uint32_t s = 0; s < kNs; ++s) {
        std::vector<std::int32_t> h_sel(kSel);
        for (std::uint32_t j = 0; j < kSel; ++j)
          h_sel[j] = static_cast<std::int32_t>((j * 7u + s * 13u) % kRing);
        Require(hipMemcpy(d_sel_state[s], h_sel.data(),
                          kSel * sizeof(std::int32_t),
                          hipMemcpyHostToDevice) == hipSuccess,
                "s44 mla cp sel");
        meta.n_sel[s] = kSel;
        meta12.n_sel[s] = kSel;
      }
      Require(hipMemcpy(d_bkv, h_bkv.data(), h_bkv.size() * sizeof(__half),
                        hipMemcpyHostToDevice) == hipSuccess,
              "s44 mla cp bkv");
      Require(hy4_dfly_mla_f16_causal(
                  d_qh, d_bkv, &meta, kNs, kBlk, kRing, d_sinks, scale,
                  d_out_f16, kHeads, kDk, kDv) == 1,
              "s44 mla f16 ns16 rc");
      Require(hy4_dfly_mla_q8kv_causal(
                  d_qh, d_bkv, &meta12, kNs, kBlk, kRing, d_sinks, scale,
                  d_out_q8, kHeads, kDk, kDv) == 1,
              "s44 mla q8 ns16 rc");

      const std::uint32_t stride = kSel + kBlk;
      for (std::uint32_t s = 0; s < kNs; ++s) {
        Require(hy4_dfly_cells_causal(d_sel_state[s], kSel, kBlk, d_cells,
                                       stride) == 1,
                "s44 mla ref cells");
        Require(hy4_dfly_gather_half(d_kv_state[s], d_sel_state[s], kSel, kDk,
                                      kRing, d_keys_pack) == 1,
                "s44 mla ref gather f16");
        Require(hipMemcpy(
                    d_keys_pack + static_cast<std::size_t>(kSel) * kDk,
                    d_bkv + static_cast<std::size_t>(s) * kBlk * kDk,
                    static_cast<std::size_t>(kBlk) * kDk * sizeof(__half),
                    hipMemcpyDeviceToDevice) == hipSuccess,
                "s44 mla ref cp bkv f16");
        for (std::uint32_t q = 0; q < kBlk; ++q) {
          const float* q_row =
              d_qf + (static_cast<std::size_t>(s) * kBlk + q) * kHeads * kDk;
          float* ref_row =
              d_ref_f16 +
              (static_cast<std::size_t>(s) * kBlk + q) * kHeads * kDv;
          Require(hy4_mla_attention_cells_f16_buf(
                      q_row, d_keys_pack, d_sinks, 1u, stride,
                      d_cells + static_cast<std::size_t>(q) * stride, kHeads,
                      kDk, kDv, scale, ref_row, d_scores) == 1,
                  "s44 mla ref attn f16");
        }
        Require(hy4_dfly_gather_q8kv_to_half(
                    d_q8_state[s], d_sel_state[s], kSel, kDk, kRing,
                    d_keys_pack) == 1,
                "s44 mla ref gather q8");
        Require(hipMemcpy(
                    d_keys_pack + static_cast<std::size_t>(kSel) * kDk,
                    d_bkv + static_cast<std::size_t>(s) * kBlk * kDk,
                    static_cast<std::size_t>(kBlk) * kDk * sizeof(__half),
                    hipMemcpyDeviceToDevice) == hipSuccess,
                "s44 mla ref cp bkv q8");
        for (std::uint32_t q = 0; q < kBlk; ++q) {
          const float* q_row =
              d_qf + (static_cast<std::size_t>(s) * kBlk + q) * kHeads * kDk;
          float* ref_row =
              d_ref_q8 +
              (static_cast<std::size_t>(s) * kBlk + q) * kHeads * kDv;
          Require(hy4_mla_attention_cells_f16_buf(
                      q_row, d_keys_pack, d_sinks, 1u, stride,
                      d_cells + static_cast<std::size_t>(q) * stride, kHeads,
                      kDk, kDv, scale, ref_row, d_scores) == 1,
                  "s44 mla ref attn q8");
        }
      }
      Require(hipDeviceSynchronize() == hipSuccess, "s44 mla ref sync");
      Require(hipMemcpy(got_f16.data(), d_out_f16,
                        got_f16.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s44 mla d2h f16");
      Require(hipMemcpy(got_q8.data(), d_out_q8,
                        got_q8.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s44 mla d2h q8");
      Require(hipMemcpy(ref_f16.data(), d_ref_f16,
                        ref_f16.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s44 mla d2h ref f16");
      Require(hipMemcpy(ref_q8.data(), d_ref_q8,
                        ref_q8.size() * sizeof(float),
                        hipMemcpyDeviceToHost) == hipSuccess,
              "s44 mla d2h ref q8");

      float max_err_f16 = 0.0f, max_err_q8 = 0.0f;
      for (std::size_t i = 0; i < out_elems; ++i) {
        Require(std::isfinite(got_f16[i]), "s44 mla f16 finite");
        Require(std::isfinite(got_q8[i]), "s44 mla q8 finite");
        max_err_f16 =
            std::fmax(max_err_f16, std::fabs(got_f16[i] - ref_f16[i]));
        max_err_q8 =
            std::fmax(max_err_q8, std::fabs(got_q8[i] - ref_q8[i]));
      }
      const std::size_t slice =
          static_cast<std::size_t>(kBlk) * kHeads * kDv;
      for (std::uint32_t s = 0; s < kNs; ++s) {
        float se_f16 = 0.0f, se_q8 = 0.0f;
        for (std::size_t i = 0; i < slice; ++i) {
          se_f16 = std::fmax(
              se_f16,
              std::fabs(got_f16[static_cast<std::size_t>(s) * slice + i] -
                        ref_f16[static_cast<std::size_t>(s) * slice + i]));
          se_q8 = std::fmax(
              se_q8,
              std::fabs(got_q8[static_cast<std::size_t>(s) * slice + i] -
                        ref_q8[static_cast<std::size_t>(s) * slice + i]));
        }
        Require(se_f16 < 2e-3f, "s44 mla f16 session max_err");
        Require(se_q8 < 1.5e-2f, "s44 mla q8 session max_err");
        if (s >= 12u) {
          std::printf(
              "[step44-test] mla ns16 kSel=%u session=%u f16_err=%.3g "
              "q8_err=%.3g ok\n",
              kSel, s, se_f16, se_q8);
        }
      }
      std::printf(
          "[step44-test] mla causal ns=16 kSel=%u f16_max=%.3g q8_max=%.3g "
          "ok\n",
          kSel, max_err_f16, max_err_q8);
    }

    Require(hy4_dfly_mla_f16_causal(
                d_qh, d_bkv, &meta, 17u, kBlk, kRing, d_sinks, scale,
                d_out_f16, kHeads, kDk, kDv) == 0,
            "s44 mla f16 ns17 rejected");
    Require(hy4_dfly_mla_q8kv_causal(
                d_qh, d_bkv, &meta12, 17u, kBlk, kRing, d_sinks, scale,
                d_out_q8, kHeads, kDk, kDv) == 0,
            "s44 mla q8 ns17 rejected");

    for (std::uint32_t s = 0; s < kNs; ++s) {
      (void)hipFree(d_sel_state[s]);
      (void)hipFree(d_q8_state[s]);
      (void)hipFree(d_kv_state[s]);
    }
    (void)hipFree(d_norm);
    (void)hipFree(d_latent);
    (void)hipFree(d_ref_q8);
    (void)hipFree(d_ref_f16);
    (void)hipFree(d_out_q8);
    (void)hipFree(d_out_f16);
    (void)hipFree(d_scores);
    (void)hipFree(d_keys_pack);
    (void)hipFree(d_cells);
    (void)hipFree(d_sinks);
    (void)hipFree(d_qf);
    (void)hipFree(d_bkv);
    (void)hipFree(d_qh);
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
  TestTreeSpecOps();
  TestStep9P2Ops();
  TestStep10P3P4Ops();
  TestStep11NpuBfpOps();
  TestStep12PrefillOps();
  TestStep13DecodeOps();
  TestStep14LosslessOps();
  TestStep15LosslessOps();
  TestStep16LosslessOps();
  TestStep29BatchTreeOps();
  TestStep30HeadTop4();
  TestStep31HeadAndMidT();
  TestStep32MlaZeroSpillPaths();
  TestStep33ZeroSpillIndexerAndRouter();
  TestStep34Ops();
  TestStep36DflyGraphCaptureParity();
  TestStep37Dfly21Kernels();
  TestStep38BatchGraphOps();
  TestStep41HeadScreenAndF16Swizzle();
  TestStep43IndexerFusedTopkMap();
  TestStep44Batch16Ops();
  std::printf("HY4_OPS_OK\n");
  return 0;
}
