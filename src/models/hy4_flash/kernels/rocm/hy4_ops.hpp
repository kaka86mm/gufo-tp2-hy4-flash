#ifndef GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_OPS_HPP_
#define GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_OPS_HPP_

#include <cstdint>

extern "C" {

int hy4_hc_mix(const float* mixes, const float* scale, const float* base,
               std::uint32_t hc, float magnitude, float eps, float* pre,
               float* post);
int hy4_hc_reduce(const float* x, const float* weights, std::uint32_t hc,
                  std::uint32_t hidden, float* out);
int hy4_hc_post(const float* residual, const float* block,
                const float* post, std::uint32_t hc, std::uint32_t hidden,
                float* out);
int hy4_hc_head(const float* x, const float* weights, std::uint32_t hc,
                std::uint32_t hidden, float* out);
/// q: [tokens][heads][kv_width], k_cache: [rows][kv_width], sinks: [heads].
/// out: [tokens][heads][v_width]. V is the first v_width of each cache row.
int hy4_mla_attention(const float* q, const float* k_cache,
                      const float* sinks, std::uint32_t n_tokens,
                      std::uint32_t n_raw, std::uint32_t start_pos,
                      std::uint32_t heads, std::uint32_t kv_width,
                      std::uint32_t v_width, std::uint32_t window,
                      float scale, float* out);

int hy4_absorb_q(const float* q_nope, const float* q_pe, const void* wk_b,
                 std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t nope,
                 std::uint32_t kv_width, std::uint32_t rot, float* out);
int hy4_apply_wv(const float* attn, const void* wv_b, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t kv_width,
                 std::uint32_t v_head_dim, float* out);

int hy4_half_to_float(const void* in, float* out, std::uint64_t n);

int hy4_router_topk(const float* logits, const float* bias,
                    std::uint32_t n_tokens, std::uint32_t n_experts,
                    std::uint32_t k, float scale, std::int32_t* selected,
                    float* weights);

int hy4_kv_store(const float* kv, const float* norm_weight, float* cache,
                 std::uint32_t n_tokens, std::uint32_t kv_width,
                 std::uint32_t v_width, std::uint32_t rot,
                 std::uint32_t pos0, float theta_base, float eps);
int hy4_engram_gate_batch(float* x, const float* kv, const float* gate_weight,
                        const float* hc_scale, const float* pre_gamma,
                        std::uint32_t hc, std::uint32_t hidden,
                        std::uint32_t count, float eps);
int hy4_engram_gate(float* x, const float* kv, const float* gate_weight,
                    const float* hc_scale, const float* pre_gamma,
                    std::uint32_t hc, std::uint32_t hidden, float eps);
int hy4_softmax_rows(float* scores, const float* sinks,
                     std::uint32_t n_tokens, std::uint32_t heads,
                     std::uint32_t n);

int hy4_mqa_value_f16(const float* weights, const void* v_cache,
                      const std::int32_t* cells, std::uint32_t n_tokens,
                      std::uint32_t n, std::uint32_t heads,
                      std::uint32_t kv_width, std::uint32_t v_width,
                      std::uint32_t ring_capacity,
                      std::uint32_t cache_start, float* out);

int hy4_q8_matvec(const void* w, const float* x, float* out,
                     std::uint32_t rows, std::uint32_t cols);

int hy4_dense_matvec(const void* w, std::uint32_t type, const float* x,
                     float* out, std::uint32_t rows, std::uint32_t cols);
int hy4_rms_norm(const float* x, const float* weight, float* out,
                 std::uint32_t rows, std::uint32_t cols, float eps);
int hy4_rms_norm_strided(const float* x, const float* weight, float* out,
                        std::uint32_t rows, std::uint32_t cols,
                        std::uint32_t stride, float eps);
int hy4_mul_add(float* x, const float* a, const float* b,
                std::uint64_t count, std::uint64_t period);
int hy4_argmax_rows(const float* logits, std::uint32_t rows,
                       std::uint32_t cols, std::int32_t* out);
int hy4_embedding(const void* table, std::uint32_t type, std::int32_t token,
                  std::uint32_t vocab, std::uint32_t hidden,
                  std::uint32_t hc, float* out);
int hy4_sigmoid_mul(float* x, const float* gate, std::uint32_t n);
int hy4_add_rows(float* dst, const float* src, std::uint32_t n);

/// Ring-cache variant. Logical row j maps to physical row
/// (start_pos+j) % ring_capacity; ring_capacity 0 selects a flat cache.
int hy4_mla_attention_ring(const float* q, const float* k_cache,
                           const float* sinks, std::uint32_t n_tokens,
                           std::uint32_t n_raw, std::uint32_t q_pos0,
                           std::uint32_t cache_start, std::uint32_t heads,
                           std::uint32_t kv_width, std::uint32_t v_width,
                           std::uint32_t window, std::uint32_t ring_capacity,
                           float scale, float* out);
/// Same as hy4_mla_attention_ring, using caller-owned score scratch of at
/// least n_tokens*heads*n_raw floats. Avoids a hipMalloc/hipFree per layer.
int hy4_mla_attention_ring_buf(const float* q, const float* k_cache,
                               const float* sinks, std::uint32_t n_tokens,
                               std::uint32_t n_raw, std::uint32_t q_pos0,
                               std::uint32_t cache_start, std::uint32_t heads,
                               std::uint32_t kv_width, std::uint32_t v_width,
                               std::uint32_t window,
                               std::uint32_t ring_capacity, float scale,
                               float* out, float* scores);
/// Ring-cache KV store. ring_capacity 0 writes rows cache_row0 + t.
int hy4_kv_store_ring(const float* kv, const float* norm_weight, float* cache,
                      std::uint32_t n_tokens, std::uint32_t kv_width,
                      std::uint32_t v_width, std::uint32_t rot,
                      std::uint32_t pos0, std::uint32_t cache_row0,
                      std::uint32_t ring_capacity, float theta_base, float eps);
/// Consecutive-pair RoPE on a [tokens][heads][rot] float tensor, in place.
int hy4_rope_pairs(float* x, std::uint32_t n_tokens, std::uint32_t heads,
                   std::uint32_t rot, std::uint32_t pos0, float theta_base);
/// Routed-expert SwiGLU with the HY4 clamp: gate is capped above at limit,
/// up is clamped to [-limit, limit], then silu(gate) * up.
int hy4_swiglu_clamp(const float* gate, const float* up, float* out,
                     std::uint32_t n, float limit);
/// Sums down[t][j][i] * weights[t][j] into out[t][i].
int hy4_moe_weighted_sum(const float* down, const float* weights, float* out,
                         std::uint32_t n_tokens, std::uint32_t n_used,
                         std::uint32_t latent);
/// Splits a [tokens][heads][key_dim] projection into the nope front and rope
/// tail used by the absorbed MLA path.
int hy4_split_q(const float* q, float* nope, float* pe, std::uint32_t n_tokens,
                std::uint32_t heads, std::uint32_t key_dim,
                std::uint32_t nope_dim, std::uint32_t rot);
/// sigmoid(mix*scale + base[i]) + eps for the output hyper-connection head.
int hy4_hc_head_gate(const float* mix, float scale, const float* base,
                     std::uint32_t hc, float eps, float* out);
/// Adds a per-channel bias row.
int hy4_add_bias(float* x, const float* bias, std::uint32_t n);
/// Per-column RMS norm of [columns][head_dim] rows with a [columns][head_dim]
/// weight; valid may be null, otherwise it scales each column.
int hy4_engram_rows_norm(float* rows, const float* weight, const float* valid,
                         std::uint32_t columns, std::uint32_t head_dim,
                         float eps);

/// Rotates the trailing `rot` values of each [rows][width] row, in place.
int hy4_rope_tail(float* x, std::uint32_t rows, std::uint32_t width,
                  std::uint32_t rot, std::uint32_t pos0, float theta_base);
/// Pools kpool consecutive indexer rows (value|gate) into one key.
int hy4_indexer_pool(const float* iv, const float* ig, const float* ape,
                     const float* norm_weight, float* pool_out,
                     std::uint32_t group_start, std::uint32_t kpool,
                     std::uint32_t width, std::uint32_t rot,
                     float theta_base, float eps);
/// scores[p] = sum_h relu(iq[h] . pool[p]) * weights[h] * weight_scale.
int hy4_indexer_scores(const float* iq, const float* weights,
                       const float* pool_cache, std::uint32_t n_pool,
                       std::uint32_t heads, std::uint32_t width,
                       float weight_scale, float* scores);
/// Selects the k largest scores. `used` is caller scratch of n_pool bytes.
int hy4_indexer_topk(const float* scores, std::uint8_t* used,
                     std::int32_t* selected, std::uint32_t n_pool,
                     std::uint32_t k);
/// MLA attention over an explicit list of cache cells.
int hy4_mla_attention_cells_buf(
    const float* q, const float* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells,
    const std::int32_t* cells, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores);

/// F16 KV variants (cache rows are __half on device; passed as void* here).
int hy4_kv_store_ring_f16(const float* kv, const float* norm_weight,
                          void* cache, std::uint32_t n_tokens,
                          std::uint32_t kv_width, std::uint32_t v_width,
                          std::uint32_t rot, std::uint32_t pos0,
                          std::uint32_t cache_row0,
                          std::uint32_t ring_capacity, float theta_base,
                          float eps);
int hy4_mla_attention_ring_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window, std::uint32_t ring_capacity,
    float scale, float* out, float* scores);
int hy4_mla_attention_cells_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells,
    const std::int32_t* cells, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores);

int hy4_dense_matmul(const void* w, std::uint32_t type, const float* x,
                     float* out, std::uint32_t rows, std::uint32_t tokens,
                     std::uint32_t cols);
int hy4_embedding_batch(const void* table, std::uint32_t type,
                        const std::int32_t* tokens, std::uint32_t n_tokens,
                        std::uint32_t vocab, std::uint32_t hidden,
                        std::uint32_t hc, float* out);
int hy4_hc_mix_batch(const float* mixes, const float* scale, const float* base,
                     std::uint32_t hc, std::uint32_t tokens, float magnitude,
                     float eps, float* pre, float* post);
int hy4_hc_reduce_batch(const float* x, const float* weights,
                        std::uint32_t hc, std::uint32_t hidden,
                        std::uint32_t tokens, float* out);
int hy4_hc_post_batch(const float* residual, const float* block,
                      const float* post, std::uint32_t hc,
                      std::uint32_t hidden, std::uint32_t tokens, float* out);
int hy4_add_bias_batch(float* x, const float* bias, std::uint32_t tokens,
                       std::uint32_t n);
int hy4_engram_rows_norm_batch(float* rows, const float* weight,
                               const float* valid, std::uint32_t tokens,
                               std::uint32_t columns, std::uint32_t head_dim,
                               float eps);

}

#endif

// Device-driven TP2 exchange: copy this rank's partial into the send window,
// then wait for the peer's arrival before adding it. `ready`, `arrived`,
// `arrivals` and `timed_out` come from Communicator::QueuePartial.
extern "C" int hy4_stage_partial(const float* partial, float* send,
                                 std::size_t count, std::uint32_t* arrivals,
                                 std::uint64_t* ready, std::uint64_t value);
extern "C" int hy4_wait_value(const std::uint64_t* flag, std::uint64_t value,
                              std::uint64_t ticks,
                              std::uint32_t* timed_out);

// Expands the indexer's selected pool indices and the current partial pool
// into the attention cell list. Unused entries become -1 so the fixed-width
// attention kernel can mask them without a host round trip.
extern "C" int hy4_indexer_build_mask(const std::int32_t* cells,
                                      std::uint32_t n_tokens,
                                      std::uint32_t n_cells,
                                      std::uint32_t n_raw,
                                      std::uint32_t* mask);
extern "C" int hy4_indexer_store_chunk(const float* iv, const float* ig, float* dst_iv,
                                float* dst_ig, std::uint32_t count,
                                std::uint32_t width, std::uint32_t pos0);
extern "C" int hy4_rope_tail_tokens(float* x, std::uint32_t tokens,
                                    std::uint32_t heads, std::uint32_t width,
                                    std::uint32_t rot, std::uint32_t pos0,
                                    float theta_base);

extern "C" int hy4_indexer_select_batch(
    const float* iq, const float* weights, const float* pool_cache,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells);

extern "C" int hy4_mla_attention_cells_batch_f16_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t stride,
    const std::int32_t* cells, const std::uint32_t* counts,
    std::uint32_t heads, std::uint32_t kv_width, std::uint32_t v_width,
    float scale, float* out, float* scores);

extern "C" int hy4_dfly_cells(const std::int32_t* selected,
                              std::uint32_t n_sel, std::uint32_t block,
                              std::int32_t* cells, std::uint32_t stride);
extern "C" int hy4_dfly_gather_half(const void* src,
                                    const std::int32_t* cells,
                                    std::uint32_t n_cells, std::uint32_t width,
                                    std::uint32_t ring, void* dst);

extern "C" int hy4_indexer_cells_strided(const std::int32_t* selected,
                                         std::uint32_t n_top,
                                         std::uint32_t kpool,
                                         std::uint32_t group_start,
                                         std::uint32_t pos,
                                         std::int32_t* cells,
                                         std::uint32_t n_cells,
                                         std::uint32_t stride);
extern "C" int hy4_indexer_cells(const std::int32_t* selected, std::uint32_t n_top,
                      std::uint32_t kpool, std::uint32_t group_start,
                      std::uint32_t pos, std::int32_t* cells,
                                 std::uint32_t max_cells);

// Coalesced dense matvec: one block per output row, threads stride over the
// row. Use for wide output-style projections where one thread per row would
// touch a different cache line per lane.
extern "C" int hy4_dense_matmul_coalesced(const void* w, std::uint32_t type,
                                         const float* x, float* out,
                                         std::uint32_t rows,
                                         std::uint32_t tokens,
                                         std::uint32_t cols);

extern "C" int hy4_dense_matvec_coalesced(const void* w, std::uint32_t type,
                                          const float* x, float* out,
                                          std::uint32_t rows,
                                          std::uint32_t cols);
