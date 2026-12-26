#ifndef GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_OPS_HPP_
#define GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_OPS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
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
int hy4_apply_wv_f16(const float* attn, const void* wv_b, std::uint32_t n_tokens,
                     std::uint32_t heads, std::uint32_t kv_width,
                     std::uint32_t v_head_dim, void* out_f16);
/// hy4_absorb_q for a caller whose next kernel reads the absorbed query as
/// F16: the same values written as F16, without an F16 pass of its own.
int hy4_absorb_q_f16(const float* q_nope, const float* q_pe, const void* wk_b,
                     std::uint32_t n_tokens, std::uint32_t heads,
                     std::uint32_t nope, std::uint32_t kv_width,
                     std::uint32_t rot, void* out);
/// 1 when hy4_absorb_q_f16 handles this many tokens: prompt passes take the
/// tiled batched projection, unless HY4_ATTN_PROJ_GEMM=big asks for the
/// earlier kernel.
int hy4_proj_gemm_tiled(std::uint32_t n_tokens);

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
                 std::uint32_t rows, std::uint32_t cols, float eps,
                 void* stream = nullptr);
int hy4_rms_norm_strided(const float* x, const float* weight, float* out,
                        std::uint32_t rows, std::uint32_t cols,
                        std::uint32_t stride, float eps);
int hy4_mul_add(float* x, const float* a, const float* b,
                std::uint64_t count, std::uint64_t period);
int hy4_argmax_rows(const float* logits, std::uint32_t rows,
                       std::uint32_t cols, std::int32_t* out);
int hy4_argmax_rows_val(const float* logits, std::uint32_t rows,
                        std::uint32_t cols, std::int32_t* out_idx,
                        float* out_val);
int hy4_argmax_stage_tp2(const std::int32_t* local_idx,
                         const float* local_val, float* tp_buf,
                         std::uint32_t rows, std::uint32_t rank);
int hy4_argmax_pick_tp2(const float* tp_buf, std::uint32_t rows,
                        std::uint32_t local_rows, std::int32_t* out_idx);
int hy4_embedding(const void* table, std::uint32_t type, std::int32_t token,
                  std::uint32_t vocab, std::uint32_t hidden,
                  std::uint32_t hc, float* out);
int hy4_sigmoid_mul(float* x, const float* gate, std::uint32_t n);
int hy4_add_rows(float* dst, const float* src, std::uint32_t n);

/// DFly2 attentive correction's block read, one launch for all heads.
/// qabs: [heads][latent] absorbed query, keys: [block_slots][latent] block
/// keys (already rms/rope'd), sink/rel_bias/gate_bias: [heads][16] tables,
/// gate_w: [heads][2*hidden], inputs: [2*hidden].  Scores are
/// dot(q,key)*scale + rel_bias[h][block_slots-1-j], softmaxed together with
/// the per-head sink; the result is the block's first kv_lora columns,
/// gated by tanh(gate_w inputs + gate_bias[h][block_slots-1]).  Adds the
/// block term to att in place.
int hy4_dfly_corr_block(const float* qabs, const float* keys, float* att,
                        const float* sink, const float* rel_bias,
                        const float* gate_w, const float* gate_bias,
                        const float* inputs, std::uint32_t block_slots,
                        std::uint32_t heads, std::uint32_t latent,
                        std::uint32_t kv_lora, std::uint32_t hidden2,
                        float scale);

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
int hy4_moe_weighted_sum_f16(const void* down_f16, const float* weights,
                             float* out, std::uint32_t n_tokens,
                             std::uint32_t n_used, std::uint32_t latent);
int hy4_moe_weighted_sum_rs_f16(const void* down_f16, const float* weights,
                                const void* peer_f16, void* out_f16,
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
int hy4_hc_head_gate_batch(const float* mix, float scale, const float* base,
                           std::uint32_t hc, float eps, std::uint32_t tokens,
                           float* out);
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
/// hy4_indexer_pool for `pools` pools whose first group starts at
/// `first_group_start`, in one launch. A nonzero `ring_rows`, a multiple of
/// kpool, finds each group at its position modulo the ring.
int hy4_indexer_pool_batch(const float* iv, const float* ig,
                           const float* ape, const float* norm_weight,
                           float* pool_out, std::uint32_t first_group_start,
                           std::uint32_t pools, std::uint32_t kpool,
                           std::uint32_t width, std::uint32_t rot,
                           float theta_base, float eps,
                           std::uint32_t ring_rows = 0);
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
                        std::uint32_t hc, float* out,
                        void* stream = nullptr);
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

struct Hy4DeviceImageGrid {
  std::uint32_t offset;
  std::uint32_t height;
  std::uint32_t width;
};

struct Hy4DeviceRope {
  const Hy4DeviceImageGrid* images;
  std::uint32_t image_count;
  std::uint32_t prefix_len;
  std::int32_t delta;
};

int hy4_inject_image_embeddings(float* hc_state, const float* emb,
                                std::uint32_t tok_offset,
                                std::uint32_t emb_row0, std::uint32_t count,
                                std::uint32_t hc, std::uint32_t hidden);

int hy4_rope_pairs_mrope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
                         std::uint32_t rot, std::uint32_t pos0,
                         Hy4DeviceRope rope, float theta_base);

int hy4_kv_store_ring_mrope(const float* kv, const float* norm_weight,
                            float* cache, std::uint32_t n_tokens,
                            std::uint32_t kv_width, std::uint32_t v_width,
                            std::uint32_t rot, std::uint32_t pos0,
                            std::uint32_t cache_row0,
                            std::uint32_t ring_capacity, Hy4DeviceRope rope,
                            float theta_base, float eps);

int hy4_kv_store_ring_f16_mrope(const float* kv, const float* norm_weight,
                                void* cache, std::uint32_t n_tokens,
                                std::uint32_t kv_width, std::uint32_t v_width,
                                std::uint32_t rot, std::uint32_t pos0,
                                std::uint32_t cache_row0,
                                std::uint32_t ring_capacity, Hy4DeviceRope rope,
                                float theta_base, float eps);

int hy4_rope_tail_tokens_mrope(float* x, std::uint32_t tokens,
                               std::uint32_t heads, std::uint32_t width,
                               std::uint32_t rot, std::uint32_t pos0,
                               Hy4DeviceRope rope, float theta_base);

int hy4_indexer_pool_mrope(const float* iv, const float* ig, const float* ape,
                           const float* norm_weight, float* pool_out,
                           std::uint32_t group_start, std::uint32_t kpool,
                           std::uint32_t width, std::uint32_t rot,
                           Hy4DeviceRope rope, float theta_base, float eps);

int hy4_indexer_pool_batch_mrope(
    const float* iv, const float* ig, const float* ape,
    const float* norm_weight, float* pool_out,
    std::uint32_t first_group_start, std::uint32_t pools,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot,
    Hy4DeviceRope rope, float theta_base, float eps,
    std::uint32_t ring_rows = 0);

}

// Device-driven TP2 exchange: copy this rank's partial into the send window,
// then wait for the peer's arrival before adding it. `ready`, `arrived`,
// `arrivals` and `timed_out` come from Communicator::QueuePartial. The stage
// also writes, at `sums`, one wrapping sum of the 32-bit words of every 8 KiB
// it staged; a write carries them along, each exclusive-or'ed with a
// function of the exchange's `value` and its block.
extern "C" int hy4_stage_partial(const float* partial, float* send,
                                 std::size_t count, std::uint32_t* sums,
                                 std::uint32_t* arrivals,
                                 std::uint64_t* ready, std::uint64_t value);
extern "C" int hy4_stage_partial_f16(const float* partial, void* send,
                                     std::uint32_t count, std::uint32_t* sums,
                                     std::uint32_t* arrivals,
                                     std::uint64_t* ready,
                                     std::uint64_t value);
// Checks the peer partial as it arrived, `payload_bytes` of it at `peer`
// with its sums right after, against those sums of the same exchange `value`,
// re-reading until they agree or a block has read `max_tries` times.
// `counters` is eight words of device memory: 0 blocks that needed a retry,
// 1 the most retries one block took, 2 blocks that never matched, 3 the
// lowest note among those, 4..6 the block, expected and found sum of the
// last of them.
extern "C" int hy4_gate(const void* peer, std::uint32_t payload_bytes,
                        std::uint64_t value, std::uint32_t max_tries,
                        std::uint32_t note, std::uint32_t* counters);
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
/// Stores `count` rows of the chunk starting at position `pos0`. A nonzero
/// `ring_rows` keeps them at their position modulo the ring.
extern "C" int hy4_indexer_store_chunk(const float* iv, const float* ig, float* dst_iv,
                                float* dst_ig, std::uint32_t count,
                                std::uint32_t width, std::uint32_t pos0,
                                std::uint32_t ring_rows = 0);
extern "C" int hy4_rope_tail_tokens(float* x, std::uint32_t tokens,
                                    std::uint32_t heads, std::uint32_t width,
                                    std::uint32_t rot, std::uint32_t pos0,
                                    float theta_base);

// Step 27: the per-token arrays span the widened 96-row verify capacity. The
// per-run arrays stay at 64 because a pass carries at most 12 sessions and so
// at most 12 runs; kernels index them by name, so the layout change is a
// recompile only, with no VGPR, LDS or scratch growth in any kernel.
struct Hy4IdxMultiMeta {
  const float* run_pools[64];
  std::uint32_t run_begin[64];
  std::uint32_t run_end[64];
  std::uint32_t run_pool_count[64];
  std::uint32_t tok_run[96];
  std::uint32_t tok_n_pool[96];
  std::uint32_t tok_pos[96];
  const void* run_pools_f16[64];
  const float* run_pool_norms[64];
};

struct Hy4IdxPrepMultiMeta {
  float* dst_iv[64];
  float* dst_ig[64];
  float* pool_out[64];
  void* pool_f16_out[64];
  float* pool_norm_out[64];
  std::uint32_t run_begin[64];
  std::uint32_t run_rows[64];
  std::uint32_t run_pos0[64];
  std::uint32_t run_first_group[64];
  std::uint32_t run_pools[64];
};

extern "C" int hy4_indexer_sync_pool_f16(const float* pool, void* pool_f16,
                                         float* pool_norm, std::uint32_t first,
                                         std::uint32_t count,
                                         std::uint32_t width);
extern "C" int hy4_indexer_fill_pool_counts(std::uint32_t* out,
                                            std::uint32_t first_pos,
                                            std::uint32_t count,
                                            std::uint32_t pool_count,
                                            std::uint32_t kpool);

extern "C" int hy4_indexer_prep_batch_multi(
    const float* iv, const float* ig, float* iq, const float* ape,
    const float* norm_weight, const Hy4IdxPrepMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t max_rows, std::uint32_t max_new_pools,
    std::uint32_t heads, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float theta_base, float eps, std::uint32_t ring_rows);

extern "C" int hy4_indexer_select_batch(
    const float* iq, const float* weights, const float* pool_cache,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells);

extern "C" int hy4_indexer_select_batch_f16pool(
    const float* iq, const float* weights, const float* pool_cache,
    const void* pool_f16, const float* pool_norm,
    const std::uint32_t* n_pool_t, std::uint32_t n_tokens,
    std::uint32_t pool_stride, std::uint32_t heads, std::uint32_t width,
    float weight_scale, std::uint32_t max_pools, std::uint32_t top_k,
    std::uint32_t kpool, std::uint32_t start_pos, std::uint32_t cell_stride,
    float* scores, std::int32_t* selected, std::int32_t* cells);

extern "C" int hy4_indexer_select_batch_multi(
    const float* iq, const float* weights, const Hy4IdxMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t n_tokens,
    std::uint32_t max_pool_count, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells);

extern "C" int hy4_indexer_select_batch_multi_f16pool(
    const float* iq, const float* weights, const Hy4IdxMultiMeta* meta,
    std::uint32_t n_runs, std::uint32_t n_tokens,
    std::uint32_t max_pool_count, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells);

extern "C" int hy4_f32_to_f16_flat(const float* src, void* dst,
                                   std::uint64_t count);

extern "C" int hy4_mla_prefill_f16(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

extern "C" int hy4_mla_prefill_f16_multi(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint);

extern "C" int hy4_indexer_tiled_resources(std::uint32_t* regs,
                                           std::uint32_t* shared,
                                           std::uint32_t* local);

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

/// Deterministic non-atomic F32 matmul for small output row counts (<=64)
/// and small token batches (<=64) using float4 loads and fixed reduction order.
extern "C" int hy4_dense_matmul_f32_small(const float* w, const float* x,
                                         float* out, std::uint32_t rows,
                                         std::uint32_t tokens,
                                         std::uint32_t cols);

/// Grouped Q8 GEMV over MoE assignments: out[a] = W[expert[a]] . x[src[a]].
extern "C" int hy4_moe_grouped_q8_gemv(const void* w, const float* x,
                                       const std::uint32_t* src,
                                       const std::int32_t* expert, float* out,
                                       std::uint32_t rows,
                                       std::uint32_t out_rows,
                                       std::uint32_t cols,
                                       std::size_t expert_stride);

extern "C" int hy4_dense_matvec_coalesced(const void* w, std::uint32_t type,
                                          const float* x, float* out,
                                          std::uint32_t rows,
                                          std::uint32_t cols);

/// Fused WMMA head projection (BF16 / Q8_0 / Q4_K / Q6_K) + per-token argmax
/// for 1 <= tokens <= 64. When `tp_buf != nullptr`, writes the 4*tokens TP2
/// exchange staging buffer for `rank` (0 or 1); otherwise writes `out_idx`.
/// Returns 0 on success, non-zero if unsupported/error.
extern "C" int hy4_head_argmax(int type, const void* w, const float* x,
                               std::uint32_t rows, std::uint32_t tokens,
                               std::uint32_t cols, std::int32_t* out_idx,
                               float* tp_buf, std::uint32_t rank,
                               void* stream = nullptr);

inline constexpr std::uint32_t kHy4MaxBatchSessions = 16u;

struct Hy4DflyMlaMeta {
  const void* kv_by_session[16];
  const std::int32_t* sel_by_session[16];
  std::uint32_t n_sel[16];
};

struct Hy4DflySlotMeta {
  std::uint32_t active[16];
  std::int32_t prev_tokens[16];
};

/// Fused RMSNorm(kv_lora) + tail RoPE(rope_pos[t]) + FP16 pack for DFly block
/// KV rows ([n_tokens][kv_width]). Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_kv_store_f16(const float* kv, const float* norm_weight,
                                     const std::uint32_t* rope_pos,
                                     void* out_f16, std::uint32_t n_tokens,
                                     std::uint32_t kv_width,
                                     std::uint32_t v_width, std::uint32_t rot,
                                     float theta_base, float eps,
                                     void* stream = nullptr);

/// Zero-gather block-shared WMMA attention for DFly2 (block_size=8, dk=576,
/// dv=512, heads=16 or 32, n_sessions=1..16). Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_mla_f16(const void* q_abs_f16,
                                const void* block_kv_f16,
                                const Hy4DflyMlaMeta* meta,
                                std::uint32_t n_sessions,
                                std::uint32_t block_size, std::uint32_t ring,
                                const float* sinks, float scale, float* out,
                                std::uint32_t heads, std::uint32_t dk,
                                std::uint32_t dv);

/// Fused DFly slot input preparation across `na` (1..16) active sessions:
/// gathers hs = dfly_xn[active[j]*block_size + slot_k], embeds prev token
/// (from `dev_prev_token` if non-null else `meta.prev_tokens[j]`), and writes
/// RMSNorm(hs, hnorm) | RMSNorm(embed, enorm) into `cat_out[j * 2 * hidden]`
/// plus raw `hs` into `hs_out[j * hidden]`. Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_slot_prep_batch(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const std::int32_t* dev_prev_token, const Hy4DflySlotMeta* meta,
    std::uint32_t na, std::uint32_t block_size, std::uint32_t slot_k,
    std::uint32_t hidden, float eps, float* hs_out, float* cat_out,
    void* stream = nullptr);

extern "C" int hy4_f16_routed_coalesced(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half,
    void* stream = nullptr);

extern "C" int hy4_f16_routed_coalesced_64(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half,
    void* stream = nullptr);

extern "C" int hy4_f16_routed_coalesced_wide1024(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half,
    void* stream = nullptr);

extern "C" int hy4_moe_prep_and_narrow_f16(
    const std::int32_t* ids, std::uint32_t slots, std::uint32_t n_experts,
    std::uint32_t tile_slots, std::int32_t* pad_bounds,
    std::int32_t* rows_slot, std::int32_t* tiles, std::uint32_t max_tiles,
    const float* x_f32, void* x_f16, std::uint32_t x_elems,
    void* stream_ptr = nullptr);

extern "C" int hy4_f16_routed_coalesced_16(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half,
    void* stream = nullptr);

extern "C" int hy4_f16_routed_coalesced_32(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half,
    void* stream = nullptr);

extern "C" int hy4_absorb_q_packed_pos0_f16_tiled(
    const float* q_packed, const void* wk_b_q8, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t nope, std::uint32_t kv_width,
    std::uint32_t rot, std::uint32_t rope_pos0, float rope_theta,
    void* out_f16, void* stream = nullptr);

extern "C" int hy4_hc_reduce_norm_f16(const float* x, const float* weights,
                                      const float* weight, float* out,
                                      void* out_f16, std::uint32_t hc,
                                      std::uint32_t hidden,
                                      std::uint32_t tokens, float eps);

extern "C" int hy4_rms_norm_f16(const float* x, const float* weight, float* out,
                                void* out_f16, std::uint32_t rows,
                                std::uint32_t cols, float eps,
                                void* stream = nullptr);

extern "C" void hy4_proj_clear_weight_cache();

extern "C" int hy4_apply_wv_f16_in_half(const void* attn_f16,
                                        const void* wv_b_q8,
                                        std::uint32_t n_tokens,
                                        std::uint32_t heads,
                                        std::uint32_t kv_width,
                                        std::uint32_t v_head_dim, void* out_f16,
                                        void* stream = nullptr);

extern "C" int hy4_mla_prefill_f16_out_half(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

extern "C" int hy4_indexer_expand_cells(const std::int32_t* selected,
                                        const std::uint32_t* n_pool_t,
                                        std::uint32_t n_tokens,
                                        std::uint32_t max_pools,
                                        std::uint32_t cell_stride,
                                        std::uint32_t kpool,
                                        std::uint32_t start_pos,
                                        std::uint32_t top_k,
                                        std::int32_t* cells);

/// Fused 1024-thread Hyper-Connection transition:
///   1) optional peer add (`peer_mode`: 0=none, 1=peer_f16, 2=peer_f32,
///      3=peer_f32 + round(local_f32)->f16, 4=local_f32 + round(peer_f32)->f16)
///   2) RMSNorm(block_in, post_norm_w)
///   3) hc_post(residual, block_norm, cur_post) -> out_state (kept in 48KB LDS)
///   4) when `next_fn_w != nullptr`: hc_norm_mix + hc_mix + hc_reduce_norm_f16
///      into `next_post_out`, optional `out_norm_f32`, and `out_norm_f16`.
extern "C" int hy4_hc_step_fused_f16(
    const float* residual, const float* block_in, const void* peer,
    int peer_mode, const float* post_norm_w, const float* cur_post,
    const float* next_fn_w, const float* next_scale, const float* next_base,
    const float* next_norm_w, float* out_state, float* next_pre_out,
    float* next_post_out, float* out_norm_f32, void* out_norm_f16,
    std::uint32_t hc, std::uint32_t hidden, std::uint32_t tokens,
    float rms_eps, float hc_magnitude, float hc_eps);

/// TP2 Sequence-Parallel (SP2) staging and pack/unpack primitives.
extern "C" int hy4_stage_bytes_padded(const void* payload,
                                      std::size_t valid_bytes, void* send,
                                      std::size_t total_bytes,
                                      std::uint32_t* sums,
                                      std::uint32_t* arrivals,
                                      std::uint64_t* ready,
                                      std::uint64_t value);

extern "C" int hy4_stage_f16_padded(const float* partial,
                                    std::uint32_t valid_count, void* send,
                                    std::uint32_t total_count,
                                    std::uint32_t* sums,
                                    std::uint32_t* arrivals,
                                    std::uint64_t* ready,
                                    std::uint64_t value);

extern "C" int hy4_sp2_finish_rs(float* local_own, const void* peer,
                                 std::uint32_t count, int peer_mode,
                                 void* out_f16 = nullptr);

extern "C" int hy4_sp2_pack_attn(
    const void* own_qr_f16, const void* own_kv_f16, const float* own_iv,
    const float* own_ig, const float* own_idx_w, void* pack_out,
    std::uint32_t own_rows, std::uint32_t max_rows, std::uint32_t q_lora_rank,
    std::uint32_t kv_width, std::uint32_t idx_width, std::uint32_t idx_heads,
    int has_idx);

extern "C" int hy4_sp2_unpack_attn(
    const void* own_pack, const void* peer_pack, void* full_qr_f16,
    void* kv_cache_f16, float* full_iv, float* full_ig, float* full_idx_w,
    std::uint32_t own_row0, std::uint32_t own_rows, std::uint32_t peer_row0,
    std::uint32_t peer_rows, std::uint32_t max_rows, std::uint32_t start_pos,
    std::uint32_t kv_ring_rows, std::uint32_t q_lora_rank,
    std::uint32_t kv_width, std::uint32_t idx_width, std::uint32_t idx_heads,
    int has_idx);

extern "C" int hy4_sp2_pack_moe(const void* own_x_f16,
                                const std::int32_t* own_sel,
                                const float* own_w, void* pack_out,
                                std::uint32_t own_rows, std::uint32_t max_rows,
                                std::uint32_t latent, std::uint32_t used);

extern "C" int hy4_sp2_unpack_moe(const void* peer_pack, void* full_x_f16,
                                  std::int32_t* full_sel, float* full_w,
                                  std::uint32_t peer_row0,
                                  std::uint32_t peer_rows,
                                  std::uint32_t max_rows, std::uint32_t latent,
                                  std::uint32_t used);

extern "C" int hy4_sp2_pack_sel_u16(const std::int32_t* src, void* dst_u16,
                                    std::uint32_t valid_count,
                                    std::uint32_t total_count);

extern "C" int hy4_sp2_unpack_sel_u16(const void* peer_u16,
                                      std::int32_t* dst_peer,
                                      std::uint32_t valid_count);

struct Hy4TreeKvCompactMeta {
  void* caches[64];
  std::uint32_t ring_cap[64];
  std::uint32_t accepted_nodes[16];
};

struct Hy4IdxTreeMeta {
  std::uint32_t rope_pos[16];
  std::uint32_t tok_pos[16];
  std::uint32_t n_pool_t[16];
  std::uint32_t anc_pool_mask[16];
  std::int32_t open_tail_kv[16 * 8];
  std::uint32_t open_tail_len[16];
  std::uint32_t pool_group_start[16];
  std::int32_t pool_src_row[16 * 8];
  std::int32_t pool_kv_slots[16 * 8];
};

struct Hy4IdxTreeCommitMeta {
  const float* src_iv[32];
  const float* src_ig[32];
  const float* ape[32];
  const float* norm_weight[32];
  float* dst_iv[32];
  float* dst_ig[32];
  float* pool_out[32];
  void* pool_f16_out[32];
  float* pool_norm_out[32];
  float theta_base[32];
  std::uint32_t accepted_nodes[16];
  std::int32_t rope_delta{0};
};

extern "C" int hy4_head_top2(
    int type, const void* w, const float* x, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t cols, std::int32_t* out_idx1,
    float* out_val1, std::int32_t* out_idx2, float* out_val2,
    float* tp_buf, std::uint32_t rank, void* stream = nullptr);

// Step 30 Track 2: fused Top-4 draft-head extraction (tokens <= 6, zero-spill).
// Single-GPU (tp_buf == nullptr): writes 4 sorted (descending value, tie-break
// lower index) pairs into out_idx[s * tokens + tok] and
// out_val[s * tokens + tok] for s = 0..3.
// TP2 (tp_buf != nullptr, 16 * tokens floats): rank 0 writes its 4 pairs
// (v0, i0, v1, i1, v2, i2, v3, i3) at tp_buf[(2 * s + 0/1) * tokens + tok]
// (s = 0..3) and zeros indices 8..15; rank 1 zeros indices 0..7 and writes its
// 4 pairs at tp_buf[(8 + 2 * s + 0/1) * tokens + tok]. Caller AllReduces
// 16 * tokens floats and merges the 8 candidates on host.
extern "C" int hy4_head_top4(int type, const void* w, const float* x,
                               std::uint32_t rows, std::uint32_t tokens,
                               std::uint32_t cols, std::int32_t* out_idx,
                               float* out_val, float* tp_buf,
                               std::uint32_t rank, void* stream_ptr = nullptr);

extern "C" int hy4_top2_pick_tp2(
    const float* tp_buf, std::uint32_t rows, std::uint32_t local_rows,
    std::int32_t* out_idx1, float* out_val1, std::int32_t* out_idx2,
    float* out_val2);

extern "C" int hy4_kv_store_ring_f16_pos(
    const float* kv, const float* norm_weight, const std::uint32_t* rope_pos,
    void* cache, std::uint32_t n_tokens, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, float theta_base, float eps);

extern "C" int hy4_rope_pairs_pos(float* x, const std::uint32_t* rope_pos,
                                  std::uint32_t n_tokens, std::uint32_t heads,
                                  std::uint32_t rot, float theta_base);

extern "C" int hy4_compact_tree_kv_f16(const Hy4TreeKvCompactMeta* meta,
                                       std::uint32_t n_layers,
                                       std::uint32_t start_pos,
                                       std::uint32_t count,
                                       std::uint32_t kv_width);

extern "C" int hy4_remap_tree_cells(std::int32_t* cells,
                                    std::uint32_t total_cells,
                                    std::uint32_t start_pos,
                                    std::uint32_t tree_nodes,
                                    const std::int32_t* node_to_depth);

extern "C" int hy4_mla_prefill_tree_f16(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv);

extern "C" int hy4_mla_prefill_tree_f16_out_half(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv);

extern "C" int hy4_mla_prefill_f16_multi_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint);

extern "C" int hy4_kv_store_ring_f16_multi(
    const float* kv, const float* norm_weight, void* const* cache_by_state,
    const std::uint32_t* tok_state, const std::int32_t* cache_row_t,
    const std::uint32_t* rope_pos_t, std::uint32_t n_tokens,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t ring_capacity, float theta_base, float eps);

extern "C" int hy4_indexer_tree_prep(
    const float* iv, const float* ig, float* iq, const float* ape,
    const float* norm_weight, const float* st_iv, const float* st_ig,
    float* pool_out, void* pool_f16_out, float* pool_norm_out,
    const Hy4IdxTreeMeta* meta, std::uint32_t n_tokens,
    std::uint32_t n_tree_pools, std::uint32_t old_pool_count,
    std::uint32_t heads, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float theta_base, float eps);

extern "C" int hy4_indexer_tree_select_f16pool(
    const float* iq, const float* weights, const float* pool_cache,
    const void* pool_f16, const float* pool_norm, const Hy4IdxTreeMeta* meta,
    std::uint32_t n_tokens, std::uint32_t old_pool_count,
    std::uint32_t n_tree_pools, std::uint32_t pool_stride,
    std::uint32_t heads, std::uint32_t width, float weight_scale,
    std::uint32_t max_pools, std::uint32_t top_k, std::uint32_t kpool,
    std::uint32_t cell_stride, float* scores, std::int32_t* selected,
    std::int32_t* cells);

extern "C" int hy4_indexer_commit_tree(
    const Hy4IdxTreeCommitMeta* meta, std::uint32_t n_layers,
    std::uint32_t count, std::uint32_t start_pos,
    std::uint32_t first_group_start, std::uint32_t new_pools,
    std::uint32_t kpool, std::uint32_t width, std::uint32_t rot, float eps,
    std::uint32_t ring_rows);

extern "C" int hy4_f16_dense_swiglu(
    int type, const void* gate_w, const void* up_w, const void* x, void* out,
    std::uint32_t m, std::uint32_t n, std::uint32_t k, std::uint32_t io,
    float limit, void* stream = nullptr);

extern "C" int hy4_indexer_kv_fused_q8(
    const float* ik_in, const float* k_norm_w, const void* w_val_q8,
    const void* w_gate_q8, float* iv_out, float* ig_out, float* tree_iv_out,
    float* tree_ig_out, std::uint32_t tokens, std::uint32_t width,
    float rms_eps);

/// Encodes Q8_0 weight matrix [n, k] (k % 32 == 0) directly into bfpgemm's
/// bfp16ebs8 tile arena layout. Returns 1 on success, 0 on error.
extern "C" int hy4_npu_encode_q8_weights(const void* q8_w,
                                         std::uint8_t* arena_dst,
                                         std::uint32_t n, std::uint32_t k,
                                         void* stream = nullptr);

/// Encodes FP16 activation rows [rows, k] into bfpgemm's 512-row band
/// bfp16ebs8 staging layout. Returns 1 on success, 0 on error.
extern "C" int hy4_npu_pack_a_f16(const void* x_f16, std::uint8_t* a_dst,
                                  std::uint32_t rows, std::uint32_t k,
                                  void* stream = nullptr);

/// Fused bfpgemm BF16 output tile unpack + attn_proj * sigmoid(gate) -> FP16.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_npu_attn_gate_epilogue_f16(const std::uint16_t* c_bf16,
                                              const void* attn_proj,
                                              int proj_is_half,
                                              void* out_gate_f16,
                                              std::uint32_t rows,
                                              std::uint32_t layer_v_dim,
                                              void* stream = nullptr);

/// Unpacks bfpgemm BF16 output tiles [rows, cols] (+ optional bias[cols]) into
/// contiguous row-major FP32 output. `cols` must be a multiple of 128.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_npu_linear_epilogue_f32(const std::uint16_t* c_bf16,
                                           const float* bias_f32,
                                           float* out_f32, std::uint32_t rows,
                                           std::uint32_t cols,
                                           void* stream = nullptr);

/// In-place vectorized FP16 addition: dst[i] += src[i] for i in [0, count).
/// Returns 1 on success, 0 on error.
extern "C" int hy4_add_f16_inplace(void* dst_f16, const void* src_f16,
                                   std::uint32_t count,
                                   void* stream = nullptr);

/// Fused DFly2 residual + optional post-norm + optional next-norm (+ optional
/// FP16 output) across [rows, cols] (cols <= 4096, cols % 4 == 0).
/// `peer_mode`: 0 = none, 1 = peer is FP16, 2 = peer is FP32.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_residual_norm_f16(
    float* x, const float* y, const void* peer, int peer_mode,
    const float* post_norm_w, const float* next_norm_w, float* out_norm_f32,
    void* out_norm_f16, std::uint32_t rows, std::uint32_t cols, float eps,
    void* stream = nullptr);

/// Load-time exact ggml Q8_0 -> Q4_K requantization (contract(off), ties-to-even).
/// `cols` must be a multiple of 256. Returns 1 on success, 0 on error.
extern "C" int hy4_q8_0_to_q4_k(const void* q8, void* q4k, std::size_t rows,
                                std::uint32_t cols, void* stream = nullptr);

/// Fused DFly2 anchor+hidden RMSNorm preparation across `ns` sessions in one
/// launch: for each session `s` in `[0, ns)`, writes
/// `cat_out[s * 2 * cols + 0..cols)` = RMSNorm(`dfly_x[s * block_len * cols]`, `enorm_w`)
/// and `cat_out[s * 2 * cols + cols..2*cols)` = RMSNorm(`spec_h_ptrs[s]` or
/// `spec_h_single`, `hnorm_w`). Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_fuse_prep_batch(
    const float* dfly_x, const float* const* spec_h_dev,
    const float* spec_h_single, const float* enorm_w, const float* hnorm_w,
    float* cat_out, std::uint32_t ns, std::uint32_t block_len,
    std::uint32_t cols, float eps, void* stream = nullptr);

/// Fused DFly2 anchor gated residual across `ns` sessions in one launch:
/// `dfly_x[s * block_len * cols + c] += dfly_f[s * cols + c] * gate_w[c]`.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_fuse_gate_batch(
    float* dfly_x, const float* dfly_f, const float* gate_w,
    std::uint32_t ns, std::uint32_t block_len, std::uint32_t cols,
    void* stream = nullptr);

// ---------------------------------------------------------------------------
// Step 26 Track 1A: Q8 KV rows (672 B/row) for the MLA layers.
//
// A row is 672 bytes = 42 x 16 B, every section 16-byte aligned:
//   byte   0..511  int8 qs[512]   - 16 groups of 32 quantised c_kv values
//   byte 512..543  __half scales[16] - maxabs/127 per group (0 if all zero)
//   byte 544..671  __half kpe[64] - the 64 RoPE keys, exact FP16
// Only c_kv carries quantisation error; the RoPE keys, softmax, sinks,
// split-KV combine and out-half packing are the F16 kernels' arithmetic.
// The Q8 kernels require kv_width == 576, v_width == 512, rot == 64.
// ---------------------------------------------------------------------------

/// Hy4DflyMlaMeta widened to the 16 sessions the Q8 block reader supports:
/// per session, the Q8 target cache, its selected positions and their count.
struct Hy4DflyMlaMeta12 {
  const void* kv_by_session[16];
  const std::int32_t* sel_by_session[16];
  std::uint32_t n_sel[16];
};

/// A Q8 row is a fixed 672 bytes, so the tree compaction descriptor keeps the
/// F16 shape: only `caches`, `ring_cap` and `accepted_nodes` are read.
using Hy4TreeKvCompactQ8Meta = Hy4TreeKvCompactMeta;

/// Q8 store: RMSNorm(kv[0..511], norm_weight, eps) -> per-32 Q8_0 groups,
/// then the exact RoPE on kv[512..575] stored as FP16 kpe[64].
extern "C" int hy4_kv_store_q8kv(const float* kv, const float* norm_weight,
                                 void* cache, std::uint32_t n_tokens,
                                 std::uint32_t kv_width, std::uint32_t v_width,
                                 std::uint32_t rot, std::uint32_t pos0,
                                 std::uint32_t cache_row0,
                                 std::uint32_t ring_capacity,
                                 float theta_base, float eps);

/// hy4_kv_store_q8kv with M-RoPE. `rope_meta` points at a host Hy4DeviceRope
/// (`const void*` keeps this header free of the device rope type).
extern "C" int hy4_kv_store_q8kv_mrope(
    const float* kv, const float* norm_weight, void* cache,
    std::uint32_t n_tokens, std::uint32_t kv_width, std::uint32_t v_width,
    std::uint32_t rot, std::uint32_t pos0, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, const void* rope_meta, float theta_base,
    float eps);

/// hy4_kv_store_q8kv with a per-token RoPE position (`pos` are positions).
extern "C" int hy4_kv_store_q8kv_pos(
    const float* kv, const float* norm_weight, void* cache,
    const std::int32_t* pos, std::uint32_t n_tokens, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t rot, std::uint32_t cache_row0,
    std::uint32_t ring_capacity, float theta_base, float eps);

/// hy4_kv_store_q8kv for tokens that belong to different sessions.
extern "C" int hy4_kv_store_q8kv_multi(
    const float* kv, const float* norm_weight, void* const* cache_by_state,
    const std::uint32_t* tok_state, const std::int32_t* cache_row_t,
    const std::uint32_t* rope_pos_t, std::uint32_t n_tokens,
    std::uint32_t kv_width, std::uint32_t v_width, std::uint32_t rot,
    std::uint32_t ring_capacity, float theta_base, float eps);

/// Tree KV compaction of Q8 rows: row d <- row accepted_nodes[d] at
/// `base` (start position), for `count_acc` accepted nodes.
extern "C" int hy4_compact_tree_kv_q8kv(const Hy4TreeKvCompactMeta* meta,
                                        std::uint32_t n_layers,
                                        std::uint32_t base,
                                        std::uint32_t count_acc);

/// DFly2 gather: `n_sel` Q8 rows (selected by `sel`, or rows 0..n_sel-1 when
/// `sel` is null) dequantised into packed FP16 `[n_sel][576]` key rows.
extern "C" int hy4_dfly_gather_q8kv_to_half(const void* kv_q8,
                                            const std::int32_t* sel,
                                            std::uint32_t n_sel,
                                            std::uint32_t kv_width,
                                            std::uint32_t ring, void* out_f16);

/// Q8 MLA prefill/decode, same signatures and semantics as the F16 kernels.
extern "C" int hy4_mla_prefill_q8kv(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

extern "C" int hy4_mla_prefill_q8kv_out_half(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

extern "C" int hy4_mla_prefill_q8kv_multi(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, float* out, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint);

extern "C" int hy4_mla_prefill_q8kv_multi_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    std::uint32_t ring, std::int32_t lo, std::uint32_t window,
    const std::int32_t* sel, std::uint32_t n_sel, const float* sinks,
    float scale, void* out_f16, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t dk, std::uint32_t dv, std::uint32_t max_keys_hint);

extern "C" int hy4_mla_prefill_tree_q8kv(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base, std::uint32_t ring,
    std::int32_t lo, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

extern "C" int hy4_mla_prefill_tree_q8kv_out_half(
    const void* q, const void* keys, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, std::int32_t tree_base, std::uint32_t ring,
    std::int32_t lo, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, void* out_f16,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

/// Sparse cell list / chunk-wide cells / ring fallbacks over Q8 rows.
extern "C" int hy4_mla_attention_cells_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_cells,
    const std::int32_t* cells, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, float scale, float* out, float* scores);

extern "C" int hy4_mla_attention_cells_batch_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t stride,
    const std::int32_t* cells, const std::uint32_t* counts,
    std::uint32_t heads, std::uint32_t kv_width, std::uint32_t v_width,
    float scale, float* out, float* scores);

extern "C" int hy4_mla_attention_ring_q8kv_buf(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n_raw, std::uint32_t q_pos0,
    std::uint32_t cache_start, std::uint32_t heads, std::uint32_t kv_width,
    std::uint32_t v_width, std::uint32_t window, std::uint32_t ring_capacity,
    float scale, float* out, float* scores);

/// DFly2 block read over Q8 target rows, 1..16 sessions. The 8-token draft
/// block stays FP16 (`block_kv_f16`), target history is Q8.
extern "C" int hy4_dfly_mla_q8kv(const void* q_abs_f16,
                                 const void* block_kv_f16,
                                 const Hy4DflyMlaMeta12* meta,
                                 std::uint32_t n_sessions,
                                 std::uint32_t block_size, std::uint32_t ring,
                                 const float* sinks, float scale, float* out,
                                 std::uint32_t heads, std::uint32_t dk,
                                 std::uint32_t dv);

// Step 29 Track 3: Fused multi-session batch-tree MLA attention and commit.
struct Hy4TreeKvCompactBatchMeta {
  static constexpr std::uint32_t kMaxSessions = 6;
  static constexpr std::uint32_t kMaxLayers = 64;
  void* caches[kMaxSessions][kMaxLayers];
  std::uint32_t ring_cap[kMaxLayers];
  std::uint32_t start_pos[kMaxSessions];
  std::uint32_t count[kMaxSessions];          // 0 => skip session (linear path)
  std::uint32_t accepted_nodes[kMaxSessions][16];
};

struct Hy4IdxTreeCommitBatchMeta {
  static constexpr std::uint32_t kMaxSessions = 6;
  static constexpr std::uint32_t kMaxLayers = 32;
  const float* src_iv[kMaxSessions][kMaxLayers];
  const float* src_ig[kMaxSessions][kMaxLayers];
  const float* ape[kMaxLayers];
  const float* norm_weight[kMaxLayers];
  float* dst_iv[kMaxSessions][kMaxLayers];
  float* dst_ig[kMaxSessions][kMaxLayers];
  float* pool_out[kMaxSessions][kMaxLayers];
  void* pool_f16_out[kMaxSessions][kMaxLayers];
  float* pool_norm_out[kMaxSessions][kMaxLayers];
  float theta_base[kMaxLayers];
  std::uint32_t start_pos[kMaxSessions];
  std::uint32_t first_group_start[kMaxSessions];
  std::uint32_t count[kMaxSessions];          // 0 => skip session
  std::uint32_t new_pools[kMaxSessions];      // 0 => skip pool kernel for session
  std::uint32_t accepted_nodes[kMaxSessions][16];
  std::int32_t rope_delta[kMaxSessions]{};
};

extern "C" int hy4_mla_prefill_tree_multi_f16(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, const std::int32_t* tree_base_by_state,
    const std::int32_t* tree_end_by_state, std::uint32_t ring, std::int32_t lo,
    std::uint32_t window, const std::int32_t* sel, std::uint32_t n_sel,
    const float* sinks, float scale, float* out, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t dk, std::uint32_t dv,
    std::uint32_t max_keys_hint);

extern "C" int hy4_mla_prefill_tree_multi_f16_out_half(
    const void* q, const void* const* keys_by_state,
    const std::uint32_t* tok_state, const std::int32_t* q_pos_t,
    const std::uint64_t* anc_packed, const std::int32_t* tree_base_by_state,
    const std::int32_t* tree_end_by_state, std::uint32_t ring, std::int32_t lo,
    std::uint32_t window, const std::int32_t* sel, std::uint32_t n_sel,
    const float* sinks, float scale, void* out_f16, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t dk, std::uint32_t dv,
    std::uint32_t max_keys_hint);

extern "C" int hy4_compact_tree_kv_batch_f16(
    const Hy4TreeKvCompactBatchMeta* meta, std::uint32_t n_sessions,
    std::uint32_t n_layers, std::uint32_t kv_width);

extern "C" int hy4_indexer_commit_tree_batch(
    const Hy4IdxTreeCommitBatchMeta* meta, std::uint32_t n_sessions,
    std::uint32_t n_layers, std::uint32_t max_count,
    std::uint32_t max_new_pools, std::uint32_t kpool, std::uint32_t width,
    std::uint32_t rot, float eps, std::uint32_t ring_rows);

// Step 34: gathers `n_sel` rows `sel_rows[0..n_sel)` (each `cols` floats)
// from `src` into contiguous `dst` `[n_sel, cols]`.
extern "C" int hy4_gather_rows_f32(const float* src,
                                   const std::uint32_t* sel_rows,
                                   float* dst, std::uint32_t n_sel,
                                   std::uint32_t cols, hipStream_t stream);

// Step 34: stitches two TP2 half-vocabulary shards (`local_half` and
// `peer_half`, each `[rows, half_vocab]` floats) into full-vocabulary
// `dst_full` `[rows, 2 * half_vocab]`. Rank 0 places `local_half` in
// `[0..half_vocab)` and `peer_half` in `[half_vocab..2*half_vocab)`; rank 1
// places `peer_half` in `[0..half_vocab)` and `local_half` in
// `[half_vocab..2*half_vocab)`. If `out_sel_rows != nullptr`, row `r` is
// written to row `out_sel_rows[r]` of `dst_full` (stride `2 * half_vocab`)
// instead of row `r`.
extern "C" int hy4_stitch_tp2_vocab_f32(const float* local_half,
                                        const float* peer_half,
                                        const std::uint32_t* out_sel_rows,
                                        float* dst_full,
                                        std::uint32_t rows,
                                        std::uint32_t half_vocab,
                                        std::uint32_t local_rank,
                                        hipStream_t stream);

// Step 34: scatters `n_sel` contiguous rows `src` `[n_sel, cols]` into
// `dst + static_cast<std::size_t>(out_sel_rows[r]) * cols`.
extern "C" int hy4_scatter_rows_f32(const float* src,
                                    const std::uint32_t* out_sel_rows,
                                    float* dst, std::uint32_t n_sel,
                                    std::uint32_t cols, hipStream_t stream);

#ifndef HY4_STEP37_DFLY21_OPS_DECLARED
#define HY4_STEP37_DFLY21_OPS_DECLARED
// Step 37: DFly2.1 (`Hy4.1-flash`) fused MTP fuse012, low-rank logit-correction
// scale + 3200-dim confidence dot, and zero-DRAM low-rank corrected top-k.
struct Hy4Dfly21BaseMap {
  std::uint32_t row[16];
};

/// Fused 3-slot MTP residual across `ns` sessions in one launch:
/// adds `dfly_f[s * cols + c] * gate0_w[c]` to slot 0, and optionally
/// `* gate1_w[c]` to slot 1 (`block_len >= 2`) and `* gate2_w[c]` to slot 2
/// (`block_len >= 3`) when `gate1_w` / `gate2_w` are non-null.
/// Returns 1 on success, 0 on error (`CheckKernel`-compatible: 1 is success,
/// 0 is error; never treat 0 as success).
extern "C" int hy4_dfly_fuse012_gate_batch(
    float* dfly_x, const float* dfly_f, const float* gate0_w,
    const float* gate1_w, const float* gate2_w, std::uint32_t ns,
    std::uint32_t block_len, std::uint32_t cols, void* stream = nullptr);

/// Scales `lc_low` (`[na, rank]`, `rank == 128`) in-place by `slot_scale`, and
/// handles optional 3200-dim (`hidden + rank`) confidence projection:
/// - `conf_mode == 0`: only scales `lc_low` in-place (`conf_out` untouched).
/// - `conf_mode == 1`: scales `lc_low` AND writes
///   `conf_out[j] = dot(conf_w[0..hidden), hs[j]) + dot(conf_w[hidden..hidden+rank), lc_low_scaled[j])`
///   (no bias; caller adds `dfly_conf_b_`).
/// - `conf_mode == 2`: scales `lc_low` AND writes `conf_out[j] = 0.0f` (TP2 rank 1 clear).
/// Returns 0 on success, 1 on error. WARNING: 0 means success here and 1 means
/// error, the opposite of `hy4_dfly_fuse012_gate_batch`; never wrap this
/// function directly in `CheckKernel`.
extern "C" int hy4_dfly21_scale_and_conf(
    float* lc_low, float slot_scale, const float* hs, const float* conf_w,
    float* conf_out, int conf_mode, std::uint32_t na, std::uint32_t hidden,
    std::uint32_t rank, void* stream = nullptr);

/// Zero-spill DFly2.1 fused low-rank logit-correction Top-1 / Top-2 / Top-4:
/// For each token `j in [0, tokens)` and vocab row `r in [0, rows)`:
///   `b_row = (base_map != nullptr) ? base_map->row[j] : uniform_base_row;`
///   `logit[j, r] = base_logits[b_row * rows + r] + dot(out_proj[r, 0..127], lc_low[j, 0..127]);`
/// Supports `type == HY4_TYPE_BF16` (30) and `type == HY4_TYPE_Q8_0` (8) with
/// `rank_cols == 128`. Output & TP2 `tp_buf` layouts and return codes are 100%
/// identical to `hy4_head_argmax` (`tokens <= 16`), `hy4_head_top2`
/// (`tokens <= 16`), and `hy4_head_top4` (`tokens <= 6`).
/// Returns 0 on success, 1 on error. WARNING: 0 means success here and 1 means
/// error; never wrap any `hy4_dfly21_lc_*` function directly in `CheckKernel`.
extern "C" int hy4_dfly21_lc_argmax(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows, std::uint32_t tokens,
    std::uint32_t rank_cols, std::int32_t* out_idx, float* tp_buf,
    std::uint32_t tp_rank, void* stream = nullptr);

/// Returns 0 on success, 1 on error; never wrap directly in `CheckKernel`.
extern "C" int hy4_dfly21_lc_top2(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows, std::uint32_t tokens,
    std::uint32_t rank_cols, std::int32_t* out_idx1, float* out_val1,
    std::int32_t* out_idx2, float* out_val2, float* tp_buf,
    std::uint32_t tp_rank, void* stream = nullptr);

/// Returns 0 on success, 1 on error; never wrap directly in `CheckKernel`.
extern "C" int hy4_dfly21_lc_top4(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, std::uint32_t uniform_base_row,
    const Hy4Dfly21BaseMap* base_map, std::uint32_t rows, std::uint32_t tokens,
    std::uint32_t rank_cols, std::int32_t* out_idx, float* out_val,
    float* tp_buf, std::uint32_t tp_rank, void* stream = nullptr);
#endif  // HY4_STEP37_DFLY21_OPS_DECLARED

#ifndef HY4_STEP37_CAUSAL_OPS_DECLARED
#define HY4_STEP37_CAUSAL_OPS_DECLARED
// Step 37: intra-block causal DFly2.1 variants. These leave the existing
// non-causal `hy4_dfly_mla_f16`, `hy4_dfly_mla_q8kv` and `hy4_dfly_cells`
// entry points unchanged; block slot q only attends to selected history plus
// block keys 0..q.

/// Intra-block causal `hy4_dfly_mla_f16`: identical 12-parameter signature and
/// behavior except that block key `b_key` is visible only when `b_key <= q`.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_mla_f16_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

/// Intra-block causal `hy4_dfly_mla_q8kv`: identical 12-parameter signature and
/// behavior except that block key `b_key` is visible only when `b_key <= q`.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_mla_q8kv_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta12* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);

/// Intra-block causal `hy4_dfly_cells`: writes `block` rows of stride `stride`
/// with selected columns mapped to packed indices (masked `selected[col] < 0`
/// becomes -1), block columns `n_sel + b_key` visible only for `b_key <= q`
/// (`col - n_sel <= q`), and tail columns `>= n_sel + block` set to -1.
/// Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_cells_causal(const std::int32_t* selected,
                                     std::uint32_t n_sel, std::uint32_t block,
                                     std::int32_t* cells,
                                     std::uint32_t stride);
#endif  // HY4_STEP37_CAUSAL_OPS_DECLARED

#ifndef HY4_STEP38_BATCH_GRAPH_OPS_DECLARED
#define HY4_STEP38_BATCH_GRAPH_OPS_DECLARED
/// Stream-aware flat FP32 -> FP16 conversion. Returns 1 on success, 0 on error.
extern "C" int hy4_f32_to_f16_flat_stream(const float* src, void* dst,
                                          std::uint64_t count,
                                          void* stream = nullptr);

/// Device-mapped variant of hy4_dfly_slot_prep_batch: reads active[j] and
/// prev_tokens[j] directly from `dev_meta` (device or hipHostMallocMapped
/// pointer) inside the kernel so hipGraph replays observe mutated metadata
/// without recapturing. Returns 1 on success, 0 on error.
extern "C" int hy4_dfly_slot_prep_batch_dev(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const Hy4DflySlotMeta* dev_meta, std::uint32_t na,
    std::uint32_t block_size, std::uint32_t slot_k, std::uint32_t hidden,
    float eps, float* hs_out, float* cat_out, void* stream = nullptr);

/// Device-mapped variants of hy4_dfly21_lc_{argmax,top2}: read base_logits
/// row indices from `dev_base_rows[0..tokens-1]` (device or
/// hipHostMallocMapped pointer) inside the kernel for hipGraph capture/replay.
/// WARNING: Returns 0 on success and 1 on error; never wrap directly in
/// `CheckKernel`.
extern "C" int hy4_dfly21_lc_argmax_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx, float* tp_buf, std::uint32_t tp_rank,
    void* stream = nullptr);

/// WARNING: Returns 0 on success and 1 on error; never wrap directly in
/// `CheckKernel`.
extern "C" int hy4_dfly21_lc_top2_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx1, float* out_val1, std::int32_t* out_idx2,
    float* out_val2, float* tp_buf, std::uint32_t tp_rank,
    void* stream = nullptr);
#endif  // HY4_STEP38_BATCH_GRAPH_OPS_DECLARED

#ifndef HY4_STEP41_HEAD_SCREEN_OPS_DECLARED
#define HY4_STEP41_HEAD_SCREEN_OPS_DECLARED
extern "C" std::size_t hy4_head_sketch_bytes(int type, std::uint32_t rows,
                                             std::uint32_t cols);
extern "C" int hy4_head_sketch_build(int type, const void* w,
                                     std::uint32_t rows, std::uint32_t cols,
                                     void* sketch,
                                     void* stream_ptr = nullptr);
extern "C" std::size_t hy4_head_screen_scratch_bytes(std::uint32_t rows,
                                                     std::uint32_t cols);
extern "C" int hy4_head_argmax_screened(
    int type, const void* w, const void* sketch, void* scratch,
    std::size_t scratch_bytes, const float* x, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t cols, std::int32_t* out_idx,
    float* tp_buf, std::uint32_t rank, void* stream_ptr = nullptr,
    std::uint32_t* out_rescored_blocks = nullptr);
#endif  // HY4_STEP41_HEAD_SCREEN_OPS_DECLARED

#endif  // GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_OPS_HPP_
