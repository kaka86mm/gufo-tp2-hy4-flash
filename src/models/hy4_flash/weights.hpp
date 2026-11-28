#ifndef GUFO_MODELS_HY4_FLASH_WEIGHTS_HPP_
#define GUFO_MODELS_HY4_FLASH_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/config.hpp"

namespace gufo::models::hy4_flash {

/// One GGUF tensor bound to its shard and geometry. `cols` is the input
/// extent (ne[0]); `rows` the output rows; `experts` the ne[2] stack count.
struct TensorRef {
  const void* data{nullptr};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{0};
  std::uint64_t experts{1};
  std::uint32_t shard{0};
  std::uint64_t file_offset{0};
  std::string_view name;

  [[nodiscard]] std::size_t RowBytes() const noexcept;
  [[nodiscard]] std::size_t SizeBytes() const noexcept {
    return RowBytes() * static_cast<std::size_t>(rows) *
           static_cast<std::size_t>(experts);
  }
  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
};

/// One block's weights. Trunk layers carry iHC mixer tensors, the MTP block
/// does not. Routed-MoE layers use the latent expert width; layer 0 is dense.
struct LayerWeights {
  bool is_draft{false};
  bool is_swa{false};
  bool dense_ffn{false};
  bool owns_indexer{false};
  std::uint32_t num_heads{0};
  int engram_index{-1};

  // Attention (MLA with a gated output).
  TensorRef attn_norm;
  TensorRef attn_sinks;
  TensorRef wq_a;
  TensorRef q_a_norm;
  TensorRef wq_b;
  TensorRef wkv_a_mqa;
  TensorRef kv_a_norm;
  TensorRef wk_b;
  TensorRef wv_b;
  TensorRef wo;
  TensorRef attn_gate;
  TensorRef attn_post_norm;

  // Compressed k-pool indexer (sparse layers and the MTP block only).
  TensorRef indexer_attn_k;
  TensorRef indexer_k_norm;
  TensorRef indexer_kpool_value;
  TensorRef indexer_kpool_gate;
  TensorRef indexer_kpool_ape;
  TensorRef indexer_kpool_norm;
  TensorRef indexer_attn_q_b;
  TensorRef indexer_proj;

  // Feed-forward.
  TensorRef ffn_norm;
  TensorRef ffn_post_norm;
  TensorRef ffn_gate;
  TensorRef ffn_up;
  TensorRef ffn_down;
  TensorRef router;
  TensorRef router_bias;
  TensorRef routed_down;
  TensorRef routed_up;
  TensorRef ffn_gate_exps;
  TensorRef ffn_up_exps;
  TensorRef ffn_down_exps;
  TensorRef ffn_gate_shexp;
  TensorRef ffn_up_shexp;
  TensorRef ffn_down_shexp;

  // Engram (trunk layers listed in ple.layers).
  TensorRef engram_kv;
  TensorRef engram_kv_b;
  TensorRef engram_gate;
  TensorRef engram_lookup_norm;
  TensorRef engram_pre_gamma;
  TensorRef engram_hc_scale;

  // Hyper-connections (trunk layers only).
  TensorRef hc_attn_fn;
  TensorRef hc_attn_base;
  TensorRef hc_attn_scale;
  TensorRef hc_ffn_fn;
  TensorRef hc_ffn_base;
  TensorRef hc_ffn_scale;

  // MTP block.
  TensorRef nextn_eh_proj;
  TensorRef nextn_enorm;
  TensorRef nextn_hnorm;
  TensorRef nextn_shared_head_norm;
};

struct ModelWeights {
  Config config;
  TensorRef token_embd;
  TensorRef output;
  TensorRef output_norm;
  TensorRef output_hc_fn;
  TensorRef output_hc_base;
  TensorRef output_hc_scale;
  /// F8_E4M3 n-gram table: [engram_head_dim, table rows]. Empty when Engram
  /// is disabled. The table may live in a later GGUF shard.
  TensorRef per_layer_token_embd;
  std::vector<LayerWeights> layers;
  /// Per shard, the offset of its first byte of tensor data: everything
  /// before it is the header, the metadata and the tensor directory, which
  /// a tokenizer reads after the weights are on the device.
  std::vector<std::uint64_t> data_start;

  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg);
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_WEIGHTS_HPP_
