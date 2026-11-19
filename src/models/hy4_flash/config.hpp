#ifndef GUFO_MODELS_HY4_FLASH_CONFIG_HPP_
#define GUFO_MODELS_HY4_FLASH_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::hy4_flash {

/// Architecture parameters of a `hy_v4_flash` GGUF artifact (Tencent Hy4
/// Flash). The model is a hybrid stack: full-attention "sparse" layers own a
/// compressed k-pool indexer and alternate with sliding-window layers. Both
/// layer types use the same MLA latent geometry; only the head count and the
/// RoPE base differ. Four layers carry Engram n-gram hash embeddings.
///
/// Every value is read from the file. The runtime's supported structure is
/// therefore bounded by the validation in FromGguf rather than by compile-time
/// geometry constants.
struct Config {
  std::uint32_t num_layers{0};      ///< Trunk layers (the MTP block excluded).
  std::uint32_t num_layers_all{0};  ///< block_count, includes the MTP block.
  std::uint32_t nextn_layers{0};    ///< Appended MTP blocks.

  std::uint32_t hidden_size{0};
  std::uint32_t vocab_size{0};
  std::uint32_t context_length{0};
  float rms_eps{1e-5F};
  std::uint32_t dense_lead{0};      ///< Leading dense-FFN layers.

  // MLA geometry, shared by both layer types.
  std::uint32_t q_lora_rank{0};
  std::uint32_t kv_lora_rank{0};
  std::uint32_t key_length_mla{0};   ///< q/k head width (192 nope + 64 rope).
  std::uint32_t value_length_mla{0};
  std::uint32_t rotary_dim{0};
  std::uint32_t kv_row_width{0};     ///< kv_lora_rank + rotary_dim.
  float rope_theta{10000.0F};
  float rope_theta_swa{10000.0F};
  std::uint32_t sliding_window{0};

  /// Per-layer, `num_layers_all` entries. The MTP block is a sparse layer.
  std::vector<std::uint8_t> is_swa;
  std::vector<std::uint32_t> heads;

  // Feed-forward.
  std::uint32_t dense_ff{0};
  std::uint32_t num_experts{0};
  std::uint32_t experts_used{0};
  std::uint32_t expert_ff{0};
  std::uint32_t expert_shared{0};
  std::uint32_t expert_latent{0};   ///< Routed experts run at this width.
  float expert_weights_scale{1.0F};
  bool expert_weights_norm{false};
  std::uint32_t expert_gating_func{0};
  std::vector<float> swiglu_clamp_exp;  ///< Per layer; routed experts only.

  // iHC / hyper-connections.
  std::uint32_t hc_mult{0};
  float hc_eps{1e-6F};
  float hc_magnitude{2.0F};

  // Compressed k-pool indexer on the sparse layers.
  bool indexer_enabled{false};
  std::uint32_t indexer_top_k{0};
  std::uint32_t indexer_heads{0};
  std::uint32_t indexer_head_dim{0};
  std::uint32_t indexer_kpool{0};
  bool indexer_select_tail{false};
  /// Per-layer, `num_layers_all` entries. Trunk entries come from
  /// attention.indexer.types; the MTP block always owns one.
  std::vector<std::uint8_t> indexer_full;

  // Engram n-gram hash embeddings.
  bool engram_enabled{false};
  std::uint32_t engram_ngram{0};
  std::uint32_t engram_heads_per_ngram{0};
  std::uint32_t engram_head_dim{0};
  std::uint32_t engram_columns{0};  ///< (ngram - 1) * heads_per_ngram.
  std::vector<std::uint32_t> engram_layers;  ///< 0-based artifact layer ids.
  std::vector<std::uint64_t> engram_multipliers;  ///< modules x ngram.
  std::vector<std::uint64_t> engram_offsets;      ///< modules x columns.
  std::vector<std::uint64_t> engram_vocab_sizes;  ///< modules x columns.
  std::uint32_t engram_pad_token_id{0};
  std::vector<std::uint32_t> engram_token_map;  ///< token id -> compressed id.

  [[nodiscard]] bool IsDraft(std::uint32_t layer) const noexcept {
    return layer >= num_layers;
  }
  [[nodiscard]] bool LayerIsSwa(std::uint32_t layer) const noexcept {
    return layer < is_swa.size() && is_swa[layer] != 0;
  }
  [[nodiscard]] std::uint32_t Heads(std::uint32_t layer) const noexcept {
    return layer < heads.size() ? heads[layer] : 0;
  }
  [[nodiscard]] bool LayerOwnsIndexer(std::uint32_t layer) const noexcept {
    return indexer_enabled && layer < indexer_full.size() &&
           indexer_full[layer] != 0;
  }
  [[nodiscard]] std::uint32_t QDim(std::uint32_t layer) const noexcept {
    return Heads(layer) * key_length_mla;
  }
  [[nodiscard]] std::uint32_t VDim(std::uint32_t layer) const noexcept {
    return Heads(layer) * value_length_mla;
  }
  [[nodiscard]] std::uint32_t NopeDim() const noexcept {
    return key_length_mla - rotary_dim;
  }
  [[nodiscard]] float RopeThetaFor(std::uint32_t layer) const noexcept {
    return LayerIsSwa(layer) ? rope_theta_swa : rope_theta;
  }
  [[nodiscard]] std::uint32_t VisibleBegin(std::uint32_t layer,
                                           std::uint32_t position) const noexcept {
    return LayerIsSwa(layer)
               ? (position + 1 > sliding_window ? position + 1 - sliding_window
                                                : 0)
               : 0;
  }
  /// Returns the Engram module index for `layer`, or -1.
  [[nodiscard]] int EngramIndex(std::uint32_t layer) const noexcept;
  /// End of the last hash bucket; this is `per_layer_token_embd` row count.
  [[nodiscard]] std::uint64_t EngramTableRows() const noexcept;

  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& gguf, std::string* error_msg);
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_CONFIG_HPP_
