#include "src/models/hy4_flash/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>
#include <variant>

#include "src/core/gguf_reader.hpp"

namespace gufo::models::hy4_flash {
namespace {

constexpr std::string_view kArchitecture = "hy_v4_flash";

struct Reader {
  const core::GgufReader& gguf;
  std::string* error{nullptr};
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::uint32_t U32(std::string_view key, bool required = true,
                    std::uint32_t fallback = 0) {
    const auto value = gguf.GetMetadataUint32(key);
    if (value.has_value()) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF integer " + std::string(key));
    }
    return fallback;
  }

  float F32(std::string_view key, float fallback, bool required = false) {
    const auto value = gguf.GetMetadataFloat32(key);
    if (!value.has_value()) {
      if (required || gguf.FindMetadata(key) != nullptr) {
        Fail("missing or invalid GGUF float " + std::string(key));
      }
      return fallback;
    }
    if (!std::isfinite(*value)) {
      Fail("non-finite GGUF float " + std::string(key));
      return fallback;
    }
    return *value;
  }

  bool Bool(std::string_view key, bool fallback, bool required = false) {
    const auto value = gguf.GetMetadataBool(key);
    if (value.has_value()) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF bool " + std::string(key));
    }
    return fallback;
  }

  /// Integer arrays of any width. GGUF writers pick the narrowest type.
  std::vector<std::uint64_t> U64Array(std::string_view key,
                                      bool required = true) {
    const auto* meta = gguf.FindMetadata(key);
    std::vector<std::uint64_t> out;
    if (meta == nullptr) {
      if (required) {
        Fail("missing GGUF array " + std::string(key));
      }
      return out;
    }
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
      out = *u;
    } else if (const auto* d =
                   std::get_if<std::vector<double>>(&meta->value)) {
      for (double v : *d) {
        if (!std::isfinite(v) || v < 0 || v != std::floor(v) || v > 4e18) {
          Fail("non-integral GGUF float array value " + std::string(key));
          return {};
        }
        out.push_back(static_cast<std::uint64_t>(v));
      }
    } else if (const auto* s =
                   std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      for (std::int64_t v : *s) {
        if (v < 0) {
          Fail("negative GGUF array value " + std::string(key));
          return {};
        }
        out.push_back(static_cast<std::uint64_t>(v));
      }
    } else {
      Fail("GGUF array must contain integers: " + std::string(key));
    }
    return out;
  }

  std::vector<double> F64Array(std::string_view key, bool required = true) {
    const auto* meta = gguf.FindMetadata(key);
    std::vector<double> out;
    if (meta == nullptr) {
      if (required) {
        Fail("missing GGUF array " + std::string(key));
      }
      return out;
    }
    if (const auto* d = std::get_if<std::vector<double>>(&meta->value)) {
      out = *d;
    } else {
      Fail("GGUF array must contain floats: " + std::string(key));
    }
    return out;
  }

  /// Converts a per-layer array to the full layer count. A one-entry array is
  /// broadcast, matching llama.cpp's get_key_or_arr convention.
  std::vector<std::uint64_t> PerLayer(std::string_view key,
                                      std::uint32_t layers,
                                      bool required = true) {
    const auto* meta = gguf.FindMetadata(key);
    if (meta == nullptr) {
      if (required) {
        Fail("missing GGUF array " + std::string(key));
      }
      return {};
    }
    std::vector<std::uint64_t> out;
    if (const auto* u = std::get_if<std::uint64_t>(&meta->value)) {
      out.assign(layers, *u);
    } else if (const auto* i = std::get_if<std::int64_t>(&meta->value)) {
      if (*i < 0) {
        Fail("negative GGUF integer " + std::string(key));
        return {};
      }
      out.assign(layers, static_cast<std::uint64_t>(*i));
    } else {
      out = U64Array(key, required);
      if (out.size() == 1 && layers > 1) {
        out.resize(layers, out[0]);
      }
    }
    return out;
  }
};

bool FitsU32(std::uint64_t value) {
  return value <= std::numeric_limits<std::uint32_t>::max();
}

}  // namespace

int Config::EngramIndex(std::uint32_t layer) const noexcept {
  int index = 0;
  for (std::uint32_t il = 0; il < layer && il < num_layers; ++il) {
    const bool is_engram = !engram_layers.empty() &&
                           il == engram_layers[static_cast<std::size_t>(index)];
    if (is_engram) {
      ++index;
    }
  }
  if (index >= static_cast<int>(engram_layers.size()) ||
      engram_layers[static_cast<std::size_t>(index)] != layer) {
    return -1;
  }
  return index;
}

std::uint64_t Config::EngramTableRows() const noexcept {
  if (!engram_enabled || engram_offsets.empty() ||
      engram_offsets.size() != engram_vocab_sizes.size()) {
    return 0;
  }
  std::uint64_t rows = 0;
  for (std::size_t i = 0; i < engram_offsets.size(); ++i) {
    rows = std::max(rows, engram_offsets[i] + engram_vocab_sizes[i]);
  }
  return rows;
}

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       std::string* error_msg) {
  Reader r{gguf, error_msg};
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    r.Fail("GGUF architecture is not hy_v4_flash");
    return std::nullopt;
  }

  Config c;
  const std::string_view p = "hy_v4_flash.";
  auto key = [&](std::string_view suffix) {
    return std::string(p) + std::string(suffix);
  };

  c.num_layers_all = r.U32(key("block_count"));
  c.nextn_layers = r.U32(key("nextn_predict_layers"), false, 0);
  if (c.num_layers_all < 2 || c.nextn_layers >= c.num_layers_all) {
    r.Fail("nextn_predict_layers must be below block_count");
    return std::nullopt;
  }
  // The compressed-indexer and Engram kernels are written for the released
  // 42+1 layout; keep the runtime honest about what has been tested.
  if (c.nextn_layers > 1) {
    r.Fail("hy_v4_flash runtime supports at most one MTP block");
    return std::nullopt;
  }
  c.num_layers = c.num_layers_all - c.nextn_layers;
  c.hidden_size = r.U32(key("embedding_length"));
  c.vocab_size = r.U32(key("vocab_size"));
  c.context_length = r.U32(key("context_length"));
  c.rms_eps = r.F32(key("attention.layer_norm_rms_epsilon"), 1e-6F, true);
  c.dense_lead = r.U32(key("leading_dense_block_count"), false, 0);

  c.q_lora_rank = r.U32(key("attention.q_lora_rank"));
  c.kv_lora_rank = r.U32(key("attention.kv_lora_rank"));
  c.key_length_mla = r.U32(key("attention.key_length_mla"));
  c.value_length_mla = r.U32(key("attention.value_length_mla"));
  c.rotary_dim = r.U32(key("rope.dimension_count"));
  c.rope_theta = r.F32(key("rope.freq_base"), 10000.0F, true);
  c.rope_theta_swa = r.F32(key("rope.freq_base_swa"), c.rope_theta, true);
  c.sliding_window = r.U32(key("attention.sliding_window"));

  if (c.hidden_size == 0 || c.vocab_size == 0 || c.context_length == 0) {
    r.Fail("hy_v4_flash requires nonzero hidden, vocab and context sizes");
    return std::nullopt;
  }
  if (c.dense_lead > c.num_layers) {
    r.Fail("leading_dense_block_count exceeds the trunk layer count");
    return std::nullopt;
  }
  if (c.q_lora_rank == 0 || c.kv_lora_rank == 0 ||
      c.key_length_mla <= c.rotary_dim || c.rotary_dim == 0 ||
      c.rotary_dim % 2 != 0 || c.value_length_mla == 0) {
    r.Fail("invalid MLA geometry");
    return std::nullopt;
  }
  c.kv_row_width = c.kv_lora_rank + c.rotary_dim;
  if (const auto attention_key = gguf.GetMetadataUint32(key("attention.key_length"));
      attention_key.has_value() && *attention_key != c.kv_row_width) {
    r.Fail("attention.key_length does not equal kv_lora_rank + rope dims");
    return std::nullopt;
  }
  if (const auto attention_value =
          gguf.GetMetadataUint32(key("attention.value_length"));
      attention_value.has_value() && *attention_value != c.kv_lora_rank) {
    r.Fail("attention.value_length does not equal kv_lora_rank");
    return std::nullopt;
  }
  if (c.sliding_window == 0) {
    r.Fail("hy_v4_flash requires a nonzero attention.sliding_window");
    return std::nullopt;
  }

  {
    const auto heads = r.PerLayer(key("attention.head_count"), c.num_layers_all);
    const auto pattern =
        r.PerLayer(key("attention.sliding_window_pattern"), c.num_layers_all);
    if (!r.ok || heads.size() != c.num_layers_all ||
        pattern.size() != c.num_layers_all) {
      r.Fail("attention.head_count and sliding_window_pattern must cover every block");
      return std::nullopt;
    }
    c.heads.resize(c.num_layers_all);
    c.is_swa.resize(c.num_layers_all);
    bool any_swa = false;
    bool any_sparse = false;
    for (std::uint32_t il = 0; il < c.num_layers_all; ++il) {
      if (heads[il] == 0 || !FitsU32(heads[il]) ||
          pattern[il] > 1) {
        r.Fail("invalid per-layer attention geometry");
        return std::nullopt;
      }
      c.heads[il] = static_cast<std::uint32_t>(heads[il]);
      c.is_swa[il] = static_cast<std::uint8_t>(pattern[il]);
      if (il < c.num_layers) {
        (c.is_swa[il] ? any_swa : any_sparse) = true;
      }
    }
    if (!any_swa || !any_sparse) {
      r.Fail("hy_v4_flash expects a hybrid sparse/sliding stack");
      return std::nullopt;
    }
    if (c.IsDraft(c.num_layers) && c.LayerIsSwa(c.num_layers)) {
      r.Fail("the MTP block must be a sparse layer");
      return std::nullopt;
    }
  }

  c.dense_ff = r.U32(key("feed_forward_length"));
  c.num_experts = r.U32(key("expert_count"));
  c.experts_used = r.U32(key("expert_used_count"));
  c.expert_ff = r.U32(key("expert_feed_forward_length"));
  c.expert_shared = r.U32(key("expert_shared_count"), false, 1);
  c.expert_latent = r.U32(key("expert_latent_length"), false, 0);
  c.expert_weights_scale = r.F32(key("expert_weights_scale"), 1.0F);
  c.expert_weights_norm = r.Bool(key("expert_weights_norm"), false);
  c.expert_gating_func = r.U32(key("expert_gating_func"), false, 0);
  if (c.dense_ff == 0 || c.num_experts == 0 || c.experts_used == 0 ||
      c.experts_used > c.num_experts || c.expert_ff == 0 ||
      c.expert_shared == 0 || c.expert_latent == 0) {
    r.Fail("invalid dense or routed expert geometry");
    return std::nullopt;
  }
  {
    const auto clamp = r.F64Array(key("swiglu_clamp_exp"));
    if (!r.ok || clamp.size() != c.num_layers_all) {
      r.Fail("swiglu_clamp_exp must cover every block");
      return std::nullopt;
    }
    for (double value : clamp) {
      if (!std::isfinite(value) || value <= 0.0) {
        r.Fail("swiglu_clamp_exp entries must be positive and finite");
        return std::nullopt;
      }
    }
    c.swiglu_clamp_exp.assign(clamp.begin(), clamp.end());
  }

  c.hc_mult = r.U32(key("hyper_connection.count"));
  c.hc_eps = r.F32(key("hyper_connection.epsilon"), 1e-6F, true);
  c.hc_magnitude = r.F32(key("hyper_connection.magnitude"), 2.0F, true);
  if (c.hc_mult == 0 || c.hc_mult > 16 || c.hc_eps <= 0.0F ||
      c.hc_magnitude <= 0.0F) {
    r.Fail("invalid hyper-connection geometry");
    return std::nullopt;
  }

  c.indexer_top_k = r.U32(key("attention.indexer.top_k"), false, 0);
  if (c.indexer_top_k != 0) {
    c.indexer_heads = r.U32(key("attention.indexer.head_count"));
    c.indexer_head_dim = r.U32(key("attention.indexer.key_length"));
    c.indexer_kpool = r.U32(key("attention.indexer.kpool"));
    c.indexer_select_tail =
        r.Bool(key("attention.indexer.kpool_select_tail"), false);
    const auto types =
        r.PerLayer(key("attention.indexer.types"), c.num_layers, false);
    if (!r.ok || types.size() != c.num_layers || c.indexer_heads == 0 ||
        c.indexer_head_dim == 0 || c.indexer_kpool < 2 ||
        c.indexer_top_k % c.indexer_kpool != 0 ||
        c.indexer_head_dim <= c.rotary_dim) {
      r.Fail("invalid compressed indexer geometry");
      return std::nullopt;
    }
    if (c.indexer_select_tail && c.indexer_top_k / c.indexer_kpool < 2) {
      r.Fail("indexer top_k must reserve a history group and the tail group");
      return std::nullopt;
    }
    c.indexer_full.assign(c.num_layers_all, 1);
    bool any = false;
    for (std::uint32_t il = 0; il < c.num_layers_all; ++il) {
      const bool full = il >= c.num_layers || types[il] != 0;
      c.indexer_full[il] = static_cast<std::uint8_t>(full);
      any = any || full;
      if (full && c.LayerIsSwa(il)) {
        r.Fail("a sliding-window layer cannot own a compressed indexer");
        return std::nullopt;
      }
    }
    c.indexer_enabled = any;
    if (!any) {
      c.indexer_top_k = 0;
    }
  } else {
    c.indexer_full.assign(c.num_layers_all, 0);
  }

  // Engram is optional; the released artifact carries it. Its absence leaves
  // a plain model that the same graph can run.
  {
    const auto layers = r.U64Array(key("ple.layers"), false);
    if (r.ok && !layers.empty()) {
      c.engram_enabled = true;
      c.engram_ngram = r.U32(key("ple.ngram_size"));
      c.engram_heads_per_ngram = r.U32(key("ple.heads_per_ngram"));
      const std::uint32_t per_layer_width =
          r.U32(key("embedding_length_per_layer_input"));
      const auto multipliers = r.U64Array(key("ple.layer_multipliers"));
      const auto offsets = r.U64Array(key("ple.head_offsets"));
      const auto vocab_sizes = r.U64Array(key("ple.head_vocab_sizes"));
      c.engram_pad_token_id = r.U32(key("engram.pad_token_id"));
      const auto token_map = r.U64Array(key("engram.token_map"));
      if (!r.ok) {
        return std::nullopt;
      }
      if (c.engram_ngram < 2 || c.engram_heads_per_ngram == 0 ||
          per_layer_width == 0) {
        r.Fail("invalid Engram n-gram geometry");
        return std::nullopt;
      }
      c.engram_columns =
          (c.engram_ngram - 1) * c.engram_heads_per_ngram;
      // embedding_length_per_layer_input is already the per-head width
      // (96 in the released artifact), not the fused 768-wide n-gram width.
      c.engram_head_dim = per_layer_width;
      if (c.engram_columns == 0 || c.engram_head_dim == 0) {
        r.Fail("invalid Engram head layout");
        return std::nullopt;
      }
      const std::size_t modules = layers.size();
      if (multipliers.size() != modules * c.engram_ngram ||
          offsets.size() != modules * c.engram_columns ||
          vocab_sizes.size() != modules * c.engram_columns) {
        r.Fail("Engram metadata lengths are inconsistent");
        return std::nullopt;
      }
      c.engram_layers.resize(modules);
      for (std::size_t e = 0; e < modules; ++e) {
        if (!FitsU32(layers[e]) || layers[e] >= c.num_layers ||
            (e > 0 && layers[e] <= layers[e - 1])) {
          r.Fail("Engram layer ids must be ascending trunk layers");
          return std::nullopt;
        }
        c.engram_layers[e] = static_cast<std::uint32_t>(layers[e]);
      }
      for (std::size_t col = 0; col < vocab_sizes.size(); ++col) {
        if (vocab_sizes[col] < 2 ||
            offsets[col] + vocab_sizes[col] >
                static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
          r.Fail("Engram bucket range is outside int32 row ids");
          return std::nullopt;
        }
      }
      if (token_map.empty() || c.engram_pad_token_id >= token_map.size()) {
        r.Fail("Engram token map is empty or does not contain the pad id");
        return std::nullopt;
      }
      c.engram_multipliers = multipliers;
      c.engram_offsets = offsets;
      c.engram_vocab_sizes = vocab_sizes;
      c.engram_token_map.resize(token_map.size());
      for (std::size_t i = 0; i < token_map.size(); ++i) {
        if (!FitsU32(token_map[i])) {
          r.Fail("Engram token map entry does not fit uint32");
          return std::nullopt;
        }
        c.engram_token_map[i] = static_cast<std::uint32_t>(token_map[i]);
      }
      if (c.EngramTableRows() == 0) {
        r.Fail("Engram table is empty");
        return std::nullopt;
      }
    }
  }

  if (!r.ok) {
    return std::nullopt;
  }
  return c;
}

}  // namespace gufo::models::hy4_flash
