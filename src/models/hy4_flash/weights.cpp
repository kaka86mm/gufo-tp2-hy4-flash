#include "src/models/hy4_flash/weights.hpp"

#include <algorithm>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>

namespace gufo::models::hy4_flash {
namespace {

using core::GgmlType;

struct Format {
  std::uint32_t block;
  std::uint32_t bytes;
};

[[nodiscard]] Format FormatOf(GgmlType type) noexcept {
  switch (type) {
    case GgmlType::kF32:
      return {1, 4};
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return {1, 2};
    case GgmlType::kF8_E4M3:
      return {1, 1};
    case GgmlType::kQ8_0:
      return {32, 34};
    case GgmlType::kQ5_1:
      return {32, 24};
    case GgmlType::kQ2_K:
      return {256, 84};
    case GgmlType::kQ3_K:
      return {256, 110};
    case GgmlType::kQ4_K:
      return {256, 144};
    case GgmlType::kQ5_K:
      return {256, 176};
    case GgmlType::kQ6_K:
      return {256, 210};
    case GgmlType::kIQ2_XXS:
      return {256, 66};
    default:
      return {0, 0};
  }
}

struct Binder {
  const core::GgufReader& reader;
  std::string* error{nullptr};
  bool ok{true};
  // Per shard, the lowest tensor offset bound so far.
  std::vector<std::uint64_t> data_start;

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  /// Binds a tensor with the exact shape and one of the accepted formats.
  TensorRef Get(const std::string& name, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts, std::initializer_list<GgmlType> types,
                bool required = true) {
    TensorRef t;
    const auto* info = reader.FindTensor(name);
    if (info == nullptr) {
      if (required) {
        Fail("missing tensor " + name);
      }
      return t;
    }
    const auto& d = info->dimensions;
    const std::uint64_t got_cols = d.size() > 0 ? d[0] : 1;
    const std::uint64_t got_rows = d.size() > 1 ? d[1] : 1;
    const std::uint64_t got_experts = d.size() > 2 ? d[2] : 1;
    if (got_cols != cols || got_rows != rows || got_experts != experts ||
        d.size() > 3) {
      Fail("tensor " + name + " has shape [" + std::to_string(got_cols) + ", " +
           std::to_string(got_rows) + ", " + std::to_string(got_experts) +
           "], expected [" + std::to_string(cols) + ", " +
           std::to_string(rows) + ", " + std::to_string(experts) + "]");
      return t;
    }
    bool type_ok = false;
    for (auto type : types) {
      type_ok = type_ok || info->type == type;
    }
    const Format format = FormatOf(info->type);
    if (!type_ok || format.block == 0 ||
        (format.block != 1 && cols % format.block != 0)) {
      Fail("tensor " + name + " has unsupported format " +
           std::string(core::ToString(info->type)));
      return t;
    }
    t.data = info->data;
    t.type = info->type;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.name = info->name;

    const auto regions = reader.GetMappedRegions();
    const auto address = reinterpret_cast<std::uintptr_t>(info->data);
    bool inside = false;
    for (std::uint32_t i = 0; i < regions.size(); ++i) {
      const auto base = reinterpret_cast<std::uintptr_t>(regions[i].data);
      if (address >= base && address < base + regions[i].size) {
        t.shard = i;
        t.file_offset = address - base;
        if (data_start.size() <= i)
          data_start.resize(i + 1, std::numeric_limits<std::uint64_t>::max());
        data_start[i] = std::min(data_start[i], t.file_offset);
        inside = t.SizeBytes() <= regions[i].size - t.file_offset;
        break;
      }
    }
    if (!inside) {
      Fail("tensor " + name + " is truncated");
      return TensorRef{};
    }
    return t;
  }
};

}  // namespace

std::size_t TensorRef::RowBytes() const noexcept {
  const Format f = FormatOf(type);
  if (f.block == 0 || (f.block != 1 && cols % f.block != 0)) {
    return 0;
  }
  return static_cast<std::size_t>(cols / f.block) * f.bytes;
}

std::optional<ModelWeights> ModelWeights::Bind(const core::GgufReader& reader,
                                               std::string* error_msg) {
  auto config = Config::FromGguf(reader, error_msg);
  if (!config.has_value()) {
    return std::nullopt;
  }
  Binder b{reader, error_msg};
  ModelWeights w;
  w.config = *config;
  const Config& c = w.config;

  const auto dense = {GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kQ5_K,
                      GgmlType::kQ4_K, GgmlType::kQ3_K, GgmlType::kBF16,
                      GgmlType::kF16, GgmlType::kF32};
  const auto experts = {GgmlType::kQ2_K, GgmlType::kQ3_K, GgmlType::kQ4_K,
                        GgmlType::kQ5_K, GgmlType::kQ6_K, GgmlType::kQ8_0,
                        GgmlType::kIQ2_XXS, GgmlType::kBF16, GgmlType::kF16,
                        GgmlType::kF32};
  const auto f32 = {GgmlType::kF32};
  const auto hc = {GgmlType::kF32, GgmlType::kF16};

  w.token_embd = b.Get("token_embd.weight", c.hidden_size, c.vocab_size, 1,
                       dense);
  w.output = b.Get("output.weight", c.hidden_size, c.vocab_size, 1, dense);
  w.output_norm = b.Get("output_norm.weight", c.hidden_size, 1, 1, f32);
  w.output_hc_base = b.Get("output_hc_base.weight", c.hc_mult, 1, 1, f32);
  w.output_hc_fn =
      b.Get("output_hc_fn.weight", c.hc_mult * c.hidden_size, c.hc_mult, 1,
            hc);
  w.output_hc_scale = b.Get("output_hc_scale.weight", 1, 1, 1, f32);
  if (c.engram_enabled) {
    w.per_layer_token_embd = b.Get("per_layer_token_embd.weight",
                                   c.engram_head_dim, c.EngramTableRows(), 1,
                                   {GgmlType::kF8_E4M3});
  }

  w.layers.resize(c.num_layers_all);
  const std::uint64_t hidden = c.hidden_size;
  const std::uint64_t nope = c.NopeDim();
  const std::uint64_t kv_lora = c.kv_lora_rank;

  for (std::uint32_t il = 0; il < c.num_layers_all; ++il) {
    LayerWeights& l = w.layers[il];
    l.is_draft = c.IsDraft(il);
    l.is_swa = c.LayerIsSwa(il);
    l.num_heads = c.Heads(il);
    l.owns_indexer = c.LayerOwnsIndexer(il);
    l.engram_index = c.EngramIndex(il);
    l.dense_ffn = !l.is_draft && il < c.dense_lead;

    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t heads = l.num_heads;
    const std::uint64_t q_dim = heads * c.key_length_mla;
    const std::uint64_t v_dim = heads * c.value_length_mla;

    l.attn_norm = b.Get(p + "attn_norm.weight", hidden, 1, 1, f32);
    l.attn_sinks = b.Get(p + "attn_sinks.weight", heads, 1, 1, f32);
    l.wq_a = b.Get(p + "attn_q_a.weight", hidden, c.q_lora_rank, 1, dense);
    l.q_a_norm =
        b.Get(p + "attn_q_a_norm.weight", c.q_lora_rank, 1, 1, f32);
    l.wq_b = b.Get(p + "attn_q_b.weight", c.q_lora_rank, q_dim, 1, dense);
    l.wkv_a_mqa = b.Get(p + "attn_kv_a_mqa.weight", hidden, c.kv_row_width, 1,
                        dense);
    l.kv_a_norm = b.Get(p + "attn_kv_a_norm.weight", kv_lora, 1, 1, f32);
    l.wk_b = b.Get(p + "attn_k_b.weight", nope, kv_lora, heads, dense);
    l.wv_b =
        b.Get(p + "attn_v_b.weight", kv_lora, c.value_length_mla, heads, dense);
    l.wo = b.Get(p + "attn_output.weight", v_dim, hidden, 1, dense);
    l.attn_gate = b.Get(p + "attn_gate.weight", hidden, v_dim, 1, dense);
    l.attn_post_norm =
        b.Get(p + "post_attention_norm.weight", hidden, 1, 1, f32);

    if (l.owns_indexer) {
      l.indexer_attn_k =
          b.Get(p + "indexer.attn_k.weight", hidden, c.indexer_head_dim, 1,
                dense);
      l.indexer_k_norm = b.Get(p + "indexer.k_norm.weight",
                               c.indexer_head_dim, 1, 1, f32);
      l.indexer_kpool_value =
          b.Get(p + "indexer_compressor_value.weight", c.indexer_head_dim,
                c.indexer_head_dim, 1, dense);
      l.indexer_kpool_gate =
          b.Get(p + "indexer_compressor_gate.weight", c.indexer_head_dim,
                c.indexer_head_dim, 1, dense);
      l.indexer_kpool_ape =
          b.Get(p + "indexer_compressor_ape.weight", c.indexer_head_dim,
                c.indexer_kpool, 1, f32);
      l.indexer_kpool_norm =
          b.Get(p + "indexer_compressor_norm.weight", c.indexer_head_dim, 1, 1,
                f32);
      l.indexer_attn_q_b = b.Get(
          p + "indexer.attn_q_b.weight", c.q_lora_rank,
          static_cast<std::uint64_t>(c.indexer_head_dim) * c.indexer_heads, 1,
          dense);
      l.indexer_proj = b.Get(p + "indexer.proj.weight", hidden,
                             c.indexer_heads, 1, dense);
    }

    l.ffn_norm = b.Get(p + "ffn_norm.weight", hidden, 1, 1, f32);
    l.ffn_post_norm = b.Get(p + "post_ffw_norm.weight", hidden, 1, 1, f32);

    if (l.dense_ffn) {
      l.ffn_gate = b.Get(p + "ffn_gate.weight", hidden, c.dense_ff, 1, dense);
      l.ffn_up = b.Get(p + "ffn_up.weight", hidden, c.dense_ff, 1, dense);
      l.ffn_down = b.Get(p + "ffn_down.weight", c.dense_ff, hidden, 1, dense);
    } else {
      l.router =
          b.Get(p + "ffn_gate_inp.weight", hidden, c.num_experts, 1, f32);
      l.router_bias = b.Get(p + "exp_probs_b.bias", c.num_experts, 1, 1, f32,
                            /*required=*/false);
      l.routed_down =
          b.Get(p + "ffn_routed_down.weight", hidden, c.expert_latent, 1,
                dense);
      l.routed_up =
          b.Get(p + "ffn_routed_up.weight", c.expert_latent, hidden, 1, dense);
      l.ffn_gate_exps =
          b.Get(p + "ffn_gate_exps.weight", c.expert_latent, c.expert_ff,
                c.num_experts, experts);
      l.ffn_up_exps =
          b.Get(p + "ffn_up_exps.weight", c.expert_latent, c.expert_ff,
                c.num_experts, experts);
      l.ffn_down_exps =
          b.Get(p + "ffn_down_exps.weight", c.expert_ff, c.expert_latent,
                c.num_experts, experts);
      const std::uint64_t shared_ff =
          static_cast<std::uint64_t>(c.expert_ff) * c.expert_shared;
      l.ffn_gate_shexp =
          b.Get(p + "ffn_gate_shexp.weight", hidden, shared_ff, 1, dense);
      l.ffn_up_shexp =
          b.Get(p + "ffn_up_shexp.weight", hidden, shared_ff, 1, dense);
      l.ffn_down_shexp =
          b.Get(p + "ffn_down_shexp.weight", shared_ff, hidden, 1, dense);
    }

    if (l.engram_index >= 0) {
      const std::uint64_t columns =
          static_cast<std::uint64_t>(c.engram_columns) * c.engram_head_dim;
      l.engram_kv = b.Get(p + "engram_kv.weight", columns,
                          hidden * (c.hc_mult + 1), 1, dense);
      l.engram_kv_b =
          b.Get(p + "engram_kv_b.weight", hidden, c.hc_mult + 1, 1, f32);
      l.engram_gate =
          b.Get(p + "engram_gate.weight", hidden, c.hc_mult, 1, f32);
      l.engram_lookup_norm =
          b.Get(p + "engram_lookup_norm.weight", c.engram_head_dim,
                c.engram_columns, 1, f32);
      l.engram_pre_gamma =
          b.Get(p + "engram_pre_gamma.weight", hidden, 1, 1, f32);
      l.engram_hc_scale =
          b.Get(p + "engram_hc_scale.weight", hidden, c.hc_mult, 1, f32);
    }

    if (!l.is_draft) {
      l.hc_attn_fn = b.Get(p + "hc_attn_fn.weight",
                           c.hc_mult * hidden, 2 * c.hc_mult, 1, hc);
      l.hc_attn_base =
          b.Get(p + "hc_attn_base.weight", 2 * c.hc_mult, 1, 1, f32);
      l.hc_attn_scale =
          b.Get(p + "hc_attn_scale.weight", 2, 1, 1, f32);
      l.hc_ffn_fn = b.Get(p + "hc_ffn_fn.weight", c.hc_mult * hidden,
                          2 * c.hc_mult, 1, hc);
      l.hc_ffn_base =
          b.Get(p + "hc_ffn_base.weight", 2 * c.hc_mult, 1, 1, f32);
      l.hc_ffn_scale = b.Get(p + "hc_ffn_scale.weight", 2, 1, 1, f32);
    } else {
      l.nextn_eh_proj =
          b.Get(p + "nextn.eh_proj.weight", 2 * hidden, hidden, 1, dense);
      l.nextn_enorm =
          b.Get(p + "nextn.enorm.weight", hidden, 1, 1, f32);
      l.nextn_hnorm =
          b.Get(p + "nextn.hnorm.weight", hidden, 1, 1, f32);
      l.nextn_shared_head_norm =
          b.Get(p + "nextn.shared_head_norm.weight", hidden, 1, 1, f32);
    }
  }

  if (!b.ok) {
    return std::nullopt;
  }
  w.data_start = std::move(b.data_start);
  return w;
}

}  // namespace gufo::models::hy4_flash
