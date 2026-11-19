#include "src/models/hy4_flash/weights.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace hy4 = gufo::models::hy4_flash;
namespace core = gufo::core;

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

using Value = std::variant<std::uint32_t, float, bool, std::string,
                           std::vector<std::uint64_t>, std::vector<double>>;
using Metadata = std::map<std::string, Value>;

struct TensorDef {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type{0};
  std::uint64_t offset{0};
  std::uint64_t bytes{0};
};

hy4::Config ExpectedConfig() {
  hy4::Config c;
  c.num_layers = 4;
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 64;
  c.vocab_size = 128;
  c.context_length = 4096;
  c.dense_lead = 1;
  c.q_lora_rank = 8;
  c.kv_lora_rank = 8;
  c.key_length_mla = 16;
  c.value_length_mla = 16;
  c.rotary_dim = 8;
  c.kv_row_width = 16;
  c.rope_theta = 1e7F;
  c.rope_theta_swa = 1e4F;
  c.sliding_window = 8;
  c.is_swa = {0, 0, 1, 1, 0};
  c.heads = {2, 2, 4, 4, 2};
  c.dense_ff = 128;
  c.num_experts = 4;
  c.experts_used = 2;
  c.expert_ff = 8;
  c.expert_shared = 1;
  c.expert_latent = 8;
  c.hc_mult = 4;
  c.indexer_enabled = true;
  c.indexer_top_k = 8;
  c.indexer_heads = 2;
  c.indexer_head_dim = 16;
  c.indexer_kpool = 2;
  c.indexer_select_tail = true;
  c.indexer_full = {1, 1, 0, 0, 1};
  c.engram_enabled = true;
  c.engram_ngram = 3;
  c.engram_heads_per_ngram = 2;
  c.engram_head_dim = 2;
  c.engram_columns = 4;
  c.engram_layers = {1, 3};
  c.engram_offsets = {0, 10, 20, 30, 40, 50, 60, 70};
  c.engram_vocab_sizes = {10, 10, 10, 10, 10, 10, 10, 10};
  c.engram_pad_token_id = 0;
  c.engram_token_map.resize(128);
  for (std::size_t i = 0; i < c.engram_token_map.size(); ++i) {
    c.engram_token_map[i] = static_cast<std::uint32_t>(i);
  }
  return c;
}

Metadata ValidMetadata() {
  Metadata fields{{"general.architecture", std::string{"hy_v4_flash"}}};
  const auto add = [&](const char* key, auto value) {
    fields.emplace(key, Value{std::move(value)});
  };
  add("hy_v4_flash.block_count", std::uint32_t{5});
  add("hy_v4_flash.nextn_predict_layers", std::uint32_t{1});
  add("hy_v4_flash.embedding_length", std::uint32_t{64});
  add("hy_v4_flash.vocab_size", std::uint32_t{128});
  add("hy_v4_flash.context_length", std::uint32_t{4096});
  add("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5F);
  add("hy_v4_flash.leading_dense_block_count", std::uint32_t{1});
  add("hy_v4_flash.attention.q_lora_rank", std::uint32_t{8});
  add("hy_v4_flash.attention.kv_lora_rank", std::uint32_t{8});
  add("hy_v4_flash.attention.key_length_mla", std::uint32_t{16});
  add("hy_v4_flash.attention.value_length_mla", std::uint32_t{16});
  add("hy_v4_flash.attention.key_length", std::uint32_t{16});
  add("hy_v4_flash.attention.value_length", std::uint32_t{8});
  add("hy_v4_flash.rope.dimension_count", std::uint32_t{8});
  add("hy_v4_flash.rope.freq_base", 1e7F);
  add("hy_v4_flash.rope.freq_base_swa", 1e4F);
  add("hy_v4_flash.attention.sliding_window", std::uint32_t{8});
  add("hy_v4_flash.attention.head_count",
      std::vector<std::uint64_t>{2, 2, 4, 4, 2});
  add("hy_v4_flash.attention.sliding_window_pattern",
      std::vector<std::uint64_t>{0, 0, 1, 1, 0});
  add("hy_v4_flash.feed_forward_length", std::uint32_t{128});
  add("hy_v4_flash.expert_count", std::uint32_t{4});
  add("hy_v4_flash.expert_used_count", std::uint32_t{2});
  add("hy_v4_flash.expert_feed_forward_length", std::uint32_t{8});
  add("hy_v4_flash.expert_shared_count", std::uint32_t{1});
  add("hy_v4_flash.expert_latent_length", std::uint32_t{8});
  add("hy_v4_flash.expert_weights_scale", 3.998F);
  add("hy_v4_flash.expert_weights_norm", true);
  add("hy_v4_flash.expert_gating_func", std::uint32_t{2});
  add("hy_v4_flash.swiglu_clamp_exp",
      std::vector<double>{10.0, 10.0, 10.0, 10.0, 10.0});
  add("hy_v4_flash.hyper_connection.count", std::uint32_t{4});
  add("hy_v4_flash.hyper_connection.epsilon", 1e-6F);
  add("hy_v4_flash.hyper_connection.magnitude", 2.0F);
  add("hy_v4_flash.attention.indexer.head_count", std::uint32_t{2});
  add("hy_v4_flash.attention.indexer.key_length", std::uint32_t{16});
  add("hy_v4_flash.attention.indexer.top_k", std::uint32_t{8});
  add("hy_v4_flash.attention.indexer.kpool", std::uint32_t{2});
  add("hy_v4_flash.attention.indexer.kpool_select_tail", true);
  add("hy_v4_flash.attention.indexer.types",
      std::vector<std::uint64_t>{1, 1, 0, 0});
  add("hy_v4_flash.ple.layers", std::vector<std::uint64_t>{1, 3});
  add("hy_v4_flash.ple.ngram_size", std::uint32_t{3});
  add("hy_v4_flash.ple.heads_per_ngram", std::uint32_t{2});
  add("hy_v4_flash.embedding_length_per_layer_input", std::uint32_t{2});
  add("hy_v4_flash.ple.layer_multipliers",
      std::vector<std::uint64_t>{11, 13, 17, 19, 23, 29});
  add("hy_v4_flash.ple.head_offsets",
      std::vector<std::uint64_t>{0, 10, 20, 30, 40, 50, 60, 70});
  add("hy_v4_flash.ple.head_vocab_sizes",
      std::vector<std::uint64_t>{10, 10, 10, 10, 10, 10, 10, 10});
  add("hy_v4_flash.engram.pad_token_id", std::uint32_t{0});
  std::vector<std::uint64_t> token_map(128);
  for (std::size_t i = 0; i < token_map.size(); ++i) {
    token_map[i] = i;
  }
  add("hy_v4_flash.engram.token_map", std::move(token_map));
  return fields;
}

std::uint64_t Product(const std::vector<std::uint64_t>& dims) {
  std::uint64_t n = 1;
  for (auto d : dims) {
    n *= d;
  }
  return n;
}

void AddTensor(std::vector<TensorDef>* tensors, std::string name,
               std::vector<std::uint64_t> dims, std::uint32_t type) {
  const std::uint64_t element_bytes = type == 43 ? 1 : 4;
  const std::uint64_t bytes = Product(dims) * element_bytes;
  tensors->push_back(TensorDef{std::move(name), std::move(dims), type, 0,
                               bytes});
}

std::vector<std::uint8_t> BuildGguf(const Metadata& fields,
                                    std::vector<TensorDef> tensors) {
  std::vector<std::uint8_t> bytes;
  const auto pod = [&]<class T>(T value) {
    const auto begin = bytes.size();
    bytes.resize(begin + sizeof(value));
    std::memcpy(bytes.data() + begin, &value, sizeof(value));
  };
  const auto text = [&](const std::string& value) {
    pod(std::uint64_t{value.size()});
    bytes.insert(bytes.end(), value.begin(), value.end());
  };
  pod(std::uint32_t{0x46554747});
  pod(std::uint32_t{3});
  pod(std::uint64_t{tensors.size()});
  pod(std::uint64_t{fields.size()});
  for (const auto& [key, value] : fields) {
    text(key);
    std::visit(
        [&](const auto& item) {
          using T = std::decay_t<decltype(item)>;
          if constexpr (std::is_same_v<T, std::uint32_t>) {
            pod(std::uint32_t{4});
            pod(item);
          } else if constexpr (std::is_same_v<T, float>) {
            pod(std::uint32_t{6});
            pod(item);
          } else if constexpr (std::is_same_v<T, bool>) {
            pod(std::uint32_t{7});
            pod(static_cast<std::uint8_t>(item ? 1 : 0));
          } else if constexpr (std::is_same_v<T, std::string>) {
            pod(std::uint32_t{8});
            text(item);
          } else if constexpr (std::is_same_v<T,
                                              std::vector<std::uint64_t>>) {
            pod(std::uint32_t{9});
            pod(std::uint32_t{10});
            pod(std::uint64_t{item.size()});
            for (const auto entry : item) {
              pod(entry);
            }
          } else {
            pod(std::uint32_t{9});
            pod(std::uint32_t{12});
            pod(std::uint64_t{item.size()});
            for (const auto entry : item) {
              pod(entry);
            }
          }
        },
        value);
  }
  std::uint64_t offset = 0;
  for (auto& t : tensors) {
    t.offset = (offset + 31) / 32 * 32;
    offset = t.offset + t.bytes;
  }
  for (const auto& t : tensors) {
    text(t.name);
    pod(std::uint32_t{static_cast<std::uint32_t>(t.dims.size())});
    for (auto d : t.dims) {
      pod(d);
    }
    pod(t.type);
    pod(t.offset);
  }
  bytes.resize((bytes.size() + 31) / 32 * 32);
  const std::size_t data_start = bytes.size();
  bytes.resize(data_start + offset, 0);
  for (const auto& t : tensors) {
    // Nonzero payload so a wrong binding is visible.
    for (std::uint64_t i = 0; i < t.bytes; ++i) {
      bytes[data_start + t.offset + i] = static_cast<std::uint8_t>(i % 251);
    }
  }
  return bytes;
}

std::vector<TensorDef> TensorList(const hy4::Config& c) {
  std::vector<TensorDef> t;
  const std::uint64_t hidden = c.hidden_size;
  AddTensor(&t, "token_embd.weight", {hidden, c.vocab_size}, 0);
  AddTensor(&t, "output.weight", {hidden, c.vocab_size}, 0);
  AddTensor(&t, "output_norm.weight", {hidden}, 0);
  AddTensor(&t, "output_hc_base.weight", {c.hc_mult}, 0);
  AddTensor(&t, "output_hc_fn.weight", {c.hc_mult * hidden, c.hc_mult}, 0);
  AddTensor(&t, "output_hc_scale.weight", {1}, 0);
  AddTensor(&t, "per_layer_token_embd.weight",
            {c.engram_head_dim, c.EngramTableRows()}, 43);
  for (std::uint32_t il = 0; il < c.num_layers_all; ++il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const std::uint64_t heads = c.Heads(il);
    const std::uint64_t q_dim = heads * c.key_length_mla;
    const std::uint64_t v_dim = heads * c.value_length_mla;
    AddTensor(&t, p + "attn_norm.weight", {hidden}, 0);
    AddTensor(&t, p + "attn_sinks.weight", {heads}, 0);
    AddTensor(&t, p + "attn_q_a.weight", {hidden, c.q_lora_rank}, 0);
    AddTensor(&t, p + "attn_q_a_norm.weight", {c.q_lora_rank}, 0);
    AddTensor(&t, p + "attn_q_b.weight", {c.q_lora_rank, q_dim}, 0);
    AddTensor(&t, p + "attn_kv_a_mqa.weight", {hidden, c.kv_row_width}, 0);
    AddTensor(&t, p + "attn_kv_a_norm.weight", {c.kv_lora_rank}, 0);
    AddTensor(&t, p + "attn_k_b.weight",
              {c.NopeDim(), c.kv_lora_rank, heads}, 0);
    AddTensor(&t, p + "attn_v_b.weight",
              {c.kv_lora_rank, c.value_length_mla, heads}, 0);
    AddTensor(&t, p + "attn_output.weight", {v_dim, hidden}, 0);
    AddTensor(&t, p + "attn_gate.weight", {hidden, v_dim}, 0);
    AddTensor(&t, p + "post_attention_norm.weight", {hidden}, 0);
    if (c.LayerOwnsIndexer(il)) {
      AddTensor(&t, p + "indexer.attn_k.weight",
                {hidden, c.indexer_head_dim}, 0);
      AddTensor(&t, p + "indexer.k_norm.weight", {c.indexer_head_dim}, 0);
      AddTensor(&t, p + "indexer_compressor_value.weight",
                {c.indexer_head_dim, c.indexer_head_dim}, 0);
      AddTensor(&t, p + "indexer_compressor_gate.weight",
                {c.indexer_head_dim, c.indexer_head_dim}, 0);
      AddTensor(&t, p + "indexer_compressor_ape.weight",
                {c.indexer_head_dim, c.indexer_kpool}, 0);
      AddTensor(&t, p + "indexer_compressor_norm.weight",
                {c.indexer_head_dim}, 0);
      AddTensor(&t, p + "indexer.attn_q_b.weight",
                {c.q_lora_rank, c.indexer_head_dim * c.indexer_heads}, 0);
      AddTensor(&t, p + "indexer.proj.weight", {hidden, c.indexer_heads}, 0);
    }
    AddTensor(&t, p + "ffn_norm.weight", {hidden}, 0);
    AddTensor(&t, p + "post_ffw_norm.weight", {hidden}, 0);
    const bool dense = !c.IsDraft(il) && il < c.dense_lead;
    if (dense) {
      AddTensor(&t, p + "ffn_gate.weight", {hidden, c.dense_ff}, 0);
      AddTensor(&t, p + "ffn_up.weight", {hidden, c.dense_ff}, 0);
      AddTensor(&t, p + "ffn_down.weight", {c.dense_ff, hidden}, 0);
    } else {
      AddTensor(&t, p + "ffn_gate_inp.weight", {hidden, c.num_experts}, 0);
      AddTensor(&t, p + "exp_probs_b.bias", {c.num_experts}, 0);
      AddTensor(&t, p + "ffn_routed_down.weight", {hidden, c.expert_latent}, 0);
      AddTensor(&t, p + "ffn_routed_up.weight", {c.expert_latent, hidden}, 0);
      AddTensor(&t, p + "ffn_gate_exps.weight",
                {c.expert_latent, c.expert_ff, c.num_experts}, 0);
      AddTensor(&t, p + "ffn_up_exps.weight",
                {c.expert_latent, c.expert_ff, c.num_experts}, 0);
      AddTensor(&t, p + "ffn_down_exps.weight",
                {c.expert_ff, c.expert_latent, c.num_experts}, 0);
      const std::uint64_t shared_ff = c.expert_ff * c.expert_shared;
      AddTensor(&t, p + "ffn_gate_shexp.weight", {hidden, shared_ff}, 0);
      AddTensor(&t, p + "ffn_up_shexp.weight", {hidden, shared_ff}, 0);
      AddTensor(&t, p + "ffn_down_shexp.weight", {shared_ff, hidden}, 0);
    }
    if (c.EngramIndex(il) >= 0) {
      AddTensor(&t, p + "engram_kv.weight",
                {c.engram_columns * c.engram_head_dim,
                 hidden * (c.hc_mult + 1)},
                0);
      AddTensor(&t, p + "engram_kv_b.weight", {hidden, c.hc_mult + 1}, 0);
      AddTensor(&t, p + "engram_gate.weight", {hidden, c.hc_mult}, 0);
      AddTensor(&t, p + "engram_lookup_norm.weight",
                {c.engram_head_dim, c.engram_columns}, 0);
      AddTensor(&t, p + "engram_pre_gamma.weight", {hidden}, 0);
      AddTensor(&t, p + "engram_hc_scale.weight", {hidden, c.hc_mult}, 0);
    }
    if (!c.IsDraft(il)) {
      AddTensor(&t, p + "hc_attn_fn.weight",
                {c.hc_mult * hidden, 2 * c.hc_mult}, 0);
      AddTensor(&t, p + "hc_attn_base.weight", {2 * c.hc_mult}, 0);
      AddTensor(&t, p + "hc_attn_scale.weight", {2}, 0);
      AddTensor(&t, p + "hc_ffn_fn.weight",
                {c.hc_mult * hidden, 2 * c.hc_mult}, 0);
      AddTensor(&t, p + "hc_ffn_base.weight", {2 * c.hc_mult}, 0);
      AddTensor(&t, p + "hc_ffn_scale.weight", {2}, 0);
    } else {
      AddTensor(&t, p + "nextn.eh_proj.weight", {2 * hidden, hidden}, 0);
      AddTensor(&t, p + "nextn.enorm.weight", {hidden}, 0);
      AddTensor(&t, p + "nextn.hnorm.weight", {hidden}, 0);
      AddTensor(&t, p + "nextn.shared_head_norm.weight", {hidden}, 0);
    }
  }
  return t;
}

void TestBind() {
  const hy4::Config expected = ExpectedConfig();
  auto bytes = BuildGguf(ValidMetadata(), TensorList(expected));
  std::string error;
  auto reader = core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  Require(reader != nullptr, ("GGUF open failed: " + error).c_str());
  auto weights = hy4::ModelWeights::Bind(*reader, &error);
  Require(weights.has_value(), ("bind failed: " + error).c_str());
  Require(weights->layers.size() == 5, "bound layer count wrong");
  Require(weights->per_layer_token_embd.rows == 80 &&
              weights->per_layer_token_embd.cols == 2 &&
              weights->per_layer_token_embd.type ==
                  core::GgmlType::kF8_E4M3,
          "Engram table binding wrong");
  Require(weights->layers[0].dense_ffn, "layer 0 should be dense");
  Require(!weights->layers[1].dense_ffn && weights->layers[1].engram_index == 0,
          "layer 1 should be routed with Engram");
  Require(weights->layers[2].is_swa && !weights->layers[2].owns_indexer,
          "layer 2 should be sliding without indexer");
  Require(weights->layers[4].is_draft && weights->layers[4].owns_indexer &&
              !weights->layers[4].nextn_eh_proj.empty(),
          "draft block binding wrong");
  Require(weights->layers[1].ffn_gate_exps.cols == 8 &&
              weights->layers[1].ffn_gate_exps.rows == 8 &&
              weights->layers[1].ffn_gate_exps.experts == 4,
          "expert tensor shape wrong");
}

}  // namespace

int main() {
  TestBind();
  return 0;
}
