#include "src/models/hy4_flash/config.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace hy4 = gufo::models::hy4_flash;

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

using Value = std::variant<std::uint32_t, float, bool, std::string,
                           std::vector<std::uint64_t>, std::vector<double>>;
using Metadata = std::map<std::string, Value>;

std::optional<hy4::Config> Parse(const Metadata& fields) {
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
  pod(std::uint64_t{0});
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
          } else if constexpr (std::is_same_v<T, std::vector<std::uint64_t>>) {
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
  bytes.resize((bytes.size() + 31) / 32 * 32);
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  assert(reader && error.empty());
  return hy4::Config::FromGguf(*reader, &error);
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

void TestValid() {
  const auto config = Parse(ValidMetadata());
  Require(config.has_value(), "valid metadata rejected");
  Require(config->num_layers == 4 && config->num_layers_all == 5,
          "layer counts wrong");
  Require(config->EngramIndex(1) == 0 && config->EngramIndex(3) == 1 &&
              config->EngramIndex(2) == -1,
          "Engram module mapping wrong");
  Require(config->EngramTableRows() == 80, "Engram row count wrong");
  Require(config->indexer_enabled && config->LayerOwnsIndexer(0) &&
              config->LayerOwnsIndexer(1) &&
              !config->LayerOwnsIndexer(2) &&
              config->LayerOwnsIndexer(4),
          "indexer layer mapping wrong");
  Require(config->QDim(0) == 32 && config->VDim(2) == 64,
          "attention geometry wrong");
  Require(config->NopeDim() == 8, "nope dimension wrong");
}

void TestRejections() {
  {
    auto fields = ValidMetadata();
    fields["general.architecture"] = std::string{"deepseek4"};
    Require(!Parse(fields).has_value(), "wrong architecture accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.attention.sliding_window_pattern"] =
        std::vector<std::uint64_t>{0, 0, 0, 0, 0};
    Require(!Parse(fields).has_value(), "all-sparse stack accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.attention.indexer.top_k"] = std::uint32_t{7};
    Require(!Parse(fields).has_value(), "unaligned indexer top_k accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.ple.layers"] =
        std::vector<std::uint64_t>{3, 1};
    Require(!Parse(fields).has_value(), "unsorted Engram layers accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.ple.layers"] =
        std::vector<std::uint64_t>{1, 4};
    Require(!Parse(fields).has_value(), "draft-layer Engram accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.ple.head_vocab_sizes"] =
        std::vector<std::uint64_t>{10, 10, 10, 10, 10, 10, 10};
    Require(!Parse(fields).has_value(), "short Engram bucket list accepted");
  }
  {
    auto fields = ValidMetadata();
    fields["hy_v4_flash.nextn_predict_layers"] = std::uint32_t{2};
    Require(!Parse(fields).has_value(), "two MTP blocks accepted");
  }
}

}  // namespace

int main() {
  TestValid();
  TestRejections();
  return 0;
}
