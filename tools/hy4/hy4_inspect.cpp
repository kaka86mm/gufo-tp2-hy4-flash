#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/weights.hpp"

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;

namespace {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

void PrintBytes(const char* label, std::uint64_t bytes) {
  std::cout << label << "=" << static_cast<double>(bytes) / kGiB << " GiB\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::uint32_t rank = 0;
  std::uint32_t world_size = 2;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) {
      model_path = argv[++i];
    } else if (arg == "--rank" && i + 1 < argc) {
      rank = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else if (arg == "--world" && i + 1 < argc) {
      world_size = static_cast<std::uint32_t>(std::stoul(argv[++i]));
    } else {
      std::cerr << "usage: hy4_inspect --model <gguf> [--rank N --world N]\n";
      return 2;
    }
  }
  if (model_path.empty()) {
    std::cerr << "usage: hy4_inspect --model <gguf> [--rank N --world N]\n";
    return 2;
  }

  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(model_path, &error);
  if (reader == nullptr) {
    std::cerr << "open: " << error << "\n";
    return 1;
  }
  auto config = hy4::Config::FromGguf(*reader, &error);
  if (!config.has_value()) {
    std::cerr << "config: " << error << "\n";
    return 1;
  }
  std::cout << "architecture=hy_v4_flash layers=" << config->num_layers << "+"
            << config->nextn_layers << " hidden=" << config->hidden_size
            << " vocab=" << config->vocab_size
            << " context=" << config->context_length
            << " experts=" << config->num_experts << "/"
            << config->experts_used << " expert_ff=" << config->expert_ff
            << " latent=" << config->expert_latent << "\n";
  std::cout << "engram_layers=";
  for (std::size_t i = 0; i < config->engram_layers.size(); ++i) {
    std::cout << (i == 0 ? "" : ",") << config->engram_layers[i];
  }
  std::cout << " table_rows=" << config->EngramTableRows()
            << " head_dim=" << config->engram_head_dim
            << " columns=" << config->engram_columns << "\n";
  std::cout << "indexer=" << (config->indexer_enabled ? "on" : "off")
            << " top_k=" << config->indexer_top_k
            << " heads=" << config->indexer_heads
            << " kpool=" << config->indexer_kpool << "\n";

  auto weights = hy4::ModelWeights::Bind(*reader, &error);
  if (!weights.has_value()) {
    std::cerr << "bind: " << error << "\n";
    return 1;
  }
  auto plan = tp::TpPlan::Create(*config, rank, world_size, &error);
  if (!plan.has_value()) {
    std::cerr << "tp: " << error << "\n";
    return 1;
  }
  auto residency = tp::PlanResidency(*weights, *plan, &error);
  if (!residency.has_value()) {
    std::cerr << "residency: " << error << "\n";
    return 1;
  }
  std::cout << "tp_rank=" << rank << "/" << world_size
            << " expert_ff=[" << plan->experts.ff_begin << ","
            << plan->experts.ff_begin + plan->experts.ff_count << ")"
            << " engram_rows=[" << plan->engram.row_begin << ","
            << plan->engram.row_begin + plan->engram.row_count << ")\n";
  PrintBytes("full", residency->full_bytes);
  PrintBytes("replicated", residency->replicated_bytes);
  PrintBytes("expert_full", residency->expert_full_bytes);
  PrintBytes("expert_local", residency->expert_local_bytes);
  PrintBytes("engram_full", residency->engram_full_bytes);
  PrintBytes("engram_local", residency->engram_local_bytes);
  PrintBytes("rank_local", residency->local_bytes);
  return 0;
}
