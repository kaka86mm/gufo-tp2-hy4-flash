#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/engram_nvme.hpp"
#include "src/models/hy4_flash/weights.hpp"

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;

int main(int argc, char** argv) {
  std::string path;
  std::uint64_t offset = 0;
  std::uint64_t first_row = 0;
  std::uint64_t rows = 0;
  std::uint32_t head_dim = 96;
  std::uint32_t threads = 8;
  std::uint32_t tokens = 4096;
  bool evict = false;
  std::string gguf;
  std::uint32_t rank = 0;
  std::uint32_t world = 2;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> std::string { return argv[++i]; };
    if (arg == "--file") {
      path = next();
    } else if (arg == "--offset") {
      offset = std::stoull(next());
    } else if (arg == "--first-row") {
      first_row = std::stoull(next());
    } else if (arg == "--rows") {
      rows = std::stoull(next());
    } else if (arg == "--head-dim") {
      head_dim = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--threads") {
      threads = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--tokens") {
      tokens = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--evict") {
      evict = true;
    } else if (arg == "--gguf") {
      gguf = next();
    } else if (arg == "--rank") {
      rank = static_cast<std::uint32_t>(std::stoul(next()));
    } else if (arg == "--world") {
      world = static_cast<std::uint32_t>(std::stoul(next()));
    } else {
      std::cerr << "usage: engram_bench --file F --offset B --first-row N "
                   "--rows N --head-dim N --threads N --tokens N\n";
      return 2;
    }
  }
  if (gguf.empty() && (path.empty() || rows == 0)) {
    std::cerr << "usage: engram_bench --file F --offset B --first-row N "
                 "--rows N --head-dim N --threads N --tokens N\n"
                 "       engram_bench --gguf MODEL.gguf --rank N --world N "
                 "--threads N --tokens N\n";
    return 2;
  }
  std::string error;
  std::unique_ptr<hy4::EngramNvmeStore> store;
  if (!gguf.empty()) {
    auto reader = gufo::core::GgufReader::OpenFile(gguf, &error);
    if (reader == nullptr) {
      std::cerr << "gguf: " << error << "\n";
      return 1;
    }
    auto weights = hy4::ModelWeights::Bind(*reader, &error);
    if (!weights.has_value()) {
      std::cerr << "bind: " << error << "\n";
      return 1;
    }
    auto plan = tp::TpPlan::Create(weights->config, rank, world, &error);
    if (!plan.has_value()) {
      std::cerr << "tp: " << error << "\n";
      return 1;
    }
    if (weights->per_layer_token_embd.empty()) {
      std::cerr << "model has no Engram table\n";
      return 1;
    }
    first_row = plan->engram.row_begin;
    rows = plan->engram.row_count;
    head_dim = weights->per_layer_token_embd.cols;
    store = hy4::EngramNvmeStore::OpenFromTensor(
        *reader, weights->per_layer_token_embd, first_row, rows, threads,
        &error);
  } else {
    store = hy4::EngramNvmeStore::Open(path, offset, first_row, rows,
                                       head_dim, threads, &error);
  }
  if (store == nullptr) {
    std::cerr << "open: " << error << "\n";
    return 1;
  }

  std::mt19937_64 rng(12345);
  std::uniform_int_distribution<std::uint64_t> row_dist(0, rows - 1);
  constexpr std::uint32_t kColumns = 16;
  const auto begin = std::chrono::steady_clock::now();
  hy4::EngramGatherStats total;
  std::vector<float> out;
  std::vector<hy4::EngramHash> batch;
  batch.resize(64);
  for (std::uint32_t done = 0; done < tokens;) {
    const std::uint32_t count = std::min<std::uint32_t>(64, tokens - done);
    for (std::uint32_t t = 0; t < count; ++t) {
      batch[t].ids.resize(kColumns);
      batch[t].valid.assign(kColumns, 1.0F);
      for (std::uint32_t c = 0; c < kColumns; ++c) {
        batch[t].ids[c] = static_cast<std::int32_t>(
            first_row + row_dist(rng));
      }
    }
    hy4::EngramGatherStats stats;
    store->GatherBatch(std::span<const hy4::EngramHash>(batch.data(), count),
                       &out, &stats);
    total.requested_rows += stats.requested_rows;
    total.unique_rows += stats.unique_rows;
    total.bytes_read += stats.bytes_read;
    total.read_ops += stats.read_ops;
    if (evict) {
      store->EvictPageCache();
    }
    done += count;
  }
  const auto end = std::chrono::steady_clock::now();
  const double seconds =
      std::chrono::duration_cast<std::chrono::duration<double>>(end - begin)
          .count();
  const double mib = static_cast<double>(total.bytes_read) / (1024.0 * 1024.0);
  std::cout << "tokens=" << tokens << " seconds=" << seconds
            << " tokens_per_sec=" << tokens / seconds
            << " requested_rows=" << total.requested_rows
            << " unique_rows=" << total.unique_rows
            << " reads=" << total.read_ops << " read_MiB=" << mib
            << " read_MiB_per_sec=" << mib / seconds << "\n";
  return 0;
}
