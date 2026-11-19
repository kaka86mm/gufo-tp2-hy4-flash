#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/deepseek_v4_flash/kernels/rocm/resident_api.h"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/weights.hpp"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s model-shard1.gguf\n", argv[0]);
    return 2;
  }
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &error);
  if (!reader) {
    std::fprintf(stderr, "open: %s\n", error.c_str());
    return 1;
  }
  auto weights = gufo::models::hy4_flash::ModelWeights::Bind(*reader, &error);
  if (!weights) {
    std::fprintf(stderr, "bind: %s\n", error.c_str());
    return 1;
  }
  const auto& c = weights->config;
  std::printf("layers=%u hidden=%u vocab=%u engram_rows=%llu\n", c.num_layers,
              c.hidden_size, c.vocab_size,
              static_cast<unsigned long long>(c.EngramTableRows()));
  const auto regions = reader->GetMappedRegions();
  if (regions.empty()) {
    std::fprintf(stderr, "no mapped region\n");
    return 1;
  }
  if (ds4_gpu_init() != 0) {
    std::fprintf(stderr, "ds4_gpu_init failed\n");
    return 1;
  }
  const auto* map = static_cast<const std::uint8_t*>(regions[0].data);
  const std::uint64_t size = regions[0].size;
  if (ds4_gpu_set_model_map_range(map, size, 0, size, size) != 0) {
    std::fprintf(stderr, "set_model_map_range failed\n");
    return 1;
  }
  auto* t = ds4_gpu_tensor_alloc(4096);
  if (!t) {
    std::fprintf(stderr, "tensor_alloc failed\n");
    return 1;
  }
  std::vector<std::uint8_t> in(4096), out(4096, 0);
  for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::uint8_t>(i * 7);
  if (ds4_gpu_tensor_write(t, 0, in.data(), in.size()) != 0 ||
      ds4_gpu_tensor_read(t, 0, out.data(), out.size()) != 0 ||
      std::memcmp(in.data(), out.data(), in.size()) != 0) {
    std::fprintf(stderr, "gpu roundtrip failed\n");
    return 1;
  }
  ds4_gpu_tensor_free(t);
  ds4_gpu_cleanup();
  std::printf("gpu roundtrip ok\n");
  return 0;
}
