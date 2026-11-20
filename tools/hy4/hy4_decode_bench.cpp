#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "src/models/hy4_flash/engine.hpp"

int main(int argc, char** argv) {
  std::string model;
  std::uint32_t layers = 2;
  std::uint32_t tokens = 8;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::stoul(argv[++i]);
    else if (a == "--tokens" && i + 1 < argc) tokens = std::stoul(argv[++i]);
  }
  if (model.empty()) return 2;
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 2048, layers, 0, {});
  engine.Load();
  auto state = engine.NewState();
  const std::vector<int> prompt = {17134, 298, 101601, 42861, 4713, 50848, 320};
  engine.Prefill(*state, prompt, true);
  hipStreamSynchronize(nullptr);
  int token = 17134;
  const auto start = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0; i < tokens; ++i) {
    engine.Evaluate(*state, token, false);
    hipStreamSynchronize(nullptr);
    auto lg = engine.LogitsHost();
    std::size_t am = 0;
    for (std::size_t k = 0; k < lg.size(); ++k)
      if (lg[k] > lg[am]) am = k;
    if (i < 6) std::printf("  tok%u argmax %zu\n", i, am);
    token = static_cast<int>(am);
  }
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start).count();
  std::printf("decode %u tokens in %.1f ms (%.2f tok/s)\n", tokens, ms,
              tokens * 1000.0 / ms);
  return 0;
}
