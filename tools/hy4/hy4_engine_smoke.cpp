#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/hy4_flash/engine.hpp"

int main(int argc, char** argv) {
  std::string model;
  std::uint32_t layers = 2;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::stoul(argv[++i]);
  }
  if (model.empty()) return 2;
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 64, layers, 0, {});
  engine.Load();
  auto state = engine.NewState();
  const std::vector<int> tokens = {17134, 298, 101601, 42861, 4713, 50848, 320};
  engine.Prefill(*state, tokens, true);
  const auto logits = engine.LogitsHost();
  int best = 0;
  for (std::size_t i = 1; i < logits.size(); ++i)
    if (logits[i] > logits[best]) best = static_cast<int>(i);
  std::printf("top=%d value=%.6f\n", best, logits[best]);
  return 0;
}
