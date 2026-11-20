// Replays (h, token, pos) cases through the engine's MTP block only.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include "src/models/hy4_flash/engine.hpp"

int main(int argc, char** argv) {
  std::string model, cases;
  int n_embd = 3072;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--cases" && i + 1 < argc) cases = argv[++i];
    else if (a == "--n-embd" && i + 1 < argc) n_embd = std::atoi(argv[++i]);
  }
  if (model.empty() || cases.empty()) return 2;
  FILE* f = std::fopen(cases.c_str(), "rb");
  if (f == nullptr) return 1;
  std::int32_t n = 0;
  if (std::fread(&n, 4, 1, f) != 1) return 1;
  std::vector<std::int32_t> tokens(n), poss(n);
  std::vector<float> hs((std::size_t)n * n_embd);
  for (int i = 0; i < n; ++i) {
    if (std::fread(&tokens[i], 4, 1, f) != 1) return 1;
    if (std::fread(&poss[i], 4, 1, f) != 1) return 1;
    if (std::fread(hs.data() + (std::size_t)i * n_embd, 4, n_embd, f) !=
        (std::size_t)n_embd) return 1;
  }
  std::fclose(f);
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 4096, 1, 0, {});
  engine.Load();
  for (int i = 0; i < n; ++i) {
    engine.MtpPredictFrom(hs.data() + (std::size_t)i * n_embd, tokens[i],
                          static_cast<std::uint32_t>(poss[i]));
    auto mine = engine.MtpLogitsHost();
    std::vector<std::pair<float, int>> best;
    for (std::size_t v = 0; v < mine.size(); ++v)
      best.emplace_back(mine[v], static_cast<int>(v));
    std::partial_sort(best.begin(), best.begin() + 5, best.end(),
                      [](auto& a, auto& b) { return a.first > b.first; });
    std::printf("mine case %d tok=%d pos=%d top:", i, tokens[i], poss[i]);
    for (int k = 0; k < 5; ++k) std::printf(" %d(%.2f)", best[k].second, best[k].first);
    std::printf("\n");
  }
  return 0;
}
