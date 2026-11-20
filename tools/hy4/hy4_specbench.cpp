// Compares greedy decoding with and without MTP speculation: same tokens and
// the speedup from one batched verify per cycle.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/hy4_flash/engine.hpp"

static std::size_t Argmax(const std::vector<float>& v) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < v.size(); ++i)
    if (v[i] > v[best]) best = i;
  return best;
}

int main(int argc, char** argv) {
  std::string model;
  std::string prompt = "The capital of France is";
  int ntok = 48;
  int k = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--tokens" && i + 1 < argc) ntok = std::atoi(argv[++i]);
    else if (a == "--drafts" && i + 1 < argc) k = std::atoi(argv[++i]);
  }
  if (model.empty()) return 2;
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 2048, 0, 0, {});
  engine.Load();
  std::string terr;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(
      *engine.reader_for_tokenizer(), &terr);
  if (!tok) return 1;
  const auto enc = tok->Encode(prompt);
  std::vector<int> ids(enc.begin(), enc.end());

  auto s1 = engine.NewState();
  engine.Prefill(*s1, ids, true);
  int seed = static_cast<int>(Argmax(engine.LogitsHost()));
  std::vector<int> base{seed};
  auto t0 = std::chrono::steady_clock::now();
  int cur = seed;
  while (static_cast<int>(base.size()) < ntok) {
    engine.Evaluate(*s1, cur, true);
    cur = static_cast<int>(Argmax(engine.LogitsHost()));
    base.push_back(cur);
  }
  hipDeviceSynchronize();
  const double base_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0).count();

  for (int kk : {1, 2, 4}) {
  auto s2 = engine.NewState();
  engine.Prefill(*s2, ids, true);
  (void)Argmax(engine.LogitsHost());
  std::vector<int> spec{seed};
  std::uint32_t cycles = 0, accepted = 0, drafted = 0;
  auto t1 = std::chrono::steady_clock::now();
  cur = seed;
  while (static_cast<int>(spec.size()) < ntok) {
    std::uint32_t acc = 0;
    auto out = engine.SpeculativeDecode(*s2, cur, static_cast<std::uint32_t>(kk), &acc);
    ++cycles;
    accepted += acc;
    drafted += static_cast<std::uint32_t>(kk);
    for (int t : out) spec.push_back(t);
    cur = out.back();
  }
  hipDeviceSynchronize();
  const double spec_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t1).count();

  bool same = true;
  for (std::size_t i = 0; i < base.size() && i < spec.size(); ++i)
    if (base[i] != spec[i]) { same = false; break; }
  std::printf("greedy %zu tok in %.1f ms = %.2f tok/s\n", base.size(), base_ms,
              base.size() * 1000.0 / base_ms);
  std::printf("spec   %zu tok in %.1f ms = %.2f tok/s  cycles=%u accept=%u/%u "
              "(%.1f%%)\n",
              spec.size(), spec_ms, spec.size() * 1000.0 / spec_ms, cycles,
              accepted, drafted,
              100.0 * accepted / (drafted > 0 ? drafted : 1));
  std::printf("k=%d token streams %s\n", kk, same ? "IDENTICAL" : "DIFFER");
  std::string text;
  for (std::size_t i = 0; i < spec.size() && i < 40; ++i)
    text += tok->DecodeTokenCopy(static_cast<gufo::tokenization::TokenId>(spec[i]));
  if (kk == 1) std::printf("spec text: %s\n", text.c_str());
  }
  return 0;
}
