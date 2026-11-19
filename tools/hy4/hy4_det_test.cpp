#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "src/models/hy4_flash/engine.hpp"

int main(int argc, char** argv) {
  std::string model;
  int layers = 6;
  int ntok = 193;
  int skip = 0;
  int chunk = 16;
  bool one = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
    else if (a == "--tokens" && i + 1 < argc) ntok = std::atoi(argv[++i]);
    else if (a == "--skip" && i + 1 < argc) skip = std::atoi(argv[++i]);
    else if (a == "--one") one = true;
    else if (a == "--chunk" && i + 1 < argc) chunk = std::atoi(argv[++i]);
  }
  if (model.empty()) return 2;
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 2048, layers, 0, {});
  engine.Load();
  std::vector<int> prompt(ntok);
  // repeat a fixed token pattern so the two runs see identical input
  for (int i = 0; i < ntok; ++i) prompt[i] = 100 + (i * 37) % 4000;
  auto run = [&](auto& st, bool dump_each) {
    for (std::size_t off = 0; off < prompt.size(); off += chunk) {
      const std::size_t n = std::min<std::size_t>(chunk, prompt.size() - off);
      const bool last = off + n == prompt.size();
      engine.PrefillChunk(st, std::span<const int>(prompt.data() + off, n),
                          last || dump_each);
      if (dump_each) {
        auto v = engine.LogitsHost();
        double sum = 0;
        std::size_t am = 0;
        for (std::size_t i = 0; i < v.size(); ++i) { sum += v[i]; if (v[i] > v[am]) am = i; }
        std::printf("  chunk %zu argmax %zu sum %.9g\n", off / 16, am, sum);
      }
    }
  };
  for (int i = 0; i < skip; ++i) {
    auto warm = engine.NewState();
    run(*warm, false);
  }
  if (one && std::getenv("HY4_CHECK_DECODE") != nullptr) {
    auto sa = engine.NewState();
    for (std::size_t off = 0; off < prompt.size(); off += chunk) {
      const std::size_t n = std::min<std::size_t>(chunk, prompt.size() - off);
      engine.PrefillChunk(*sa, std::span<const int>(prompt.data() + off, n),
                          off + n == prompt.size());
    }
    auto la = engine.LogitsHost();
    auto sb = engine.NewState();
    for (std::size_t off = 0; off + 1 < prompt.size(); off += chunk) {
      const std::size_t n = std::min<std::size_t>(chunk, prompt.size() - 1 - off);
      engine.PrefillChunk(*sb, std::span<const int>(prompt.data() + off, n),
                          false);
    }
    engine.Evaluate(*sb, prompt.back(), true);
    auto lb = engine.LogitsHost();
    double mx = 0;
    std::size_t am = 0, bm = 0;
    for (std::size_t i = 0; i < la.size() && i < lb.size(); ++i) {
      mx = std::fmax(mx, std::fabs(double(la[i]) - double(lb[i])));
      if (la[i] > la[am]) am = i;
      if (lb[i] > lb[bm]) bm = i;
    }
    std::printf("decode-vs-prefill maxdiff=%.6g argmax %zu/%zu\n", mx, am, bm);
  }
  auto s1 = engine.NewState();
  const auto pf0 = std::chrono::steady_clock::now();
  run(*s1, false);
  hipDeviceSynchronize();
  const double pf_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - pf0).count();
  std::printf("prefill %.1f ms (%.2f tok/s)\n", pf_ms,
              ntok * 1000.0 / pf_ms);
  auto a = engine.LogitsHost();
  if (one) { std::printf("one done %zu\n", a.size()); return 0; }
  auto s2 = engine.NewState();
  run(*s2, false);
  auto b = engine.LogitsHost();
  if (a.size() != b.size() || a.empty()) { std::printf("bad logits\n"); return 1; }
  double mx = 0, mean = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = std::fabs(double(a[i]) - double(b[i]));
    mx = std::max(mx, d); mean += d;
  }
  mean /= a.size();
  std::size_t ia = 0, ib = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { if (a[i] > a[ia]) ia = i; if (b[i] > b[ib]) ib = i; }
  double sa = 0, sb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { sa += double(a[i]) * double(i % 97); sb += double(b[i]) * double(i % 97); }
  std::printf("tokens=%d logits=%zu maxdiff=%.9g meandiff=%.9g argmax %zu/%zu chk %.9g/%.9g\n",
              ntok, a.size(), mx, mean, ia, ib, sa, sb);
  return 0;
}
