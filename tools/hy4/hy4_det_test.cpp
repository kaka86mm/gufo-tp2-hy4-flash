#include <hip/hip_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "src/models/hy4_flash/engine.hpp"

int main(int argc, char** argv) {
  std::string model;
  int layers = 6;
  int ntok = 193;
  int skip = 0;
  int chunk = 16;
  int ctx = 2048;
  int rank = 0;
  int world = 1;
  int wait = 0;
  bool one = false;
  const auto started = std::chrono::steady_clock::now();
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
    else if (a == "--tokens" && i + 1 < argc) ntok = std::atoi(argv[++i]);
    else if (a == "--skip" && i + 1 < argc) skip = std::atoi(argv[++i]);
    else if (a == "--chunk" && i + 1 < argc) chunk = std::atoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) ctx = std::atoi(argv[++i]);
    else if (a == "--one") one = true;
    else if (a == "--wait" && i + 1 < argc) wait = std::atoi(argv[++i]);
    else if (a == "--rank" && i + 1 < argc) rank = std::atoi(argv[++i]);
    else if (a == "--world" && i + 1 < argc) world = std::atoi(argv[++i]);
  }
  if (model.empty()) return 2;
  const auto elapsed = [&] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         started)
        .count();
  };
  gufo::models::hy4_flash::Hy4Engine engine(
      model, static_cast<std::uint32_t>(rank), static_cast<std::uint32_t>(world),
      static_cast<std::uint32_t>(ctx), layers, 0, {});
  engine.Load();
  std::printf("loaded at %.1f s\n", elapsed());
  std::vector<int> prompt(ntok);
  // repeat a fixed token pattern so the two runs see identical input
  for (int i = 0; i < ntok; ++i) prompt[i] = 100 + (i * 37) % 4000;
  auto run = [&](auto& st, bool dump_each) {
    const std::size_t step = static_cast<std::size_t>(chunk > 0 ? chunk : 16);
    for (std::size_t off = 0; off < prompt.size(); off += step) {
      const std::size_t n = std::min<std::size_t>(step, prompt.size() - off);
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
  std::printf("warm at %.1f s\n", elapsed());
  // A profiler that collects from a fixed second (rocprofv3 -P) would trace
  // the load too, which it slows to a crawl: hold the measured run until
  // that second has passed.
  std::fflush(stdout);
  if (wait > 0)
    std::this_thread::sleep_for(std::chrono::seconds(wait));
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
