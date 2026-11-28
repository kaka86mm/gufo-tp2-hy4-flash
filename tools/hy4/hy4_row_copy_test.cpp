#include <cstdio>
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
  using E = gufo::models::hy4_flash::Hy4Engine;
  E engine(model, 0, 1, 2048, layers, 0, {});
  engine.Load();
  auto a = engine.NewState();
  auto b = engine.NewState();
  std::vector<int> prompt;
  for (int i = 0; i < 12; ++i) prompt.push_back(1000 + i);
  engine.Prefill(*a, prompt, true);
  const std::size_t pos = prompt.size();
  std::vector<std::byte> buf(16 << 20);
  buf.resize(pos * 4);
  engine.CopyTokenRowsOut(*a, 0, pos, buf);
  engine.CopyTokenRowsIn(*b, 0, pos, buf);
  const std::size_t kv_bytes = engine.KvRowBytes();
  const std::size_t idx_bytes = engine.IndexerRowBytes();
  for (std::uint32_t il = 0; il < engine.LayerCount(); ++il) {
    const std::size_t rows = engine.KvRows(il);
    const std::size_t first = engine.LayerIsSwa(il) && pos > rows ? pos - rows : 0;
    buf.resize((pos - first) * kv_bytes);
    engine.CopyKvRowsOut(*a, il, first, pos, buf);
    engine.CopyKvRowsIn(*b, il, first, pos, buf);
    if (!engine.LayerHasIndexer(il)) continue;
    // Values and gates ring: a continuation reads only the open group.
    const std::size_t iv_first = pos > 4 ? pos - 4 : 0;
    buf.resize((pos - iv_first) * idx_bytes);
    for (std::uint32_t which = 0; which < 2; ++which) {
      engine.CopyIndexerRowsOut(*a, il, which, iv_first, pos, buf);
      engine.CopyIndexerRowsIn(*b, il, which, iv_first, pos, buf);
    }
    const std::size_t pools = pos / 4;
    buf.resize(pools * idx_bytes);
    engine.CopyIndexerRowsOut(*a, il, 2, 0, pools, buf);
    engine.CopyIndexerRowsIn(*b, il, 2, 0, pools, buf);
  }
  engine.CommitRowRestore(*b);
  engine.Evaluate(*a, 4242, true);
  engine.Evaluate(*b, 4242, true);
  const auto la = engine.LogitsHost();
  const auto lb = engine.LogitsHost();
  double maxdiff = 0.0;
  for (std::size_t i = 0; i < la.size(); ++i)
    maxdiff = std::max(maxdiff, std::abs((double)la[i] - lb[i]));
  std::size_t topa = 0, topb = 0;
  for (std::size_t i = 1; i < la.size(); ++i) {
    if (la[i] > la[topa]) topa = i;
    if (lb[i] > lb[topb]) topb = i;
  }
  std::printf("top a=%zu b=%zu maxdiff=%.6f\n", topa, topb, maxdiff);
  return topa == topb && maxdiff < 0.05 ? 0 : 1;
}
