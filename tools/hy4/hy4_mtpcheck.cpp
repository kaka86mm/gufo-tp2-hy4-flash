// Measures one-step MTP draft acceptance on free-running generation.
//
// The draft block keeps its own KV cache, so it has to be advanced for every
// position the trunk consumes: the prompt is fed token by token (teacher
// forced) to fill it, then generation measures draft == trunk argmax.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <utility>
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
  std::string dump_cases;
  int steps = 48;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--steps" && i + 1 < argc) steps = std::atoi(argv[++i]);
    else if (a == "--dump-cases" && i + 1 < argc) dump_cases = argv[++i];
  }
  if (model.empty()) return 2;
  gufo::models::hy4_flash::Hy4Engine engine(model, 0, 1, 2048, 0, 0, {});
  engine.Load();
  std::string terr;
  auto tok = gufo::tokenization::QwenTokenizer::CreateFromGguf(
      *engine.reader_for_tokenizer(), &terr);
  if (!tok) {
    std::fprintf(stderr, "tokenizer: %s\n", terr.c_str());
    return 1;
  }
  const auto encoded = tok->Encode(prompt);
  std::vector<int> ids(encoded.begin(), encoded.end());
  std::printf("prompt tokens: %zu\n", ids.size());
  auto state = engine.NewState();
  FILE* case_file = nullptr;
  if (!dump_cases.empty()) {
    case_file = std::fopen(dump_cases.c_str(), "wb");
    const std::int32_t n = static_cast<std::int32_t>(ids.size() - 1 + steps);
    if (case_file != nullptr) std::fwrite(&n, 4, 1, case_file);
  }
  auto dump_case = [&](int tok, std::uint32_t pos) {
    if (case_file == nullptr) return;
    const auto h = engine.LastHiddenHost();
    std::fwrite(&tok, 4, 1, case_file);
    const std::int32_t p32 = static_cast<std::int32_t>(pos);
    std::fwrite(&p32, 4, 1, case_file);
    std::fwrite(h.data(), 4, h.size(), case_file);
  };
  // Teacher-forced warmup: fill the draft KV for the prompt positions.
  for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
    engine.Evaluate(*state, ids[i], true);
    dump_case(ids[i + 1], static_cast<std::uint32_t>(i + 1));
    (void)engine.MtpPredictNext(ids[i + 1], static_cast<std::uint32_t>(i + 1));
  }
  engine.Evaluate(*state, ids.back(), true);
  std::uint32_t pos = static_cast<std::uint32_t>(ids.size());
  int token = static_cast<int>(Argmax(engine.LogitsHost()));
  int matches = 0;
  int total = 0;
  double draft_ms = 0.0;
  std::string text;
  for (int step = 0; step < steps; ++step) {
    engine.Evaluate(*state, token, true);
    const int next = static_cast<int>(Argmax(engine.LogitsHost()));
    dump_case(next, pos);
    const auto t0 = std::chrono::steady_clock::now();
    const int draft = engine.MtpPredictNext(next, pos);
    const auto t1 = std::chrono::steady_clock::now();
    draft_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto mtp_logits = engine.MtpLogitsHost();
    engine.Evaluate(*state, next, true);
    const auto trunk_logits = engine.LogitsHost();
    const int actual = static_cast<int>(Argmax(trunk_logits));
    {
      int rank = 0;
      for (std::size_t i = 0; i < trunk_logits.size(); ++i)
        if (trunk_logits[i] > trunk_logits[static_cast<std::size_t>(draft)]) ++rank;
      if (step < 8) std::printf("  draft rank in trunk: %d\n", rank);
    }
    if (case_file != nullptr) {
      const auto mine = engine.MtpLogitsHost();
      std::vector<std::pair<float, int>> best;
      for (std::size_t v = 0; v < mine.size(); ++v) {
        best.emplace_back(mine[v], static_cast<int>(v));
      }
      std::partial_sort(best.begin(), best.begin() + 5, best.end(),
                        [](auto& a, auto& b) { return a.first > b.first; });
      std::printf("engine case %d tok=%d pos=%u top:", step, next, pos);
      for (int k = 0; k < 5; ++k)
        std::printf(" %d(%.2f)", best[k].second, best[k].first);
      std::printf("\n");
      std::fflush(stdout);
    }
    if (step < 2) {
      double dot = 0, na = 0, nb = 0;
      for (std::size_t i = 0; i < mtp_logits.size(); ++i) {
        dot += static_cast<double>(mtp_logits[i]) * trunk_logits[i];
        na += static_cast<double>(mtp_logits[i]) * mtp_logits[i];
        nb += static_cast<double>(trunk_logits[i]) * trunk_logits[i];
      }
      std::printf("  cosine(mtp,trunk)=%.4f\n", dot / (std::sqrt(na * nb) + 1e-9));
    }
    if (draft == actual) ++matches;
    ++total;
    text += tok->DecodeTokenCopy(static_cast<gufo::tokenization::TokenId>(actual));
    if (step < 6) {
      std::printf("  step %d: draft %d actual %d %s\n", step, draft, actual,
                  draft == actual ? "HIT" : "miss");
    }
    token = actual;
    pos += 1;
  }
  if (case_file != nullptr) std::fclose(case_file);
  std::printf("generated: %s\n", text.c_str());
  std::printf("acceptance %d/%d = %.1f%%  draft %.2f ms/step\n", matches, total,
              100.0 * matches / (total > 0 ? total : 1),
              draft_ms / (total > 0 ? total : 1));
  return 0;
}
