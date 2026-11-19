#include "src/models/hy4_flash/engram.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace hy4 = gufo::models::hy4_flash;

namespace {

void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void RequireEq(std::int32_t got, std::int32_t want, const char* message) {
  if (got != want) {
    throw std::runtime_error(std::string(message) + ": got " +
                             std::to_string(got) + " want " +
                             std::to_string(want));
  }
}

hy4::Config TestConfig() {
  hy4::Config c;
  c.engram_enabled = true;
  c.engram_ngram = 3;
  c.engram_heads_per_ngram = 2;
  c.engram_head_dim = 2;
  c.engram_columns = 4;
  c.engram_layers = {1, 3};
  c.engram_multipliers = {11, 13, 17, 19, 23, 29};
  c.engram_offsets = {0, 10, 20, 30, 40, 50, 60, 70};
  c.engram_vocab_sizes = {10, 10, 10, 10, 10, 10, 10, 10};
  c.engram_pad_token_id = 0;
  c.engram_token_map.resize(128);
  for (std::size_t i = 0; i < c.engram_token_map.size(); ++i) {
    c.engram_token_map[i] = static_cast<std::uint32_t>(i);
  }
  return c;
}

void TestHashToken() {
  const hy4::EngramHasher hasher(TestConfig());
  Require(hasher.enabled(), "hasher disabled for valid config");
  Require(hasher.modules() == 2, "module count wrong");
  const std::int32_t prior[] = {1, 2};
  hy4::EngramHash h;
  hasher.HashToken(0, 5, prior, 2, &h);
  RequireEq(h.ids[0], 5, "module 0 col 0");
  RequireEq(h.ids[1], 15, "module 0 col 1");
  RequireEq(h.ids[2], 20, "module 0 col 2");
  RequireEq(h.ids[3], 30, "module 0 col 3");
  Require(h.valid[0] == 1.0F, "valid flag should be set");

  hasher.HashToken(1, 5, prior, 2, &h);
  RequireEq(h.ids[0], 43, "module 1 col 0");
  RequireEq(h.ids[1], 53, "module 1 col 1");
  RequireEq(h.ids[2], 68, "module 1 col 2");
  RequireEq(h.ids[3], 78, "module 1 col 3");
}

void TestShortHistoryPads() {
  const hy4::EngramHasher hasher(TestConfig());
  hy4::EngramHash h;
  hasher.HashToken(0, 0, {}, 0, &h);
  RequireEq(h.ids[0], 0, "padded first token col 0");
  RequireEq(h.ids[1], 10, "padded first token col 1");
  RequireEq(h.ids[2], 20, "padded first token col 2");
  RequireEq(h.ids[3], 30, "padded first token col 3");
  Require(h.valid[0] == 1.0F, "padded first token must stay valid");
}

void TestDeadToken() {
  const hy4::EngramHasher hasher(TestConfig());
  hy4::EngramHash h;
  hasher.HashToken(0, -1, {}, 0, &h);
  Require(h.valid[0] == 0.0F && h.valid[3] == 0.0F,
          "negative token should be invalid");
  hasher.HashToken(0, 200, {}, 0, &h);
  Require(h.valid[0] == 0.0F, "out-of-map token should be invalid");
}

void TestBatchWindow() {
  const hy4::EngramHasher hasher(TestConfig());
  const std::int32_t tokens[] = {5, 6, 7};
  const std::int32_t history[] = {1, 2, 3, 4};
  std::vector<hy4::EngramHash> out;
  hasher.HashBatch(0, tokens, history, 10, &out);
  Require(out.size() == 3, "batch size wrong");
  // Token 5 sees [3,4]: 5*11 ^ 4*13 ^ 3*17 = 55 ^ 52 ^ 51 = 48.
  RequireEq(out[0].ids[2], 48 % 10 + 20, "batch token 0 n-gram");
  // Token 7 sees [5,6]: 7*11 ^ 6*13 ^ 5*17 = 77 ^ 78 ^ 85 = 86.
  RequireEq(out[2].ids[2], 86 % 10 + 20, "batch token 2 n-gram");

  // A longer in-batch prefix must use the *last* two tokens, not the first two.
  const std::int32_t four[] = {5, 6, 7, 8};
  std::vector<hy4::EngramHash> four_out;
  hasher.HashBatch(0, four, {}, 0, &four_out);
  hy4::EngramHash h;
  const std::int32_t prior[] = {6, 7};
  hasher.HashToken(0, 8, prior, 3, &h);
  for (std::size_t c = 0; c < h.ids.size(); ++c) {
    RequireEq(four_out[3].ids[c], h.ids[c], "batch trailing window");
  }
}

void TestGatherRows() {
  const std::uint8_t table[] = {
      0x38, 0x3C,  // row 0: 1.0, 1.5
      0x40, 0x00,  // row 1: 2.0, 0.0
      0x00, 0x38,  // row 2: 0.0, 1.0
      0xB8, 0x00,  // row 3: -1.0, 0.0
  };
  hy4::EngramTableView view{table + 2, 1, 2, 2};
  hy4::EngramHash hash;
  hash.ids = {1, 2, 3, 4};
  hash.valid = {1.0F, 1.0F, 1.0F, 0.0F};
  std::vector<float> out;
  hy4::GatherEngramRows(view, hash, &out);
  Require(out.size() == 8, "gather output size wrong");
  Require(out[0] == 2.0F && out[1] == 0.0F, "owned row 1 wrong");
  Require(out[2] == 0.0F && out[3] == 1.0F, "owned row 2 wrong");
  Require(out[4] == 0.0F && out[5] == 0.0F, "unowned row not zeroed");
  Require(out[6] == 0.0F && out[7] == 0.0F, "invalid row not zeroed");
}

void TestFp8() {
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0x00) == 0.0F, "fp8 zero");
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0x38) == 1.0F, "fp8 one");
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0x3C) == 1.5F, "fp8 1.5");
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0xB8) == -1.0F, "fp8 -1");
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0x7E) == 448.0F, "fp8 max");
  Require(hy4::EngramHasher::Fp8E4M3ToFloat(0x01) ==
              0.001953125F,
          "fp8 subnormal");
  Require(std::isnan(hy4::EngramHasher::Fp8E4M3ToFloat(0x7F)), "fp8 NaN");
}

}  // namespace

int main() {
  TestHashToken();
  TestShortHistoryPads();
  TestDeadToken();
  TestBatchWindow();
  TestGatherRows();
  TestFp8();
  return 0;
}
