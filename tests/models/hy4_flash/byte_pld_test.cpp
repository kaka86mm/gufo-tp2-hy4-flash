#include "src/models/hy4_flash/byte_pld.hpp"

#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using gufo::models::hy4_flash::SessionByteIndex;
using gufo::models::hy4_flash::VocabByteTable;

int g_failures = 0;
long long g_checks = 0;

void Check(bool cond, const char* what) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::printf("FAIL: %s\n", what);
  }
}

void CheckInt(long long got, long long want, const char* what) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL: %s got=%lld want=%lld\n", what, got, want);
  }
}

void CheckVec(const std::vector<int>& got, const std::vector<int>& want,
              const char* what) {
  ++g_checks;
  if (got != want) {
    ++g_failures;
    std::printf("FAIL: %s got=[", what);
    for (std::size_t i = 0; i < got.size(); ++i) {
      std::printf("%s%d", i == 0 ? "" : ",", got[i]);
    }
    std::printf("] want=[");
    for (std::size_t i = 0; i < want.size(); ++i) {
      std::printf("%s%d", i == 0 ? "" : ",", want[i]);
    }
    std::printf("]\n");
  }
}

void BuildAll(VocabByteTable& vocab, const std::vector<std::string>& pieces,
              VocabByteTable::RawEncodeFn cb = {}) {
  std::vector<std::uint8_t> mask(pieces.size(), 1u);
  vocab.Build(std::span<const std::string>(pieces),
              std::span<const std::uint8_t>(mask), std::move(cb));
}

void TestCanonicalRealignment() {
  VocabByteTable vocab;
  BuildAll(vocab, {"PADPADPADPADPAD", "(", "Capacity", " next", " tail",
                   "(C", "ap", "acity"});
  Check(vocab.Ready(), "t1 ready");
  CheckInt(static_cast<long long>(vocab.Size()), 8, "t1 size");

  std::vector<int> hist = {0, 1, 2, 3, 4};
  const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
  SessionByteIndex idx;
  idx.Sync(vocab, static_cast<std::uint32_t>(hist.size()), at);
  CheckInt(idx.SyncedCount(), 5, "t1 synced");

  const std::vector<int> tail = {5, 6, 7};
  const auto m = idx.Lookup(vocab, static_cast<std::uint32_t>(hist.size()),
                            at, std::span<const int>(tail), 4u, 8u, 8u);
  CheckInt(m.match_bytes, 9, "t1 match_bytes");
  CheckInt(m.non_ws_bytes, 9, "t1 non_ws");
  CheckInt(m.equiv_mlen, 8, "t1 equiv_mlen");
  CheckVec(m.cont, {3, 4}, "t1 canonical continuation");
  Check(m.alt_cont.empty(), "t1 no alt");
}

void TestOnePieceHealingQuote() {
  VocabByteTable vocab;
  const std::string context = "0123456789abcdefghijklmnopABCDEFG";
  const std::string spaces15(15, ' ');
  const std::string candidate = spaces15 + "\"\"";
  BuildAll(vocab, {"PADPADPADPADPAD",
                   context,
                   " ",
                   candidate,
                   "AFTERABCDEFG",
                   spaces15,
                   " \"",
                   "\""});

  std::vector<int> hist = {0, 1, 2, 3, 4};
  const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
  SessionByteIndex idx;
  idx.Sync(vocab, static_cast<std::uint32_t>(hist.size()), at);

  const std::vector<int> tail = {5, 6};
  const auto m = idx.Lookup(vocab, static_cast<std::uint32_t>(hist.size()),
                            at, std::span<const int>(tail), 4u, 16u, 8u);
  CheckInt(m.match_bytes, 24, "t2 match_bytes");
  CheckInt(m.non_ws_bytes, 8, "t2 non_ws");
  CheckVec(m.cont, {7, 4}, "t2 heals quote then canonical tokens");
  Check(m.alt_cont.empty(), "t2 no alt");
}

void TestTwoAndThreePieceHealing() {
  const std::string context = "abcdefghijklmnopqrstuvwxyz012345";
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", context, "PREF0008XY", "NEXT",
                     "PREF0008", "X", "Y"});
    std::vector<int> hist = {0, 1, 2, 3};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 4u, at);
    const std::vector<int> tail = {1, 4};
    const auto m = idx.Lookup(vocab, 4u, at, std::span<const int>(tail), 4u,
                              16u, 8u);
    CheckInt(m.match_bytes, 40, "t3 two-piece match_bytes");
    CheckVec(m.cont, {5, 6, 3}, "t3 two-piece fallback");
  }
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", context, "PREF0009UVW", "NEXT",
                     "PREF0009", "U", "V", "W"});
    std::vector<int> hist = {0, 1, 2, 3};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 4u, at);
    const std::vector<int> tail = {1, 4};
    const auto m = idx.Lookup(vocab, 4u, at, std::span<const int>(tail), 4u,
                              16u, 8u);
    CheckInt(m.match_bytes, 40, "t3 three-piece match_bytes");
    CheckVec(m.cont, {5, 6, 7, 3}, "t3 three-piece fallback");
  }
}

void TestRawEncodePriorityCacheAndFallback() {
  VocabByteTable vocab;
  int raw_calls = 0;
  VocabByteTable::RawEncodeFn cb =
      [&](std::string_view rem) -> std::vector<int> {
    ++raw_calls;
    if (rem == "AB") return {1, 2};
    if (rem == "ABC") return {4};       // wrong bytes -> reject
    if (rem == "XYZ") return {999};     // invalid token -> reject
    return {};
  };
  BuildAll(vocab, {"AB", "A", "B", "C", "X", "Y", "Z", "ABC"},
           std::move(cb));

  std::vector<int> out;
  Check(vocab.HealSuffix("AB", &out), "t4 raw AB succeeds");
  CheckVec(out, {1, 2}, "t4 raw priority over exact AB");
  CheckInt(raw_calls, 1, "t4 raw called once");
  Check(vocab.HealSuffix("AB", &out), "t4 raw AB cache hit succeeds");
  CheckVec(out, {1, 2}, "t4 raw AB cache hit result");
  CheckInt(raw_calls, 1, "t4 raw AB cache hit no call");

  Check(vocab.HealSuffix("ABC", &out), "t4 bad raw falls back");
  CheckVec(out, {7}, "t4 exact piece fallback after bad raw");
  CheckInt(raw_calls, 2, "t4 raw called for ABC");
  Check(vocab.HealSuffix("ABC", &out), "t4 negative cache hit falls back");
  CheckVec(out, {7}, "t4 negative cache hit fallback result");
  CheckInt(raw_calls, 2, "t4 negative cache hit no call");

  Check(vocab.HealSuffix("XYZ", &out), "t4 invalid raw falls back split");
  CheckVec(out, {4, 5, 6}, "t4 3-piece fallback after invalid raw");
  CheckInt(raw_calls, 3, "t4 raw called for XYZ");
  Check(vocab.HealSuffix("XYZ", &out), "t4 XYZ negative cache hit");
  CheckVec(out, {4, 5, 6}, "t4 XYZ negative cache hit result");
  CheckInt(raw_calls, 3, "t4 XYZ negative cache hit no call");

  out = {99};
  Check(!vocab.HealSuffix("", &out), "t4 empty rem rejected");
  Check(out.empty(), "t4 out cleared on failure");
  Check(!vocab.HealSuffix("AB", nullptr), "t4 null out rejected");
  const std::string too_long(25, 'a');
  out = {99};
  Check(!vocab.HealSuffix(too_long, &out), "t4 rem > 24 rejected");
  Check(out.empty(), "t4 out cleared on long failure");
  CheckInt(raw_calls, 3, "t4 raw not called on rejected rem");
}

void TestWhitespaceRejection() {
  VocabByteTable vocab;
  const std::string spaces32(32, ' ');
  const std::string spaces8(8, ' ');
  BuildAll(vocab, {"PADPADPADPADPAD", spaces32, spaces8, "Z"});
  std::vector<int> hist = {0, 1, 2, 3};
  const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
  SessionByteIndex idx;
  idx.Sync(vocab, 4u, at);
  const std::vector<int> tail = {1, 2};

  const auto rejected = idx.Lookup(vocab, 4u, at, std::span<const int>(tail),
                                   4u, 28u, 8u);
  CheckInt(rejected.match_bytes, 0, "t5 whitespace-only rejected");
  Check(rejected.cont.empty(), "t5 rejected cont empty");

  const auto accepted = idx.Lookup(vocab, 4u, at, std::span<const int>(tail),
                                   4u, 16u, 0u);
  CheckInt(accepted.match_bytes, 40, "t5 min_non_ws=0 accepted");
  CheckInt(accepted.non_ws_bytes, 0, "t5 non_ws zero");
  CheckVec(accepted.cont, {3}, "t5 accepted cont");
}

void TestFenceIsolation() {
  const std::string context = "abcdefghijklmnopqrstuvwxyz012345";
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", context, "CONT", "AFTER"});
    std::vector<int> hist = {0, 1, 2, -5, 3};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    CheckInt(idx.SyncedCount(), 5, "t6 neg fence synced");
    Check(idx.tok_seg_[3] == ~std::uint32_t{0}, "t6 neg fence seg invalid");
    CheckInt(idx.prev_[3], -1, "t6 neg fence prev -1");
    CheckInt(idx.seg_start_byte_, 51, "t6 neg fence seg_start");
    CheckInt(idx.tok_byte_off_[4], 51, "t6 neg fence no bytes");
    CheckInt(idx.tok_byte_off_[5], 56, "t6 after fence bytes");
    Check(idx.tok_seg_[4] != ~std::uint32_t{0}, "t6 after fence valid seg");
    CheckInt(idx.tok_seg_min_byte_[4], 51, "t6 after fence seg min");
    CheckInt(idx.prev_[4], -1, "t6 short segment not indexed");

    const std::vector<int> tail = {1};
    const auto m = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u);
    CheckInt(m.match_bytes, 32, "t6 neg fence match_bytes");
    CheckVec(m.cont, {2}, "t6 cont stops at fence");
  }
  {
    VocabByteTable vocab;
    std::vector<std::string> pieces = {"PADPADPADPADPAD", context, "CONT",
                                       "AFTER", "BAD"};
    std::vector<std::uint8_t> mask = {1, 1, 1, 1, 0};
    vocab.Build(std::span<const std::string>(pieces),
                std::span<const std::uint8_t>(mask));
    Check(!vocab.IsValid(4), "t6 invalid positive token");
    std::vector<int> hist = {0, 1, 2, 4, 3};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    Check(idx.bytes_.find("BAD") == std::string::npos,
          "t6 invalid token bytes not appended");
    Check(idx.tok_seg_[3] == ~std::uint32_t{0},
          "t6 invalid positive fence seg invalid");
    CheckInt(idx.seg_start_byte_, 51, "t6 invalid positive seg_start");
    CheckInt(idx.prev_[4], -1, "t6 invalid positive short segment");
    CheckInt(idx.tok_byte_off_[4], 51, "t6 invalid positive no bytes");
    CheckInt(idx.tok_byte_off_[5], 56, "t6 invalid positive after bytes");

    const std::vector<int> tail = {1};
    const auto m = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u);
    CheckInt(m.match_bytes, 32, "t6 invalid positive match_bytes");
    CheckVec(m.cont, {2}, "t6 cont stops at invalid positive fence");

    const std::vector<int> bad_tail = {4};
    const auto no_match =
        idx.Lookup(vocab, 5u, at, std::span<const int>(bad_tail), 4u);
    CheckInt(no_match.match_bytes, 0, "t6 invalid tail stops query");
  }
}

void TestSyncResetModes() {
  VocabByteTable vocab;
  BuildAll(vocab, {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"});
  std::vector<int> seq = {0, 1, 2, 3, 4};
  const auto at = [&](std::uint32_t i) -> int { return seq[i]; };
  SessionByteIndex idx;
  idx.Sync(vocab, 5u, at);
  CheckInt(idx.SyncedCount(), 5, "t7 initial synced");
  Check(idx.bytes_ == "alphabetagammadeltaepsilon", "t7 initial bytes");

  idx.Sync(vocab, 3u, at);
  CheckInt(idx.SyncedCount(), 3, "t7 truncate synced");
  Check(idx.bytes_ == "alphabetagamma", "t7 truncate bytes");

  SessionByteIndex fresh_trunc;
  fresh_trunc.Sync(vocab, 3u, at);
  Check(idx.bytes_ == fresh_trunc.bytes_, "t7 truncate equals fresh bytes");
  Check(idx.tok_byte_off_ == fresh_trunc.tok_byte_off_,
        "t7 truncate equals fresh offsets");
  Check(idx.head_ == fresh_trunc.head_, "t7 truncate equals fresh head");

  std::vector<int> seq2 = {0, 1, 2, 3, 4};
  const auto at2 = [&](std::uint32_t i) -> int { return seq2[i]; };
  idx.Sync(vocab, 5u, at2);
  seq2[4] = 5;
  idx.Sync(vocab, 5u, at2);
  CheckInt(idx.SyncedCount(), 5, "t7 mutated synced");
  CheckInt(idx.last_tok_, 5, "t7 mutated last_tok");
  Check(idx.bytes_ == "alphabetagammadeltazeta", "t7 mutated bytes");

  SessionByteIndex fresh_mut;
  fresh_mut.Sync(vocab, 5u, at2);
  Check(idx.bytes_ == fresh_mut.bytes_, "t7 mutation equals fresh bytes");
  Check(idx.tok_byte_off_ == fresh_mut.tok_byte_off_,
        "t7 mutation equals fresh offsets");
  Check(idx.tok_seg_ == fresh_mut.tok_seg_, "t7 mutation equals fresh seg");
  Check(idx.head_ == fresh_mut.head_, "t7 mutation equals fresh head");
  Check(idx.prev_ == fresh_mut.prev_, "t7 mutation equals fresh prev");

  idx.Sync(vocab, 0u, at2);
  CheckInt(idx.SyncedCount(), 0, "t7 zero synced");
  Check(idx.bytes_.empty(), "t7 zero bytes empty");
  Check(idx.tok_byte_off_.size() == 1u && idx.tok_byte_off_[0] == 0u,
        "t7 zero tok_byte_off {0}");
  Check(idx.last_tok_ == -1, "t7 zero last_tok -1");
  Check(idx.tok_seg_.empty(), "t7 zero seg cleared");

  idx.Sync(vocab, 5u, at2);
  VocabByteTable empty_vocab;
  empty_vocab.Build(std::span<const std::string>(),
                    std::span<const std::uint8_t>());
  idx.Sync(empty_vocab, 5u, at2);
  CheckInt(idx.SyncedCount(), 0, "t7 not-ready resets");
  Check(idx.bytes_.empty(), "t7 not-ready bytes empty");
}

void TestDualBranchAltAndSuppression() {
  const std::string context = "abcdefghijklmnopqrstuvwxyz012345";
  {
    VocabByteTable vocab;
    BuildAll(vocab, {context, "AA", "BB"});
    std::vector<int> hist = {0, 1, -1, 0, 2};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    const std::vector<int> tail = {0};
    const auto m = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u);
    CheckInt(m.match_bytes, 32, "t8 dual match_bytes");
    CheckInt(m.non_ws_bytes, 32, "t8 dual non_ws");
    CheckInt(m.equiv_mlen, 10, "t8 dual equiv_mlen");
    CheckVec(m.cont, {2}, "t8 dual best cont");
    CheckVec(m.alt_cont, {1}, "t8 dual alt cont");
  }
  {
    const std::string q = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmn";
    const std::string alt_ctx = "XXghijklmn";
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPA", alt_ctx, "ALT", q, "BEST"});
    std::vector<int> hist = {0, 1, 2, -1, 3, 4};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 6u, at);
    const std::vector<int> tail = {3};
    const auto m = idx.Lookup(vocab, 6u, at, std::span<const int>(tail), 4u,
                              8u, 8u);
    CheckInt(m.match_bytes, 40, "t8 suppression match_bytes");
    CheckInt(m.equiv_mlen, 13, "t8 suppression equiv_mlen");
    CheckVec(m.cont, {4}, "t8 suppression best cont");
    Check(m.alt_cont.empty(), "t8 suppression alt suppressed");
  }
}

void TestDuplicateLowestTokenId() {
  VocabByteTable vocab;
  BuildAll(vocab, {"dup", "dup", "other", "dup"});
  CheckInt(vocab.FindExactPiece("dup"), 0, "t9 duplicate lowest id");
  Check(vocab.IsValid(0), "t9 id0 valid");
  Check(vocab.Piece(0) == "dup", "t9 piece0");
  Check(vocab.Piece(1) == "dup", "t9 piece1");

  std::vector<std::string> pieces = {"dup", "dup", "other"};
  std::vector<std::uint8_t> mask = {0, 1, 1};
  vocab.Build(std::span<const std::string>(pieces),
              std::span<const std::uint8_t>(mask));
  Check(!vocab.IsValid(0), "t9 id0 invalid");
  CheckInt(vocab.FindExactPiece("dup"), 1,
           "t9 duplicate lowest valid id");
  Check(vocab.Piece(0).empty(), "t9 invalid piece empty");

  const std::string long_piece(65, 'x');
  BuildAll(vocab, {long_piece});
  Check(!vocab.IsValid(0), "t9 >64 piece invalid");
  CheckInt(vocab.FindExactPiece(long_piece), -1, "t9 >64 lookup miss");

  VocabByteTable empty_vocab;
  empty_vocab.Build(std::span<const std::string>(),
                    std::span<const std::uint8_t>());
  Check(!empty_vocab.Ready(), "t9 empty not ready");
  CheckInt(empty_vocab.Size(), 0, "t9 empty size");
  CheckInt(empty_vocab.FindExactPiece("dup"), -1, "t9 empty lookup -1");
  Check(empty_vocab.Piece(0).empty(), "t9 empty piece");
}

void TestIncrementalSyncEqualsFresh() {
  VocabByteTable vocab;
  std::vector<std::string> pieces = {
      "abcdefghijklmnopqrstuvwxyz012345",
      "tok1",
      "tok2",
      "AA",
      "BB",
      "CC",
      std::string(20, ' '),
      "PADPADPADPADPAD",
      "xx",
      "yy",
  };
  std::vector<std::uint8_t> mask = {1, 1, 1, 1, 1, 1, 1, 1, 1, 0};
  vocab.Build(std::span<const std::string>(pieces),
              std::span<const std::uint8_t>(mask));

  std::vector<int> seq;
  seq.reserve(60);
  for (int i = 0; i < 60; ++i) {
    switch (i % 12) {
      case 0: seq.push_back(0); break;
      case 1: seq.push_back(1); break;
      case 2: seq.push_back(2); break;
      case 3: seq.push_back(-1); break;
      case 4: seq.push_back(3); break;
      case 5: seq.push_back(4); break;
      case 6: seq.push_back(0); break;
      case 7: seq.push_back(5); break;
      case 8: seq.push_back(6); break;
      case 9: seq.push_back(7); break;
      case 10: seq.push_back(8); break;
      default: seq.push_back(9); break;
    }
  }
  const std::uint32_t n = static_cast<std::uint32_t>(seq.size());
  const auto at = [&](std::uint32_t i) -> int { return seq[i]; };

  SessionByteIndex inc;
  for (std::uint32_t i = 1u; i <= n; ++i) {
    inc.Sync(vocab, i, at);
    CheckInt(inc.SyncedCount(), i, "t10 incremental synced count");
  }
  SessionByteIndex fresh;
  fresh.Sync(vocab, n, at);

  Check(inc.bytes_ == fresh.bytes_, "t10 bytes equal fresh");
  Check(inc.tok_byte_off_ == fresh.tok_byte_off_, "t10 offsets equal fresh");
  Check(inc.tok_seg_ == fresh.tok_seg_, "t10 seg equal fresh");
  Check(inc.tok_seg_min_byte_ == fresh.tok_seg_min_byte_,
        "t10 seg_min equal fresh");
  CheckInt(inc.seg_start_byte_, fresh.seg_start_byte_,
           "t10 seg_start equal fresh");
  Check(inc.head_ == fresh.head_, "t10 head equal fresh");
  Check(inc.prev_ == fresh.prev_, "t10 prev equal fresh");
  CheckInt(inc.synced_tokens_, fresh.synced_tokens_,
           "t10 synced_tokens equal fresh");
  CheckInt(inc.last_tok_, fresh.last_tok_, "t10 last_tok equal fresh");
  CheckInt(inc.cur_seg_, fresh.cur_seg_, "t10 cur_seg equal fresh");
  Check(inc.head_.size() == SessionByteIndex::kBuckets,
        "t10 head bucket count");
}

void TestRequireBpeDivergence() {
  const std::string prefix = "0123456789abcdefghijklmnopqr";  // 28 bytes
  // 1. Identical token sequence (>= 32 bytes): rejected when divergence required.
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", prefix, "(", "Capacity", " next"});
    std::vector<int> hist = {0, 1, 2, 3, 4};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    const std::vector<int> tail = {1, 2, 3};  // 37 identical bytes
    const auto m_rej = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u,
                                  32u, 10u, /*require_bpe_divergence=*/true);
    CheckInt(m_rej.match_bytes, 0, "t11 identical tokens rejected");
    const auto m_ok = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u,
                                 32u, 10u, /*require_bpe_divergence=*/false);
    CheckInt(m_ok.match_bytes, 37, "t11 identical tokens allowed if off");
  }
  // 2. Multi-token BPE re-alignment at delta == 0: accepted.
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", prefix, "(", "Capacity", " next",
                     "(C", "ap", "acity"});
    std::vector<int> hist = {0, 1, 2, 3, 4};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    const std::vector<int> tail = {1, 5, 6, 7};  // 37 bytes, diverged last 9
    const auto m = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u,
                              32u, 10u, /*require_bpe_divergence=*/true);
    CheckInt(m.match_bytes, 37, "t11 delta0 bpe realignment match_bytes");
    CheckVec(m.cont, {4}, "t11 delta0 bpe realignment cont");
  }
  // 3. Sub-token BPE healing at delta > 0: accepted.
  {
    VocabByteTable vocab;
    BuildAll(vocab, {"PADPADPADPADPAD", prefix, "(", "Capacity", " next",
                     "(C", "ap", "acity", "apacity"});
    std::vector<int> hist = {0, 1, 2, 3, 4};
    const auto at = [&](std::uint32_t i) -> int { return hist[i]; };
    SessionByteIndex idx;
    idx.Sync(vocab, 5u, at);
    const std::vector<int> tail = {1, 5};  // 30 bytes ending inside "Capacity"
    const auto m = idx.Lookup(vocab, 5u, at, std::span<const int>(tail), 4u,
                              28u, 10u, /*require_bpe_divergence=*/true);
    CheckInt(m.match_bytes, 30, "t11 delta>0 healing match_bytes");
    CheckVec(m.cont, {8, 4}, "t11 delta>0 healing cont");
  }
}

}  // namespace

int main() {
  TestCanonicalRealignment();
  TestOnePieceHealingQuote();
  TestTwoAndThreePieceHealing();
  TestRawEncodePriorityCacheAndFallback();
  TestWhitespaceRejection();
  TestFenceIsolation();
  TestSyncResetModes();
  TestDualBranchAltAndSuppression();
  TestDuplicateLowestTokenId();
  TestIncrementalSyncEqualsFresh();
  TestRequireBpeDivergence();

  std::printf("byte_pld_test: %lld checks, %d failures\n", g_checks,
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
