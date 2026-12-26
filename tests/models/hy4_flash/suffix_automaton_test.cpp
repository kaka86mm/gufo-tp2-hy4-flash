#include "src/models/hy4_flash/suffix_automaton.hpp"
#include "src/models/hy4_flash/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace {

using gufo::models::hy4_flash::SessionSam;

int g_failures = 0;
long long g_checks = 0;

void Report(const char* ctx, const char* what, long long got, long long want,
            const SessionSam::Match& m, const SessionSam::Match& e,
            std::uint32_t hist_n, std::uint64_t window_start) {
  ++g_failures;
  if (g_failures > 20) return;
  std::printf("MISMATCH [%s] %s: got=%lld want=%lld "
              "(hist_n=%u win_start=%llu got{m=%u,ep=%llu,alt=%d,am=%u,aep=%llu} "
              "want{m=%u,ep=%llu,alt=%d,am=%u,aep=%llu})\n",
              ctx, what, got, want, hist_n,
              static_cast<unsigned long long>(window_start), m.match_len,
              static_cast<unsigned long long>(m.endpos), m.has_alt ? 1 : 0,
              m.alt_match_len, static_cast<unsigned long long>(m.alt_endpos),
              e.match_len, static_cast<unsigned long long>(e.endpos),
              e.has_alt ? 1 : 0, e.alt_match_len,
              static_cast<unsigned long long>(e.alt_endpos));
}

SessionSam::Match Oracle(const std::vector<int>& hist, std::uint64_t window_start,
                         std::uint32_t hist_n, const std::vector<int>& tail,
                         std::uint32_t max_out, std::uint32_t max_mlen,
                         std::uint32_t alt_min_mlen) {
  SessionSam::Match out;
  max_mlen = std::min<std::uint32_t>(max_mlen, SessionSam::kMaxMatchLen);
  const std::uint64_t total = static_cast<std::uint64_t>(hist_n) + tail.size();
  const std::uint64_t keep = std::min<std::uint64_t>(max_mlen, total);
  std::vector<int> q;
  q.reserve(static_cast<std::size_t>(keep));
  for (std::uint64_t k = 0; k < keep; ++k) {
    const std::uint64_t idx = total - 1u - k;
    const int tok = idx >= hist_n ? tail[static_cast<std::size_t>(idx - hist_n)]
                                  : hist[static_cast<std::size_t>(idx)];
    if (tok < 0) break;
    q.push_back(tok);
  }
  std::reverse(q.begin(), q.end());
  if (q.empty()) return out;

  struct Occ {
    std::uint32_t len;
    std::uint64_t pos;
    int next;
  };
  std::vector<Occ> occs;
  for (std::uint64_t p = window_start; p < hist_n; ++p) {
    if (p + 1u >= hist_n) continue;
    const int nxt = hist[static_cast<std::size_t>(p + 1u)];
    if (nxt < 0) continue;
    std::uint32_t m = 0;
    while (m < q.size() && static_cast<std::uint64_t>(m) <= p - window_start &&
           hist[static_cast<std::size_t>(p - m)] == q[q.size() - 1u - m]) {
      ++m;
    }
    if (m > 0) occs.push_back(Occ{m, p, nxt});
  }
  if (occs.empty()) return out;

  Occ best{0, 0, -1};
  for (const Occ& o : occs) {
    if (o.len > best.len || (o.len == best.len && o.pos > best.pos)) best = o;
  }
  out.match_len = best.len;
  out.endpos = best.pos;
  for (std::uint64_t p = best.pos + 1u;
       p < hist_n && out.cont.size() < max_out; ++p) {
    const int t = hist[static_cast<std::size_t>(p)];
    if (t < 0) break;
    out.cont.push_back(t);
  }

  const std::uint32_t eff_alt_min =
      std::max<std::uint32_t>(alt_min_mlen, best.len);
  Occ alt{0, 0, -1};
  bool has_alt = false;
  for (const Occ& o : occs) {
    if (o.len < eff_alt_min) continue;
    if (o.next == best.next) continue;
    if (!has_alt || o.len > alt.len || (o.len == alt.len && o.pos > alt.pos)) {
      alt = o;
      has_alt = true;
    }
  }
  out.has_alt = has_alt;
  if (has_alt) {
    out.alt_match_len = alt.len;
    out.alt_endpos = alt.pos;
    const std::uint32_t lim = std::min<std::uint32_t>(max_out, 3u);
    for (std::uint64_t p = alt.pos + 1u; p < hist_n && out.alt_cont.size() < lim; ++p) {
      const int t = hist[static_cast<std::size_t>(p)];
      if (t < 0) break;
      out.alt_cont.push_back(t);
    }
  }
  return out;
}

void CheckQuery(const char* ctx, const SessionSam& sam, const std::vector<int>& hist,
                std::uint32_t hist_n, const std::vector<int>& tail,
                std::uint32_t max_out, std::uint32_t max_mlen = SessionSam::kMaxMatchLen,
                std::uint32_t alt_min_mlen = 4u) {
  const SessionSam::Match got = sam.Lookup(
      hist_n, [&](std::uint32_t i) { return hist[i]; },
      std::span<const int>(tail.data(), tail.size()), max_out, max_mlen, alt_min_mlen);
  const SessionSam::Match want = Oracle(hist, sam.WindowStart(), hist_n, tail, max_out,
                                        max_mlen, alt_min_mlen);
  ++g_checks;
  if (got.match_len != want.match_len) {
    Report(ctx, "match_len", got.match_len, want.match_len, got, want, hist_n,
           sam.WindowStart());
  } else if (got.endpos != want.endpos) {
    Report(ctx, "endpos", static_cast<long long>(got.endpos),
           static_cast<long long>(want.endpos), got, want, hist_n, sam.WindowStart());
  } else if (got.has_alt != want.has_alt) {
    Report(ctx, "has_alt", got.has_alt, want.has_alt, got, want, hist_n,
           sam.WindowStart());
  } else if (got.has_alt && (got.alt_match_len != want.alt_match_len ||
                             got.alt_endpos != want.alt_endpos)) {
    Report(ctx, "alt", static_cast<long long>(got.alt_match_len),
           static_cast<long long>(want.alt_match_len), got, want, hist_n,
           sam.WindowStart());
  } else if (got.cont != want.cont) {
    Report(ctx, "cont", static_cast<long long>(got.cont.size()),
           static_cast<long long>(want.cont.size()), got, want, hist_n,
           sam.WindowStart());
  } else if (got.alt_cont != want.alt_cont) {
    Report(ctx, "alt_cont", static_cast<long long>(got.alt_cont.size()),
           static_cast<long long>(want.alt_cont.size()), got, want, hist_n,
           sam.WindowStart());
  }
}

void SyncHist(SessionSam& sam, const std::vector<int>& hist, std::uint32_t n) {
  sam.Sync(n, [&](std::uint32_t i) { return hist[i]; });
}

int ZipfSample(std::mt19937& rng, int vocab) {
  const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
  const int idx = static_cast<int>(static_cast<double>(vocab) * u * u * u);
  return std::min(idx, vocab - 1);
}

void Scenario1Randomized() {
  std::mt19937 rng(1234567u);
  const int vocabs[] = {4, 16, 256, 4096};
  const std::uint32_t hist_len = 1200;
  int queries = 0;
  for (int vocab : vocabs) {
    std::vector<int> hist(hist_len);
    for (std::uint32_t i = 0; i < hist_len; ++i) {
      if ((i % 7u) == 0u) {
        hist[i] = static_cast<int>(rng() % static_cast<std::uint32_t>(vocab));
      } else {
        hist[i] = ZipfSample(rng, vocab);
      }
    }
    SessionSam sam;
    SyncHist(sam, hist, hist_len);
    if (sam.IndexedCount() != hist_len) ++g_failures;
    for (int q = 0; q < 1300; ++q) {
      const std::uint32_t tail_len =
          static_cast<std::uint32_t>(1u + (rng() % 3u));
      std::vector<int> tail(tail_len);
      if ((q & 1) == 0) {
        // Tail copied from the history to produce matches.
        const std::uint32_t pos =
            static_cast<std::uint32_t>(rng() % (hist_len - 4u)) + 4u;
        for (std::uint32_t k = 0; k < tail_len; ++k) {
          tail[tail_len - 1u - k] = hist[pos - k];
        }
      } else {
        for (std::uint32_t k = 0; k < tail_len; ++k) {
          tail[k] = static_cast<int>(rng() % static_cast<std::uint32_t>(vocab));
        }
      }
      const std::uint32_t max_out =
          static_cast<std::uint32_t>(1u + (rng() % 15u));
      const std::uint32_t alt_min = (q % 3 == 0) ? 2u : ((q % 3 == 1) ? 4u : 6u);
      const std::uint32_t max_mlen = (q % 5 == 0) ? 8u : ((q % 5 == 1) ? 16u : 24u);
      CheckQuery("scenario1", sam, hist, hist_len, tail, max_out, max_mlen, alt_min);
      ++queries;
    }
  }
  if (queries < 5000) ++g_failures;
  std::printf("scenario1: %d queries\n", queries);
}

void Scenario2Repetitive() {
  std::vector<int> hist(500, 0);
  for (int i = 0; i < 500; ++i) hist[i] = 0;
  // Insert a few breaks.
  hist[250] = 1;
  hist[251] = 2;
  hist[252] = 1;
  hist[480] = 2;
  SessionSam sam;
  SyncHist(sam, hist, 500);
  for (std::uint32_t max_out : {1u, 2u, 4u, 8u, 15u}) {
    for (std::uint32_t l = 1; l <= 24; ++l) {
      std::vector<int> tail;
      tail.reserve(l);
      for (std::uint32_t k = 0; k < l; ++k) tail.push_back(0);
      CheckQuery("scenario2", sam, hist, 500, tail, max_out, 24u, 4u);
      CheckQuery("scenario2", sam, hist, 500, {}, max_out, l, 4u);
    }
  }
  // Pure run of 500 'a's.
  std::vector<int> pure(500, 0);
  SessionSam sam2;
  SyncHist(sam2, pure, 500);
  for (std::uint32_t l = 1; l <= 24; ++l) {
    std::vector<int> tail(l, 0);
    CheckQuery("scenario2-pure", sam2, pure, 500, tail, 5u, 24u, 4u);
  }
  std::printf("scenario2: done\n");
}

void Scenario3Adversarial() {
  std::vector<int> prefix(45);
  for (int i = 0; i < 45; ++i) prefix[i] = 1000 + i;
  const std::vector<int> suffix = {7, 8, 9, 10};
  const int divergence = 9999;
  std::vector<int> hist;
  hist.insert(hist.end(), prefix.begin(), prefix.end());
  hist.insert(hist.end(), suffix.begin(), suffix.end());
  hist.push_back(divergence);
  hist.insert(hist.end(), prefix.begin(), prefix.end());
  hist.insert(hist.end(), suffix.begin(), suffix.end());
  hist.push_back(divergence);
  hist.insert(hist.end(), prefix.begin(), prefix.end());
  hist.insert(hist.end(), suffix.begin(), suffix.end());
  SessionSam sam;
  SyncHist(sam, hist, static_cast<std::uint32_t>(hist.size()));
  const std::uint32_t n = static_cast<std::uint32_t>(hist.size());
  for (std::uint32_t l = 1; l <= 24; ++l) {
    CheckQuery("scenario3", sam, hist, n, {}, 6u, l, 2u);
    CheckQuery("scenario3", sam, hist, n, {7, 8, 9, 10}, 6u, l, 2u);
  }
  // Also query each length by appending a prefix-tail directly.
  for (std::uint32_t l = 1; l <= 24; ++l) {
    std::vector<int> tail(hist.end() - l, hist.end());
    CheckQuery("scenario3-tail", sam, hist, n, tail, 4u, 24u, 4u);
  }
  // Regression: a unique 12-token match whose 4-token suffix [7,8,9,10] appears
  // earlier with a different next token must remain unambiguous (has_alt=false).
  {
    const std::vector<int> reg_hist = {
        7, 8, 9, 10, 50,
        101, 102, 103, 104, 105, 106, 107, 108, 7, 8, 9, 10, 60, 61, 62};
    const std::vector<int> reg_tail = {
        101, 102, 103, 104, 105, 106, 107, 108, 7, 8, 9, 10};
    SessionSam reg_sam;
    SyncHist(reg_sam, reg_hist, static_cast<std::uint32_t>(reg_hist.size()));
    const SessionSam::Match m1 = reg_sam.Lookup(
        static_cast<std::uint32_t>(reg_hist.size()),
        [&](std::uint32_t i) { return reg_hist[i]; },
        std::span<const int>(reg_tail.data(), reg_tail.size()), 4u, 24u, 4u);
    ++g_checks;
    if (m1.match_len != 12u || m1.has_alt || !m1.alt_cont.empty()) {
      ++g_failures;
      std::printf("scenario3-reg-uniq mismatch: m=%u alt=%d alt_cont=%zu\n",
                  m1.match_len, m1.has_alt ? 1 : 0, m1.alt_cont.size());
    }
    CheckQuery("scenario3-reg-uniq", reg_sam, reg_hist,
               static_cast<std::uint32_t>(reg_hist.size()), reg_tail, 4u, 24u,
               4u);
  }
  // Regression: an 8-token match occurring twice with distinct next tokens
  // 111 != 222 must report has_alt=true with alt_match_len=8.
  {
    const std::vector<int> reg_hist = {
        201, 202, 203, 204, 205, 206, 207, 208, 111, 900,
        201, 202, 203, 204, 205, 206, 207, 208, 222, 901};
    const std::vector<int> reg_tail = {
        201, 202, 203, 204, 205, 206, 207, 208};
    SessionSam reg_sam;
    SyncHist(reg_sam, reg_hist, static_cast<std::uint32_t>(reg_hist.size()));
    const SessionSam::Match m2 = reg_sam.Lookup(
        static_cast<std::uint32_t>(reg_hist.size()),
        [&](std::uint32_t i) { return reg_hist[i]; },
        std::span<const int>(reg_tail.data(), reg_tail.size()), 4u, 24u, 4u);
    ++g_checks;
    if (m2.match_len != 8u || !m2.has_alt || m2.alt_match_len != 8u ||
        m2.cont.empty() || m2.cont[0] != 222 || m2.alt_cont.empty() ||
        m2.alt_cont[0] != 111) {
      ++g_failures;
      std::printf(
          "scenario3-reg-dup mismatch: m=%u alt=%d am=%u c0=%d ac0=%d\n",
          m2.match_len, m2.has_alt ? 1 : 0, m2.alt_match_len,
          m2.cont.empty() ? -1 : m2.cont[0],
          m2.alt_cont.empty() ? -1 : m2.alt_cont[0]);
    }
    CheckQuery("scenario3-reg-dup", reg_sam, reg_hist,
               static_cast<std::uint32_t>(reg_hist.size()), reg_tail, 4u, 24u,
               4u);
  }
  std::printf("scenario3: done\n");
}

void Scenario4Separators() {
  std::vector<int> hist = {1, 2, 3, -1, 1, 2, 3, -2, 4, 5,
                           -1, -1, 6, 7, 8, -1, 6, 7, 8, 6, 7, 8};
  SessionSam sam;
  SyncHist(sam, hist, static_cast<std::uint32_t>(hist.size()));
  const std::uint32_t n = static_cast<std::uint32_t>(hist.size());
  const std::vector<std::vector<int>> tails = {
      {}, {8}, {6, 7, 8}, {-1}, {6, 7, 8, -1}, {3, -1, 1, 2, 3}, {2, 3, -2, 4}};
  for (const auto& tail : tails) {
    for (std::uint32_t max_out : {0u, 1u, 3u, 8u}) {
      CheckQuery("scenario4", sam, hist, n, tail, max_out, 24u, 2u);
    }
  }
  // Consecutive separators at start and middle, plus trailing separator.
  std::vector<int> hist2 = {-1, -2, 5, 5, -1, 5, 5, 5, -2, -2};
  SessionSam sam2;
  SyncHist(sam2, hist2, static_cast<std::uint32_t>(hist2.size()));
  for (const auto& tail : tails) {
    CheckQuery("scenario4b", sam2, hist2, static_cast<std::uint32_t>(hist2.size()),
               tail, 5u, 24u, 2u);
  }
  // All-negative history.
  std::vector<int> neg(10, -1);
  SessionSam sam3;
  SyncHist(sam3, neg, 10);
  CheckQuery("scenario4c", sam3, neg, 10, {}, 4u, 24u, 2u);
  CheckQuery("scenario4c", sam3, neg, 10, {5, 5}, 4u, 24u, 2u);
  std::printf("scenario4: done\n");
}

void Scenario5WindowRotation() {
  const std::uint32_t n_total = 70000;
  std::mt19937 rng(424242u);
  std::vector<int> hist(n_total);
  for (std::uint32_t i = 0; i < n_total; ++i) {
    hist[i] = static_cast<int>(rng() % 8u);
  }
  // Cross-half uniqueness markers.
  std::vector<int> marker(24);
  for (int i = 0; i < 24; ++i) marker[i] = 500 + i;
  const std::uint32_t prev_pos = 40000u;
  for (int i = 0; i < 24; ++i) hist[prev_pos + i] = marker[i];
  hist[prev_pos + 24u] = 100;
  const std::uint32_t active_pos = 66000u;
  for (int i = 0; i < 24; ++i) hist[active_pos + i] = marker[i];
  hist[active_pos + 24u] = 101;

  SessionSam sam;
  const std::uint32_t checkpoints[] = {32768u, 32769u, 32770u, 32775u, 32800u,
                                       65535u, 65536u, 65537u, 65538u, 65540u,
                                       65568u, 70000u};
  std::uint32_t synced = 0;
  for (std::uint32_t cp : checkpoints) {
    SyncHist(sam, hist, cp);
    synced = cp;
    if (sam.IndexedCount() != cp) ++g_failures;
    const std::uint64_t ws = sam.WindowStart();
    if (cp > SessionSam::kWindowTokens &&
        ws + SessionSam::kWindowTokens + SessionSam::kOverlapTokens < cp) {
      ++g_failures;
    }
    if (sam.AllocatedBytes() > 12u * 1024u * 1024u) {
      ++g_failures;
      std::printf("AllocatedBytes too large: %zu at n=%u\n", sam.AllocatedBytes(), cp);
    }
    if (cp == 65536u) {
      std::printf("scenario5: AllocatedBytes at n=65536 = %zu\n", sam.AllocatedBytes());
    }
    for (int q = 0; q < 6; ++q) {
      std::vector<int> tail;
      const int kind = (q + static_cast<int>(cp)) % 4;
      if (kind == 0) {
        tail = {};
      } else if (kind == 1) {
        const std::uint32_t l = 1u + (rng() % 3u);
        for (std::uint32_t k = 0; k < l; ++k) {
          tail.push_back(hist[cp - 1u - k]);
        }
        std::reverse(tail.begin(), tail.end());
      } else if (kind == 2) {
        for (std::uint32_t k = 0; k < 4u; ++k) {
          tail.push_back(static_cast<int>(rng() % 8u));
        }
      } else {
        for (int i = 0; i < 24; ++i) tail.push_back(marker[i]);
      }
      CheckQuery("scenario5", sam, hist, cp, tail, 4u + (rng() % 8u), 24u,
                 (q & 1) ? 4u : 2u);
    }
  }
  (void)synced;

  // Specific cross-half alternate detection query.
  SyncHist(sam, hist, n_total);
  const SessionSam::Match m = sam.Lookup(
      n_total, [&](std::uint32_t i) { return hist[i]; },
      std::span<const int>(marker.data(), marker.size()), 6u, 24u, 4u);
  CheckQuery("scenario5-marker", sam, hist, n_total, marker, 6u, 24u, 4u);
  if (m.match_len != 24u || m.endpos != active_pos + 23u || !m.has_alt ||
      m.alt_endpos != prev_pos + 23u || m.alt_match_len != 24u) {
    ++g_failures;
    std::printf("scenario5 cross-half marker mismatch: m=%u ep=%llu alt=%d am=%u aep=%llu\n",
                m.match_len, static_cast<unsigned long long>(m.endpos),
                m.has_alt ? 1 : 0, m.alt_match_len,
                static_cast<unsigned long long>(m.alt_endpos));
  }
  std::printf("scenario5: AllocatedBytes at n=%u = %zu\n", n_total,
              sam.AllocatedBytes());
}

void Scenario6SyncEdges() {
  // Shrink.
  std::vector<int> hist(5000);
  std::mt19937 rng(777u);
  for (int i = 0; i < 5000; ++i) hist[i] = static_cast<int>(rng() % 32u);
  SessionSam sam;
  SyncHist(sam, hist, 5000);
  CheckQuery("scenario6-pre-shrink", sam, hist, 5000, {hist[4998], hist[4999]}, 5u);
  SyncHist(sam, hist, 3000);
  if (sam.IndexedCount() != 3000u) ++g_failures;
  CheckQuery("scenario6-shrink", sam, hist, 3000, {hist[2998], hist[2999]}, 5u);

  // Tail mutation on the last token.
  std::vector<int> h2(500);
  for (int i = 0; i < 500; ++i) h2[i] = i % 7;
  SessionSam sam2;
  SyncHist(sam2, h2, 500);
  CheckQuery("scenario6-mutate-before", sam2, h2, 500, {h2[499]}, 4u);
  h2[499] = 6;
  SyncHist(sam2, h2, 500);
  if (sam2.IndexedCount() != 500u) ++g_failures;
  CheckQuery("scenario6-mutate-after", sam2, h2, 500, {h2[499]}, 4u);
  CheckQuery("scenario6-mutate-suffix", sam2, h2, 500, {}, 4u);

  // 1,048,576-token cold tail-jump.
  const std::uint32_t big_n = 1048576u;
  std::vector<int> big(big_n);
  for (std::uint32_t i = 0; i < big_n; ++i) {
    big[i] = static_cast<int>((static_cast<std::uint64_t>(i) * 2654435761ull) % 128u);
  }
  SessionSam big_sam;
  const auto t0 = std::chrono::steady_clock::now();
  big_sam.SyncSpan(std::span<const std::int32_t>(
      reinterpret_cast<const std::int32_t*>(big.data()), big.size()));
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("scenario6: 1,048,576-token cold tail-jump = %.3f ms, "
              "AllocatedBytes=%zu, WindowStart=%llu\n",
              ms, big_sam.AllocatedBytes(),
              static_cast<unsigned long long>(big_sam.WindowStart()));
  if (ms >= 100.0) {
    ++g_failures;
    std::printf("cold tail-jump exceeded 100 ms\n");
  }
  if (big_sam.IndexedCount() != big_n) ++g_failures;
  if (big_sam.WindowStart() !=
      big_n - SessionSam::kWindowTokens - SessionSam::kOverlapTokens) {
    ++g_failures;
  }
  if (big_sam.AllocatedBytes() > 12u * 1024u * 1024u) ++g_failures;
  for (int q = 0; q < 8; ++q) {
    std::vector<int> tail;
    const std::uint32_t l = 1u + static_cast<std::uint32_t>(q % 3);
    for (std::uint32_t k = 0; k < l; ++k) {
      tail.push_back(big[big_n - 1u - k]);
    }
    std::reverse(tail.begin(), tail.end());
    CheckQuery("scenario6-cold", big_sam, big, big_n, tail, 6u, 24u, 4u);
  }
  CheckQuery("scenario6-cold-empty", big_sam, big, big_n, {}, 8u, 24u, 4u);

  // Path-independence regression: block-aligned rotation guarantees identical
  // WindowStart() and Lookup results regardless of when Sync() first ran.
  {
    const std::uint32_t total_n = 105000u;
    std::vector<int> seq(total_n);
    std::mt19937 prng(987654u);
    for (std::uint32_t i = 0; i < total_n; ++i) {
      seq[i] = static_cast<int>(prng() % 64u);
    }
    const std::uint32_t marker_pos[3] = {10000u, 40000u, 68000u};
    std::vector<std::vector<int>> markers(3, std::vector<int>(16));
    for (int m = 0; m < 3; ++m) {
      for (int j = 0; j < 16; ++j) {
        markers[m][j] = 5000 + m * 100 + j;
        seq[marker_pos[m] + static_cast<std::uint32_t>(j)] = markers[m][j];
      }
      seq[marker_pos[m] + 16u] = 9000 + m;
    }
    auto check_same = [&](const char* ctx, const SessionSam& a,
                          const SessionSam& b, std::uint32_t n) {
      ++g_checks;
      if (a.WindowStart() != b.WindowStart()) {
        ++g_failures;
        std::printf("MISMATCH [%s] WindowStart: a=%llu b=%llu (n=%u)\n", ctx,
                    static_cast<unsigned long long>(a.WindowStart()),
                    static_cast<unsigned long long>(b.WindowStart()), n);
      }
      for (int m = 0; m < 3; ++m) {
        const auto ma = a.Lookup(
            n, [&](std::uint32_t i) { return seq[i]; },
            std::span<const int>(markers[m].data(), markers[m].size()), 6u, 24u,
            4u);
        const auto mb = b.Lookup(
            n, [&](std::uint32_t i) { return seq[i]; },
            std::span<const int>(markers[m].data(), markers[m].size()), 6u, 24u,
            4u);
        ++g_checks;
        if (ma.match_len != mb.match_len || ma.endpos != mb.endpos ||
            ma.has_alt != mb.has_alt || ma.alt_match_len != mb.alt_match_len ||
            ma.alt_endpos != mb.alt_endpos || ma.cont != mb.cont ||
            ma.alt_cont != mb.alt_cont) {
          ++g_failures;
          Report(ctx, "path-independence-marker", ma.match_len, mb.match_len,
                 ma, mb, n, a.WindowStart());
        }
      }
      for (int q = 0; q < 100; ++q) {
        const std::uint32_t pos =
            static_cast<std::uint32_t>(prng() % (n - 8u)) + 4u;
        const std::uint32_t tlen = 1u + static_cast<std::uint32_t>(q % 4u);
        std::vector<int> tail(tlen);
        for (std::uint32_t k = 0; k < tlen; ++k) {
          tail[tlen - 1u - k] = seq[pos - k];
        }
        const auto ma = a.Lookup(
            n, [&](std::uint32_t i) { return seq[i]; },
            std::span<const int>(tail.data(), tail.size()), 6u, 24u, 4u);
        const auto mb = b.Lookup(
            n, [&](std::uint32_t i) { return seq[i]; },
            std::span<const int>(tail.data(), tail.size()), 6u, 24u, 4u);
        ++g_checks;
        if (ma.match_len != mb.match_len || ma.endpos != mb.endpos ||
            ma.has_alt != mb.has_alt || ma.alt_match_len != mb.alt_match_len ||
            ma.alt_endpos != mb.alt_endpos || ma.cont != mb.cont ||
            ma.alt_cont != mb.alt_cont) {
          ++g_failures;
          Report(ctx, "path-independence-rand", ma.match_len, mb.match_len, ma,
                 mb, n, a.WindowStart());
        }
      }
    };

    // TP2 exact scenario: Rank 0 activates at 70,000 -> 70,001 -> 70,050 while
    // Rank 1 cold-activates at 70,050.
    SessionSam sam_r0, sam_r1;
    SyncHist(sam_r0, seq, 70000u);
    SyncHist(sam_r0, seq, 70001u);
    SyncHist(sam_r0, seq, 70050u);
    SyncHist(sam_r1, seq, 70050u);
    if (sam_r0.WindowStart() != 32736u || sam_r1.WindowStart() != 32736u) {
      ++g_failures;
      std::printf("path-independence 70050 WindowStart: r0=%llu r1=%llu\n",
                  static_cast<unsigned long long>(sam_r0.WindowStart()),
                  static_cast<unsigned long long>(sam_r1.WindowStart()));
    }
    check_same("scenario6-tp2-70050", sam_r0, sam_r1, 70050u);

    // Incremental 0 -> ... -> 105,000 vs cold 105,000.
    SessionSam sam_inc, sam_cold;
    for (std::uint32_t step : {1000u, 32768u, 50000u, 65536u, 98304u, total_n}) {
      SyncHist(sam_inc, seq, step);
    }
    SyncHist(sam_cold, seq, total_n);
    check_same("scenario6-inc-vs-cold-105k", sam_inc, sam_cold, total_n);
  }
}

void Scenario7Tiny() {
  SessionSam fresh;
  if (!fresh.Empty() || fresh.IndexedCount() != 0u || fresh.AllocatedBytes() != 0u) {
    ++g_failures;
    std::printf("fresh SessionSam is not zero-cost\n");
  }
  CheckQuery("scenario7-fresh", fresh, {}, 0, {}, 4u);
  fresh.SyncSpan(std::span<const std::int32_t>{});
  if (!fresh.Empty() || fresh.AllocatedBytes() != 0u) ++g_failures;

  for (std::uint32_t n = 1; n <= 3; ++n) {
    for (int variant = 0; variant < 4; ++variant) {
      std::vector<int> hist(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        if (variant == 0) hist[i] = static_cast<int>(i);
        else if (variant == 1) hist[i] = -1;
        else if (variant == 2) hist[i] = (i & 1u) ? -2 : 3;
        else hist[i] = 3;
      }
      SessionSam sam;
      SyncHist(sam, hist, n);
      if (sam.Empty() != (n == 0u)) ++g_failures;
      if (sam.IndexedCount() != n) ++g_failures;
      CheckQuery("scenario7-tiny", sam, hist, n, {}, 0u);
      CheckQuery("scenario7-tiny", sam, hist, n, {}, 4u);
      CheckQuery("scenario7-tiny", sam, hist, n, {hist[n - 1u]}, 0u);
      CheckQuery("scenario7-tiny", sam, hist, n, {hist[n - 1u]}, 4u);
      CheckQuery("scenario7-tiny", sam, hist, n, {3, 3}, 4u);
      CheckQuery("scenario7-tiny", sam, hist, n, {-1, 3}, 4u);
    }
  }
  // Explicit empty tail and max_out=0 on a small non-empty history.
  std::vector<int> h = {1, 2, 1, 2, 3, 1, 2};
  SessionSam sam;
  SyncHist(sam, h, static_cast<std::uint32_t>(h.size()));
  CheckQuery("scenario7", sam, h, static_cast<std::uint32_t>(h.size()), {}, 0u);
  CheckQuery("scenario7", sam, h, static_cast<std::uint32_t>(h.size()), {1, 2}, 0u);
  std::printf("scenario7: done\n");
}

void TestStep42SharedCorpusAndDualBranch() {
  using gufo::models::hy4_flash::SharedNgramCorpus;
  auto check = [&](const char* what, bool ok) {
    ++g_checks;
    if (!ok) {
      ++g_failures;
      std::printf("step42 %s failed\n", what);
    }
  };

  // 1. 24-token premature-break regression.
  {
    std::vector<std::int32_t> prefix;
    for (int i = 0; i < 24; ++i) prefix.push_back(1000 + i);
    std::vector<std::int32_t> run_a = prefix;
    run_a.insert(run_a.end(), {101, 102, 103});
    std::vector<std::int32_t> run_b = prefix;
    run_b.insert(run_b.end(), {201, 202, 203});
    SharedNgramCorpus corpus;
    corpus.IngestTokens(run_a);
    corpus.IngestTokens(run_b);
    const auto legacy = corpus.Lookup(prefix, 24u, false);
    check("24tok legacy unique",
          legacy.Unique() && legacy.match_len == 24u);
    const auto filtered = corpus.Lookup(prefix, 24u, true);
    check("24tok filtered match_len", filtered.match_len == 24u);
    check("24tok filtered not unique", !filtered.Unique());
    check("24tok filtered alt_len", filtered.alt_len == 24u);
    const auto cont = corpus.Continuation(filtered.pos, 8u);
    check("24tok filtered cont",
          cont == std::vector<int>({201, 202, 203}));
    const auto alt = corpus.Continuation(filtered.alt_pos, 8u);
    check("24tok filtered alt cont",
          alt == std::vector<int>({101, 102, 103}));
  }

  // 2. Short noise-collision filter in both probe orders.
  {
    std::vector<std::int32_t> q;
    for (int i = 0; i < 24; ++i) q.push_back(100 + i);
    for (int noise_len : {4, 6}) {
      for (bool noise_first : {true, false}) {
        std::vector<std::int32_t> noise;
        noise.push_back(556);
        for (int i = 24 - noise_len; i < 24; ++i) noise.push_back(q[i]);
        noise.push_back(999);
        std::vector<std::int32_t> exact;
        for (int i = 6; i < 24; ++i) exact.push_back(q[i]);
        exact.push_back(777);
        SharedNgramCorpus corpus;
        if (noise_first) {
          corpus.IngestTokens(noise);
          corpus.IngestTokens(exact);
        } else {
          corpus.IngestTokens(exact);
          corpus.IngestTokens(noise);
        }
        const auto m = corpus.Lookup(q, 24u, true);
        check("noise filtered match_len", m.match_len == 18u);
        check("noise filtered unique", m.Unique());
        check("noise filtered alt_len", m.alt_len == 0u);
      }
    }
    // Genuine 17-token alternate survives the filter.
    for (bool alt_first : {true, false}) {
      std::vector<std::int32_t> primary;
      for (int i = 6; i < 24; ++i) primary.push_back(q[i]);
      primary.push_back(777);
      std::vector<std::int32_t> alternate;
      for (int i = 7; i < 24; ++i) alternate.push_back(q[i]);
      alternate.push_back(888);
      SharedNgramCorpus corpus;
      if (alt_first) {
        corpus.IngestTokens(alternate);
        corpus.IngestTokens(primary);
      } else {
        corpus.IngestTokens(primary);
        corpus.IngestTokens(alternate);
      }
      const auto m = corpus.Lookup(q, 24u, true);
      check("genuine alt match_len", m.match_len == 18u);
      check("genuine alt not unique", !m.Unique());
      check("genuine alt alt_len", m.alt_len == 17u);
      const auto alt = corpus.Continuation(m.alt_pos, 3u);
      check("genuine alt cont", !alt.empty() && alt[0] == 888);
      const auto cont = corpus.Continuation(m.pos, 3u);
      check("genuine primary cont", !cont.empty() && cont[0] == 777);
    }
  }

  // 3. Continues() seam check and prompt-tail corpus seeding.
  {
    SharedNgramCorpus corpus;
    int tag = 0;
    check("continues fresh false", !corpus.Continues(&tag, 0u));
    std::vector<std::int32_t> prompt;
    for (int i = 0; i < 24; ++i) prompt.push_back(400 + i);
    corpus.IngestContinuation(&tag, 0u, prompt);
    check("continues contiguous true", corpus.Continues(&tag, 24u));
    check("continues wrong pos false", !corpus.Continues(&tag, 23u));
    int other_tag = 0;
    check("continues tag mismatch false",
          !corpus.Continues(&other_tag, 24u));
    const std::vector<std::int32_t> fed = {301, 302, 303};
    corpus.IngestContinuation(&tag, 24u, fed);
    check("continues after fed", corpus.Continues(&tag, 27u));

    SharedNgramCorpus seeded_corpus;
    int state_tag = 0;
    std::vector<std::int32_t> seeded = prompt;
    seeded.insert(seeded.end(), fed.begin(), fed.end());
    seeded_corpus.IngestContinuation(&state_tag, 0u, seeded);
    const auto hit = seeded_corpus.Lookup(prompt, 24u, true);
    check("seeded prompt tail match_len", hit.match_len == 24u);
    const auto cont = seeded_corpus.Continuation(hit.pos, 8u);
    check("seeded prompt tail cont",
          cont == std::vector<int>({301, 302, 303}));
  }
}

}  // namespace

int main() {
  Scenario1Randomized();
  Scenario2Repetitive();
  Scenario3Adversarial();
  Scenario4Separators();
  Scenario5WindowRotation();
  Scenario6SyncEdges();
  Scenario7Tiny();
  TestStep42SharedCorpusAndDualBranch();
  std::printf("checks=%lld failures=%d\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
