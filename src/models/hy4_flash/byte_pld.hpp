#ifndef GUFO_MODELS_HY4_FLASH_BYTE_PLD_HPP_
#define GUFO_MODELS_HY4_FLASH_BYTE_PLD_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::hy4_flash {

namespace detail {

inline std::uint64_t Fnv1a64(std::string_view s) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (const char c : s) {
    h ^= static_cast<unsigned char>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace detail

// Compact vocabulary byte table with exact-piece lookup and token-healing
// fallback for byte-aligned prompt lookup decoding.
class VocabByteTable {
 public:
  using RawEncodeFn = std::function<std::vector<int>(std::string_view)>;

  struct HtEntry {
    std::uint64_t hash{0};
    std::int32_t tok{-1};
  };

  struct HealCacheEntry {
    std::uint64_t hash{0};
    std::uint8_t len{0};
    std::uint8_t ok{0};
    std::uint8_t count{0};
    std::array<char, 24> key{};
    std::array<std::int32_t, 3> toks{};
  };

  void Clear() noexcept {
    blob_.clear();
    offsets_.clear();
    valid_.clear();
    piece_ht_.clear();
    raw_encode_ = nullptr;
    heal_cache_.fill(HealCacheEntry{});
  }

  void Build(std::span<const std::string> pieces,
             std::span<const std::uint8_t> valid_mask,
             RawEncodeFn raw_encode = {}) {
    Clear();
    if (pieces.empty() || valid_mask.size() != pieces.size()) return;

    std::uint64_t total_bytes = 0;
    std::size_t valid_count = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (valid_mask[i] != 0 && !pieces[i].empty() &&
          pieces[i].size() <= 64u) {
        total_bytes += pieces[i].size();
        ++valid_count;
      }
    }
    if (total_bytes > 0xFFFFFFFFULL) return;

    blob_.reserve(static_cast<std::size_t>(total_bytes));
    offsets_.resize(pieces.size() + 1u);
    valid_.resize(pieces.size(), 0);
    offsets_[0] = 0;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      const bool ok = valid_mask[i] != 0 && !pieces[i].empty() &&
                      pieces[i].size() <= 64u;
      offsets_[i] = static_cast<std::uint32_t>(blob_.size());
      if (ok) {
        valid_[i] = 1;
        blob_.append(pieces[i].data(), pieces[i].size());
      }
      offsets_[i + 1u] = static_cast<std::uint32_t>(blob_.size());
    }

    std::size_t cap = 16u;
    const std::size_t need =
        std::max<std::size_t>(16u, 2u * valid_count);
    while (cap < need) cap <<= 1u;
    piece_ht_.assign(cap, HtEntry{});
    const std::size_t mask = cap - 1u;

    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (valid_[i] == 0) continue;
      const std::string_view s = Piece(static_cast<std::int32_t>(i));
      const std::uint64_t h = detail::Fnv1a64(s);
      std::size_t slot = static_cast<std::size_t>(h) & mask;
      for (;;) {
        HtEntry& e = piece_ht_[slot];
        if (e.tok < 0) {
          e.hash = h;
          e.tok = static_cast<std::int32_t>(i);
          break;
        }
        if (e.hash == h &&
            Piece(e.tok) == s) {
          // Duplicate byte string: keep the lowest token id (first inserted).
          break;
        }
        slot = (slot + 1u) & mask;
      }
    }

    raw_encode_ = std::move(raw_encode);
  }

  [[nodiscard]] bool Ready() const noexcept {
    return !valid_.empty() && !piece_ht_.empty();
  }

  [[nodiscard]] std::size_t Size() const noexcept { return valid_.size(); }

  [[nodiscard]] bool IsValid(std::int32_t tok) const noexcept {
    return tok >= 0 && static_cast<std::size_t>(tok) < valid_.size() &&
           valid_[static_cast<std::size_t>(tok)] != 0;
  }

  [[nodiscard]] std::string_view Piece(std::int32_t tok) const noexcept {
    if (!IsValid(tok)) return {};
    const std::size_t idx = static_cast<std::size_t>(tok);
    const std::uint32_t begin = offsets_[idx];
    const std::uint32_t end = offsets_[idx + 1u];
    return std::string_view(blob_.data() + begin,
                            static_cast<std::size_t>(end - begin));
  }

  [[nodiscard]] std::int32_t FindExactPiece(std::string_view s) const noexcept {
    if (!Ready() || s.empty() || s.size() > 64u) return -1;
    const std::uint64_t h = detail::Fnv1a64(s);
    const std::size_t mask = piece_ht_.size() - 1u;
    std::size_t slot = static_cast<std::size_t>(h) & mask;
    for (;;) {
      const HtEntry& e = piece_ht_[slot];
      if (e.tok < 0) return -1;
      if (e.hash == h && Piece(e.tok) == s) return e.tok;
      slot = (slot + 1u) & mask;
    }
  }

  [[nodiscard]] bool HealSuffix(std::string_view rem,
                                std::vector<int>* out_healed) const {
    if (out_healed != nullptr) out_healed->clear();
    if (!Ready() || out_healed == nullptr || rem.empty() ||
        rem.size() > 24u) {
      return false;
    }

    if (raw_encode_) {
      const std::uint64_t h = detail::Fnv1a64(rem);
      const std::size_t slot = static_cast<std::size_t>(h) & 511u;
      bool need_call = false;
      {
        std::lock_guard<std::mutex> lock(cache_mu_);
        const HealCacheEntry& e = heal_cache_[slot];
        const bool hit = e.len == rem.size() && e.hash == h &&
                         std::memcmp(e.key.data(), rem.data(), rem.size()) == 0;
        if (hit) {
          if (e.ok != 0 && e.count >= 1u && e.count <= 3u) {
            out_healed->assign(
                e.toks.begin(),
                e.toks.begin() + static_cast<std::ptrdiff_t>(e.count));
            return true;
          }
        } else {
          need_call = true;
        }
      }

      if (need_call) {
        std::vector<int> raw = raw_encode_(rem);
        const bool ok = VerifyTokens(
            rem, std::span<const int>(raw.data(), raw.size()));
        {
          std::lock_guard<std::mutex> lock(cache_mu_);
          HealCacheEntry& e = heal_cache_[slot];
          e = HealCacheEntry{};
          e.hash = h;
          e.len = static_cast<std::uint8_t>(rem.size());
          e.ok = ok ? 1u : 0u;
          e.count = ok ? static_cast<std::uint8_t>(raw.size()) : 0u;
          std::memcpy(e.key.data(), rem.data(), rem.size());
          if (ok) {
            for (std::size_t k = 0; k < raw.size(); ++k) {
              e.toks[k] = static_cast<std::int32_t>(raw[k]);
            }
          }
        }
        if (ok) {
          out_healed->assign(raw.begin(), raw.end());
          return true;
        }
      }
    }

    // Step 2: exact piece-table splitting fallback.
    const std::int32_t p1 = FindExactPiece(rem);
    if (p1 >= 0) {
      out_healed->push_back(p1);
      return true;
    }

    if (rem.size() >= 2u) {
      for (std::size_t l1 = rem.size() - 1u; l1 >= 1u; --l1) {
        const std::int32_t a = FindExactPiece(rem.substr(0, l1));
        if (a < 0) continue;
        const std::int32_t b = FindExactPiece(rem.substr(l1));
        if (b >= 0) {
          out_healed->push_back(a);
          out_healed->push_back(b);
          return true;
        }
      }
    }

    if (rem.size() >= 3u) {
      for (std::size_t l1 = rem.size() - 2u; l1 >= 1u; --l1) {
        const std::int32_t a = FindExactPiece(rem.substr(0, l1));
        if (a < 0) continue;
        for (std::size_t l2 = rem.size() - l1 - 1u; l2 >= 1u; --l2) {
          const std::int32_t b = FindExactPiece(rem.substr(l1, l2));
          if (b < 0) continue;
          const std::int32_t c = FindExactPiece(rem.substr(l1 + l2));
          if (c >= 0) {
            out_healed->push_back(a);
            out_healed->push_back(b);
            out_healed->push_back(c);
            return true;
          }
        }
      }
    }

    return false;
  }

 private:
  [[nodiscard]] bool VerifyTokens(
      std::string_view rem, std::span<const int> toks) const noexcept {
    if (toks.empty() || toks.size() > 3u) return false;
    std::size_t pos = 0;
    for (const int t : toks) {
      if (t < 0 || !IsValid(static_cast<std::int32_t>(t))) return false;
      const std::string_view sv = Piece(static_cast<std::int32_t>(t));
      if (sv.size() > rem.size() - pos) return false;
      if (sv.size() != 0u &&
          std::memcmp(rem.data() + pos, sv.data(), sv.size()) != 0) {
        return false;
      }
      pos += sv.size();
    }
    return pos == rem.size();
  }

  std::string blob_;
  std::vector<std::uint32_t> offsets_;
  std::vector<std::uint8_t> valid_;
  std::vector<HtEntry> piece_ht_;
  RawEncodeFn raw_encode_;
  mutable std::mutex cache_mu_;
  mutable std::array<HealCacheEntry, 512> heal_cache_{};
};

// Byte-level session index for token-healing byte-aligned prompt lookup.
struct SessionByteIndex {
  static constexpr std::uint32_t kBuckets = 32768u;
  static constexpr std::size_t kMaxQueryBytes = 96u;
  static constexpr std::size_t kMaxDeltaBytes = 20u;
  static constexpr std::uint32_t kMaxProbesPerShift = 20u;

  struct ByteMatch {
    std::uint32_t match_bytes{0};
    std::uint32_t non_ws_bytes{0};
    std::uint32_t equiv_mlen{0};
    bool subtoken_healed{false};
    std::vector<int> cont;
    std::vector<int> alt_cont;
  };

  std::string bytes_;
  std::vector<std::uint32_t> tok_byte_off_{0u};
  std::vector<std::uint32_t> tok_seg_;
  std::vector<std::uint32_t> tok_seg_min_byte_;
  std::uint32_t seg_start_byte_{0u};
  std::vector<std::int32_t> head_;
  std::vector<std::int32_t> prev_;
  std::uint32_t synced_tokens_{0u};
  std::int32_t last_tok_{-1};
  std::uint32_t cur_seg_{0u};

  static std::uint32_t Hash8(const char* p) noexcept {
    std::uint64_t v = 0;
    std::memcpy(&v, p, 8);
    v ^= v >> 30;
    v *= 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 27;
    v *= 0x94d049bb133111ebULL;
    v ^= v >> 31;
    return static_cast<std::uint32_t>(v);
  }

  [[nodiscard]] std::uint32_t SyncedCount() const noexcept {
    return synced_tokens_;
  }

  void Reset() noexcept {
    bytes_.clear();
    tok_byte_off_.assign(1u, 0u);
    tok_seg_.clear();
    tok_seg_min_byte_.clear();
    seg_start_byte_ = 0u;
    head_.clear();
    prev_.clear();
    synced_tokens_ = 0u;
    last_tok_ = -1;
    cur_seg_ = 0u;
  }

  template <typename TokenAtFn>
  void Sync(const VocabByteTable& vocab, std::uint32_t n_tokens,
            TokenAtFn&& token_at) {
    if (!vocab.Ready()) {
      Reset();
      return;
    }
    if (n_tokens < synced_tokens_ ||
        (synced_tokens_ > 0u &&
         token_at(synced_tokens_ - 1u) != last_tok_)) {
      Reset();
    }
    if (n_tokens == 0u) {
      tok_byte_off_.assign(1u, 0u);
      synced_tokens_ = 0u;
      last_tok_ = -1;
      return;
    }
    if (head_.empty()) head_.assign(kBuckets, -1);
    if (tok_byte_off_.empty()) tok_byte_off_.assign(1u, 0u);

    tok_byte_off_.resize(static_cast<std::size_t>(n_tokens) + 1u);
    tok_seg_.resize(n_tokens, ~std::uint32_t{0});
    tok_seg_min_byte_.resize(n_tokens, 0u);
    prev_.resize(n_tokens, -1);

    for (std::uint32_t i = synced_tokens_; i < n_tokens; ++i) {
      const std::int32_t t = static_cast<std::int32_t>(token_at(i));
      const std::size_t si = static_cast<std::size_t>(i);
      if (t < 0 || !vocab.IsValid(t)) {
        tok_seg_[si] = ~std::uint32_t{0};
        prev_[si] = -1;
        ++cur_seg_;
        seg_start_byte_ = static_cast<std::uint32_t>(bytes_.size());
        tok_byte_off_[si + 1u] = seg_start_byte_;
        tok_seg_min_byte_[si] = seg_start_byte_;
      } else {
        const std::uint32_t start_b =
            static_cast<std::uint32_t>(bytes_.size());
        if (static_cast<std::uint64_t>(start_b) >=
            static_cast<std::uint64_t>(seg_start_byte_) + 16u) {
          const std::uint32_t b =
              Hash8(bytes_.data() + start_b - 8u) & (kBuckets - 1u);
          prev_[si] = head_[b];
          head_[b] = static_cast<std::int32_t>(i);
        } else {
          prev_[si] = -1;
        }
        const std::string_view piece = vocab.Piece(t);
        if (static_cast<std::uint64_t>(bytes_.size()) + piece.size() >
            0xFFFFFFFFULL) {
          Reset();
          return;
        }
        bytes_.append(piece.data(), piece.size());
        tok_seg_[si] = cur_seg_;
        tok_seg_min_byte_[si] = seg_start_byte_;
        tok_byte_off_[si + 1u] =
            static_cast<std::uint32_t>(bytes_.size());
      }
    }
    synced_tokens_ = n_tokens;
    last_tok_ = static_cast<std::int32_t>(token_at(n_tokens - 1u));
  }

  template <typename TokenAtFn>
  [[nodiscard]] ByteMatch Lookup(const VocabByteTable& vocab,
                                 std::uint32_t hist_n, TokenAtFn&& token_at,
                                 std::span<const int> tail,
                                 std::uint32_t max_out,
                                 std::uint32_t min_match_bytes = 28u,
                                 std::uint32_t min_non_ws_bytes = 8u,
                                 bool require_bpe_divergence = false) const {
    if (!vocab.Ready() || max_out == 0u || tail.empty() || hist_n < 4u ||
        synced_tokens_ != hist_n || head_.empty()) {
      return {};
    }

    char qbuf[kMaxQueryBytes];
    std::size_t q_len = 0;
    const std::size_t total =
        static_cast<std::size_t>(hist_n) + tail.size();
    for (std::size_t k = 0; k < total && q_len < kMaxQueryBytes; ++k) {
      const std::size_t idx = total - 1u - k;
      int tok;
      if (idx >= hist_n) {
        tok = tail[idx - hist_n];
      } else {
        tok = token_at(static_cast<std::uint32_t>(idx));
      }
      if (tok < 0 || !vocab.IsValid(static_cast<std::int32_t>(tok))) break;
      const std::string_view piece =
          vocab.Piece(static_cast<std::int32_t>(tok));
      const std::size_t remain = kMaxQueryBytes - q_len;
      const std::size_t take = std::min(piece.size(), remain);
      if (take == 0u) break;
      const std::size_t dst = kMaxQueryBytes - q_len - take;
      std::memcpy(qbuf + dst, piece.data() + (piece.size() - take), take);
      q_len += take;
    }
    const char* q_ptr = qbuf + (kMaxQueryBytes - q_len);
    const std::size_t min_q = std::max<std::size_t>(
        static_cast<std::size_t>(min_match_bytes), 16u);
    if (q_len < min_q) return {};

    std::uint32_t best_bytes = 0;
    std::uint32_t best_non_ws = 0;
    std::size_t best_delta = 0;
    std::uint32_t best_pos = 0;
    std::vector<int> best_cont;

    std::uint32_t alt_bytes = 0;
    std::vector<int> alt_cont;

    const std::size_t max_delta =
        std::min<std::size_t>(kMaxDeltaBytes, q_len - 16u);
    for (std::size_t delta = 0; delta <= max_delta; ++delta) {
      const std::uint32_t b =
          Hash8(q_ptr + q_len - delta - 8u) & (kBuckets - 1u);
      std::int32_t p = head_[b];
      std::uint32_t probes = 0;
      while (p >= 0 && probes < kMaxProbesPerShift) {
        ++probes;
        const std::uint32_t up = static_cast<std::uint32_t>(p);
        p = up < prev_.size() ? prev_[up] : -1;
        if (up >= hist_n || tok_seg_[up] == ~std::uint32_t{0}) continue;

        const std::uint32_t p_off = tok_byte_off_[up];
        const std::uint32_t p_end = tok_byte_off_[up + 1u];
        const std::uint32_t p_len = p_end - p_off;
        if (delta > 0u) {
          if (static_cast<std::size_t>(p_len) <= delta) continue;
          if (std::memcmp(bytes_.data() + p_off,
                          q_ptr + q_len - delta, delta) != 0) {
            continue;
          }
        }
        const std::uint32_t min_b = tok_seg_min_byte_[up];
        if (p_off < min_b) continue;
        const std::size_t max_back = std::min<std::size_t>(
            static_cast<std::size_t>(p_off - min_b), q_len - delta);
        std::size_t back = 0;
        while (back < max_back &&
               bytes_[p_off - 1u - back] ==
                   q_ptr[q_len - delta - 1u - back]) {
          ++back;
        }
        const std::uint32_t mbytes =
            static_cast<std::uint32_t>(back + delta);
        if (mbytes < min_match_bytes) continue;

        std::uint32_t non_ws = 0;
        const std::size_t mstart = q_len - mbytes;
        for (std::size_t j = mstart; j < q_len; ++j) {
          const char c = q_ptr[j];
          if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r')) {
            ++non_ws;
          }
        }
        if (non_ws < min_non_ws_bytes) continue;

        if (require_bpe_divergence && delta == 0u) {
          std::size_t exact_tok_bytes = 0;
          for (std::size_t k = 0; k < up && k < total; ++k) {
            const std::uint32_t h_idx = up - 1u - static_cast<std::uint32_t>(k);
            if (tok_seg_[h_idx] == ~std::uint32_t{0}) break;
            const std::size_t q_idx = total - 1u - k;
            const int ht = token_at(h_idx);
            const int qt = (q_idx >= hist_n)
                               ? tail[q_idx - hist_n]
                               : token_at(static_cast<std::uint32_t>(q_idx));
            if (ht < 0 || qt < 0 ||
                !vocab.IsValid(static_cast<std::int32_t>(ht)) ||
                !vocab.IsValid(static_cast<std::int32_t>(qt)) || ht != qt) {
              break;
            }
            exact_tok_bytes +=
                vocab.Piece(static_cast<std::int32_t>(ht)).size();
            if (exact_tok_bytes >= mbytes) break;
          }
          if (exact_tok_bytes + 6u > static_cast<std::size_t>(mbytes)) {
            continue;
          }
        }

        std::vector<int> cand_cont;
        if (delta == 0u) {
          for (std::uint32_t idx = up;
               cand_cont.size() < max_out && idx < hist_n; ++idx) {
            if (tok_seg_[idx] == ~std::uint32_t{0}) break;
            const int t = token_at(idx);
            if (t < 0 || !vocab.IsValid(static_cast<std::int32_t>(t))) break;
            cand_cont.push_back(t);
          }
        } else {
          const std::string_view rem(
              bytes_.data() + p_off + delta,
              static_cast<std::size_t>(p_len) - delta);
          if (!vocab.HealSuffix(rem, &cand_cont)) continue;
          if (cand_cont.size() > max_out) cand_cont.resize(max_out);
          for (std::uint32_t idx = up + 1u;
               cand_cont.size() < max_out && idx < hist_n; ++idx) {
            if (tok_seg_[idx] == ~std::uint32_t{0}) break;
            const int t = token_at(idx);
            if (t < 0 || !vocab.IsValid(static_cast<std::int32_t>(t))) break;
            cand_cont.push_back(t);
          }
        }
        if (cand_cont.empty()) continue;

        const bool better =
            best_bytes == 0u || mbytes > best_bytes ||
            (mbytes == best_bytes && delta == 0u && best_delta > 0u) ||
            (mbytes == best_bytes && delta == best_delta && up > best_pos);
        if (better) {
          if (best_bytes > 0u && !best_cont.empty() &&
              !cand_cont.empty() && best_cont[0] != cand_cont[0] &&
              best_bytes >= alt_bytes) {
            alt_bytes = best_bytes;
            alt_cont = best_cont;
          }
          best_bytes = mbytes;
          best_non_ws = non_ws;
          best_delta = delta;
          best_pos = up;
          best_cont = std::move(cand_cont);
        } else if (!best_cont.empty() && !cand_cont.empty() &&
                   cand_cont[0] != best_cont[0] &&
                   mbytes > alt_bytes) {
          alt_bytes = mbytes;
          alt_cont = std::move(cand_cont);
        }
      }
    }

    ByteMatch out;
    if (best_bytes == 0u) return out;
    out.match_bytes = best_bytes;
    out.non_ws_bytes = best_non_ws;
    out.subtoken_healed = (best_delta > 0u);
    out.cont = std::move(best_cont);
    if (alt_bytes > 0u && alt_bytes + 4u >= best_bytes &&
        !alt_cont.empty() && !out.cont.empty() &&
        alt_cont[0] != out.cont[0]) {
      const std::size_t cap = std::min<std::size_t>(
          std::min<std::size_t>(static_cast<std::size_t>(max_out), 3u),
          alt_cont.size());
      out.alt_cont.assign(
          alt_cont.begin(),
          alt_cont.begin() + static_cast<std::ptrdiff_t>(cap));
    }
    out.equiv_mlen = std::min<std::uint32_t>(
        24u, std::max<std::uint32_t>(8u, best_bytes / 3u));
    return out;
  }
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_BYTE_PLD_HPP_
