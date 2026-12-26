#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace gufo::models::hy4_flash {

// Windowed online Suffix Automaton (double-buffered 2 x 32,768 = 65,536 tokens)
// for exact O(L) prompt/session suffix lookup without 64-probe hash-chain
// truncation. Negative tokens act as hard segment separators (e.g., vision
// image spans) and are never indexed into transitions or returned as
// continuations.
class SessionSam {
 public:
  static constexpr std::uint32_t kHalfTokens = 32768u;
  static constexpr std::uint32_t kWindowTokens = 2u * kHalfTokens;
  static constexpr std::uint32_t kOverlapTokens = 32u;
  static constexpr std::uint32_t kMaxMatchLen = 24u;
  static constexpr std::uint32_t kShortTrackMaxLen = 25u;

  struct Match {
    std::uint32_t match_len{0};
    std::uint64_t endpos{0};       // absolute index of matched suffix's last token
    std::uint64_t alt_endpos{0};   // absolute index of alternate occurrence (if any)
    bool has_alt{false};           // true when another occurrence >= max(alt_min_mlen, match_len) has a different next token
    std::uint32_t alt_match_len{0};
    std::vector<std::int32_t> cont;
    std::vector<std::int32_t> alt_cont;
  };

  void Reset() noexcept;
  [[nodiscard]] bool Empty() const noexcept;
  [[nodiscard]] std::uint64_t IndexedCount() const noexcept;
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept;

  // Incrementally syncs the automaton with `tokens`, reading sanitized tokens
  // via `token_at(std::uint32_t idx) -> std::int32_t` (negative = separator).
  // Handles shrinking, tail mutation, and cold jumps > kWindowTokens by
  // resetting and indexing only the trailing kWindowTokens window.
  template <typename TokenAt>
  void Sync(std::uint32_t n, TokenAt&& token_at);

  // Convenience wrapper when tokens are already in a contiguous span.
  void SyncSpan(std::span<const std::int32_t> tokens);

  // Looks up the longest exact suffix match ending at the last token of `tail`
  // (combined view: history `[0..hist_n)` + `tail`). Only positions `p` with
  // `p + 1 < hist_n` and `token_at(p + 1) >= 0` are eligible continuations.
  // Alternate occurrences are tracked when `match_len >= max(alt_min_mlen,
  // primary match_len)` and their immediate next token differs from the primary
  // continuation's first token. Continuation stops at a negative separator or
  // `max_out` tokens.
  // `alt_cont` is populated with at most `min(max_out, 3u)` tokens when found.
  template <typename TokenAt>
  [[nodiscard]] Match Lookup(std::uint32_t hist_n,
                             TokenAt&& token_at,
                             std::span<const int> tail,
                             std::uint32_t max_out,
                             std::uint32_t max_mlen = kMaxMatchLen,
                             std::uint32_t alt_min_mlen = 4u) const;

  // Oldest absolute position still represented by the live window.
  [[nodiscard]] std::uint64_t WindowStart() const noexcept;

 private:
  static constexpr std::uint64_t kNoPos = ~std::uint64_t{0};
  static constexpr std::uint32_t kMaxStates = 2u * (kHalfTokens + kOverlapTokens) + 5u;
  static constexpr std::uint32_t kMaxEdges = 100000u;

  struct Node {
    std::int32_t link{-1};
    std::uint32_t len{0};
    std::uint64_t last_endpos{kNoPos};
    std::uint64_t alt_endpos{kNoPos};
    std::int32_t last_next_tok{-1};
    std::int32_t alt_next_tok{-1};
    std::int32_t inline_tok{-1};
    std::int32_t inline_to{-1};
    std::int32_t extra_head{-1};
    std::uint32_t out_deg{0};
  };

  struct Edge {
    std::int32_t tok;
    std::int32_t to;
    std::int32_t next;
  };

  class RootMap {
   public:
    static constexpr std::int32_t kEmpty = -1;

    struct Entry {
      std::int32_t key{kEmpty};
      std::int32_t val{-1};
    };

    [[nodiscard]] std::int32_t Find(std::int32_t tok) const noexcept {
      if (table_.empty()) return -1;
      const std::uint32_t mask = static_cast<std::uint32_t>(table_.size() - 1u);
      std::uint32_t h = Hash(tok) & mask;
      for (;;) {
        const Entry& e = table_[h];
        if (e.key == kEmpty) return -1;
        if (e.key == tok) return e.val;
        h = (h + 1u) & mask;
      }
    }

    void Set(std::int32_t tok, std::int32_t val) {
      if (table_.empty()) {
        table_.assign(16u, Entry{});
      } else if ((size_ + 1u) * 2u > table_.size()) {
        // Only grow when the key is not already present.
        bool found = false;
        {
          const std::uint32_t mask = static_cast<std::uint32_t>(table_.size() - 1u);
          std::uint32_t h = Hash(tok) & mask;
          for (;;) {
            const Entry& e = table_[h];
            if (e.key == kEmpty) break;
            if (e.key == tok) {
              found = true;
              break;
            }
            h = (h + 1u) & mask;
          }
        }
        if (found) {
          InsertOrUpdate(tok, val);
          return;
        }
        Grow();
      }
      InsertOrUpdate(tok, val);
    }

    void Release() noexcept {
      std::vector<Entry>().swap(table_);
      size_ = 0;
    }

    [[nodiscard]] std::size_t AllocatedBytes() const noexcept {
      return table_.capacity() * sizeof(Entry);
    }

   private:
    static std::uint32_t Hash(std::int32_t tok) noexcept {
      std::uint32_t x = static_cast<std::uint32_t>(tok);
      x ^= x >> 16u;
      x *= 0x7feb352du;
      x ^= x >> 15u;
      x *= 0x846ca68bu;
      x ^= x >> 16u;
      return x;
    }

    void InsertOrUpdate(std::int32_t tok, std::int32_t val) {
      const std::uint32_t mask = static_cast<std::uint32_t>(table_.size() - 1u);
      std::uint32_t h = Hash(tok) & mask;
      for (;;) {
        Entry& e = table_[h];
        if (e.key == tok) {
          e.val = val;
          return;
        }
        if (e.key == kEmpty) {
          e.key = tok;
          e.val = val;
          ++size_;
          return;
        }
        h = (h + 1u) & mask;
      }
    }

    void Grow() {
      std::vector<Entry> old;
      old.swap(table_);
      table_.assign(old.size() * 2u, Entry{});
      size_ = 0;
      for (const Entry& e : old) {
        if (e.key != kEmpty) InsertOrUpdate(e.key, e.val);
      }
    }

    std::vector<Entry> table_;
    std::uint32_t size_{0};
  };

  struct Occurrence {
    std::uint32_t len{0};
    std::uint64_t endpos{0};
    std::int32_t next{-1};
  };

  struct HalfCandidates {
    Occurrence primary{};
    Occurrence alt{};
  };

  class HalfSam {
   public:
    void Release() noexcept {
      std::vector<Node>().swap(nodes_);
      std::vector<Edge>().swap(edges_);
      root_map_.Release();
      last_ = 0;
      short_u_ = 0;
      short_l_ = 0;
      has_prev_tok_ = false;
      start_pos_ = 0;
      used_ = false;
    }

    void Init(std::uint64_t start_pos) {
      nodes_.clear();
      edges_.clear();
      root_map_.Release();
      nodes_.reserve(kMaxStates);
      edges_.reserve(kMaxEdges);
      nodes_.push_back(Node{});
      last_ = 0;
      short_u_ = 0;
      short_l_ = 0;
      has_prev_tok_ = false;
      start_pos_ = start_pos;
      used_ = true;
    }

    [[nodiscard]] bool Used() const noexcept { return used_; }
    [[nodiscard]] std::uint64_t StartPos() const noexcept { return start_pos_; }

    [[nodiscard]] std::size_t AllocatedBytes() const noexcept {
      return nodes_.capacity() * sizeof(Node) + edges_.capacity() * sizeof(Edge) +
             root_map_.AllocatedBytes();
    }

    [[nodiscard]] std::int32_t Next(std::int32_t u, std::int32_t tok) const noexcept {
      if (u == 0) return root_map_.Find(tok);
      const Node& nd = nodes_[static_cast<std::size_t>(u)];
      if (nd.out_deg == 0u) return -1;
      if (nd.out_deg == 1u) return nd.inline_tok == tok ? nd.inline_to : -1;
      for (std::int32_t e = nd.extra_head; e != -1; e = edges_[static_cast<std::size_t>(e)].next) {
        const Edge& ed = edges_[static_cast<std::size_t>(e)];
        if (ed.tok == tok) return ed.to;
      }
      return -1;
    }

    void IndexToken(std::uint64_t pos, std::int32_t tok) {
      if (tok < 0) {
        last_ = 0;
        short_u_ = 0;
        short_l_ = 0;
        has_prev_tok_ = false;
        return;
      }
      if (has_prev_tok_) {
        const std::uint64_t ep = pos - 1u;
        for (std::int32_t u = short_u_; u > 0; u = nodes_[static_cast<std::size_t>(u)].link) {
          Node& nd = nodes_[static_cast<std::size_t>(u)];
          if (nd.last_endpos == kNoPos) {
            nd.last_endpos = ep;
            nd.last_next_tok = tok;
          } else if (nd.last_next_tok != tok) {
            nd.alt_endpos = nd.last_endpos;
            nd.alt_next_tok = nd.last_next_tok;
            nd.last_endpos = ep;
            nd.last_next_tok = tok;
          } else {
            nd.last_endpos = ep;
          }
        }
      }

      last_ = Extend(last_, tok);

      if (short_u_ > 0) {
        while (short_u_ > 0 &&
               nodes_[static_cast<std::size_t>(nodes_[static_cast<std::size_t>(short_u_)].link)].len >=
                   short_l_) {
          short_u_ = nodes_[static_cast<std::size_t>(short_u_)].link;
        }
      }

      while (short_u_ > 0 && Next(short_u_, tok) < 0) {
        short_u_ = nodes_[static_cast<std::size_t>(short_u_)].link;
        short_l_ = nodes_[static_cast<std::size_t>(short_u_)].len;
      }
      const std::int32_t nx = Next(short_u_, tok);
      if (nx >= 0) {
        short_u_ = nx;
        short_l_ = std::min<std::uint32_t>(
            short_l_ + 1u, nodes_[static_cast<std::size_t>(short_u_)].len);
      } else {
        short_u_ = 0;
        short_l_ = 0;
      }
      if (short_l_ > kShortTrackMaxLen) short_l_ = kShortTrackMaxLen;
      while (short_u_ > 0 &&
             nodes_[static_cast<std::size_t>(nodes_[static_cast<std::size_t>(short_u_)].link)].len >=
                 short_l_) {
        short_u_ = nodes_[static_cast<std::size_t>(short_u_)].link;
      }
      has_prev_tok_ = true;
    }

    template <typename TokenAt>
    [[nodiscard]] HalfCandidates Query(std::span<const std::int32_t> q,
                                       std::uint32_t hist_n,
                                       TokenAt&& token_at,
                                       std::uint32_t alt_min_mlen) const {
      HalfCandidates result{};
      if (!used_ || nodes_.empty()) return result;

      std::int32_t v = 0;
      std::uint32_t l = 0;
      for (const std::int32_t c : q) {
        while (v != 0 && Next(v, c) < 0) {
          v = nodes_[static_cast<std::size_t>(v)].link;
          l = nodes_[static_cast<std::size_t>(v)].len;
        }
        const std::int32_t nx = Next(v, c);
        if (nx >= 0) {
          v = nx;
          ++l;
        } else {
          v = 0;
          l = 0;
        }
      }
      if (l == 0u || v == 0) return result;

      std::int32_t u = v;
      std::uint32_t len_u = l;
      while (u > 0) {
        const Node& nd = nodes_[static_cast<std::size_t>(u)];
        const std::uint64_t ep = nd.last_endpos;
        if (ep != kNoPos && ep + 1u < hist_n &&
            token_at(static_cast<std::uint32_t>(ep + 1u)) >= 0) {
          result.primary.len = len_u;
          result.primary.endpos = ep;
          result.primary.next = nd.last_next_tok;
          break;
        }
        u = nd.link;
        if (u > 0) len_u = nodes_[static_cast<std::size_t>(u)].len;
      }
      if (result.primary.len == 0u) return result;

      const std::uint32_t eff_alt_min =
          std::max<std::uint32_t>(alt_min_mlen, result.primary.len);
      u = v;
      len_u = l;
      while (u > 0 && len_u >= eff_alt_min) {
        const Node& nd = nodes_[static_cast<std::size_t>(u)];
        const auto consider = [&](std::uint64_t ep, std::int32_t next_tok) {
          if (ep == kNoPos || ep + 1u >= hist_n) return;
          if (token_at(static_cast<std::uint32_t>(ep + 1u)) < 0) return;
          if (next_tok == result.primary.next) return;
          if (result.alt.len < len_u ||
              (result.alt.len == len_u && ep > result.alt.endpos)) {
            result.alt.len = len_u;
            result.alt.endpos = ep;
            result.alt.next = next_tok;
          }
        };
        consider(nd.last_endpos, nd.last_next_tok);
        consider(nd.alt_endpos, nd.alt_next_tok);
        u = nd.link;
        if (u > 0) len_u = nodes_[static_cast<std::size_t>(u)].len;
      }
      return result;
    }

   private:
    std::int32_t NewNode() {
      nodes_.push_back(Node{});
      return static_cast<std::int32_t>(nodes_.size() - 1u);
    }

    std::int32_t AddEdge(std::int32_t tok, std::int32_t to, std::int32_t next) {
      edges_.push_back(Edge{tok, to, next});
      return static_cast<std::int32_t>(edges_.size() - 1u);
    }

    void SetNext(std::int32_t u, std::int32_t tok, std::int32_t to) {
      if (u == 0) {
        root_map_.Set(tok, to);
        return;
      }
      Node& nd = nodes_[static_cast<std::size_t>(u)];
      if (nd.out_deg == 0u) {
        nd.inline_tok = tok;
        nd.inline_to = to;
        nd.out_deg = 1u;
        return;
      }
      if (nd.out_deg == 1u) {
        if (nd.inline_tok == tok) {
          nd.inline_to = to;
          return;
        }
        const std::int32_t old_tok = nd.inline_tok;
        const std::int32_t old_to = nd.inline_to;
        const std::int32_t e1 = AddEdge(old_tok, old_to, -1);
        const std::int32_t e2 = AddEdge(tok, to, e1);
        nd.extra_head = e2;
        nd.inline_tok = -1;
        nd.inline_to = -1;
        nd.out_deg = 2u;
        return;
      }
      for (std::int32_t e = nd.extra_head; e != -1;
           e = edges_[static_cast<std::size_t>(e)].next) {
        Edge& ed = edges_[static_cast<std::size_t>(e)];
        if (ed.tok == tok) {
          ed.to = to;
          return;
        }
      }
      const std::int32_t e = AddEdge(tok, to, nd.extra_head);
      nd.extra_head = e;
      ++nd.out_deg;
    }

    void CopyTransitions(std::int32_t from, std::int32_t to) {
      const Node& src = nodes_[static_cast<std::size_t>(from)];
      if (src.out_deg == 1u) {
        SetNext(to, src.inline_tok, src.inline_to);
      } else if (src.out_deg >= 2u) {
        std::int32_t e = src.extra_head;
        while (e != -1) {
          const Edge& ed = edges_[static_cast<std::size_t>(e)];
          const std::int32_t t = ed.tok;
          const std::int32_t dst = ed.to;
          const std::int32_t nx = ed.next;
          SetNext(to, t, dst);
          e = nx;
        }
      }
    }

    void CopyTracking(std::int32_t from, std::int32_t to) {
      const Node& src = nodes_[static_cast<std::size_t>(from)];
      Node& dst = nodes_[static_cast<std::size_t>(to)];
      dst.last_endpos = src.last_endpos;
      dst.last_next_tok = src.last_next_tok;
      dst.alt_endpos = src.alt_endpos;
      dst.alt_next_tok = src.alt_next_tok;
    }

    std::int32_t Extend(std::int32_t last, std::int32_t tok) {
      const std::int32_t existing = Next(last, tok);
      if (existing >= 0) {
        const std::uint32_t last_len = nodes_[static_cast<std::size_t>(last)].len;
        if (last_len + 1u == nodes_[static_cast<std::size_t>(existing)].len) {
          return existing;
        }
        const std::int32_t clone = NewNode();
        nodes_[static_cast<std::size_t>(clone)].len = last_len + 1u;
        nodes_[static_cast<std::size_t>(clone)].link =
            nodes_[static_cast<std::size_t>(existing)].link;
        CopyTransitions(existing, clone);
        CopyTracking(existing, clone);
        std::int32_t p = last;
        while (p != -1 && Next(p, tok) == existing) {
          SetNext(p, tok, clone);
          p = nodes_[static_cast<std::size_t>(p)].link;
        }
        nodes_[static_cast<std::size_t>(existing)].link = clone;
        return clone;
      }

      const std::int32_t cur = NewNode();
      nodes_[static_cast<std::size_t>(cur)].len =
          nodes_[static_cast<std::size_t>(last)].len + 1u;
      std::int32_t p = last;
      while (p != -1 && Next(p, tok) == -1) {
        SetNext(p, tok, cur);
        p = nodes_[static_cast<std::size_t>(p)].link;
      }
      if (p == -1) {
        nodes_[static_cast<std::size_t>(cur)].link = 0;
        return cur;
      }
      const std::int32_t q = Next(p, tok);
      if (nodes_[static_cast<std::size_t>(p)].len + 1u ==
          nodes_[static_cast<std::size_t>(q)].len) {
        nodes_[static_cast<std::size_t>(cur)].link = q;
        return cur;
      }
      const std::int32_t clone = NewNode();
      nodes_[static_cast<std::size_t>(clone)].len =
          nodes_[static_cast<std::size_t>(p)].len + 1u;
      nodes_[static_cast<std::size_t>(clone)].link =
          nodes_[static_cast<std::size_t>(q)].link;
      CopyTransitions(q, clone);
      CopyTracking(q, clone);
      while (p != -1 && Next(p, tok) == q) {
        SetNext(p, tok, clone);
        p = nodes_[static_cast<std::size_t>(p)].link;
      }
      nodes_[static_cast<std::size_t>(q)].link = clone;
      nodes_[static_cast<std::size_t>(cur)].link = clone;
      return cur;
    }

    std::vector<Node> nodes_;
    std::vector<Edge> edges_;
    RootMap root_map_;
    std::int32_t last_{0};
    std::int32_t short_u_{0};
    std::uint32_t short_l_{0};
    bool has_prev_tok_{false};
    std::uint64_t start_pos_{0};
    bool used_{false};
  };

  template <typename TokenAt>
  void AppendPosition(std::uint64_t pos, TokenAt&& token_at) {
    if (!active_.Used()) {
      active_.Init(pos);
      active_start_ = pos;
      active_new_tokens_ = 0;
      has_prev_ = false;
    } else if (active_new_tokens_ >= kHalfTokens) {
      Rotate(pos, token_at);
    }
    active_.IndexToken(pos, token_at(static_cast<std::uint32_t>(pos)));
    ++active_new_tokens_;
  }

  template <typename TokenAt>
  void Rotate(std::uint64_t split, TokenAt&& token_at) {
    prev_.Release();
    prev_ = std::move(active_);
    has_prev_ = true;

    const std::uint64_t ov = std::min<std::uint64_t>(kOverlapTokens, split);
    std::uint64_t seed_start = split - ov;
    if (seed_start < prev_.StartPos()) seed_start = prev_.StartPos();
    active_.Init(seed_start);
    active_start_ = seed_start;
    active_new_tokens_ = 0;
    for (std::uint64_t p = seed_start; p < split; ++p) {
      active_.IndexToken(p, token_at(static_cast<std::uint32_t>(p)));
    }
  }

  template <typename TokenAt>
  void ResetAndPopulate(std::uint32_t n, TokenAt&& token_at) {
    active_.Release();
    prev_.Release();
    indexed_n_ = 0;
    last_tok_ = -1;
    has_prev_ = false;
    active_start_ = 0;
    active_new_tokens_ = 0;
    if (n == 0u) return;
    if (n <= kWindowTokens) {
      for (std::uint64_t i = 0; i < n; ++i) AppendPosition(i, token_at);
    } else {
      const std::uint64_t cur_blk =
          (static_cast<std::uint64_t>(n) - 1u) / kHalfTokens;
      const std::uint64_t prev_base = (cur_blk - 1u) * kHalfTokens;
      const std::uint64_t cur_base = cur_blk * kHalfTokens;
      const std::uint64_t prev_seed =
          prev_base >= kOverlapTokens ? (prev_base - kOverlapTokens) : 0u;
      active_.Init(prev_seed);
      active_start_ = prev_seed;
      active_new_tokens_ = 0;
      for (std::uint64_t p = prev_seed; p < cur_base; ++p) {
        active_.IndexToken(p, token_at(static_cast<std::uint32_t>(p)));
      }
      active_new_tokens_ = kHalfTokens;
      Rotate(cur_base, token_at);
      for (std::uint64_t p = cur_base; p < n; ++p) {
        active_.IndexToken(p, token_at(static_cast<std::uint32_t>(p)));
        ++active_new_tokens_;
      }
    }
    indexed_n_ = n;
    last_tok_ = token_at(static_cast<std::uint32_t>(n - 1u));
  }

  HalfSam active_;
  HalfSam prev_;
  std::uint64_t indexed_n_{0};
  std::uint64_t active_start_{0};
  std::uint64_t active_new_tokens_{0};
  std::int32_t last_tok_{-1};
  bool has_prev_{false};
};

inline void SessionSam::Reset() noexcept {
  active_.Release();
  prev_.Release();
  indexed_n_ = 0;
  active_start_ = 0;
  active_new_tokens_ = 0;
  last_tok_ = -1;
  has_prev_ = false;
}

inline bool SessionSam::Empty() const noexcept { return indexed_n_ == 0; }

inline std::uint64_t SessionSam::IndexedCount() const noexcept { return indexed_n_; }

inline std::size_t SessionSam::AllocatedBytes() const noexcept {
  return active_.AllocatedBytes() + prev_.AllocatedBytes();
}

inline std::uint64_t SessionSam::WindowStart() const noexcept {
  if (has_prev_ && prev_.Used()) return prev_.StartPos();
  if (active_.Used()) return active_.StartPos();
  return 0;
}

inline void SessionSam::SyncSpan(std::span<const std::int32_t> tokens) {
  Sync(static_cast<std::uint32_t>(tokens.size()),
       [tokens](std::uint32_t i) { return tokens[i]; });
}

template <typename TokenAt>
void SessionSam::Sync(std::uint32_t n, TokenAt&& token_at) {
  if (n == 0u) {
    Reset();
    return;
  }
  if (indexed_n_ > 0) {
    if (n >= indexed_n_ &&
        token_at(static_cast<std::uint32_t>(indexed_n_ - 1u)) != last_tok_) {
      ResetAndPopulate(n, token_at);
      return;
    }
    if (n < indexed_n_ || static_cast<std::uint64_t>(n) - indexed_n_ > kHalfTokens) {
      ResetAndPopulate(n, token_at);
      return;
    }
  }
  if (indexed_n_ == 0) {
    ResetAndPopulate(n, token_at);
    return;
  }
  for (std::uint64_t i = indexed_n_; i < n; ++i) AppendPosition(i, token_at);
  indexed_n_ = n;
  last_tok_ = token_at(static_cast<std::uint32_t>(n - 1u));
}

template <typename TokenAt>
SessionSam::Match SessionSam::Lookup(std::uint32_t hist_n,
                                     TokenAt&& token_at,
                                     std::span<const int> tail,
                                     std::uint32_t max_out,
                                     std::uint32_t max_mlen,
                                     std::uint32_t alt_min_mlen) const {
  Match match{};
  max_mlen = std::min<std::uint32_t>(max_mlen, kMaxMatchLen);
  if (max_mlen == 0u) return match;

  const std::uint64_t total = static_cast<std::uint64_t>(hist_n) + tail.size();
  const std::uint64_t keep = std::min<std::uint64_t>(max_mlen, total);
  std::vector<std::int32_t> q;
  q.reserve(static_cast<std::size_t>(keep));
  for (std::uint64_t k = 0; k < keep; ++k) {
    const std::uint64_t idx = total - 1u - k;
    std::int32_t tok;
    if (idx >= hist_n) {
      tok = static_cast<std::int32_t>(tail[static_cast<std::size_t>(idx - hist_n)]);
    } else {
      tok = token_at(static_cast<std::uint32_t>(idx));
    }
    if (tok < 0) break;
    q.push_back(tok);
  }
  if (q.empty()) return match;
  std::reverse(q.begin(), q.end());

  const std::span<const std::int32_t> qspan(q);
  const HalfCandidates active_c = active_.Query(qspan, hist_n, token_at, alt_min_mlen);
  HalfCandidates prev_c{};
  if (has_prev_ && prev_.Used()) {
    prev_c = prev_.Query(qspan, hist_n, token_at, alt_min_mlen);
  }

  Occurrence winner{};
  const auto consider_primary = [&](const Occurrence& o) {
    if (o.len == 0u) return;
    if (o.len > winner.len || (o.len == winner.len && o.endpos > winner.endpos)) {
      winner = o;
    }
  };
  consider_primary(active_c.primary);
  consider_primary(prev_c.primary);
  if (winner.len == 0u) return match;

  match.match_len = winner.len;
  match.endpos = winner.endpos;

  const std::uint32_t eff_alt_min =
      std::max<std::uint32_t>(alt_min_mlen, winner.len);
  Occurrence alt{};
  bool has_alt = false;
  const auto consider_alt = [&](const Occurrence& o) {
    if (o.len < eff_alt_min || o.len == 0u) return;
    if (o.next == winner.next) return;
    if (!has_alt || o.len > alt.len || (o.len == alt.len && o.endpos > alt.endpos)) {
      alt = o;
      has_alt = true;
    }
  };
  consider_alt(active_c.primary);
  consider_alt(active_c.alt);
  consider_alt(prev_c.primary);
  consider_alt(prev_c.alt);

  if (has_alt) {
    match.has_alt = true;
    match.alt_match_len = alt.len;
    match.alt_endpos = alt.endpos;
  }

  for (std::uint64_t p = winner.endpos + 1u;
       p < hist_n && match.cont.size() < max_out; ++p) {
    const std::int32_t t = token_at(static_cast<std::uint32_t>(p));
    if (t < 0) break;
    match.cont.push_back(t);
  }
  if (has_alt) {
    const std::uint32_t lim = std::min<std::uint32_t>(max_out, 3u);
    for (std::uint64_t p = alt.endpos + 1u; p < hist_n && match.alt_cont.size() < lim; ++p) {
      const std::int32_t t = token_at(static_cast<std::uint32_t>(p));
      if (t < 0) break;
      match.alt_cont.push_back(t);
    }
  }
  return match;
}

}  // namespace gufo::models::hy4_flash
