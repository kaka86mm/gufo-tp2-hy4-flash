#ifndef GUFO_MODELS_HY4_FLASH_ENGINE_HPP_
#define GUFO_MODELS_HY4_FLASH_ENGINE_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/mem/account.hpp"
#include "src/models/hy4_flash/config.hpp"

namespace gufo {
namespace core {
class GgufReader;
}
namespace hip {
class TransferStream;
}
namespace models::qwen38_flash_next::rocm {
class Communicator;
}
}  // namespace gufo

namespace gufo::models::hy4_flash {

struct Hy4VisionConfig;
struct Hy4VisionPrompt;

// ---- Step 26 Track 2: cross-session suffix corpus -------------------------
// Rank 0 only, ~4.3 MiB host RAM, zero RDMA. A circular ring of the tokens
// this rank has committed (prompt chunks + accepted decode tokens, sessions
// separated by a -1 sentinel so a boundary can never form a bogus 3-gram) with
// every valid 3-gram indexed into a chained hash table. Suffix matches that the
// single session cannot supply (a fresh conversation whose prompt tail matches
// another session's history) therefore still drive PLD.
//
// Wrap-around safety is O(1) and exact: `stamp[slot]` holds the absolute write
// position of the token in that slot, so a slot overwritten by a later lap can
// never be mistaken for history. A probe stops as soon as the chain head is
// older than `kCap - 32` positions (the ring is about to reach it) or after 64
// probes.
struct SharedNgramCorpus {
  static constexpr std::uint32_t kCap = 262144u;     // 2^18 tokens
  static constexpr std::uint32_t kBuckets = 65536u;  // 2^16 3-gram buckets
  static constexpr std::uint32_t kMask = kCap - 1u;
  static constexpr std::uint32_t kMaxProbes = 64u;
  static constexpr std::uint64_t kEmpty = ~static_cast<std::uint64_t>(0);

  // One suffix match: the 3-gram tail of the query also occurs at `pos` in the
  // corpus ending a match of `match_len` tokens. `alt_pos`/`alt_len` record a
  // second occurrence whose continuation differs (so the hit is not unique).
  struct Match {
    std::uint32_t match_len{0};
    std::uint64_t pos{0};
    std::uint32_t alt_len{0};
    std::uint64_t alt_pos{0};
    [[nodiscard]] bool Unique() const noexcept { return alt_len == 0u; }
  };

  std::vector<std::int32_t> tokens;  // kCap ring of raw tokens (-1 boundary)
  std::vector<std::uint64_t> stamp;  // absolute write position per slot
  std::vector<std::int32_t> head;    // kBuckets 3-gram chain heads (slot)
  std::vector<std::int32_t> prev;    // kCap chain links (slot, -1 = end)
  std::uint64_t write_pos{0};
  // Source of the last streamed run and the corpus position where it ended, so
  // IngestContinuation can tell a seamless continuation from a fence.
  const void* last_tag_{nullptr};
  std::uint64_t last_end_pos_{0};

  [[nodiscard]] bool Continues(const void* tag,
                               std::uint64_t expected_pos) const noexcept {
    return last_tag_ != nullptr && tag != nullptr && tag == last_tag_ &&
           expected_pos == last_end_pos_;
  }

  [[nodiscard]] bool Allocated() const noexcept { return !tokens.empty(); }

  void Init() {
    if (!tokens.empty()) return;
    tokens.assign(kCap, -1);
    stamp.assign(kCap, kEmpty);
    head.assign(kBuckets, -1);
    prev.assign(kCap, -1);
    write_pos = 0u;
  }

  static std::uint32_t Hash3(std::int32_t t0, std::int32_t t1,
                            std::int32_t t2) noexcept {
    std::uint32_t h = static_cast<std::uint32_t>(t0) * 2654435761u;
    h ^= static_cast<std::uint32_t>(t1) * 2246822519u;
    h = (h << 13) | (h >> 19);
    h = (h + static_cast<std::uint32_t>(t2)) * 3266489917u;
    return h ^ (h >> 16);
  }

  // Reads the token written at absolute position `abs`, but only when that
  // slot still holds exactly that position (never a stale lap).
  [[nodiscard]] bool ReadAt(std::uint64_t abs, std::int32_t* out) const noexcept {
    if (out == nullptr || abs >= write_pos) return false;
    const std::size_t slot = static_cast<std::size_t>(abs & kMask);
    if (slot >= stamp.size() || stamp[slot] != abs) return false;
    *out = tokens[slot];
    return true;
  }

  // Appends one token and indexes the 3-gram that ends at it.
  void Push(std::int32_t tok) {
    const std::uint64_t pos = write_pos;
    const std::size_t slot = static_cast<std::size_t>(pos & kMask);
    tokens[slot] = tok;
    stamp[slot] = pos;
    prev[slot] = -1;
    ++write_pos;
    if (tok < 0 || pos < 2u) return;
    std::int32_t t1 = 0;
    std::int32_t t0 = 0;
    if (!ReadAt(pos - 1u, &t1) || !ReadAt(pos - 2u, &t0)) return;
    if (t0 < 0 || t1 < 0) return;
    const std::uint32_t b =
        Hash3(t0, t1, tok) & (kBuckets - 1u);
    prev[slot] = head[b];
    head[b] = static_cast<std::int32_t>(slot);
  }

  // Appends a batch of committed tokens, fenced by sentinels on both sides so
  // no 3-gram can span a session/chunk boundary. Negative tokens (image spans
  // are masked to -1 by the callers) stay hard separators. A fenced batch ends
  // any open continuation stream.
  void IngestTokens(std::span<const std::int32_t> toks) {
    last_tag_ = nullptr;
    last_end_pos_ = 0u;
    if (toks.empty()) return;
    Init();
    Push(-1);
    for (const std::int32_t t : toks) Push(t < 0 ? -1 : t);
    Push(-1);
  }

  // Streams committed tokens of the source identified by `tag`, whose next
  // token sits at `expected_pos` in that source (a state index or a token
  // count). When the previous call was the same tag ending exactly here, the
  // run continues with no separator: a 2-6 token decode step, or a 4096-token
  // prompt split into chunks, then forms one long corpus run and can produce
  // 6-24 token matches. A tag switch, a gap or an overlap fences with -1 first.
  void IngestContinuation(const void* tag, std::uint64_t expected_pos,
                          std::span<const std::int32_t> toks) {
    if (toks.empty()) return;
    Init();
    const bool continues = last_tag_ != nullptr && tag != nullptr &&
                           tag == last_tag_ &&
                           expected_pos == last_end_pos_;
    if (!continues) Push(-1);
    for (const std::int32_t t : toks) Push(t < 0 ? -1 : t);
    last_tag_ = tag;
    last_end_pos_ = expected_pos + toks.size();
  }

  // Finds the best suffix match of `query`'s last three tokens (query must end
  // with them) inside the corpus, extending backwards up to `max_mlen` tokens.
  [[nodiscard]] Match Lookup(std::span<const std::int32_t> query,
                             std::uint32_t max_mlen,
                             bool step42_alt_filter = false) const noexcept {
    Match out;
    if (tokens.empty() || query.size() < 3u || max_mlen < 3u) return out;
    const std::int32_t q0 = query[query.size() - 3u];
    const std::int32_t q1 = query[query.size() - 2u];
    const std::int32_t q2 = query[query.size() - 1u];
    if (q0 < 0 || q1 < 0 || q2 < 0) return out;
    const std::int32_t first_slot =
        head[Hash3(q0, q1, q2) & (kBuckets - 1u)];
    std::int32_t slot = first_slot;
    std::uint32_t probes = 0u;
    std::uint32_t extra_alt_probes = 0u;
    const std::uint64_t oldest = static_cast<std::uint64_t>(kCap - 32u);
    while (slot >= 0 && probes < kMaxProbes) {
      const std::size_t us = static_cast<std::size_t>(slot);
      if (us >= stamp.size()) break;
      const std::uint64_t pos = stamp[us];
      if (pos == kEmpty) break;
      if (write_pos - pos >= oldest) break;
      ++probes;
      const std::int32_t next = prev[us];
      std::int32_t c2 = 0;
      std::int32_t c1 = 0;
      std::int32_t c0 = 0;
      if (pos < 2u || !ReadAt(pos, &c2) || !ReadAt(pos - 1u, &c1) ||
          !ReadAt(pos - 2u, &c0) || c0 != q0 || c1 != q1 || c2 != q2) {
        slot = next;
        continue;
      }
      std::uint32_t mlen = 3u;
      while (mlen < max_mlen && pos >= mlen && mlen < query.size()) {
        std::int32_t hist = 0;
        if (!ReadAt(pos - mlen, &hist) || hist < 0) break;
        if (hist != query[query.size() - 1u - mlen]) break;
        ++mlen;
      }
      if (mlen > out.match_len) {
        if (out.match_len >= 4u && out.alt_len < out.match_len) {
          std::int32_t prev_next = 0;
          std::int32_t cand_next = 0;
          const bool differs =
              ReadAt(out.pos + 1u, &prev_next) &&
              ReadAt(pos + 1u, &cand_next) && prev_next != cand_next;
          if (differs) {
            out.alt_len = out.match_len;
            out.alt_pos = out.pos;
          }
        }
        out.match_len = mlen;
        out.pos = pos;
      } else if (mlen >= 4u && mlen > out.alt_len && out.match_len > 0u) {
        std::int32_t best_next = 0;
        std::int32_t cand_next = 0;
        if (ReadAt(out.pos + 1u, &best_next) &&
            ReadAt(pos + 1u, &cand_next) && best_next != cand_next) {
          out.alt_len = mlen;
          out.alt_pos = pos;
        }
      }
      if (out.match_len >= max_mlen) {
        if (!step42_alt_filter ||
            (out.alt_len >= 6u && out.alt_len + 2u >= out.match_len) ||
            ++extra_alt_probes >= 16u) {
          break;
        }
      }
      slot = next;
    }
    if (step42_alt_filter &&
        !(out.alt_len >= 6u && out.alt_len + 2u >= out.match_len)) {
      out.alt_len = 0u;
      out.alt_pos = 0u;
    }
    return out;
  }

  // The tokens that followed the match at `pos`, up to `max_out`.
  [[nodiscard]] std::vector<int> Continuation(std::uint64_t pos,
                                             std::uint32_t max_out) const {
    std::vector<int> out;
    out.reserve(max_out);
    for (std::uint32_t i = 1u; i <= max_out; ++i) {
      std::int32_t t = 0;
      if (!ReadAt(pos + i, &t) || t < 0) break;
      out.push_back(static_cast<int>(t));
    }
    return out;
  }
};

class Hy4Engine {
 public:
  struct State;

  Hy4Engine(std::string model_path, std::uint32_t rank, std::uint32_t world,
            std::uint32_t context, std::uint32_t layers,
            std::uint32_t pad_gib,
            std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator>
                communicator,
            std::string vision_model_path = {},
            std::uint32_t vision_max_pixels = 0);
  ~Hy4Engine();
  Hy4Engine(const Hy4Engine&) = delete;
  Hy4Engine& operator=(const Hy4Engine&) = delete;

  void Load();
  [[nodiscard]] bool HasVision() const;
  [[nodiscard]] const Hy4VisionConfig& VisionConfig() const;
  [[nodiscard]] const std::string& VisionIdentity() const;
  void PrepareVisionForServing();
  void ConfigureVision(State& state,
                       std::shared_ptr<const Hy4VisionPrompt> prompt);
  [[nodiscard]] std::shared_ptr<State> NewState();
  void Reset(State& state);
  /// Step 44 Track 44A: install host mutation hooks called before any KV or
  /// indexer row is overwritten (token range [first_tok, end_tok)) and before
  /// a state is reset or replaced by a row restore. Used by the cache adapter
  /// to materialize borrowed rows before their backing memory is mutated.
  void SetStateMutationHooks(
      State& state,
      std::function<void(std::size_t first_tok, std::size_t end_tok)>
          on_overwrite,
      std::function<void()> on_reset);
  /// Step 44 Track 44A: zero-copy view of a completed range of a non-SWA
  /// full-attention KV layer's rows. Empty when borrowing is disabled or the
  /// range is not backed/valid.
  [[nodiscard]] std::span<const std::byte> BorrowKvRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept;
  /// Step 44 Track 44A: zero-copy view of a completed range of an indexer
  /// pool layer's rows. Empty when borrowing is disabled or the range is not
  /// backed/valid.
  [[nodiscard]] std::span<const std::byte> BorrowIndexerPoolRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept;
  void Prefill(State& state, std::span<const int> tokens, bool want_logits);
  void PrefillChunk(State& state, std::span<const int> tokens,
                    bool want_logits);
  /// Step 32: one single-stream prefill pass that captures intermediate
  /// prefix checkpoints at the strictly increasing absolute positions
  /// `capture_boundaries` (at most kMaxInPassCheckpoints, each strictly inside
  /// `[start_pos + 1, start_pos + tokens.size() - 1]`). The pass leaves the
  /// live state at `start_pos + tokens.size()` untouched while exposing each
  /// boundary's bit-exact PrivateState for CopyPrivateOut; the non-private
  /// rows stay resident because the pass fits one chunk.
  static constexpr std::size_t kMaxInPassCheckpoints = 4;
  void PrefillChunkWithCheckpoints(
      State& state, std::span<const int> tokens,
      std::span<const std::uint32_t> capture_boundaries, bool want_logits);
  void SetCaptureBoundary(State& state, std::size_t index);
  void ClearCaptureBoundary(State& state) noexcept;
  /// One batched target pass over one token from each of `states` (all
  /// decode position).  The dense/MoE projections are shared; KV, indexer
  /// selections and attention run per session.  Writes one argmax per token.
  /// One row per state at the state's own token count, or at `positions` when
  /// given (rows of one state consecutive), so a prefill slice and single
  /// decode rows can share one pass.
  void PrefillBatch(std::span<State*> states, std::span<const int> tokens,
                    std::vector<std::int32_t>* argmax,
                    std::span<const std::uint32_t> positions = {});
  /// Multi-row batched target pass. Rows may repeat a session as long as
  /// `positions` are increasing for that session (a speculative verify block).
  /// `argmax_first` is the first row whose token the pass needs, for a pass
  /// that also carries prompt rows: those keep no logits and need no argmax.
  void PrefillBatchRows(std::span<State*> states,
                        std::span<const int> tokens,
                        std::span<const std::uint32_t> state_indices,
                        std::span<const std::uint32_t> positions,
                        std::vector<std::int32_t>* argmax,
                        bool need_full_logits = false,
                        std::uint32_t argmax_first = 0,
                        bool rank0_only_logits = false,
                        bool want_prefill_logits = false,
                        std::span<const std::uint32_t> capture_boundaries = {});
  /// Step 27: one batched pass that advances several prompt slices at once.
  /// `finish_state_indices[k]` names the state of the slice that reaches its
  /// prompt's end and `finish_last_rows[k]` the pass row holding that slice's
  /// final token; each such row gets the output head and its full logits, both
  /// in `out_logits[k]` and in the state's restored logits. A pass with no
  /// finished slice is a plain multi-prefill pass.
  void PrefillBatchMulti(
      std::span<State*> states, std::span<const int> tokens,
      std::span<const std::uint32_t> state_indices,
      std::span<const std::uint32_t> positions,
      std::span<const std::uint32_t> finish_state_indices,
      std::span<const std::uint32_t> finish_last_rows,
      std::vector<std::vector<float>>* out_logits);
  /// Copies hidden row `row` of the most recent batched pass into `state`'s
  /// per-session MTP/DFly hidden slot.
  void SaveBatchSpecRow(State& state, std::uint32_t row);
  [[nodiscard]] std::size_t StateTokenCount(const State& state) const;
  void PrepareBatchSpecState(State& state, std::uint32_t rows);
  void CommitBatchSpecState(State& state, std::size_t keep,
                            std::uint32_t accepted,
                            bool allow_corpus = true);
  /// Drafts for a batched speculative cycle using the loaded DFly2 drafter.
  /// Returns an empty vector when no drafter is loaded.
  std::vector<int> DraftNext(State& state, int token, std::uint32_t count);
  /// Batched DFly2 draft for up to twelve sessions in one five-layer pass.
  bool DraftBatchNext(std::span<State*> states, std::span<const int> anchors,
                      std::span<const std::uint32_t> counts,
                      std::span<std::vector<int>> drafts, float min_accept,
                      bool* out_tp_synced = nullptr);
  /// Step 28 Track 2: per-session draft tree shared between single-session
  /// and batched (C=2..6) mini-tree speculative decoding.
  struct DraftTree {
    std::vector<int> tokens;
    std::vector<std::int32_t> parents;
    std::vector<std::uint32_t> depths;
    std::vector<std::uint64_t> anc_packed;
    std::uint32_t max_depth{0};
    bool has_branch{false};
  };
  /// Returns true when the loaded DFly2 drafter supports C=2..6 mini-tree
  /// drafting (block drafter without attentive correction, prefetch engram on).
  [[nodiscard]] bool CanDflyBatchTree() const;
  /// Returns true when `state` carries vision MRoPE geometry.
  [[nodiscard]] bool StateHasVisionRope(const State& state) const;
  /// Batched DFly2 mini-tree draft for 2..6 sessions in one five-layer pass.
  bool DraftBatchTrees(std::span<State*> states, std::span<const int> anchors,
                       std::span<const std::uint32_t> counts,
                       std::span<DraftTree> trees, float min_accept,
                       bool* out_tp_synced = nullptr,
                       bool sampled_micro_tree = false);
  /// Makes every TP rank hold rank 0's first tokens and draft trees.
  void SyncBatchTrees(std::span<int> firsts, std::span<DraftTree> trees);
  /// Verifies 2..6 per-session draft trees in one target prefill pass (T <= 64).
  void PrefillBatchTreeRows(std::span<State*> states,
                            std::span<const DraftTree> trees,
                            std::vector<std::int32_t>* argmax,
                            bool need_full_logits = false,
                            bool rank0_only_logits = false);
  /// Compacts KV + commits indexer + saves spec_h + updates tokens/corpus for
  /// one session's accepted tree path after PrefillBatchTreeRows.
  void CommitBatchTreeState(std::uint32_t sidx, State& state,
                            const DraftTree& tree,
                            std::span<const std::uint32_t> path_nodes,
                            std::uint32_t row0, bool allow_corpus = true);
  struct BatchTreeDecision {
    std::uint32_t accepted{0};
    int corrected{-1};
    bool stopped{false};
    std::uint32_t path_nodes[16]{};
  };
  void SyncBatchTreeDecisions(std::span<BatchTreeDecision> decisions);
  /// Step 29 Track 3: one session's accepted tree path, as handed to the fused
  /// multi-session commit. `sidx` is the session's index inside the batch tree
  /// pass and `row0` the pass row holding its root token.
  struct BatchTreeCommitItem {
    std::uint32_t sidx{0};
    State* state{nullptr};
    const DraftTree* tree{nullptr};
    std::span<const std::uint32_t> path_nodes{};
    std::uint32_t row0{0};
    bool allow_corpus{true};
  };
  /// Step 29 Track 3: compacts KV, commits the indexer and saves the spec row
  /// of every accepted tree path in ONE fused multi-session launch instead of
  /// one serial commit per session. Bit-exact with the per-session
  /// CommitBatchTreeState loop, which it falls back to whenever the fused
  /// shape is not eligible. Items must be one per session, in session order.
  void CommitBatchTreeStates(std::span<const BatchTreeCommitItem> items);
  /// Makes every TP rank use rank 0's first tokens and draft ids. The vector
  /// shape must be identical on both ranks (fixed draft count).
  void SyncBatchSpec(std::span<int> firsts,
                     std::span<std::vector<int>> drafts,
                     std::uint32_t max_drafts);
  /// Copies the per-token logits produced by the most recent PrefillBatch.
  void CopyBatchLogits(std::size_t tokens, std::span<float> out) const;
  /// Copies a contiguous slice of verify rows `[row_offset, row_offset + rows)`
  /// from the most recent batched pass.
  void CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                            std::span<float> out) const;
  /// Step 34 Track 1: true when `state` either has no vision M-RoPE or has
  /// moved past its vision prefix AND past any straddling kpool group so tree
  /// verification/commit and 1D TextRopePos are bit-exact.
  [[nodiscard]] bool PostImageTreeSafe(const State& state) const;
  /// Step 34 Track 1: true when `state` still holds an unencoded image whose
  /// token span overlaps `[offset, offset + count)`.
  [[nodiscard]] bool HasUnencodedImageInSpan(const State& state,
                                             std::size_t offset,
                                             std::size_t count) const;
  /// Step 34 Track 1A: earliest token offset `>= offset` of an unencoded
  /// image whose span overlaps `[offset, offset + count)`, or `std::nullopt`
  /// when every overlapping image is already encoded (or none overlaps).
  [[nodiscard]] std::optional<std::size_t> FirstUnencodedImageOffsetInSpan(
      const State& state, std::size_t offset, std::size_t count) const;
  /// Step 34 Track 2: restricts full-vocabulary logit materialization in the
  /// next verify pass (`PrefillBatchRows` / `PrefillBatchTreeRows` with
  /// `need_full_logits = true`) to the sorted 0-based verify row indices in
  /// `row_indices` (`0 <= idx < rows_out`), while all remaining rows still
  /// produce exact greedy argmax via zero-DRAM `hy4_head_argmax`. Auto-cleared
  /// by the pass (or on exception). Empty means materialize all `rows_out`.
  void SetNextVerifyLogitRows(std::span<const std::uint32_t> row_indices);
  /// Authoritative per-session verification outcome broadcast from rank 0 to
  /// rank 1 on TP2 so sampled/penalized/constrained batches stay in lockstep.
  struct BatchVerifyDecision {
    std::uint32_t accepted{0};
    int corrected{-1};
    bool stopped{false};
  };
  void SyncBatchVerifyDecisions(std::span<BatchVerifyDecision> decisions);
  /// Generalized exact verification callback for sampled, penalized,
  /// constrained (including reasoning/budget), and logprobs speculative cycles.
  /// Invoked on rank 0 (or single-GPU) for each verified row along the
  /// accepted path; on TP2 the compact decision is broadcast to rank 1.
  struct SampleVerifier {
    std::function<int(std::span<const float> row_logits, bool* is_stop)>
        sample_row;
    std::function<void(int token)> accept_token;
    bool has_constraint{false};
    /// Step 30 Track 2: the session samples freely (no constraint), so the
    /// drafter may expand an exact Top-4 root fanout and cut confident
    /// branches by their sampled probability instead of the greedy Top-2 gap.
    /// Left false by every greedy and grammar cycle, which keeps the canonical
    /// hashes and the grammar/JSON/tool-call paths bit-identical. The runner
    /// agrees this shape across TP2 ranks before the draft stage runs.
    bool sampled_tree{false};
    bool random_sampling{false};
    /// Optional Step 20 grammar fast-forward: returns up to `max_drafts`
    /// grammar-forced tokens immediately after the current anchor.
    std::function<std::vector<int>(std::uint32_t max_drafts)> draft_forced;
    /// Optional Step 20 grammar draft repair/extension for linear chains.
    std::function<bool(std::vector<int>& drafts, std::uint32_t max_drafts)>
        repair_drafts;
    /// Optional Step 20 grammar repair/pruning/extension for draft trees
    /// (tokens[0] is the anchor with parents[0] == -1).
    std::function<bool(std::vector<int>& tokens,
                       std::vector<std::int32_t>& parents,
                       std::uint32_t max_drafts)>
        repair_tree;
  };
  /// Synchronizes a single boolean decision from Rank 0 across TP2 ranks.
  [[nodiscard]] bool SyncRank0Flag(bool local_flag);
  /// Synchronizes one small integer from Rank 0 across TP2 ranks (one 4-byte
  /// AllReduce; a single packet carries two independent decisions).
  [[nodiscard]] int SyncRank0Int(int local_value);
  /// Step 26 Track 2 hybrid batch PLD: Rank 0 looks up a high-confidence
  /// continuation for `anchor` across the session history and the shared
  /// cross-session corpus. Honours `state.pld_cooldown`.
  bool LookupBatchPld(State& state, int anchor, std::uint32_t max_out,
                      std::vector<int>* out_tokens,
                      std::uint32_t* out_match_len, bool* out_unique);
  /// Step 26 Track 2: updates the PLD streak/cooldown after a batch verify, on
  /// Rank 0 only, with exactly the single-stream rules.
  void NoteBatchPldOutcome(State& state, bool used_pld,
                           std::uint32_t accepted);
  static constexpr std::uint32_t kMaxVerifyRows = 96;
  [[nodiscard]] std::uint32_t Rank() const;
  [[nodiscard]] std::uint32_t WorldSize() const;
  [[nodiscard]] std::vector<float> Evaluate(State& state, int token,
                                            bool want_logits = true);
  [[nodiscard]] std::vector<float> LogitsHost();
  [[nodiscard]] std::vector<float> LogitsHost(const State& state);
  void SetStateLogits(State& state, std::span<const float> values);
  /// Step 43 Track A: install the tokenizer's piece table for token-healing
  /// byte-aligned PLD. `valid_mask` marks normal (non-special) pieces.
  void SetVocabPieces(
      std::span<const std::string> pieces,
      std::span<const std::uint8_t> valid_mask,
      std::function<std::vector<int>(std::string_view)> raw_encode = {});
  void ClearVocabPieces() noexcept;
  /// MTP draft: predicts the token after `token` (which sits at `pos`) from the
  /// hidden state of the last consumed token. Returns -1 when no MTP block is
  /// loaded. Requires HY4_MTP=1 at load time.
  int MtpPredictNext(int token, std::uint32_t pos);
  int MtpPredictFrom(const float* h_host, int token, std::uint32_t pos);
  /// Speculative cycle: `token` is the already-selected pending token. Emits
  /// the accepted drafts plus the corrected token (1..drafts+1 tokens), returns
  /// how many drafts the trunk accepted and rolls the state back to the kept
  /// prefix.
  /// A constrained request still decodes greedily once its mask is applied,
  /// so its drafts verify against the argmax the constraint allows instead of
  /// the trunk's bare argmax. The picker gets the cycle's token prefix (the
  /// pending token first) and that row's logits, and returns the masked
  /// argmax. Null means free text: bare argmax, no logits downloaded.
  using ConstraintPicker =
      std::function<int(std::span<const int> prefix,
                        std::span<const float> row_logits)>;
  /// `first_fresh` says whether `token` is a token the caller has not
  /// emitted yet (the first cycle after prefill), so the constraint prefix
  /// starts with it; in steady state it is the already-accepted pending token.
  /// `drafted` receives how many tokens the draft stage actually proposed this
  /// cycle (a PLD bypass chain can be longer than `drafts`, and DFly2 early
  /// stops can be shorter), so the caller's speculative statistics report the
  /// real width instead of the plan.
  std::vector<int> SpeculativeDecode(State& state, int token,
                                     std::uint32_t drafts,
                                     std::uint32_t* accepted,
                                     const ConstraintPicker* picker = nullptr,
                                     bool first_fresh = false,
                                     int* synced_first = nullptr,
                                     const SampleVerifier* verifier = nullptr,
                                     std::uint32_t pld_max_k = 0u,
                                     std::uint32_t* drafted = nullptr);
  [[nodiscard]] std::vector<float> MtpLogitsHost();
  /// The trunk hidden state the MTP block consumes (post output_norm).
  [[nodiscard]] std::vector<float> LastHiddenHost();
  /// Monotonic count of all-reduce calls; used to keep TP2 step widths equal.
  [[nodiscard]] std::uint64_t AllReduceCount() const;
  /// Number of tokens the most recent speculative cycle fed to the trunk
  /// (pending token plus accepted drafts, including the fallback feed).
  [[nodiscard]] std::uint32_t LastSpecCycleConsumed() const;
  [[nodiscard]] bool HasSpecHidden(const State& state) const;
  /// Whether this state carries a vision prompt or M-RoPE image layout.
  [[nodiscard]] bool HasVisionPrompt(const State& state) const;
  [[nodiscard]] const Config& config() const;
  [[nodiscard]] const gufo::core::GgufReader* reader_for_tokenizer() const;
  [[nodiscard]] std::uint32_t Context() const;
  [[nodiscard]] std::uint32_t RunLayers() const;
  [[nodiscard]] std::size_t WeightBytes() const;
  /// Bytes a session holds from its creation whatever it writes: its
  /// sliding-window K/V and indexer rings, tokens and the drafter's rows.
  [[nodiscard]] std::size_t FixedStateBytes() const;
  /// Bytes a session at the full context holds in its state regions: the K/V
  /// rows of the full-attention layers and the indexer pools. A region maps
  /// its pages as the session writes (DemandMapped()), or is allocated whole.
  [[nodiscard]] std::size_t DemandStateBytes() const;
  /// Whether the state regions take pages as a session writes them. Then
  /// FixedStateBytes() + DemandStateBytes() is what a session may come to
  /// hold, and less than that is held at first.
  [[nodiscard]] bool DemandMapped() const;
  /// The session's account of its regions' pages; null unless DemandMapped().
  [[nodiscard]] std::shared_ptr<gufo::mem::StateAccount> StateAccount(
      const State& state) const;
  /// Tokens of one prefill pass at most.
  [[nodiscard]] std::uint32_t ChunkTokens() const;
  /// Rows one prefill pass may reach when the pass is a single elastic chunk
  /// (a whole image prompt), never above ChunkTokens()'s scratch bound. The
  /// prefill scratch is sized for this, so one pass can carry the prompt
  /// without a second, trailing chunk; ChunkTokens() stays the pass size that
  /// the stream cache identity is keyed on.
  [[nodiscard]] std::uint32_t ElasticChunkTokens() const;
  /// Serialized bytes of one complete session state (tokens + KV + indexer)
  /// of a session allocated whole. A demand-mapped session has no such image.
  [[nodiscard]] std::size_t StateBytes() const;
  /// Copies bytes [offset, offset + out.size()) of a state snapshot.
  void CaptureStatePiece(const State& state, std::size_t offset,
                         std::span<std::byte> out) const;
  /// Restores a snapshot piece. Pieces may arrive in any order; call
  /// CommitRestore once every byte has been loaded.
  void LoadStatePiece(State& state, std::size_t offset,
                      std::span<const std::byte> in);
  void CommitRestore(State& state);
  [[nodiscard]] bool BeginTpOperation(std::uint64_t index, std::string* error);
  [[nodiscard]] bool EndTpOperation(std::uint64_t index, std::string* error);
  /// Waits for this rank's stream and every queued TP2 exchange.
  [[nodiscard]] bool Drain(std::string* error);

  // Row granularity for the component cache.
  [[nodiscard]] std::size_t LayerCount() const;
  [[nodiscard]] bool LayerIsSwa(std::uint32_t layer) const;
  [[nodiscard]] bool LayerHasIndexer(std::uint32_t layer) const;
  [[nodiscard]] std::size_t KvRowBytes() const;
  /// Step 26 Track 1B: whether the MLA layers store Q8_0 KV rows (672 bytes)
  /// instead of FP16 rows (1152 bytes).  Opt-in via `HY4_KV_Q8=1` (or
  /// `/tmp/hy4-kv-q8`), gated off by `HY4_NO_STEP26` / `HY4_NO_STEP26_KVQ8`,
  /// sampled once at load time with the model's MLA geometry, and fixed for
  /// the engine's lifetime.  SWA layers always stay FP16.
  [[nodiscard]] bool Q8KvEnabled() const;
  /// Step 29 Track 2A: whether this boot trims the SWA checkpoint components
  /// to one live window (512 rows, exact same lossless math as layout 6's
  /// SWA trim) while the full-attention MLA rows stay 100% lossless FP16.
  /// Sampled once at load time right beside the Q8_0 KV mode, so the
  /// checkpoint layout (`layout 7`), every component descriptor and the
  /// runner's `state_abi` derive from one decision for the engine's lifetime.
  /// Off under Q8_0 (layout 6 already trims) and under `HY4_NO_STEP29` /
  /// `HY4_NO_STEP29_SWA_TRIM` / `/tmp/hy4-no-step29[-swa-trim]`.
  [[nodiscard]] bool SwaCheckpointTrimEnabled() const noexcept;
  /// Bytes one KV row of `layer` occupies on device (672 when
  /// Q8KvEnabled() and the layer is a full-attention MLA layer, else 1152).
  [[nodiscard]] std::size_t KvRowBytes(std::uint32_t layer) const;
  [[nodiscard]] std::size_t KvRows(std::uint32_t layer) const;
  [[nodiscard]] std::size_t IndexerRowBytes() const;
  [[nodiscard]] std::size_t IndexerPoolRows() const;
  /// Step 32: ring capacities that bound how far past an in-pass checkpoint
  /// boundary a chunk may advance without overwriting rows a continuation
  /// from that boundary still needs.
  [[nodiscard]] std::uint32_t SwaRows() const;
  [[nodiscard]] std::uint32_t IndexerRingRows() const;
  void CopyKvRowsOut(const State& state, std::uint32_t layer,
                     std::size_t first, std::size_t end,
                     std::span<std::byte> out,
                     gufo::hip::TransferStream* transfer = nullptr) const;
  void CopyKvRowsIn(State& state, std::uint32_t layer, std::size_t first,
                    std::size_t end, std::span<const std::byte> in,
                    gufo::hip::TransferStream* transfer = nullptr,
                    std::size_t valid_rows = 0);
  // which: 0 = iv, 1 = ig, 2 = pool.
  void CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                          std::uint32_t which, std::size_t first,
                          std::size_t end, std::span<std::byte> out,
                          gufo::hip::TransferStream* transfer = nullptr) const;
  void CopyIndexerRowsIn(State& state, std::uint32_t layer,
                         std::uint32_t which, std::size_t first,
                         std::size_t end, std::span<const std::byte> in,
                         gufo::hip::TransferStream* transfer = nullptr,
                         std::size_t valid_rows = 0);
  void CopyTokenRowsOut(const State& state, std::size_t first,
                        std::size_t end, std::span<std::byte> out) const;
  void CopyTokenRowsIn(State& state, std::size_t first, std::size_t end,
                       std::span<const std::byte> in);
  void BeginRowRestore(State& state, std::size_t valid_rows = 0);
  void CommitRowRestore(
      State& state,
      std::size_t valid_rows = static_cast<std::size_t>(-1));
  void ReconcilePosition(State& state, std::size_t valid_rows);
  [[nodiscard]] std::size_t LogitsBytes() const;
  void CopyLogitsOut(std::span<std::byte> out) const;
  void CopyLogitsIn(std::span<const std::byte> in);
  [[nodiscard]] std::size_t PrivateStateBytes() const;
  void CopyPrivateOut(const State& state, std::span<std::byte> out) const;
  void CopyPrivateIn(State& state, std::span<const std::byte> in,
                     gufo::hip::TransferStream* transfer = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_ENGINE_HPP_
