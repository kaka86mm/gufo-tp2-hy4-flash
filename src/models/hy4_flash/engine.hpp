#ifndef GUFO_MODELS_HY4_FLASH_ENGINE_HPP_
#define GUFO_MODELS_HY4_FLASH_ENGINE_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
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
  void Prefill(State& state, std::span<const int> tokens, bool want_logits);
  void PrefillChunk(State& state, std::span<const int> tokens,
                    bool want_logits);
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
                        bool rank0_only_logits = false);
  /// Copies hidden row `row` of the most recent batched pass into `state`'s
  /// per-session MTP/DFly hidden slot.
  void SaveBatchSpecRow(State& state, std::uint32_t row);
  [[nodiscard]] std::size_t StateTokenCount(const State& state) const;
  void PrepareBatchSpecState(State& state, std::uint32_t rows);
  void CommitBatchSpecState(State& state, std::size_t keep,
                            std::uint32_t accepted);
  /// Drafts for a batched speculative cycle using the loaded DFly2 drafter.
  /// Returns an empty vector when no drafter is loaded.
  std::vector<int> DraftNext(State& state, int token, std::uint32_t count);
  /// Batched DFly2 draft for up to six sessions in one five-layer pass.
  bool DraftBatchNext(std::span<State*> states, std::span<const int> anchors,
                      std::span<const std::uint32_t> counts,
                      std::span<std::vector<int>> drafts, float min_accept,
                      bool* out_tp_synced = nullptr);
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
  static constexpr std::uint32_t kMaxVerifyRows = 64;
  [[nodiscard]] std::uint32_t Rank() const;
  [[nodiscard]] std::uint32_t WorldSize() const;
  [[nodiscard]] std::vector<float> Evaluate(State& state, int token,
                                            bool want_logits = true);
  [[nodiscard]] std::vector<float> LogitsHost();
  [[nodiscard]] std::vector<float> LogitsHost(const State& state);
  void SetStateLogits(State& state, std::span<const float> values);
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
  std::vector<int> SpeculativeDecode(State& state, int token,
                                     std::uint32_t drafts,
                                     std::uint32_t* accepted,
                                     const ConstraintPicker* picker = nullptr,
                                     bool first_fresh = false,
                                     int* synced_first = nullptr,
                                     const SampleVerifier* verifier = nullptr);
  [[nodiscard]] std::vector<float> MtpLogitsHost();
  /// The trunk hidden state the MTP block consumes (post output_norm).
  [[nodiscard]] std::vector<float> LastHiddenHost();
  /// Monotonic count of all-reduce calls; used to keep TP2 step widths equal.
  [[nodiscard]] std::uint64_t AllReduceCount() const;
  /// Number of tokens the most recent speculative cycle fed to the trunk
  /// (pending token plus accepted drafts, including the fallback feed).
  [[nodiscard]] std::uint32_t LastSpecCycleConsumed() const;
  [[nodiscard]] bool HasSpecHidden(const State& state) const;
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
  [[nodiscard]] std::size_t KvRows(std::uint32_t layer) const;
  [[nodiscard]] std::size_t IndexerRowBytes() const;
  [[nodiscard]] std::size_t IndexerPoolRows() const;
  void CopyKvRowsOut(const State& state, std::uint32_t layer,
                     std::size_t first, std::size_t end,
                     std::span<std::byte> out) const;
  void CopyKvRowsIn(State& state, std::uint32_t layer, std::size_t first,
                    std::size_t end, std::span<const std::byte> in,
                    gufo::hip::TransferStream* transfer = nullptr,
                    std::size_t valid_rows = 0);
  // which: 0 = iv, 1 = ig, 2 = pool.
  void CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                          std::uint32_t which, std::size_t first,
                          std::size_t end, std::span<std::byte> out) const;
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
