#ifndef GUFO_SERVER_TP_EXECUTOR_HPP_
#define GUFO_SERVER_TP_EXECUTOR_HPP_

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/cli/serve/tp_bulk.hpp"
#include "src/cli/serve/tp_control.hpp"
#include "src/cli/serve/tp_peer_store.hpp"
#include "src/core/platform/direct_io.hpp"

namespace gufo::server {

/// Running digest of the model calls one TP2 request made and their results.
///
/// Rank 0 adds each call as it runs it and rank 1 as it executes the same
/// instruction, through the same functions below, so a difference means the
/// ranks ran different calls or got different results. FNV-1a detects
/// accidents; it is not meant to resist an adversary.
class TpExecutionDigest {
public:
  void Add(std::uint64_t value) noexcept;
  void Add(std::span<const TextRunnerToken> tokens) noexcept;
  [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

private:
  std::uint64_t value_{0xcbf29ce484222325ULL};
};

/// The instruction's operation and arguments, before the call runs. The index
/// and the `kEnd` digest are transport fields and are not part of the digest.
void DigestTpCall(TpExecutionDigest& digest, const TpInstruction& instruction,
                  std::span<const TextRunnerToken> prefill_prompt = {});
/// What a call produced, including the state's checkpoint position after it.
void DigestTpPrefill(TpExecutionDigest& digest, const TextPrefillStep& step,
                     std::size_t checkpoint);
void DigestTpAdvance(TpExecutionDigest& digest, std::size_t checkpoint);
void DigestTpDecode(TpExecutionDigest& digest, const TextDecodeStep& step,
                    std::size_t checkpoint);
/// A call that threw. Both ranks record a deterministic failure identically.
void DigestTpFailure(TpExecutionDigest& digest);

bool TpCacheAcknowledged(TpInstructionOp op) noexcept;

/// Where rank 0's instructions go: the control channel in production, a
/// capture in tests.
class TpInstructionSink {
public:
  virtual ~TpInstructionSink() = default;
  virtual void Synchronize(std::uint64_t sequence, TpInstruction instruction,
                           const std::function<void()>& local) = 0;
  /// Sends one instruction for `sequence` (zero for one that belongs to no
  /// single request) and assigns its channel-wide index, stored in `*index`.
  [[nodiscard]] virtual bool Send(std::uint64_t sequence,
                                  TpInstruction instruction,
                                  std::uint64_t* index, std::string* error) = 0;
};

class TpControlInstructionSink final : public TpInstructionSink {
public:
  explicit TpControlInstructionSink(std::shared_ptr<TpControlChannel> channel,
                                    std::shared_ptr<TpResponseBroker> broker)
      : channel_(std::move(channel)), broker_(std::move(broker)) {}
  void Synchronize(std::uint64_t sequence, TpInstruction instruction,
                   const std::function<void()>& local) override;

  [[nodiscard]] bool Send(std::uint64_t sequence, TpInstruction instruction,
                          std::uint64_t* index, std::string* error) override;

private:
  std::shared_ptr<TpControlChannel> channel_;
  std::shared_ptr<TpResponseBroker> broker_;
  std::mutex sync_mutex_;
  std::mutex mutex_;
  std::uint64_t next_index_{0};
};

/// The collective scope of one model call. Both ranks bind the channel-wide
/// index of the call's instruction around it, so an exchange of one call can
/// never pair with an exchange of another, whichever requests are open.
/// Serving binds the communicator's operation scope; tests without one pass
/// none.
class TpCallScope {
public:
  virtual ~TpCallScope() = default;
  [[nodiscard]] virtual bool Begin(std::uint64_t index, std::string* error) = 0;
  [[nodiscard]] virtual bool End(std::uint64_t index, std::string* error) = 0;
};

/// Names the TP2 request a scheduled request belongs to. Serving passes it as
/// the request's prompt context, so `TpMirroredRunner::SetPromptContext`, which
/// the pool calls when it leases a state to the request, binds the state's
/// model calls to the request.
struct TpRequestContext final : TextPromptContext {
  explicit TpRequestContext(
      std::uint64_t sequence,
      std::shared_ptr<const TextPromptContext> images = {})
      : sequence(sequence), images(std::move(images)) {
    if (this->images != nullptr) {
      cache_identity = this->images->cache_identity;
      cache_prefixes = this->images->cache_prefixes;
    }
  }
  std::uint64_t sequence;
  /// The request's own prompt context from `PreparePrompt` (its images), which
  /// the model sees; rank 1 receives it with the request.
  std::shared_ptr<const TextPromptContext> images;
};

/// Rank 0's runner in a TP2 pair.
///
/// Runs every call on the wrapped runner. Just before each call that changes
/// model state it sends the call to rank 1 as an instruction, so rank 1 makes
/// the same call on the same state while rank 0 makes it; both then meet in the
/// call's exchanges. Selection (`SelectNext`, `PreviewFirstToken`) reads only
/// logits and stays local. The scheduler above is unchanged, so its stop,
/// cancellation and length decisions reach rank 1 simply as the calls rank 0
/// no longer makes. Several requests may be open: each call belongs to the
/// request whose state it runs on, and a batched call to all of its members.
///
/// Rank 0's component cache owns both ranks' checkpoints: its adapter presents
/// rank 1's state as further components holding references into rank 1's own
/// store (`PairAdapter`, `TpPeerStore`), so rank 1's half stays on rank 1.
/// Cache operations that change a slot are acknowledged before the next
/// forward on it. It never
/// forwards a request's cancellation check to the model session: a session
/// aborting between layers would strand rank 1 inside an exchange, so
/// cancellation acts only between calls, where the scheduler already checks.
///
/// A request may reuse what another computed before rank 1 judged it; it then
/// fails if rank 1 rejects that producer (`AwaitDependencies`), and nothing a
/// rejected request left is reused (`CanContinue`, and a checkpoint's producer
/// at restore), so a disagreement never spreads through the cache.
class TpMirroredRunner final
    : public TextModelRunner,
      public std::enable_shared_from_this<TpMirroredRunner> {
public:
  /// Reads rank 1's cache components from `bulk`, so rank 1's `TpExecutor`
  /// must be coming up meanwhile. Rank 1's halves of checkpoints stay in rank
  /// 1's store; `bulk` carries their completions and releases.
  TpMirroredRunner(std::shared_ptr<TextModelRunner> inner,
                   std::shared_ptr<TpInstructionSink> sink,
                   std::shared_ptr<TpBulkSocket> bulk,
                   std::shared_ptr<TpCallScope> scope = {});
  ~TpMirroredRunner() override;

  /// Opens `sequence`, the request rank 1 was just told about. Its model calls
  /// are those on the state the pool leases to it, which `SetPromptContext`
  /// binds to the request through its `TpRequestContext`.
  /// `constraint_mirrored`: rank 1 rebuilt the request's constraint, so its
  /// multi-token cycles can be mirrored like an unconstrained request's.
  void BeginRequest(std::uint64_t sequence, bool constraint_mirrored = false);
  /// Sends `kEnd` with the request's instruction count and digest and
  /// releases its state. Returns false when the send failed.
  [[nodiscard]] bool EndRequest(std::uint64_t sequence, std::string* error);
  /// Records rank 1's verdict on an ended request, which must include
  /// `AwaitDependencies`. A state it left is not reused once rank 1 disagreed.
  void Settle(std::uint64_t sequence, bool agreed);
  /// Waits for the verdicts on the requests whose state `sequence` reused
  /// before their verdict arrived, however long those requests stay open;
  /// false when rank 1 rejected one, or a verdict did not arrive in time after
  /// its request ended. The request then fails too.
  [[nodiscard]] bool AwaitDependencies(std::uint64_t sequence) const;
  /// How long an ended producer's verdict may take. For tests.
  void SetDependencyGrace(std::chrono::milliseconds grace) noexcept {
    dependency_grace_ = grace;
  }
  /// Why the instruction channel failed, or empty while it works.
  [[nodiscard]] std::string Failure() const;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override;
  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override;
  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override;
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override;
  [[nodiscard]] std::string ToolDialectId() const override;
  /// Rank 1 builds a request's reasoning budget with its own runner, so rank
  /// 0 must build it from the same tags, control tokens and vocabulary.
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override;
  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override;
  [[nodiscard]] std::uint32_t VocabularySize() const override;
  [[nodiscard]] DeviceProbeStatus PollDevice() const override;
  [[nodiscard]] bool DeviceUsable() const override;
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override;
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override;
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override;
  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override;
  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override;
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override;
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override;
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override;
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram,
                                           std::size_t sessions) const override;
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override;
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override;
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override;
  [[nodiscard]] bool CanContinue(const TextRunnerState& state,
                                 std::size_t prompt_tokens) const override;
  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override;
  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override;
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override;
  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override;
  void PrepareBatchExecution(TextRunnerState& state) const override;
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override;
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t boundary) const override;
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const InPassConsumer& consume) const override;
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override;
  void Advance(TextRunnerState& state, TextRunnerToken token) const override;
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override;
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override;
  void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const override;
  [[nodiscard]] bool MixedDecodeReady(
      const TextRunnerState& state) const override;
  [[nodiscard]] TextMixedStep PrefillBesideDecode(
      TextRunnerState& prefill, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders) const override;
  [[nodiscard]] TextMixedStep PrefillBesideDecodeThrough(
      TextRunnerState& prefill, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders,
      std::span<const std::size_t> checkpoints,
      const std::function<void(std::size_t)>& capture) const override;
  [[nodiscard]] TextPrefillBatchStep PrefillBatch(
      std::span<const TextPrefillBatchItem> items) const override;
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override;
  void PrepareCancellation(TextRunnerState& state) const override;

private:
  class State;
  class CallScope;
  class Bulk;
  class PairSlot;
  class PairAdapter;
  class DiskMirror;
  /// An open request's share of the instruction stream.
  struct Request {
    std::uint64_t count{0};
    TpExecutionDigest digest;
    bool constraint_mirrored{false};
  };
  /// Where an instruction went: its request and channel-wide index.
  struct Sent {
    std::uint64_t sequence{0};
    std::uint64_t index{0};
  };

  /// Whether rank 1 can mirror the multi-token cycles of the request `state`
  /// is leased to: always without a constraint, else when rank 1 rebuilt it.
  [[nodiscard]] bool CyclesMirrored(
      const TextRunnerState& state,
      const sampling::SamplerState& sampler) const;
  /// Runs a cache call on both ranks and returns the request it belongs to.
  std::uint64_t CacheCall(std::uint32_t state, const TpInstruction& instruction,
                          const std::function<void()>& local) const;

  [[nodiscard]] static State& Mirrored(TextRunnerState& state);
  [[nodiscard]] static const State& Mirrored(const TextRunnerState& state);
  /// Records and sends an instruction for the request `state` is leased to.
  /// Throws when the state serves no request or the channel has failed; the
  /// call must not run then, because rank 1 would never join its exchanges.
  Sent Send(std::uint32_t state, const TpInstruction& instruction,
            std::span<const TextRunnerToken> prefill_prompt = {}) const;
  /// Sends a batched advance or decode, recording each member in its own
  /// request.
  Sent SendBatch(TpInstruction& instruction) const;
  /// Sends a pass that prefills for one request and decodes one row for each
  /// member: the prefill is recorded in its request, each member in its own.
  Sent SendMixed(std::uint32_t prefill_state,
                 TpInstruction& instruction) const;
  /// Sends a reset, which may happen between requests too. Cannot throw: the
  /// component cache resets states from `noexcept` paths, so a failed send
  /// is kept and fails the next call instead.
  void SendInvalidate(std::uint32_t state) const noexcept;
  /// Sends that rank 0's cache freed the pages of `state`'s session past
  /// `tokens` tokens, so rank 1 frees the same ones. Cannot throw, as a
  /// reset cannot: the cache frees pages from its own trim path.
  void SendTrim(std::uint32_t state, std::uint64_t tokens) const noexcept;
  void Record(std::uint64_t sequence,
              const std::function<void(TpExecutionDigest&)>& add) const;
  /// A cache operation that belongs to no request, unacknowledged and
  /// acknowledged. Both throw when the channel failed.
  void SendCacheOp(const TpInstruction& instruction) const;
  void SyncCacheOp(const TpInstruction& instruction) const;
  void FailBulk(const std::string& reason) const noexcept;
  /// The request that last changed the state, recorded in its checkpoints.
  [[nodiscard]] std::uint64_t ProducerOf(std::uint32_t state) const;
  /// A restore into `state` completed; false refuses what a rejected request
  /// left. `nonce` names the process that wrote the checkpoint.
  [[nodiscard]] bool AdoptRestored(std::uint32_t state, std::uint64_t nonce,
                                   std::uint64_t producer) const;
  void ForgetProducer(std::uint32_t state) const noexcept;

  std::shared_ptr<TextModelRunner> inner_;
  std::shared_ptr<TpInstructionSink> sink_;
  std::shared_ptr<TpCallScope> scope_;
  mutable std::recursive_mutex call_mutex_;
  bool multi_token_decode_{false};
  mutable std::mutex mutex_;
  mutable std::unordered_map<std::uint64_t, Request> requests_;
  /// State id to the request it is leased to.
  mutable std::unordered_map<std::uint32_t, std::uint64_t> leases_;
  /// State id to the last request that changed it, zero after a reset.
  mutable std::unordered_map<std::uint32_t, std::uint64_t> producers_;
  /// Requests rank 1 has not judged yet, and those it disagreed with.
  mutable std::unordered_set<std::uint64_t> unsettled_;
  mutable std::unordered_set<std::uint64_t> rejected_;
  /// Request to the unjudged requests whose live state it reused.
  mutable std::unordered_map<std::uint64_t, std::unordered_set<std::uint64_t>>
      dependencies_;
  mutable std::condition_variable settled_;
  std::chrono::milliseconds dependency_grace_{std::chrono::seconds(60)};
  mutable std::string failure_;
  /// Names this process in the checkpoints it writes, so a restore in the same
  /// process can check the producing request's verdict.
  std::uint64_t nonce_{0};
  /// Rank 1's cache components, as it reported them.
  std::vector<cache::ComponentDescriptor> peer_components_;
  /// Bytes of session state rank 1 can back of the demand-mapped sessions
  /// (its hello's last word); zero when it named none.
  std::uint64_t peer_state_capacity_bytes_{0};
  /// Last: its reader thread uses everything above.
  std::unique_ptr<Bulk> bulk_;
};

/// Rank 1's side of a TP2 pair: executes rank 0's instructions on its own
/// states, which it creates up front in the same number and order as rank 0's
/// pool, so a state id names corresponding states on both ranks. It keeps its
/// half of rank 0's checkpoints in a `TpPeerStore` under rank 0's keys.
class TpExecutor {
public:
  /// Sends rank 1's cache components over `bulk`, then allocates the states
  /// and the store's backing (`store.ram_bytes` of pinned host memory).
  TpExecutor(std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
             std::shared_ptr<TpBulkSocket> bulk,
             std::shared_ptr<TpCallScope> scope = {},
             TpPeerStoreOptions store = {});
  ~TpExecutor();

  using Respond = std::function<bool(const TpControlResponse&, std::string*)>;
  [[nodiscard]] std::size_t open_requests() const { return requests_.size(); }
  /// Rank 1's half of rank 0's checkpoints.
  [[nodiscard]] TpPeerStore::Stats PeerStoreStats() const {
    return store_->Snapshot();
  }
  /// See `TpPeerStore::Flush`.
  bool FlushPeerStore(std::chrono::milliseconds timeout) {
    return store_->Flush(timeout);
  }

  /// Executes one command from rank 0: `kSingle` opens a request, and an
  /// instruction makes a model call for the request it names, for the members
  /// of a batch, or (sequence 0) a reset or drop between requests. `respond`
  /// sends cache acknowledgements, and a request's verdict when its `kEnd`
  /// arrives: empty when both ranks agree, else the first difference or
  /// failure. False when the stream broke the protocol or a send failed: the
  /// pair can no longer be trusted.
  [[nodiscard]] bool Execute(const TpControlCommand& command,
                             const Respond& respond, std::string* error);

private:
  struct OwnChoice {
    bool stop{false};
    TextRunnerToken token{0};
  };
  struct Request;
  class Bulk;

  [[nodiscard]] bool Open(const TpControlCommand& begin, std::string* error);
  [[nodiscard]] bool ExecuteIdle(const TpInstruction& instruction,
                                 std::string* error);
  [[nodiscard]] bool ExecuteCall(std::uint64_t sequence, Request& request,
                                 const TpInstruction& instruction,
                                 const Respond& respond, std::string* error);
  [[nodiscard]] bool ExecuteCacheOp(std::uint64_t sequence,
                                    const TpInstruction& instruction,
                                    const Respond& respond, std::string* error);
  [[nodiscard]] bool ExecuteBatch(const TpInstruction& instruction,
                                  std::string* error);
  /// Rank 1's half of kPrefillBesideDecode: one pass that advances the
  /// owner's prompt and produces one token for each member.
  [[nodiscard]] bool ExecuteMixed(const TpInstruction& instruction,
                                  std::string* error);
  /// Rank 1's half of kPrefillBatch: one pass that advances several prompts
  /// together, each member's slice ending at or before its prompt.
  [[nodiscard]] bool ExecutePrefillBatch(const TpInstruction& instruction,
                                         std::string* error);
  /// Runs a kStash or kLoadStashed on this thread, so the channel orders it
  /// between the slot's calls; throws when it fails.
  void RunStored(const TpInstruction& instruction);
  /// Runs a kLoadStashed on the async SDMA load worker thread using its own
  /// staging buffer and restore stream (inside BesideDecodeScope).
  void RunStoredLoad(const TpInstruction& instruction);
  /// Background worker loop draining queued kLoadStashed ops on Rank 1's SDMA
  /// copy engine while the instruction thread keeps stepping kDecodeBatch.
  void LoadWorkerLoop();
  /// Starts the lazy 8-lane O_DIRECT + io_uring prefetch pool. Called under
  /// `load_mutex_` on the first disk-only kLoadStashed job.
  void EnsureDirectLoadPoolLocked() noexcept;
  /// Prefetch reader lane loop: fills one 4 MiB aligned lane per job.
  void LoadReaderLoop();
  [[nodiscard]] std::span<std::byte> DirectLaneSpan(int lane) noexcept;
  /// Waits until all queued and in-flight kLoadStashed jobs for `slot` (or all
  /// slots when nullopt) have finished.
  void DrainLoadWorker(std::optional<std::uint32_t> slot);
  /// Host memory for a load read back from disk (inline path).
  [[nodiscard]] std::span<std::byte> Staging(std::size_t bytes);
  /// Host memory for a load read back from disk (async SDMA worker path).
  [[nodiscard]] std::span<std::byte> LoadStaging(std::size_t bytes);
  [[nodiscard]] const cache::ComponentDescriptor& Descriptor(
      cache::ComponentId id) const;
  [[nodiscard]] bool TakeIndex(const TpControlCommand& command,
                               std::string* error);
  [[nodiscard]] TextRunnerState& StateFor(std::uint32_t id);
  /// Rank 1's own greedy choice from the state's current logits.
  [[nodiscard]] OwnChoice ChooseGreedy(TextRunnerState& state) const;
  /// Binds or releases a forward's collective scope; false when the pair's
  /// collectives can no longer be trusted.
  [[nodiscard]] bool BeginScope(std::uint64_t index, std::string* error);
  [[nodiscard]] bool EndScope(std::uint64_t index, std::string* error);

  // Host time a batched decode takes after its forward: the members'
  // bookkeeping and greedy choices, which rank 0's next instruction waits
  // behind on this rank. Logged per batch, averaged over 64, while
  // /tmp/hy4-batch-timing exists.
  void NoteBatchAfter(std::chrono::steady_clock::time_point start);
  double batch_after_ms_{0.0};
  std::uint32_t batch_after_batches_{0};

  std::shared_ptr<TextModelRunner> runner_;
  std::shared_ptr<TpCallScope> scope_;
  std::unique_ptr<cache::ResourceLedger> ledger_;
  std::unique_ptr<ComponentCacheResources> resources_;
  cache::Adapter* adapter_{nullptr};
  std::unique_ptr<cache::MutationGuard> guard_;
  std::vector<std::unique_ptr<cache::Slot>> slots_;
  std::vector<std::unique_ptr<TextRunnerState>> states_;
  std::unordered_map<std::uint64_t, std::unique_ptr<Request>> requests_;
  std::uint64_t next_index_{0};
  /// Holds payloads from `resources_`' pool.
  std::shared_ptr<TpPeerStore> store_;
  std::shared_ptr<std::atomic<std::size_t>> state_sheds_{
      std::make_shared<std::atomic<std::size_t>>(0)};
  bool shed_installed_{false};
  /// Slots whose restore lost a load since its kBeginRestore: its kValidate
  /// refuses.
  std::unordered_set<std::uint32_t> failed_restores_;
  /// Set once this rank capped the sessions' state promise as rank 0 did;
  /// the destructor lifts the cap.
  bool shared_promise_{false};
  /// The store's backing, registered with the state ledger as its own grant;
  /// the destructor removes it.
  std::size_t lender_grant_{0};
  std::shared_ptr<void> staging_owner_;
  std::span<std::byte> staging_;
  enum class LoadPrefetchState : std::uint8_t {
    kQueued = 0,
    kReading = 1,
    kReady = 2,
  };
  struct LoadJob {
    TpInstruction instruction;
    std::uint64_t sequence{0};
    std::vector<cache::ComponentPosition> positions;
    Respond respond;
    LoadPrefetchState prefetch_state{LoadPrefetchState::kQueued};
    int lane{-1};
    std::span<const std::byte> prefetched_source{};
    std::string prefetch_error;
  };
  static constexpr std::size_t kDirectLoadLanes = 8;
  static constexpr std::size_t kDirectLoadLaneBytes = 4ULL << 20;
  static constexpr std::size_t kMaxInFlightLoadCopies = 4;
  [[nodiscard]] bool SendRespond(const Respond& respond,
                                 const TpControlResponse& response,
                                 std::string* error);
  // Async SDMA load worker for restore-beside-decode on Rank 1.
  std::mutex respond_mutex_;
  std::mutex load_mutex_;
  std::condition_variable load_cv_;
  std::deque<std::shared_ptr<LoadJob>> load_queue_;
  std::optional<std::uint32_t> load_in_flight_slot_;
  std::string load_respond_error_;
  bool load_stop_{false};
  std::shared_ptr<void> load_staging_owner_;
  std::span<std::byte> load_staging_;
  std::thread load_worker_;
  std::shared_ptr<void> direct_load_owner_;
  std::byte* direct_load_base_{nullptr};
  std::array<platform::DirectIoRing, kDirectLoadLanes> direct_load_rings_;
  std::uint32_t free_load_lanes_mask_{(1u << kDirectLoadLanes) - 1u};
  bool direct_load_pool_started_{false};
  bool direct_load_pool_failed_{false};
  std::vector<std::thread> load_readers_;
  /// Last: its thread uses the store above.
  std::unique_ptr<Bulk> bulk_;
};

}  // namespace gufo::server

#endif  // GUFO_SERVER_TP_EXECUTOR_HPP_
