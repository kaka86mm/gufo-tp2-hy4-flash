#include "src/models/hy4_flash/runner.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "gufo/ext/component_cache_resources.hpp"
#include "gufo/ext/host_budget.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/admission_query.hpp"
#include "src/core/hip/component_cache_resources.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/logging/logging.hpp"
#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/hy4_flash/cache_adapter.hpp"
#include "src/models/hy4_flash/chat_template.hpp"
#include "src/models/hy4_flash/engine.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#ifdef GUFO_ENABLE_TP2_RDMA
#include "src/models/qwen38_flash_next/kernels/rocm/verbs.hpp"
#endif

namespace gufo::models::hy4_flash {
namespace {

using namespace gufo::ext;

bool RunnerFileExists(const char* path) {
  if (std::FILE* f = std::fopen(path, "r")) {
    std::fclose(f);
    return true;
  }
  return false;
}

bool Step14SpecEnabled() {
  if (const char* v = std::getenv("HY4_NO_STEP14")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP14_SPEC")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  return !RunnerFileExists("/tmp/hy4-no-step14") &&
         !RunnerFileExists("/tmp/hy4-no-step14-spec");
}

bool HasBatchSpecOverride() {
  if (const char* v = std::getenv("HY4_BATCH_SPEC_K")) {
    if (v[0] != '\0') return true;
  }
  return RunnerFileExists("/tmp/hy4-batch-spec-k");
}

constexpr std::string_view kStateAbi = "hy4-flash-rocm-session-v1";
// Bump this whenever a kernel that feeds the KV cache or the logits changes:
// checkpoints carry KV rows and a logits row, so a build with different
// arithmetic must never restore another build's checkpoint.
constexpr std::string_view kNumericsId = "hy4-num-20261206-b62dec2";
std::uint32_t SpeculativeWidth() {
  const char* v = std::getenv("HY4_SPEC_K");
  int n = v != nullptr ? std::atoi(v) : 0;
  // Development-only tuning hook: lets a running TP2 pair compare draft
  // widths without paying a full model reload per experiment.
  if (std::FILE* f = std::fopen("/tmp/hy4-spec-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  return static_cast<std::uint32_t>(n > 0 ? std::min(n, 8) : 0);
}

// Zero means "choose from the prompt length": short prompts amortize weight
// reads with a wide 2048-token chunk, while long prompts keep the 512-token
// sparse/masked attention footprint.
std::uint32_t PrefillChunkOverride() {
  std::uint32_t v = 0;
  if (const char* s = std::getenv("HY4_PREFILL_CHUNK")) {
    const int n = std::atoi(s);
    if (n >= 16) v = static_cast<std::uint32_t>(n);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-prefill-chunk", "r")) {
    int n = 0;
    if (std::fscanf(f, "%d", &n) == 1 && n >= 16) {
      v = static_cast<std::uint32_t>(n);
    }
    std::fclose(f);
  }
  return v;
}

// Memory the sessions' demand-mapped state may come to hold on this host,
// read after the model and its scratch are resident. The HIP heap is the
// GTT aperture, wider than RAM, so its free bytes are not memory the host
// can back: what counts is the host's available memory above the floor the
// state page pool keeps free. HY4_STATE_CAPACITY_GIB names the figure
// instead, for two ranks that must share one budget or for a small pool.
// The aperture's free bytes are read raw: every admission reads them less
// the state sessions were promised, and this figure is what bounds that
// promise (so read on rank 1, it found 3 GiB where the host could back
// over 20).
std::optional<std::size_t> StateCapacityBytes() {
  if (const char* v = std::getenv("HY4_STATE_CAPACITY_GIB")) {
    const double gib = std::atof(v);
    if (gib > 0.0 && gib < 1024.0)
      return static_cast<std::size_t>(
          gib * static_cast<double>(std::uint64_t{1} << 30));
  }
  std::size_t aperture_free = 0, aperture_total = 0;
  if (hipMemGetInfo(&aperture_free, &aperture_total) != hipSuccess) {
    (void)hipGetLastError();
    return std::nullopt;
  }
  const std::uint64_t host = gufo::mem::HostAvailableBytes();
  const std::uint64_t floor = gufo::mem::HostFloorBytes();
  const std::uint64_t host_left = host > floor ? host - floor : 0;
  return static_cast<std::size_t>(
      std::min<std::uint64_t>(aperture_free, host_left));
}

// Draft width for one batched speculative verify pass. The default is
// intentionally smaller than the single-session width: one pass carries
// sessions * (drafts + 1) rows.
std::uint32_t BatchSpecWidth() {
  int n = 3;
  if (const char* v = std::getenv("HY4_BATCH_SPEC_K")) {
    if (v[0] != '\0') n = std::atoi(v);
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-batch-spec-k", "r")) {
    int file_n = 0;
    if (std::fscanf(f, "%d", &file_n) == 1) n = file_n;
    std::fclose(f);
  }
  if (n < 0) n = 0;
  if (n > 7) n = 7;
  return static_cast<std::uint32_t>(n);
}

class Hy4TextRunnerState final : public TextRunnerState {
 public:
  Hy4TextRunnerState(Hy4Engine& engine,
                     std::shared_ptr<Hy4Engine::State> engine_state,
                     cache::Slot* slot)
      : engine_(&engine),
        engine_state_(std::move(engine_state)),
        slot_(slot) {}

  void Invalidate() noexcept override {
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[pending] invalidate pos=%zu pending=%d\n",
                   position_, static_cast<int>(pending_));
    }
    position_ = 0;
    try {
      engine_->Reset(*engine_state_);
    } catch (...) {
    }
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).valid = false;
    pending_ = -1;
    reset_spec_ema();
    logits_.clear();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    // What the session holds now: its rings, and the pages of its regions
    // that are mapped (all of them where the regions are allocated whole).
    std::size_t held = engine_->FixedStateBytes();
    const auto account = engine_->StateAccount(*engine_state_);
    held += account ? account->mapped_bytes() : engine_->DemandStateBytes();
    return {.per_request_state_bytes = held, .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] std::shared_ptr<gufo::mem::StateAccount> state_account()
      const override {
    return engine_->StateAccount(*engine_state_);
  }

  [[nodiscard]] Hy4Engine::State& engine_state() const {
    return *engine_state_;
  }
  [[nodiscard]] const std::vector<float>& logits() const { return logits_; }
  void set_logits(std::vector<float> values) {
    logits_ = std::move(values);
  }
  [[nodiscard]] std::int32_t pending() const noexcept { return pending_; }
  void set_pending(std::int32_t v) noexcept { pending_ = v; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t value) noexcept {
    position_ = value;
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).position = value;
  }
  void mark_valid() noexcept {
    if (slot_ != nullptr) Hy4CacheAdapter::As(*slot_).valid = true;
  }
  [[nodiscard]] std::uint32_t ema_accept_pm() const noexcept {
    return ema_accept_pm_;
  }
  [[nodiscard]] std::uint32_t spec_rounds() const noexcept {
    return spec_rounds_;
  }
  void reset_spec_ema() noexcept {
    ema_accept_pm_ = 500;
    spec_rounds_ = 0;
  }
  void note_spec_round(std::uint32_t proposed,
                       std::uint32_t accepted) noexcept {
    if (proposed == 0) return;
    const std::uint32_t clamped = std::min(accepted, proposed);
    const std::uint32_t rate_pm = (clamped * 1000u) / proposed;
    ema_accept_pm_ = (ema_accept_pm_ * 3u + rate_pm) / 4u;
    if (spec_rounds_ < 0xffffffffu) ++spec_rounds_;
  }

 private:
  Hy4Engine* engine_{nullptr};
  std::shared_ptr<Hy4Engine::State> engine_state_;
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
  std::vector<float> logits_;
  // Last token a speculative step emitted but did not feed; SelectNext feeds
  // it before sampling so the trunk logits always match the state.
  std::int32_t pending_{-1};
  std::uint32_t ema_accept_pm_{500};
  std::uint32_t spec_rounds_{0};
};

Hy4TextRunnerState& RequireState(TextRunnerState& state) {
  auto* result = dynamic_cast<Hy4TextRunnerState*>(&state);
  if (result == nullptr) {
    throw std::logic_error("text runner state is not Hy4");
  }
  return *result;
}

const Hy4TextRunnerState& RequireState(const TextRunnerState& state) {
  const auto* result = dynamic_cast<const Hy4TextRunnerState*>(&state);
  if (result == nullptr) {
    throw std::logic_error("text runner state is not Hy4");
  }
  return *result;
}

Hy4ChatDialect LoadDialect(const Hy4Engine& engine) {
  const auto* reader = engine.reader_for_tokenizer();
  const auto raw =
      reader != nullptr ? reader->GetMetadataString("tokenizer.chat_template")
                        : std::nullopt;
  return raw ? Hy4ChatDialect::FromTemplate(*raw)
             : Hy4ChatDialect::FromSuffix(":6124c78e");
}

}  // namespace

class Hy4TextRunner final : public HipTextModelRunner {
 public:
  Hy4TextRunner(std::shared_ptr<Hy4Engine> engine,
                std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                cache::Identity identity)
      : engine_(std::move(engine)),
        tokenizer_(std::move(tokenizer)),
        identity_(std::move(identity)),
        dialect_(LoadDialect(*engine_)) {}

  // Tokens of one prefill pass: the engine's widest, unless overridden.
  [[nodiscard]] std::uint32_t PassTokens() const {
    const std::uint32_t override = PrefillChunkOverride();
    return override != 0 ? override : engine_->ChunkTokens();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "hy4-flash",
        .state_abi = std::string(kStateAbi),
        .max_context = engine_->Context(),
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = engine_->HasVision(),
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = SpeculativeWidth() > 0,
                .batched_multi_token_decode =
                    !RunnerFileExists("/tmp/hy4-no-batch-lookahead"),
                .batched_multi_token_decode_max_width = 6,
                .prefix_reuse = true,
                .mixed_prefill_decode = true,
                .prefill_alignment = 1,
            },
        .scheduling =
            TextSchedulingProfile{
                .pass_tokens = PassTokens(),
                .max_layer_groups = 1,
                .max_yield_decode_width = 6,
            },
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 6; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    const std::size_t fixed = engine_->FixedStateBytes();
    const std::size_t demand = engine_->DemandStateBytes();
    // Sessions that map their state on demand share what the host can back
    // of it; where the regions are allocated whole, every session holds all
    // of it from its creation and the claim says so.
    const bool shared = engine_->DemandMapped();
    const std::optional<std::size_t> capacity =
        shared ? StateCapacityBytes() : std::nullopt;
    server::Logger::Info(
        "loader",
        "event=hy4_state fixed_bytes=" + std::to_string(fixed) +
            " demand_bytes=" + std::to_string(demand) +
            " capacity_bytes=" +
            (capacity ? std::to_string(*capacity) : std::string("none")) +
            " demand_mapped=" + (shared ? "true" : "false") +
            " chunk_tokens=" + std::to_string(engine_->ChunkTokens()));
    return {
        .resident_weights_bytes = engine_->WeightBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = fixed + demand,
        // Pass scratch is shared and already resident; the host fits the
        // sessions' state against the capacity only when this is set.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = ext::HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = ext::HostSnapshotCeilingBytes(),
        .demand_mapped_state_bytes = capacity ? demand : 0,
    };
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tokenizer_->GetVocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              tokenizer_->DecodeTokenCopy(id),
              tokenizer_->IsStopToken(
                  static_cast<tokenization::TokenId>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tokenizer_->GetVocabSize());
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return dialect_.ToolDialectId();
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {
        .start = dialect_.think_begin,
        .forced_end = dialect_.think_end,
        .ends = {dialect_.think_end, dialect_.tools.calls_open},
    };
  }

  [[nodiscard]] ReasoningMarkup ReasoningDelimiters() const override {
    return {.open = dialect_.think_begin, .close = dialect_.think_end};
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return ResolveHy4ReasoningEffort(request.reasoning, dialect_) == "no_think"
               ? ext::InitialOutputState::kContent
               : ext::InitialOutputState::kThought;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(std::string(text), {});
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    const auto ids = tokenizer_->Encode(
        std::string(text),
        {.add_bos = false, .add_eos = false, .parse_special_tokens = true});
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderHy4Chat(request, dialect_);
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizePieces(
      std::string_view rendered, std::span<const Hy4ContentSpan> spans,
      std::optional<std::size_t> stable_prefix_bytes = std::nullopt,
      std::size_t* out_stable_tokens = nullptr) const {
    const auto pieces = SplitHy4ControlTokens(rendered, dialect_, spans);
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(rendered.size() / 3 + 16);
    const tokenization::TokenizerOptions raw_opts{
        .add_bos = false, .add_eos = false, .parse_special_tokens = false};
    if (out_stable_tokens != nullptr) *out_stable_tokens = 0;
    bool recorded_stable = false;
    for (const auto& piece : pieces) {
      const std::size_t piece_start =
          static_cast<std::size_t>(piece.text.data() - rendered.data());
      if (stable_prefix_bytes.has_value() && !recorded_stable &&
          piece_start >= *stable_prefix_bytes) {
        if (piece_start != *stable_prefix_bytes) {
          throw std::logic_error("Hy4 stable prefix is not a token boundary");
        }
        if (out_stable_tokens != nullptr) *out_stable_tokens = tokens.size();
        recorded_stable = true;
      }
      if (piece.is_control) {
        if (const auto id = tokenizer_->FindSpecialToken(piece.text)) {
          tokens.push_back(static_cast<TextRunnerToken>(*id));
          continue;
        }
      }
      const auto chunk = tokenizer_->Encode(piece.text, raw_opts);
      tokens.insert(tokens.end(), chunk.begin(), chunk.end());
    }
    if (stable_prefix_bytes.has_value() && !recorded_stable) {
      if (*stable_prefix_bytes != rendered.size()) {
        throw std::logic_error("Hy4 stable prefix landed inside a piece");
      }
      if (out_stable_tokens != nullptr) *out_stable_tokens = 0;
    }
    return tokens;
  }

  [[nodiscard]] static bool RequestHasImages(
      const ChatRequest& request) noexcept {
    return std::any_of(request.messages.begin(), request.messages.end(),
                       [](const auto& msg) { return !msg.images.empty(); });
  }

  [[nodiscard]] Hy4TokenizerAdapter MakeTokenizerAdapter() const {
    return {
        .encode_raw =
            [this](std::string_view text) {
              const auto ids = tokenizer_->Encode(
                  text, {.add_bos = false,
                         .add_eos = false,
                         .parse_special_tokens = false});
              return std::vector<TextRunnerToken>(ids.begin(), ids.end());
            },
        .find_special =
            [this](std::string_view token) -> std::optional<TextRunnerToken> {
          if (const auto id = tokenizer_->FindSpecialToken(token)) {
            return static_cast<TextRunnerToken>(*id);
          }
          return std::nullopt;
        },
    };
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<Hy4ContentSpan> spans;
    const std::string rendered = RenderHy4Chat(request, dialect_, &spans);
    return TokenizePieces(rendered, spans);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (!RequestHasImages(request)) {
      std::vector<Hy4ContentSpan> spans;
      std::size_t stable_prefix_bytes = 0;
      const std::string rendered = RenderHy4Chat(
          request, dialect_, &spans, nullptr, &stable_prefix_bytes);
      TextPreparedPrompt prepared;
      prepared.tokens = TokenizePieces(rendered, spans, stable_prefix_bytes,
                                       &prepared.cache_prefix_tokens);
      return prepared;
    }
    if (!engine_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    auto prompt = std::make_shared<Hy4VisionPrompt>(PrepareHy4VisionPrompt(
        request, dialect_, MakeTokenizerAdapter(), engine_->VisionConfig(),
        engine_->VisionIdentity(), engine_->Context()));
    auto context = std::make_shared<Hy4ImageContext>();
    context->cache_identity = prompt->cache_identity;
    for (const auto& image : prompt->images) {
      const auto prefix_id = prompt->IdentityForPrefix(image.grid.offset);
      context->cache_prefixes.push_back(
          {image.grid.offset, {prefix_id.begin(), prefix_id.end()}});
    }
    context->prompt = prompt;
    const std::size_t stable_prefix = prompt->stable_prefix_tokens;
    return TextPreparedPrompt{prompt->tokens, std::move(context),
                              stable_prefix};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (!RequestHasImages(request)) {
      const auto tokens = RenderAndTokenize(request);
      return tokens ? std::optional<std::size_t>(tokens->size()) : std::nullopt;
    }
    if (!engine_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    const auto prompt = PrepareHy4VisionPrompt(
        request, dialect_, MakeTokenizerAdapter(), engine_->VisionConfig(),
        engine_->VisionIdentity(), engine_->Context());
    return prompt.tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& hy4 = RequireState(state);
    // A new request must not inherit the corrected token of the last
    // speculative cycle of whatever ran on this state before it: the next
    // cycle would emit that stale token instead of sampling the one the new
    // prompt's logits call for. Both ranks bind the context at the same point
    // in the call order, so clearing it here clears it alike on both.
    hy4.set_pending(-1);
    hy4.reset_spec_ema();
    if (!context) {
      engine_->ConfigureVision(hy4.engine_state(), nullptr);
      return;
    }
    const auto* image = dynamic_cast<const Hy4ImageContext*>(context.get());
    if (image == nullptr) {
      throw std::invalid_argument("invalid Hy4 prompt context");
    }
    engine_->ConfigureVision(hy4.engine_state(), image->prompt);
  }

  [[nodiscard]] std::vector<std::uint8_t> EncodePromptContext(
      const TextPromptContext& context) const override {
    return EncodeHy4ImageContext(context);
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> DecodePromptContext(
      std::span<const std::uint8_t> bytes) const override {
    if (!engine_->HasVision()) {
      throw std::invalid_argument("image input requires --mmproj");
    }
    return DecodeHy4ImageContext(bytes, engine_->Context(),
                                 engine_->VisionIdentity());
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
    return tokenizer_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    return CreateResources(ledger, ram);
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(cache::ResourceLedger& ledger,
                                           std::size_t ram,
                                           std::size_t sessions) const override {
    return CreateResources(ledger, ram, sessions);
  }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources> CreateResources(
      cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions = 0) const {
    // Backing diagnostics (segments prepared, grown or refused) go to the
    // process log under the cache component, as the other runners' do.
    hip::ComponentCacheHooks hooks{
        [] { return ext::HostSnapshotCeilingBytes(); },
        [](std::string_view message) { server::Logger::Warn("cache", message); },
        [](std::string_view message) {
          server::Logger::Info("cache", message);
        }};
    if (sessions > 0) {
      const auto plan = hip::PlanComponentTransfers(sessions);
      hooks.transfer_streams =
          std::max<std::size_t>(hooks.transfer_streams, plan.native_streams);
      hooks.transfer_leases =
          std::max<std::size_t>(hooks.transfer_streams, plan.leases);
    }
    return hip::CreateHipComponentCacheResources(
        std::make_unique<Hy4CacheAdapter>(engine_, identity_), ledger,
        std::move(hooks));
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& hy4 = dynamic_cast<Hy4CacheAdapter&>(adapter);
    auto& state = Hy4CacheAdapter::As(slot);
    auto bound =
        std::make_unique<Hy4TextRunnerState>(*engine_, state.state, &slot);
    if (!state.valid) engine_->Reset(*state.state);
    bound->set_position(state.valid ? state.position : 0);
    return bound;
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& hy4 = RequireState(state);
    hy4.set_position(position);
    hy4.set_pending(-1);
    hy4.set_logits({});
    engine_->ReconcilePosition(hy4.engine_state(), position);
    hy4.reset_spec_ema();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& hy4 = RequireState(state);
    if (offset != hy4.position()) {
      throw std::logic_error("Hy4 prefill offset does not match its state");
    }
    const std::size_t available =
        offset >= prompt.size() ? 0 : prompt.size() - offset;
    const std::size_t count =
        std::min({available, max_input_tokens,
                  static_cast<std::size_t>(engine_->Context()) - offset});
    if (count == 0) return {.consumed_tokens = 0, .decode_ready = true};
    std::size_t done = 0;
    while (done < count) {
      const std::size_t chunk = std::min<std::size_t>(
          PassTokens(), count - done);
      const bool last = offset + done + chunk == prompt.size();
      std::vector<int> ids(chunk);
      for (std::size_t i = 0; i < chunk; ++i) {
        ids[i] = static_cast<int>(prompt[offset + done + i]);
      }
      engine_->PrefillChunk(hy4.engine_state(), ids, last);
      if (last) {
        auto host_logits = engine_->LogitsHost();
        engine_->SetStateLogits(hy4.engine_state(), host_logits);
        hy4.set_logits(std::move(host_logits));
      }
      done += chunk;
    }
    hy4.set_position(offset + count);
    hy4.mark_valid();
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[spec] prefill done pos=%zu ar=%llu\n",
                   hy4.position(),
                   static_cast<unsigned long long>(engine_->AllReduceCount()));
    }
    {
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 prefill drain failed: " + drain_error);
      }
    }
    return {.consumed_tokens = count,
            .decode_ready = offset + count == prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& hy4 = RequireState(state);
    if (hy4.position() >= engine_->Context()) {
      return {.stop = true, .piece = {}};
    }
    if (hy4.pending() >= 0 && hy4.logits().empty() &&
        !sampler.config().uses_random_sampling() &&
        sampler.config().can_use_unmodified_argmax() &&
        !sampler.config().logprobs.has_value() &&
        !sampler.ForcedToken().has_value()) {
      const auto token = hy4.pending();
      const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(token);
      return {.stop = stop,
              .token = static_cast<TextRunnerToken>(token),
              .piece = stop ? std::string{} : tokenizer_->DecodeTokenCopy(token)};
    }
    const auto sel_start = std::chrono::steady_clock::now();
    const auto logits =
        hy4.logits().empty() ? engine_->LogitsHost(hy4.engine_state())
                             : hy4.logits();
    const auto logits_done = std::chrono::steady_clock::now();
    if (logits.empty()) {
      throw std::runtime_error("Hy4 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    if (std::getenv("HY4_RUNNER_TIMING") != nullptr) {
      const auto sample_done = std::chrono::steady_clock::now();
      std::fprintf(stderr,
                   "[hy4] select %.1f ms (logits %.1f sample %.1f)\n",
                   std::chrono::duration<double, std::milli>(sample_done -
                                                             sel_start)
                       .count(),
                   std::chrono::duration<double, std::milli>(logits_done -
                                                             sel_start)
                       .count(),
                   std::chrono::duration<double, std::milli>(sample_done -
                                                             logits_done)
                       .count());
    }
    const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : tokenizer_->DecodeTokenCopy(token),
            .logprobs =
                sampling::CollectLogprobs(logits, token,
                                          sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& hy4 = RequireState(state);
    const auto adv_start = std::chrono::steady_clock::now();
    engine_->Evaluate(hy4.engine_state(), static_cast<int>(token), false);
    {
      auto host_logits = engine_->LogitsHost();
      engine_->SetStateLogits(hy4.engine_state(), host_logits);
      hy4.set_logits(std::move(host_logits));
    }
    if (std::getenv("HY4_RUNNER_TIMING") != nullptr) {
      std::fprintf(stderr, "[hy4] advance %.1f ms\n",
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - adv_start)
                       .count());
    }
    hy4.set_position(hy4.position() + 1);
    hy4.mark_valid();
    {
      const auto drain_start = std::chrono::steady_clock::now();
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 decode drain failed: " + drain_error);
      }
      if (std::getenv("HY4_DETAIL_TIMING") != nullptr) {
        std::fprintf(stderr, "[hy4] decode drain %.1f ms\n",
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - drain_start)
                         .count());
      }
    }
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2) {
      TextModelRunner::AdvanceBatch(advances);
      return;
    }
    // A batch may hold several consecutive rows of one state: that is how a
    // prefill slice rides beside one decode row per other state. Gather the
    // states it names, then index every row into that list.
    std::vector<Hy4TextRunnerState*> states;
    std::vector<Hy4Engine::State*> engine_states;
    std::vector<int> tokens;
    std::vector<std::uint32_t> positions;
    std::vector<std::uint32_t> state_indices;
    tokens.reserve(advances.size());
    positions.reserve(advances.size());
    state_indices.reserve(advances.size());
    states.reserve(advances.size());
    engine_states.reserve(advances.size());
    for (const auto& advance : advances) {
      auto& hy4 = RequireState(advance.state.get());
      if (!states.empty() && states.back() == &hy4) {
        state_indices.push_back(static_cast<std::uint32_t>(states.size() - 1));
      } else {
        auto found = std::find(states.begin(), states.end(), &hy4);
        state_indices.push_back(
            found != states.end()
                ? static_cast<std::uint32_t>(found - states.begin())
                : static_cast<std::uint32_t>(states.size()));
        if (found == states.end()) {
          states.push_back(&hy4);
          engine_states.push_back(&hy4.engine_state());
        }
      }
      tokens.push_back(static_cast<int>(advance.token));
      positions.push_back(advance.position != 0
                              ? advance.position
                              : static_cast<std::uint32_t>(hy4.position()));
    }
    const bool one_row_per_state = states.size() == advances.size();
    try {
      std::vector<std::int32_t> argmax;
      if (one_row_per_state)
        engine_->PrefillBatch(engine_states, tokens, &argmax, positions);
      else
        engine_->PrefillBatchRows(engine_states, tokens, state_indices,
                                  positions, &argmax, true);
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 batch decode drain failed: " +
                                 drain_error);
      }
      const std::size_t vocab = engine_->config().vocab_size;
      std::vector<float> all(states.size() * vocab);
      engine_->CopyBatchLogits(states.size(), all);
      for (std::size_t i = 0; i < states.size(); ++i) {
        states[i]->set_logits(std::vector<float>(
            all.begin() + static_cast<std::ptrdiff_t>(i * vocab),
            all.begin() + static_cast<std::ptrdiff_t>((i + 1) * vocab)));
        engine_->SetStateLogits(*engine_states[i], states[i]->logits());
        states[i]->set_position(states[i]->position() + 1);
        states[i]->mark_valid();
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& advance : advances) {
        if (advance.failure != nullptr) {
          *advance.failure = failure;
        } else {
          std::rethrow_exception(failure);
        }
      }
    }
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    return DecodeStepPlanned(state, max_tokens, sampler,
                             PlanDecodeStep(state, max_tokens, sampler, 1));
  }

  [[nodiscard]] bool MixedDecodeReady(
      const TextRunnerState& state) const override {
    // The row's input is the corrected token the last cycle left pending. A
    // state without one would have to sample the pass's logits for that row
    // alone, which the mixed pass does not produce.
    return RequireState(state).pending() >= 0;
  }

  /// One pass that carries a prompt slice and one row per greedy decoder.
  /// The prompt rows come first; each decoder's pending token is its own row,
  /// at its own position, and its token is that row's argmax.
  [[nodiscard]] TextMixedStep PrefillBesideDecode(
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t rows,
      std::span<TextMixedDecode> decoders) const override {
    auto& prefill = RequireState(prefill_state);
    if (decoders.empty() || rows == 0) return {.supported = false};
    if (offset != prefill.position()) {
      throw std::logic_error(
          "Hy4 mixed prefill offset does not match its state");
    }
    if (offset + rows > prompt.size()) {
      throw std::invalid_argument("Hy4 mixed prefill rows exceed the prompt");
    }
    std::vector<Hy4Engine::State*> states;
    std::vector<Hy4TextRunnerState*> row_states;
    std::vector<int> tokens;
    std::vector<std::uint32_t> state_indices;
    std::vector<std::uint32_t> positions;
    states.push_back(&prefill.engine_state());
    row_states.push_back(&prefill);
    for (std::size_t i = 0; i < rows; ++i) {
      tokens.push_back(static_cast<int>(prompt[offset + i]));
      state_indices.push_back(0);
      positions.push_back(static_cast<std::uint32_t>(offset + i));
    }
    for (const auto& decoder : decoders) {
      auto& hy4 = RequireState(decoder.state.get());
      if (hy4.pending() < 0) {
        throw std::logic_error("Hy4 mixed decode row has no pending token");
      }
      state_indices.push_back(static_cast<std::uint32_t>(states.size()));
      states.push_back(&hy4.engine_state());
      row_states.push_back(&hy4);
      tokens.push_back(hy4.pending());
      positions.push_back(static_cast<std::uint32_t>(hy4.position()));
    }
    // Only the decode rows produce a token: the prompt rows keep no logits,
    // which is what keeps the prompt's final slice out of this call.
    TextMixedStep step;
    std::vector<std::int32_t> argmax;
    if (RunnerFileExists("/tmp/hy4-mixed-debug")) {
      std::fprintf(stderr, "[mixed] runner enter offset=%zu rows=%zu decoders=%zu\n",
                   offset, rows, decoders.size());
      std::fflush(stderr);
    }
    for (std::size_t i = 1; i < row_states.size(); ++i) {
      engine_->PrepareBatchSpecState(row_states[i]->engine_state(), 1);
    }
    try {
      engine_->PrefillBatchRows(states, tokens, state_indices, positions,
                                &argmax, false,
                                static_cast<std::uint32_t>(rows));
      std::string drain_error;
      if (!engine_->Drain(&drain_error)) {
        throw std::runtime_error("Hy4 mixed pass drain failed: " +
                                 drain_error);
      }
      if (RunnerFileExists("/tmp/hy4-mixed-debug")) {
        std::fprintf(stderr, "[mixed] runner pass returned argmax=%zu\n",
                     argmax.size());
        std::fflush(stderr);
      }
      if (argmax.size() != decoders.size()) {
        throw std::runtime_error(
            "Hy4 mixed pass returned the wrong row count");
      }
      prefill.set_position(offset + rows);
      prefill.mark_valid();
      step.prefill = {.consumed_tokens = rows, .decode_ready = false};
      step.decoders.resize(decoders.size());
      for (std::size_t i = 0; i < decoders.size(); ++i) {
        // row_states is the prompt's state followed by one per decoder.
        auto& hy4 = *row_states[1 + i];
        auto& engine_state = hy4.engine_state();
        const std::int32_t corrected = argmax[i];
        // The row consumed the pending token; the token it produced is the
        // next pending one, exactly as a batched verify's accepted == 0 row.
        engine_->CommitBatchSpecState(engine_state, hy4.position() + 1, 0);
        // The head ran over the decode rows alone, so this row's hidden state
        // sits at its index among them, not at its index in the pass.
        engine_->SaveBatchSpecRow(engine_state, static_cast<std::uint32_t>(i));
        auto& out = step.decoders[i];
        if (hy4.stop_at_eos() && tokenizer_->IsStopToken(corrected)) {
          out.stop = true;
          hy4.set_pending(-1);
        } else {
          TextDecodeSelection selection;
          selection.token = static_cast<TextRunnerToken>(corrected);
          selection.piece = tokenizer_->DecodeTokenCopy(corrected);
          out.selections.push_back(std::move(selection));
          hy4.set_pending(corrected);
        }
        hy4.set_position(hy4.position() + 1);
        hy4.mark_valid();
        out.execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = static_cast<std::uint32_t>(1 + decoders.size()),
        };
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& decoder : decoders) {
        if (decoder.failure != nullptr) {
          *decoder.failure = failure;
        } else {
          std::rethrow_exception(failure);
        }
      }
    }
    return step;
  }

  // A constrained request whose only modifier is the grammar still samples
  // the masked argmax, and the speculative verify reproduces that row by row.
  static bool ConstraintOnly(const sampling::SamplingConfig& cfg) {
    // On by default: a constrained request decodes greedily once the grammar's
    // mask is applied, so verifying its drafts against the masked argmax is
    // exact. A request that asked for reasoning is excluded — its stream
    // outside the grammar is the template's, not the constraint's. The live
    // switch turns the path off without a restart (set it on both ranks).
    if (std::FILE* off = std::fopen("/tmp/hy4-no-constrained-spec", "r")) {
      std::fclose(off);
      return false;
    }
    return static_cast<bool>(cfg.constraint) && !cfg.reasoning_budget &&
           !cfg.reasoning_enabled && cfg.temperature == 0.0F &&
           !cfg.penalties_enabled();
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      const sampling::SamplerState& sampler, std::size_t) const override {
    const std::uint32_t width = SpeculativeWidth();
    const auto& cfg = sampler.config();
    const auto& hy4 = RequireState(state);
    const bool greedy_ok =
        !cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
        (cfg.can_use_unmodified_argmax() || ConstraintOnly(cfg)) &&
        !sampler.ForcedToken().has_value();
    if (hy4.pending() >= 0) {
      if (max_tokens == 0) return std::nullopt;
      if (!greedy_ok || width == 0 || max_tokens == 1) {
        return std::uint32_t{0};
      }
      return std::min<std::uint32_t>(
          width, static_cast<std::uint32_t>(max_tokens - 1));
    }
    if (!greedy_ok || width == 0 || max_tokens < 3) {
      return std::nullopt;
    }
    return width;
  }

  // Greedy-only speculative step: SelectNext picks the pending token, the MTP
  // drafts up to the plan width, one batched trunk pass verifies them, and the
  // accepted prefix plus the corrected token are emitted.
  [[nodiscard]] TextDecodeStep DecodeStepPlanned(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler,
      std::optional<std::uint32_t> plan) const override {
    auto& hy4 = RequireState(state);
    const std::uint32_t width = SpeculativeWidth();
    const auto& cfg = sampler.config();
    const bool greedy_ok =
        !cfg.uses_random_sampling() && !cfg.logprobs.has_value() &&
        (cfg.can_use_unmodified_argmax() || ConstraintOnly(cfg)) &&
        !sampler.ForcedToken().has_value();
    // The previous cycle leaves the corrected token as pending together with
    // the trunk hidden row of the last consumed token. Pair them directly so
    // the next cycle is one batched target pass rather than feed + draft +
    // verify. Only the first cycle after prefill still has to sample a token
    // from the prompt logits.
    std::optional<TextDecodeSelection> first;
    std::int32_t pending = hy4.pending();
    // A pending token inherited from the previous cycle was already emitted as
    // that cycle's corrected token. Only a token freshly sampled from the
    // prompt logits still has to be added to this step's output.
    const bool emit_pending = pending < 0;
    // A cycle emits the corrected token plus up to `plan` accepted drafts. At
    // the start it also emits the freshly sampled token, so a request with
    // fewer tokens left must shorten the proposal block instead of
    // overrunning the server's token budget.
    const std::uint32_t reserve = emit_pending ? 2U : 1U;
    const bool need_fallback =
        !greedy_ok || max_tokens < reserve ||
        (emit_pending && (width == 0 || !plan || *plan == 0 ||
                          max_tokens <= reserve)) ||
        (!emit_pending && max_tokens == 1 &&
         !engine_->HasSpecHidden(hy4.engine_state())) ||
        // A masked cycle must never let the engine pick `first` from its own
        // bare argmax, which only the no-saved-row path does.
        (ConstraintOnly(cfg) && !engine_->HasSpecHidden(hy4.engine_state()));
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr,
                   "[pending] step enter pending=%d pos=%zu emit=%d fallback=%d\n",
                   static_cast<int>(pending), hy4.position(),
                   emit_pending ? 1 : 0, need_fallback ? 1 : 0);
    }
    if (need_fallback) {
      if (hy4.pending() >= 0 && max_tokens > 0) {
        const auto p = static_cast<TextRunnerToken>(hy4.pending());
        hy4.set_pending(-1);
        Advance(state, p);
      }
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    std::uint32_t plan_width = 0;
    if (max_tokens > reserve) {
      const std::uint32_t cap =
          static_cast<std::uint32_t>(max_tokens - reserve);
      plan_width = plan ? std::min<std::uint32_t>(*plan, cap)
                        : std::min<std::uint32_t>(width, cap);
    }
    if (emit_pending) {
      auto sampled = SelectNext(state, sampler);
      if (sampled.stop) {
        return {.selections = {}, .stop = true};
      }
      pending = static_cast<std::int32_t>(sampled.token);
      first = std::move(sampled);
    } else {
      hy4.set_pending(-1);
    }
    std::uint32_t accepted = 0;
    Hy4Engine::ConstraintPicker picker;
    const Hy4Engine::ConstraintPicker* picker_ptr = nullptr;
    const auto& constraint_state = sampler.constraint_state();
    if (ConstraintOnly(cfg) &&
        !cfg.constraint->InReasoning(constraint_state) &&
        !cfg.constraint->AtStart(constraint_state)) {
      const auto& constraint = *cfg.constraint;
      const auto start = constraint_state;
      const auto& grammar = *constraint.grammar;
      const auto& vocabulary = *constraint.vocabulary;
      picker = [start, &grammar, &vocabulary, &constraint](
                   std::span<const int> prefix,
                   std::span<const float> row_logits) {
        auto state = start;
        for (const int token : prefix) {
          state = vocabulary.Accept(grammar, state,
                                    static_cast<std::uint32_t>(token));
        }
        // TokenConstraint caches the mask per grammar state, and consecutive
        // cycles usually revisit the same handful of states.
        const auto mask = constraint.Allowed(state);
        int best = -1;
        float best_value = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < row_logits.size(); ++i) {
          if ((*mask)[i] != 0 && row_logits[i] > best_value) {
            best_value = row_logits[i];
            best = static_cast<int>(i);
          }
        }
        return best;
      };
      picker_ptr = &picker;
    }
    int synced_pending = static_cast<int>(pending);
    auto emitted = engine_->SpeculativeDecode(
        hy4.engine_state(), static_cast<int>(pending), plan_width, &accepted,
        picker_ptr, emit_pending, &synced_pending);
    if (emitted.empty()) {
      throw std::runtime_error("Hy4 speculative step emitted no token");
    }
    TextDecodeStep step;
    if (emit_pending) {
      if (first.has_value() &&
          first->token != static_cast<TextRunnerToken>(synced_pending)) {
        const bool stop =
            hy4.stop_at_eos() && tokenizer_->IsStopToken(synced_pending);
        first->stop = stop;
        first->token = static_cast<TextRunnerToken>(synced_pending);
        first->piece =
            stop ? std::string{} : tokenizer_->DecodeTokenCopy(synced_pending);
      }
      step.selections.push_back(std::move(*first));
    }
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      const auto tok = static_cast<TextRunnerToken>(emitted[i]);
      const bool stop = hy4.stop_at_eos() && tokenizer_->IsStopToken(tok);
      if (stop) {
        // The serve loop rejects stop selections inside a step: only the
        // step's stop flag may end the request, and the stop token is not
        // emitted.
        step.stop = true;
        break;
      }
      TextDecodeSelection sel;
      sel.token = tok;
      sel.piece = tokenizer_->DecodeTokenCopy(tok);
      step.selections.push_back(std::move(sel));
    }
    step.draft_rounds = 1;
    step.draft_tokens = plan_width;
    step.draft_accepted_tokens = accepted;
    if (!step.stop) {
      hy4.note_spec_round(plan_width, accepted);
    }
    if (step.stop) {
      hy4.set_pending(-1);
    } else {
      // The engine consumed every emitted token except the corrected last
      // one; the next cycle pairs it with the saved verify-row hidden state.
      hy4.set_pending(static_cast<std::int32_t>(step.selections.back().token));
    }
    // Keep the reported position within the executed-output history even when
    // a stop token cuts the step short. Normal cycles consume the pending
    // token plus the accepted drafts, exactly the emitted selections.
    const std::uint32_t consumed = std::min<std::uint32_t>(
        engine_->LastSpecCycleConsumed(),
        static_cast<std::uint32_t>(step.selections.size()) +
            (emit_pending ? 0U : 1U));
    const std::size_t new_pos = hy4.position() + consumed;
    hy4.set_position(new_pos);
    if (engine_->StateTokenCount(hy4.engine_state()) > new_pos) {
      engine_->ReconcilePosition(hy4.engine_state(), new_pos);
    }
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::string toks;
      for (const auto& sel : step.selections) {
        toks += std::to_string(sel.token);
        toks.push_back(',');
      }
      std::fprintf(stderr,
                   "[spec] pos=%zu emitted=%zu accepted=%u plan=%u pending=%d"
                   " emit_pending=%d stop=%d used=%u toks=%s\n",
                   hy4.position(), step.selections.size(), accepted, plan_width,
                   static_cast<int>(pending), emit_pending ? 1 : 0,
                   step.stop ? 1 : 0,
                   static_cast<unsigned>(engine_->LastSpecCycleConsumed()),
                   toks.c_str());
    }
    hy4.mark_valid();
    std::string drain_error;
    if (!engine_->Drain(&drain_error)) {
      throw std::runtime_error("Hy4 decode drain failed: " + drain_error);
    }
    return step;
  }

  [[nodiscard]] std::optional<std::uint32_t> PlanDecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2) return std::nullopt;
    // Width 0 is still a planned batch: one lookahead row per member with no
    // drafter. Keeping it as a value (not nullopt) tells TP2 to use the same
    // one-row instruction on both ranks instead of per-member MTP plans.
    std::uint32_t width = BatchSpecWidth();
    if (Step14SpecEnabled() && !HasBatchSpecOverride()) {
      width = decodes.size() <= 2 ? 4u : 3u;
      bool all_warmed = true;
      std::uint32_t max_ema = 0u;
      for (const auto& decode : decodes) {
        const auto& hy4 = RequireState(decode.state.get());
        if (hy4.spec_rounds() < 4u) {
          all_warmed = false;
          break;
        }
        max_ema = std::max(max_ema, hy4.ema_accept_pm());
      }
      if (all_warmed) {
        if (decodes.size() >= 3 && max_ema < 140u) {
          width = ((++batch_probe_tick_ & 15u) == 0u) ? 2u : 0u;
        } else if (max_ema < 180u) {
          width = std::min<std::uint32_t>(width, 2u);
        }
      }
    }
    for (const auto& decode : decodes) {
      const auto& cfg = decode.sampler.get().config();
      if (cfg.uses_random_sampling() || cfg.logprobs.has_value() ||
          (!cfg.can_use_unmodified_argmax() && !ConstraintOnly(cfg)) ||
          decode.sampler.get().ForcedToken().has_value()) {
        return std::nullopt;
      }
    }
    return width;
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    return RunDecodeBatch(decodes, nullptr);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchPlanned(
      std::span<const TextRunnerDecode> decodes,
      std::optional<std::uint32_t> plan) const override {
    return RunDecodeBatch(decodes, &plan);
  }

  struct BatchSpecItem {
    Hy4TextRunnerState* hy4{nullptr};
    std::size_t index{0};
    int first{0};
    bool emit_pending{false};
    bool skip{false};
    std::optional<TextDecodeSelection> first_sel;
    std::vector<int> drafts;
    std::uint32_t drafts_wanted{0};
    std::size_t base{0};
    std::size_t row0{0};
    bool constrained{false};
    Hy4Engine::ConstraintPicker picker;
  };

  [[nodiscard]] std::vector<TextDecodeStep> RunDecodeBatch(
      std::span<const TextRunnerDecode> decodes,
      const std::optional<std::uint32_t>* plan) const {
    std::vector<TextDecodeStep> steps(decodes.size());
    if (decodes.size() < 2) return TextModelRunner::DecodeBatch(decodes);
    const std::uint32_t width =
        plan != nullptr && plan->has_value() ? **plan : BatchSpecWidth();
    const auto fallback = [&]() {
      auto fallback_steps = TextModelRunner::DecodeBatch(decodes);
      for (auto& step : fallback_steps) {
        if (!step.failure) {
          step.execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(decodes.size()),
          };
        }
      }
      return fallback_steps;
    };
    for (const auto& decode : decodes) {
      const auto& cfg = decode.sampler.get().config();
      const bool constrained = ConstraintOnly(cfg);
      if (cfg.uses_random_sampling() || cfg.logprobs.has_value() ||
          (!cfg.can_use_unmodified_argmax() && !constrained) ||
          decode.sampler.get().ForcedToken().has_value()) {
        return fallback();
      }
      if (constrained) {
        // The picker's start state is the sampler's grammar position. At the
        // start or during the reasoning prefix the single-stream path leaves
        // the mask to the ordinary sampler, so this batch would have to mix
        // masked and unmasked rows; let the base path take that one cycle.
        const auto& state = decode.sampler.get().constraint_state();
        if (cfg.constraint->AtStart(state) ||
            cfg.constraint->InReasoning(state)) {
          return fallback();
        }
      }
      auto& hy4 = RequireState(decode.state.get());
      const std::size_t reserve = hy4.pending() < 0 ? 2U : 1U;
      if (decode.max_tokens < reserve) return fallback();
    }

    std::vector<BatchSpecItem> items;
    items.reserve(decodes.size());
    batch_mark_ = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      auto& hy4 = RequireState(decodes[i].state.get());
      BatchSpecItem item;
      item.hy4 = &hy4;
      item.index = i;
      const std::int32_t pending = hy4.pending();
      item.emit_pending = pending < 0;
      if (item.emit_pending) {
        auto sampled =
            SelectNext(decodes[i].state.get(), decodes[i].sampler.get());
        if (sampled.stop) {
          steps[i].stop = true;
          steps[i].execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = static_cast<std::uint32_t>(decodes.size()),
          };
          item.skip = true;
          items.push_back(std::move(item));
          continue;
        }
        item.first = static_cast<int>(sampled.token);
        item.first_sel = std::move(sampled);
      } else {
        item.first = static_cast<int>(pending);
        hy4.set_pending(-1);
      }
      if (ConstraintOnly(decodes[i].sampler.get().config())) {
        const auto& cfg = decodes[i].sampler.get().config();
        const auto& constraint_state =
            decodes[i].sampler.get().constraint_state();
        const auto& constraint = *cfg.constraint;
        const auto start = constraint_state;
        const auto& grammar = *constraint.grammar;
        const auto& vocabulary = *constraint.vocabulary;
        item.constrained = true;
        item.picker = [start, &grammar, &vocabulary, &constraint](
                          std::span<const int> prefix,
                          std::span<const float> row_logits) {
          auto state = start;
          for (const int token : prefix) {
            state = vocabulary.Accept(
                grammar, state, static_cast<std::uint32_t>(token));
          }
          const auto mask = constraint.Allowed(state);
          int best = -1;
          float best_value = -std::numeric_limits<float>::infinity();
          for (std::size_t k = 0; k < row_logits.size(); ++k) {
            if ((*mask)[k] != 0 && row_logits[k] > best_value) {
              best_value = row_logits[k];
              best = static_cast<int>(k);
            }
          }
          return best;
        };
      }
      const std::uint32_t reserve = item.emit_pending ? 2U : 1U;
      std::uint32_t drafts_wanted = 0;
      if (decodes[i].max_tokens > reserve) {
        drafts_wanted = std::min<std::uint32_t>(
            width, static_cast<std::uint32_t>(decodes[i].max_tokens - reserve));
      }
      item.drafts_wanted = drafts_wanted;
      item.base = engine_->StateTokenCount(hy4.engine_state());
      items.push_back(std::move(item));
    }
    MarkBatchPhase(0);

    // One five-layer DFly2 pass drafts for every session in the batch that
    // wants proposals. The correction/head slot loop is batched across the
    // active sessions; per-session attention still reads its own target taps.
    std::vector<Hy4Engine::State*> draft_states;
    std::vector<int> draft_anchors;
    std::vector<std::uint32_t> draft_counts;
    std::vector<std::vector<int>> batch_draft_sets;
    std::vector<std::size_t> draft_items;
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& item = items[i];
      if (item.skip || item.drafts_wanted == 0) continue;
      draft_items.push_back(i);
      draft_states.push_back(&item.hy4->engine_state());
      draft_anchors.push_back(item.first);
      draft_counts.push_back(item.drafts_wanted);
      batch_draft_sets.emplace_back();
    }
    // The batch path keeps the whole draft block by default.  On 6x48K the
    // confidence cut fired on half the passes and left one draft behind; with
    // the full seven drafts the same boot went from 9.4 to 12.1 tok/s per
    // stream (turn p50 20.4 -> 19.2 s) while the single-stream path, where a
    // 2-row verify is cheaper, stays on its 0.20 cut.  The two paths therefore
    // read separate knobs: HY4_DFLY_BATCH_MIN_ACCEPT and
    // /tmp/hy4-dfly-batch-min-accept.
    const bool step6_policy_off =
        (std::getenv("HY4_NO_STEP6") != nullptr &&
         std::strcmp(std::getenv("HY4_NO_STEP6"), "0") != 0) ||
        (std::getenv("HY4_NO_STEP6_POLICY") != nullptr &&
         std::strcmp(std::getenv("HY4_NO_STEP6_POLICY"), "0") != 0) ||
        RunnerFileExists("/tmp/hy4-no-step6") ||
        RunnerFileExists("/tmp/hy4-no-step6-policy");
    float batch_min_accept = step6_policy_off ? 0.0F : 0.15F;
    if (const char* v = std::getenv("HY4_DFLY_BATCH_MIN_ACCEPT")) {
      batch_min_accept = std::strtof(v, nullptr);
    }
    if (std::FILE* f = std::fopen("/tmp/hy4-dfly-batch-min-accept", "r")) {
      float file_value = 0.0F;
      if (std::fscanf(f, "%f", &file_value) == 1) {
        batch_min_accept = file_value;
      }
      std::fclose(f);
    }
    bool batch_tp_synced = false;
    if (!draft_states.empty() &&
        engine_->DraftBatchNext(draft_states, draft_anchors, draft_counts,
                                batch_draft_sets, batch_min_accept,
                                &batch_tp_synced)) {
      for (std::size_t j = 0; j < draft_items.size(); ++j) {
        items[draft_items[j]].drafts = std::move(batch_draft_sets[j]);
      }
    }
    MarkBatchPhase(1);

    std::vector<int> firsts;
    std::vector<std::vector<int>> draft_sets;
    for (const auto& item : items) {
      if (item.skip) continue;
      firsts.push_back(item.first);
      draft_sets.push_back(item.drafts);
    }
    const bool skip_batch_sync =
        batch_tp_synced && draft_items.size() == firsts.size() &&
        !RunnerFileExists("/tmp/hy4-no-step13") &&
        !RunnerFileExists("/tmp/hy4-no-step13-dfly") &&
        (std::getenv("HY4_NO_STEP13") == nullptr ||
         std::strcmp(std::getenv("HY4_NO_STEP13"), "0") == 0) &&
        (std::getenv("HY4_NO_STEP13_DFLY") == nullptr ||
         std::strcmp(std::getenv("HY4_NO_STEP13_DFLY"), "0") == 0);
    if (!firsts.empty() && !skip_batch_sync) {
      engine_->SyncBatchSpec(firsts, draft_sets, width);
      std::size_t next = 0;
      for (auto& item : items) {
        if (item.skip) continue;
        if (item.emit_pending && item.first_sel.has_value() &&
            item.first_sel->token !=
                static_cast<TextRunnerToken>(firsts[next])) {
          const bool stop =
              item.hy4->stop_at_eos() && tokenizer_->IsStopToken(firsts[next]);
          item.first_sel->stop = stop;
          item.first_sel->token = static_cast<TextRunnerToken>(firsts[next]);
          item.first_sel->piece =
              stop ? std::string{} : tokenizer_->DecodeTokenCopy(firsts[next]);
        }
        item.first = firsts[next];
        item.drafts = std::move(draft_sets[next]);
        ++next;
      }
    }
    MarkBatchPhase(2);

    std::vector<Hy4Engine::State*> engine_states;
    std::vector<int> batch_tokens;
    std::vector<std::uint32_t> batch_state;
    std::vector<std::uint32_t> batch_pos;
    std::uint32_t active_count = 0;
    for (auto& item : items) {
      if (item.skip) continue;
      auto& engine_state = item.hy4->engine_state();
      const std::uint32_t sidx = active_count++;
      engine_states.push_back(&engine_state);
      item.row0 = batch_tokens.size();
      const std::uint32_t rows =
          static_cast<std::uint32_t>(1 + item.drafts.size());
      engine_->PrepareBatchSpecState(engine_state, rows);
      for (std::uint32_t r = 0; r < rows; ++r) {
        batch_tokens.push_back(r == 0 ? item.first : item.drafts[r - 1]);
        batch_state.push_back(sidx);
        batch_pos.push_back(static_cast<std::uint32_t>(item.base) + r);
      }
    }

    if (active_count == 0) {
      for (auto& step : steps) {
        step.execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = static_cast<std::uint32_t>(decodes.size()),
        };
      }
      return steps;
    }

    const bool batch_constrained =
        std::any_of(items.begin(), items.end(), [](const BatchSpecItem& item) {
          return item.constrained && !item.skip;
        });
    std::vector<std::int32_t> argmax;
    engine_->PrefillBatchRows(engine_states, batch_tokens, batch_state,
                              batch_pos, &argmax, batch_constrained);
    if (argmax.size() != batch_tokens.size()) {
      throw std::runtime_error("batched verify returned the wrong row count");
    }
    std::vector<float> batch_logits;
    if (batch_constrained) {
      batch_logits.resize(batch_tokens.size() * engine_->config().vocab_size);
      engine_->CopyBatchLogits(batch_tokens.size(), batch_logits);
    }
    MarkBatchPhase(3);

    for (auto& item : items) {
      if (item.skip) {
        steps[item.index].execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = active_count,
        };
        continue;
      }
      auto& hy4 = *item.hy4;
      auto& engine_state = hy4.engine_state();
      std::uint32_t accepted = 0;
      std::vector<int> prefix;
      if (item.constrained && item.emit_pending) {
        prefix.push_back(item.first);
      }
      const std::size_t vocab = engine_->config().vocab_size;
      const auto pick = [&](std::uint32_t row) {
        return item.picker(
            prefix, std::span<const float>(
                        batch_logits.data() +
                            static_cast<std::size_t>(row) * vocab,
                        vocab));
      };
      if (item.constrained) {
        while (accepted < item.drafts.size()) {
          const int masked = pick(item.row0 + accepted);
          if (masked != item.drafts[accepted]) break;
          prefix.push_back(masked);
          ++accepted;
        }
      } else {
        while (accepted < item.drafts.size() &&
               argmax[item.row0 + accepted] == item.drafts[accepted]) {
          ++accepted;
        }
      }
      if (std::FILE* flag = std::fopen("/tmp/hy4-dfly-accept", "r")) {
        std::fclose(flag);
        std::fprintf(stderr, "[dfly-accept] drafts=%zu accepted=%u\n",
                     item.drafts.size(), accepted);
      }
      const std::int32_t corrected =
          item.constrained ? pick(item.row0 + accepted)
                           : argmax[item.row0 + accepted];
      if (item.constrained && corrected < 0) {
        throw std::runtime_error("batch constraint picker returned no token");
      }
      const std::size_t keep = item.base + 1 + accepted;
      engine_->CommitBatchSpecState(engine_state, keep, accepted);
      engine_->SaveBatchSpecRow(engine_state,
                                static_cast<std::uint32_t>(item.row0 + accepted));

      auto& step = steps[item.index];
      if (item.emit_pending && item.first_sel.has_value()) {
        step.selections.push_back(std::move(*item.first_sel));
      }
      bool stopped = false;
      for (std::uint32_t j = 0; j < accepted; ++j) {
        const int tok = item.drafts[j];
        if (hy4.stop_at_eos() && tokenizer_->IsStopToken(tok)) {
          stopped = true;
          break;
        }
        TextDecodeSelection sel;
        sel.token = static_cast<TextRunnerToken>(tok);
        sel.piece = tokenizer_->DecodeTokenCopy(tok);
        step.selections.push_back(std::move(sel));
      }
      if (!stopped) {
        if (hy4.stop_at_eos() && tokenizer_->IsStopToken(corrected)) {
          stopped = true;
        } else {
          TextDecodeSelection sel;
          sel.token = static_cast<TextRunnerToken>(corrected);
          sel.piece = tokenizer_->DecodeTokenCopy(corrected);
          step.selections.push_back(std::move(sel));
        }
      }
      step.stop = stopped;
      if (stopped) {
        hy4.set_pending(-1);
      } else {
        hy4.set_pending(corrected);
      }
      // The position counts the tokens in the engine's history. As in the
      // single-stream cycle, the corrected token stays pending until the
      // next cycle feeds it, and a stop token inside the drafts leaves the
      // rest of the committed block out as well. Counting the pending token
      // put the position one row past the history, so every capture of a
      // batch-generated frontier read a token row that does not exist.
      const std::uint32_t consumed = std::min<std::uint32_t>(
          1u + accepted,
          static_cast<std::uint32_t>(step.selections.size()) +
              (item.emit_pending ? 0u : 1u));
      if (item.base + consumed < keep) {
        engine_->ReconcilePosition(engine_state, item.base + consumed);
      }
      hy4.set_position(hy4.position() + consumed);
      hy4.mark_valid();
      step.draft_rounds = 1;
      step.draft_tokens = item.drafts.size();
      step.draft_accepted_tokens = accepted;
      if (!stopped) {
        hy4.note_spec_round(item.drafts_wanted, accepted);
      }
      step.execution_plan = {
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = active_count,
      };
    }

    std::string drain_error;
    if (!engine_->Drain(&drain_error)) {
      throw std::runtime_error("Hy4 batch speculative drain failed: " +
                               drain_error);
    }
    NoteBatchTiming();
    return steps;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const Hy4TextRunnerState&>(state).position();
  }

  [[nodiscard]] bool BeginTpOperation(std::uint64_t index,
                                      std::string* error) const override {
    if (std::getenv("HY4_SPEC_DEBUG") != nullptr) {
      std::fprintf(stderr, "[tp] begin scope %llu\n",
                   static_cast<unsigned long long>(index));
    }
    return engine_->BeginTpOperation(index, error);
  }
  [[nodiscard]] bool EndTpOperation(std::uint64_t index,
                                    std::string* error) const override {
    return engine_->EndTpOperation(index, error);
  }

 private:
  std::shared_ptr<Hy4Engine> engine_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  cache::Identity identity_;
  Hy4ChatDialect dialect_;

  // Host time of the phases of a batched decode cycle (RunDecodeBatch),
  // logged every kBatchTimingBatches cycles while /tmp/hy4-batch-timing
  // exists. The two ranks run the same cycle; a phase that is longer on
  // one rank is where the other waits at their next exchange.
  static constexpr std::uint32_t kBatchTimingBatches = 64;
  mutable double batch_phase_ms_[5] = {};
  mutable std::uint32_t batch_timing_batches_{0};
  mutable std::uint32_t batch_probe_tick_{0};
  mutable std::chrono::steady_clock::time_point batch_mark_{};

  // A phase's time per cycle, over the cycles about to be reported.
  [[nodiscard]] static std::string PerCycle(double total_ms) {
    const double per = total_ms / static_cast<double>(kBatchTimingBatches);
    char text[32];
    std::snprintf(text, sizeof(text), "%.3f", per);
    return text;
  }

  // Ends the cycle's timing: adds the last phase and reports when due.
  void NoteBatchTiming() const {
    batch_phase_ms_[4] +=
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - batch_mark_)
            .count();
    if (++batch_timing_batches_ < kBatchTimingBatches) return;
    batch_timing_batches_ = 0;
    if (RunnerFileExists("/tmp/hy4-batch-timing")) {
      server::Logger::Info(
          "hy4", "event=batch_timing cycles=" +
                     std::to_string(kBatchTimingBatches) +
                     " select_ms=" + PerCycle(batch_phase_ms_[0]) +
                     " draft_ms=" + PerCycle(batch_phase_ms_[1]) +
                     " sync_ms=" + PerCycle(batch_phase_ms_[2]) +
                     " verify_ms=" + PerCycle(batch_phase_ms_[3]) +
                     " commit_ms=" + PerCycle(batch_phase_ms_[4]));
    }
    for (auto& ms : batch_phase_ms_) ms = 0.0;
  }

  // The phase `index` ends now: its time is kept and the next starts.
  void MarkBatchPhase(int index) const {
    const auto now = std::chrono::steady_clock::now();
    batch_phase_ms_[index] +=
        std::chrono::duration<double, std::milli>(now - batch_mark_)
            .count();
    batch_mark_ = now;
  }
};

std::shared_ptr<ext::TextModelRunner> CreateHy4TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const std::uint32_t world = std::max<std::uint32_t>(1, options.tp.world_size);
  const std::uint32_t rank = options.tp.rank;
  std::shared_ptr<qwen38_flash_next::rocm::Communicator> communicator;
  if (world > 1) {
#ifdef GUFO_ENABLE_TP2_RDMA
    std::string tp_error;
    communicator = qwen38_flash_next::rocm::CreateIbrverbsCommunicator(
        qwen38_flash_next::rocm::IbrverbsConfig{
            .rank = rank,
            .world_size = world,
            .bootstrap_host = options.tp.bootstrap_host,
            .bootstrap_port = options.tp.bootstrap_port,
            .device_index = static_cast<int>(options.tp.hip_device),
            .rdma_device = options.tp.rdma_device,
            .rdma_port = options.tp.rdma_port,
            .gid_index = options.tp.gid_index,
        },
        &tp_error);
    if (communicator == nullptr) {
      if (error) *error = "creating the TP2 RDMA communicator: " + tp_error;
      return nullptr;
    }
#else
    if (error) *error = "this build has no TP2 RDMA support";
    return nullptr;
#endif
  }
  auto engine = std::make_shared<Hy4Engine>(
      options.model_path, rank, world, options.max_context, 0, 0, communicator,
      options.vision_model_path, options.vision_max_pixels);
  try {
    engine->Load();
    engine->PrepareVisionForServing();
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return nullptr;
  }
  std::string tokenizer_error;
  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(
      *engine->reader_for_tokenizer(), &tokenizer_error);
  if (!tokenizer) {
    if (error) *error = "tokenizer: " + tokenizer_error;
    return nullptr;
  }
  std::string identity = "hy4-flash;abi=" + std::string(kStateAbi) +
                         ";num=" + std::string(kNumericsId) +
                         ";layout=" +
                         std::to_string(Hy4CacheAdapter::kCheckpointLayout) +
                         ";chunk=" + std::to_string(engine->ChunkTokens()) +
                         ";ctx=" + std::to_string(engine->Context()) +
                         ";layers=" + std::to_string(engine->RunLayers()) +
                         ";model=" + options.model_path;
  RegisterHy4ToolDialects();
  cache::Identity bytes(identity.begin(), identity.end());
  return std::make_shared<Hy4TextRunner>(std::move(engine), std::move(tokenizer),
                                         std::move(bytes));
}

}  // namespace gufo::models::hy4_flash
