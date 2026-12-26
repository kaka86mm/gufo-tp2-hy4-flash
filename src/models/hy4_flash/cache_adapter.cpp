#include "src/models/hy4_flash/cache_adapter.hpp"
#include "src/core/hip/transfer_pool.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace gufo::models::hy4_flash {
namespace {

[[nodiscard]] bool Step17BackingEnabled() noexcept {
  if (const char* v = std::getenv("HY4_NO_STEP17")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP17_BACKING")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step17", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step17-backing", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

// 64 KiB backing blocks match Qwen / DeepSeek / Flash-Next:
//  1) 1,179,648-byte KV chunks are exactly 18 * 64 KiB (0% slack), while
//     16 KiB TP peer-ref chunks and 8-16 KiB indexer chunks take 64 KiB
//     instead of 1.125 MiB (cutting 52K checkpoint RAM footprint ~2.6x and
//     short-prompt footprint ~18x).
//  2) 2 MiB demand-mapped state pages divide evenly by 64 KiB (32 blocks/page),
//     enabling VMM lendable state_pages backing so the RAM cache uses its full
//     configured budget without hitting host_reserve early.
constexpr std::size_t kBackingBlockBytes = 65536;
constexpr std::size_t kBackingMetadataPerBlock = 1024;
constexpr std::size_t kBackingMetadataHeader = 4096;

// One disk chunk covers this many token rows.  The store writes one file per
// (component, chunk), so 64-row chunks made a 4K-token checkpoint about six
// thousand files and a 13 GiB cache close to a million; startup then spent
// twenty minutes scanning them.  1024 rows keeps restore granularity at a
// checkpoint-sized block and cuts the file count by 16x.
constexpr std::size_t kRowsPerChunk = 1024;

// The backing charges every payload a whole page of the largest class, here
// a KV chunk (1024 rows of 1152 bytes), and a disk manifest carries one
// reference per chunk. An indexer row is half a KV row, and the pool keeps
// one row per kpool tokens, so their chunks cover more tokens and fill a
// page as well. A pool chunk per kpool tokens once made an 8K capture take
// 24,000 pages for 12 MB of pool rows, and no checkpoint past about 86K
// tokens fitted a manifest.
constexpr std::size_t kIndexerChunkTokens = 2048;

// The indexer values and gates live in a ring one prefill chunk long, and a
// continuation reads only the rows of the group still open at its end: one
// window of kpool rows. At 64 rows a chunk that window is one or two small
// files, where a chunk of its own size made two per component.
constexpr std::size_t kIndexerWindowChunkRows = 64;

class ReadySignal final : public cache::CompletionSignal {
 public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

}  // namespace

std::vector<cache::ComponentDescriptor> Hy4CacheAdapter::BuildDescriptors(
    const Hy4Engine& engine, std::vector<Spec>* specs) {
  std::vector<Spec> local_specs;
  std::vector<Spec>* out_specs = specs != nullptr ? specs : &local_specs;
  out_specs->clear();
  std::vector<cache::ComponentDescriptor> descriptors;
  std::uint32_t next = 1;
  const std::uint32_t layout = LayoutVersionFor(engine);
  const bool q8_kv = engine.Q8KvEnabled();
  const auto add = [&](cache::ComponentKind kind, std::uint32_t layer,
                       std::uint32_t part, std::size_t row_bytes,
                       std::size_t rows_per_chunk, std::size_t state_bytes,
                       cache::Rows window_rows) {
    cache::ComponentDescriptor d{};
    d.id = cache::ComponentId{next++};
    d.layout_version = layout;
    d.kind = kind;
    d.row_bytes = row_bytes;
    d.rows_per_chunk = rows_per_chunk;
    d.state_bytes = state_bytes;
    d.window_rows = window_rows;
    out_specs->push_back({d.id, kind, layer, part});
    descriptors.push_back(d);
  };

  add(cache::ComponentKind::kAppendRows, 0, 0, sizeof(std::int32_t),
      kRowsPerChunk, 0, 0);
  add(cache::ComponentKind::kPrivateState, 0, 5, 0, 0,
      engine.PrivateStateBytes(), 0);
  for (std::uint32_t il = 0; il < engine.LayerCount(); ++il) {
    const bool swa = engine.LayerIsSwa(il);
    const std::size_t row_bytes = engine.KvRowBytes(il);
    // Step 26 Track 1B / Step 29 Track 2A: an SWA layer never reads past one
    // sliding window once its prefill has finished, so a trimmed checkpoint
    // keeps one live window (512 rows) of its ring instead of the whole
    // 4,607-row device ring.  The capture and restore paths copy
    // `[pos - window, pos)` at its exact ring positions, so the continuation is
    // bit-exact.  Layout 6 (a Q8_0 boot) and layout 7 (a Step 29 FP16 boot with
    // the SWA trim on) both trim; a plain layout-5 boot keeps its historical
    // 1,024-row chunks and full ring window.
    const std::size_t swa_win = std::min<std::size_t>(
        engine.KvRows(il),
        std::max<std::size_t>(1, engine.config().sliding_window));
    const bool trim = (q8_kv || engine.SwaCheckpointTrimEnabled()) && swa;
    add(swa ? cache::ComponentKind::kWindowRows
            : cache::ComponentKind::kAppendRows,
        il, 1, row_bytes, trim ? swa_win : kRowsPerChunk, 0,
        trim ? swa_win : (swa ? engine.KvRows(il) : 0));
    if (!engine.LayerHasIndexer(il)) continue;
    const std::size_t indexer_bytes = engine.IndexerRowBytes();
    const auto kpool =
        std::max<std::uint32_t>(1, engine.config().indexer_kpool);
    for (const std::uint32_t part : {2u, 3u})
      add(cache::ComponentKind::kWindowRows, il, part, indexer_bytes,
          kIndexerWindowChunkRows, 0, kpool);
    add(cache::ComponentKind::kAppendRows, il, 4, indexer_bytes,
        std::max<std::size_t>(1, kIndexerChunkTokens / kpool), 0, 0);
  }
  return descriptors;
}

Hy4CacheAdapter::Hy4CacheAdapter(std::shared_ptr<Hy4Engine> engine,
                                 cache::Identity identity)
    : engine_(std::move(engine)), identity_(std::move(identity)) {
  descriptors_ = BuildDescriptors(*engine_, &specs_);
}

std::vector<cache::BackingClass> Hy4CacheAdapter::BackingPlan(
    std::size_t budget) const {
  if (Step17BackingEnabled()) {
    if (budget <= kBackingMetadataHeader) return {};
    const std::size_t blocks =
        (budget - kBackingMetadataHeader) /
        (kBackingBlockBytes + kBackingMetadataPerBlock);
    if (blocks == 0) return {};
    return {cache::BackingClass{
        .block_bytes = kBackingBlockBytes,
        .blocks = blocks,
        .metadata_bytes =
            kBackingMetadataHeader + blocks * kBackingMetadataPerBlock}};
  }
  std::size_t block = 0;
  for (const auto& d : descriptors_)
    block = std::max<std::size_t>(block, d.row_bytes * d.rows_per_chunk);
  block = (block + 4095) / 4096 * 4096;
  if (block == 0) return {};
  const std::size_t metadata =
      std::max<std::size_t>(1u << 20, (budget / block) * 1024 + (64u << 10));
  const std::size_t blocks = budget > metadata ? (budget - metadata) / block : 0;
  if (blocks == 0) return {};
  return {cache::BackingClass{.block_bytes = block,
                              .blocks = blocks,
                              .metadata_bytes = metadata}};
}

std::size_t Hy4CacheAdapter::DiskCaptureStepBytes(
    std::size_t step_tokens) const {
  const auto kpool =
      std::max<std::uint32_t>(1, engine_->config().indexer_kpool);
  if (Step17BackingEnabled()) {
    const auto round_up = [](std::size_t n) -> std::size_t {
      return n == 0 ? 0
                    : ((n + kBackingBlockBytes - 1) / kBackingBlockBytes) *
                          kBackingBlockBytes;
    };
    std::size_t total = 0;
    for (const auto& d : descriptors_) {
      if (d.kind == cache::ComponentKind::kPrivateState) {
        total += round_up(d.state_bytes);
        continue;
      }
      const bool pool = Find(d.id).part == 4;
      const std::size_t rows =
          d.kind == cache::ComponentKind::kWindowRows
              ? d.window_rows
              : step_tokens / (pool ? kpool : 1);
      const std::size_t chunk_bytes = round_up(d.row_bytes * d.rows_per_chunk);
      const std::size_t count =
          rows / d.rows_per_chunk +
          (d.kind == cache::ComponentKind::kWindowRows ? 2 : 1);
      total += count * chunk_bytes;
    }
    return total;
  }
  // Legacy: every payload takes whole pages of the largest class.
  std::size_t page = 0;
  for (const auto& d : descriptors_)
    page = std::max<std::size_t>(page, d.row_bytes * d.rows_per_chunk);
  page = (page + 4095) / 4096 * 4096;
  if (page == 0) return 0;
  // Payloads one step takes: its whole chunks and a tail. A window keeps
  // its own rows, and its first row may fall in a chunk of its own.
  std::size_t payloads = 0;
  for (const auto& d : descriptors_) {
    if (d.kind == cache::ComponentKind::kPrivateState) {
      ++payloads;
      continue;
    }
    const bool pool = Find(d.id).part == 4;
    const std::size_t rows =
        d.kind == cache::ComponentKind::kWindowRows
            ? d.window_rows
            : step_tokens / (pool ? kpool : 1);
    payloads += rows / d.rows_per_chunk +
                (d.kind == cache::ComponentKind::kWindowRows ? 2 : 1);
  }
  return payloads * page;
}

cache::Capabilities Hy4CacheAdapter::GetCapabilities() const {
  return cache::Capabilities{.continuation = true,
                             .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> Hy4CacheAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity Hy4CacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

Hy4CacheAdapter::SlotImpl::~SlotImpl() {
  if (!state) return;
  if (owner != nullptr && owner->engine_ != nullptr) {
    // Clear the hooks before releasing the state so no callback can outlive
    // this SlotImpl, then let the guard materialize/retire borrowed rows
    // while the state memory is still intact.
    owner->engine_->SetStateMutationHooks(
        *state, std::function<void(std::size_t, std::size_t)>{},
        std::function<void()>{});
    owner->ReleaseBorrowed(*this);
  }
}

void Hy4CacheAdapter::GuardAll(SlotImpl& slot) const {
  if (slot.guard == nullptr) return;
  const auto kpool =
      std::max<std::uint32_t>(1u, engine_->config().indexer_kpool);
  for (const auto& spec : specs_) {
    if (spec.kind != cache::ComponentKind::kAppendRows) continue;
    if (spec.part == 1) {
      const cache::Rows end = std::max<cache::Rows>(
          slot.position, static_cast<cache::Rows>(engine_->Context()));
      slot.guard->BeforeOverwrite(spec.id, 0, end);
    } else if (spec.part == 4) {
      const cache::Rows end = std::max<cache::Rows>(
          (slot.position + kpool - 1u) / kpool,
          static_cast<cache::Rows>(engine_->IndexerPoolRows()));
      slot.guard->BeforeOverwrite(spec.id, 0, end);
    }
  }
}

void Hy4CacheAdapter::ReleaseBorrowed(SlotImpl& slot) const noexcept {
  if (slot.guard == nullptr) return;
  const auto kpool =
      std::max<std::uint32_t>(1u, engine_->config().indexer_kpool);
  for (const auto& spec : specs_) {
    if (spec.kind != cache::ComponentKind::kAppendRows) continue;
    if (spec.part == 1) {
      const cache::Rows end = std::max<cache::Rows>(
          slot.position, static_cast<cache::Rows>(engine_->Context()));
      slot.guard->BeforeRelease(spec.id, 0, end);
    } else if (spec.part == 4) {
      const cache::Rows end = std::max<cache::Rows>(
          (slot.position + kpool - 1u) / kpool,
          static_cast<cache::Rows>(engine_->IndexerPoolRows()));
      slot.guard->BeforeRelease(spec.id, 0, end);
    }
  }
}

std::unique_ptr<cache::Slot> Hy4CacheAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  auto slot =
      std::make_unique<SlotImpl>(engine_->NewState(), specs_.size());
  slot->guard = &guard;
  slot->owner = this;
  SlotImpl* raw = slot.get();
  engine_->SetStateMutationHooks(
      *raw->state,
      [raw](std::size_t first_tok, std::size_t end_tok) {
        if (raw->guard == nullptr || raw->owner == nullptr) return;
        const Hy4CacheAdapter& owner = *raw->owner;
        const std::uint32_t kpool = std::max<std::uint32_t>(
            1u, owner.engine_->config().indexer_kpool);
        for (const auto& spec : owner.specs_) {
          if (spec.kind != cache::ComponentKind::kAppendRows) continue;
          const cache::Rows first = static_cast<cache::Rows>(first_tok);
          const cache::Rows end = static_cast<cache::Rows>(end_tok);
          if (spec.part == 1) {
            raw->guard->BeforeOverwrite(spec.id, first,
                                        std::max(first, end));
          } else if (spec.part == 4) {
            const cache::Rows r0 = first / kpool;
            const cache::Rows r1 = (end + kpool - 1u) / kpool;
            raw->guard->BeforeOverwrite(spec.id, r0, std::max(r0, r1));
          }
        }
      },
      [raw]() {
        if (raw->owner != nullptr && !raw->invalidating)
          raw->owner->GuardAll(*raw);
      });
  return slot;
}

std::vector<cache::ComponentPosition> Hy4CacheAdapter::PositionsAt(
    cache::Rows pos) const {
  std::vector<cache::ComponentPosition> out;
  out.reserve(specs_.size());
  for (const auto& spec : specs_) {
    if (spec.part == 0 || spec.part == 5) {
      out.push_back({spec.id, pos});
    } else if (spec.part == 4) {
      out.push_back({spec.id, pos /
                                  std::max<std::uint32_t>(
                                      1, engine_->config().indexer_kpool)});
    } else {
      out.push_back({spec.id, pos});
    }
  }
  return out;
}

std::vector<cache::ComponentPosition> Hy4CacheAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.valid) return {};
  return PositionsAt(state.capture_override_pos.value_or(state.position));
}

std::vector<cache::ComponentPosition>
Hy4CacheAdapter::PrefillCheckpointPositions(const cache::Slot&,
                                            cache::Rows boundary) const {
  return boundary > 0 ? PositionsAt(boundary)
                      : std::vector<cache::ComponentPosition>{};
}

void Hy4CacheAdapter::SetCaptureOverride(cache::Slot& slot,
                                         cache::Rows boundary,
                                         std::size_t index) {
  auto& state = As(slot);
  if (!state.state) throw std::logic_error("Hy4 slot has no state");
  state.capture_override_pos = boundary;
  engine_->SetCaptureBoundary(*state.state, index);
}

void Hy4CacheAdapter::ClearCaptureOverride(cache::Slot& slot) noexcept {
  try {
    auto& state = As(slot);
    state.capture_override_pos.reset();
    if (state.state) engine_->ClearCaptureBoundary(*state.state);
  } catch (...) {
  }
}

std::size_t Hy4CacheAdapter::EstimateCheckpointBytesFor(
    const Hy4Engine& engine, cache::Rows boundary) {
  if (boundary == 0) return 0;
  std::vector<Spec> specs;
  const auto descriptors = BuildDescriptors(engine, &specs);
  const auto kpool =
      std::max<std::uint32_t>(1, engine.config().indexer_kpool);
  std::size_t total = 0;
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    const auto& d = descriptors[i];
    if (d.kind == cache::ComponentKind::kPrivateState) {
      total += d.state_bytes;
      continue;
    }
    if (!cache::HasRows(d.kind)) continue;
    const cache::Rows rows =
        specs[i].part == 4 ? boundary / kpool : boundary;
    const cache::Rows first = cache::FirstChunkRow(d, rows);
    total += static_cast<std::size_t>(rows > first ? rows - first : 0) *
             d.row_bytes;
  }
  return total;
}

std::size_t Hy4CacheAdapter::EstimateCheckpointBytes(
    cache::Rows boundary) const {
  if (boundary == 0) return 0;
  const auto positions = PositionsAt(boundary);
  std::size_t total = 0;
  for (std::size_t i = 0; i < descriptors_.size(); ++i) {
    const auto& d = descriptors_[i];
    if (d.kind == cache::ComponentKind::kPrivateState) {
      total += d.state_bytes;
      continue;
    }
    if (!cache::HasRows(d.kind)) continue;
    const cache::Rows rows = positions[i].valid_rows;
    const cache::Rows first = cache::FirstChunkRow(d, rows);
    total += static_cast<std::size_t>(rows > first ? rows - first : 0) *
             d.row_bytes;
  }
  return total;
}

std::vector<cache::Rows> Hy4CacheAdapter::PlanPrefill(const cache::Slot&,
                                                      cache::Rows first,
                                                      cache::Rows end) const {
  std::vector<cache::Rows> out;
  if (end <= first) return out;
  (void)first;
  out.push_back(end);
  return out;
}

void Hy4CacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  GuardAll(state);
  state.restoring = true;
  state.failed = false;
  state.capture_override_pos.reset();
  for (auto& ranges : state.loaded) ranges.clear();
  std::fill(state.restore_end.begin(), state.restore_end.end(), 0);
  cache::Rows max_rows = 0;
  for (const auto& position : positions) {
    if (position.id == specs_.front().id) state.position = position.valid_rows;
    if (position.id.value >= 1 &&
        position.id.value <= state.restore_end.size()) {
      state.restore_end[position.id.value - 1] = position.valid_rows;
    }
    const auto& spec = Find(position.id);
    if (spec.part == 0 || spec.part == 1) {
      max_rows = std::max(max_rows, position.valid_rows);
    } else if (spec.part == 4) {
      const auto kpool =
          std::max<std::uint32_t>(1, engine_->config().indexer_kpool);
      max_rows = std::max(max_rows, position.valid_rows * kpool);
    }
  }
  if (state.state) engine_->BeginRowRestore(*state.state, max_rows);
}

cache::Completion Hy4CacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream&) {
  const auto& spec = Find(id);
  if (spec.part != 5) throw std::logic_error("unknown Hy4 private component");
  engine_->CopyPrivateOut(*As(slot).state, bytes);
  return Ready();
}

cache::Completion Hy4CacheAdapter::CopyRowsOut(
    const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
    cache::Rows end, std::span<std::byte> bytes, cache::Stream& stream) {
  const auto& spec = Find(id);
  const auto& state = As(slot);
  const auto descriptor = std::find_if(
      descriptors_.begin(), descriptors_.end(),
      [&](const auto& d) { return d.id == id; });
  if (descriptor == descriptors_.end() ||
      bytes.size() != (end - first) * descriptor->row_bytes) {
    throw std::invalid_argument("incorrect Hy4 row capture size");
  }
  auto* transfer = dynamic_cast<gufo::hip::TransferStream*>(&stream);
  switch (spec.part) {
    case 0:
      engine_->CopyTokenRowsOut(*state.state, first, end, bytes);
      break;
    case 1:
      engine_->CopyKvRowsOut(*state.state, spec.layer, first, end, bytes,
                             transfer);
      break;
    case 2:
    case 3:
    case 4:
      engine_->CopyIndexerRowsOut(*state.state, spec.layer, spec.part - 2,
                                  first, end, bytes, transfer);
      break;
    default:
      throw std::logic_error("unknown Hy4 row component");
  }
  if (spec.part != 0 && transfer != nullptr) return transfer->Complete();
  return Ready();
}

std::span<const std::byte> Hy4CacheAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
    cache::Rows end) const {
  const auto& s = As(slot);
  if (!s.valid || s.restoring || s.failed || !s.state || first >= end) {
    return {};
  }
  const auto& spec = Find(id);
  if (spec.kind != cache::ComponentKind::kAppendRows || spec.part == 0) {
    return {};
  }
  const auto kpool =
      std::max<std::uint32_t>(1u, engine_->config().indexer_kpool);
  const cache::Rows pos = s.capture_override_pos.value_or(s.position);
  const cache::Rows valid_rows = spec.part == 4 ? pos / kpool : pos;
  if (end > valid_rows) return {};
  if (spec.part == 1) {
    return engine_->BorrowKvRowsView(
        *s.state, spec.layer, static_cast<std::size_t>(first),
        static_cast<std::size_t>(end));
  }
  if (spec.part == 4) {
    return engine_->BorrowIndexerPoolRowsView(
        *s.state, spec.layer, static_cast<std::size_t>(first),
        static_cast<std::size_t>(end));
  }
  return {};
}

cache::Completion Hy4CacheAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, cache::Rows first, cache::Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed)
    throw std::logic_error("Hy4 row load requires an unfailed restore");
  auto* transfer = dynamic_cast<gufo::hip::TransferStream*>(&stream);
  try {
    const auto& spec = Find(id);
    const auto descriptor = std::find_if(
        descriptors_.begin(), descriptors_.end(),
        [&](const auto& d) { return d.id == id; });
    if (descriptor == descriptors_.end() ||
        bytes.size() != (end - first) * descriptor->row_bytes) {
      throw std::invalid_argument("incorrect Hy4 row load size");
    }
    const std::size_t restore_end = state.restore_end[id.value - 1];
    switch (spec.part) {
      case 0:
        engine_->CopyTokenRowsIn(*state.state, first, end, bytes);
        break;
      case 1:
        engine_->CopyKvRowsIn(*state.state, spec.layer, first, end, bytes,
                              transfer, restore_end);
        break;
      case 2:
      case 3:
      case 4:
        engine_->CopyIndexerRowsIn(*state.state, spec.layer, spec.part - 2,
                                   first, end, bytes, transfer, restore_end);
        break;
      default:
        throw std::logic_error("unknown Hy4 row component");
    }
    state.loaded[id.value - 1].emplace_back(first, end);
    if (spec.part != 0 && transfer != nullptr) return transfer->Complete();
  } catch (...) {
    state.failed = true;
    throw;
  }
  return Ready();
}

cache::Completion Hy4CacheAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed)
    throw std::logic_error("Hy4 logits load requires an unfailed restore");
  const auto& spec = Find(id);
  if (spec.part != 5) throw std::logic_error("unknown Hy4 private component");
  auto* transfer = dynamic_cast<gufo::hip::TransferStream*>(&stream);
  try {
    engine_->CopyPrivateIn(*state.state, bytes, transfer);
    state.loaded[id.value - 1].emplace_back(0, bytes.size());
    if (transfer != nullptr) return transfer->Complete();
  } catch (...) {
    state.failed = true;
    throw;
  }
  return Ready();
}

cache::Completion Hy4CacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  if (offset != 0) throw std::logic_error("logits private piece offset");
  return CapturePrivate(slot, id, bytes, stream);
}

cache::Completion Hy4CacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  if (offset != 0) throw std::logic_error("logits private piece offset");
  return LoadPrivate(slot, id, bytes, stream);
}

bool Hy4CacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) return false;
  cache::Rows token_position = 0;
  for (const auto& position : positions) {
    const auto& spec = Find(position.id);
    const auto descriptor = std::find_if(
        descriptors_.begin(), descriptors_.end(),
        [&](const auto& d) { return d.id == position.id; });
    if (descriptor == descriptors_.end()) return false;
    if (spec.part == 0) token_position = position.valid_rows;
    const bool private_state =
        descriptor->kind == cache::ComponentKind::kPrivateState;
    const cache::Rows expected =
        private_state ? descriptor->state_bytes : position.valid_rows;
    const auto required_first =
        cache::HasRows(descriptor->kind)
            ? cache::FirstChunkRow(*descriptor, position.valid_rows)
            : 0;
    if (expected <= required_first) continue;
    auto& ranges = state.loaded[position.id.value - 1];
    std::sort(ranges.begin(), ranges.end());
    cache::Rows covered = required_first;
    for (const auto& [first, end] : ranges) {
      if (first > covered) break;
      covered = std::max(covered, end);
    }
    if (covered < expected) {
      std::fprintf(stderr,
                   "[hy4] row cache coverage component=%u covered=%llu "
                   "expected=%llu\n",
                   position.id.value,
                   static_cast<unsigned long long>(covered),
                   static_cast<unsigned long long>(expected));
      state.failed = true;
      return false;
    }
  }
  engine_->CommitRowRestore(*state.state, token_position);
  state.restoring = false;
  state.valid = true;
  state.position = token_position;
  return true;
}

bool Hy4CacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  auto& state = As(slot);
  state.capture_override_pos.reset();
  ReleaseBorrowed(state);
  struct ResetScope {
    bool& active;
    ~ResetScope() { active = false; }
  } reset_scope{state.invalidating};
  state.invalidating = true;
  try {
    engine_->Reset(*state.state);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[hy4] Invalidate Reset failed: %s\n", e.what());
    std::fflush(stderr);
    state.failed = true;
    return false;
  } catch (...) {
    std::fprintf(stderr, "[hy4] Invalidate Reset failed: unknown error\n");
    std::fflush(stderr);
    state.failed = true;
    return false;
  }
  state.valid = false;
  state.restoring = false;
  for (auto& ranges : state.loaded) ranges.clear();
  state.position = 0;
  if (state.guard != nullptr) state.guard->AfterReset();
  return true;
}

Hy4CacheAdapter::SlotImpl& Hy4CacheAdapter::As(cache::Slot& slot) {
  auto* result = dynamic_cast<SlotImpl*>(&slot);
  if (result == nullptr) throw std::logic_error("slot is not a Hy4 slot");
  return *result;
}

const Hy4CacheAdapter::SlotImpl& Hy4CacheAdapter::As(const cache::Slot& slot) {
  const auto* result = dynamic_cast<const SlotImpl*>(&slot);
  if (result == nullptr) throw std::logic_error("slot is not a Hy4 slot");
  return *result;
}

const Hy4CacheAdapter::Spec& Hy4CacheAdapter::Find(cache::ComponentId id) const {
  const auto it = std::find_if(specs_.begin(), specs_.end(),
                               [&](const auto& s) { return s.id == id; });
  if (it == specs_.end()) throw std::invalid_argument("unknown Hy4 component");
  return *it;
}

cache::Completion Hy4CacheAdapter::Ready() const {
  return cache::Completion(std::make_unique<ReadySignal>());
}

}  // namespace gufo::models::hy4_flash
