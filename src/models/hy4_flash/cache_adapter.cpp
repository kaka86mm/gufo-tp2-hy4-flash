#include "src/models/hy4_flash/cache_adapter.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace gufo::models::hy4_flash {
namespace {

constexpr cache::ComponentId kState{1};

class ReadySignal final : public cache::CompletionSignal {
 public:
  [[nodiscard]] bool Ready() const noexcept override { return true; }
  [[nodiscard]] cache::TransferResult Wait() noexcept override {
    return cache::TransferResult::kSucceeded;
  }
};

}  // namespace

Hy4CacheAdapter::Hy4CacheAdapter(std::shared_ptr<Hy4Engine> engine,
                                 cache::Identity identity)
    : engine_(std::move(engine)), identity_(std::move(identity)) {
  component_.id = kState;
  component_.layout_version = 1;
  component_.kind = cache::ComponentKind::kPrivateState;
  component_.state_bytes = (engine_->StateBytes() + 4095) / 4096 * 4096;
}

std::vector<cache::BackingClass> Hy4CacheAdapter::BackingPlan(
    std::size_t budget) const {
  const std::size_t state_block = component_.state_bytes;
  if (state_block == 0) return {};
  // The TP2 peer store keeps only small references to rank 1's half, so it
  // commits a much smaller budget than one whole-session snapshot needs.
  const std::size_t block =
      budget < state_block ? std::size_t{4096} : state_block;
  // The backing pool charges about 1 KiB of metadata per block.
  const std::size_t metadata =
      std::max<std::size_t>(1u << 20,
                            (budget / block) * 1024 + (64u << 10));
  const std::size_t blocks =
      budget > metadata ? (budget - metadata) / block : 0;
  if (blocks == 0) return {};
  return {cache::BackingClass{.block_bytes = block,
                              .blocks = blocks,
                              .metadata_bytes = metadata}};
}

cache::Capabilities Hy4CacheAdapter::GetCapabilities() const {
  return cache::Capabilities{.continuation = true,
                             .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> Hy4CacheAdapter::Components()
    const {
  return std::span<const cache::ComponentDescriptor>(&component_, 1);
}

cache::Identity Hy4CacheAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> Hy4CacheAdapter::CreateSlot(
    cache::MutationGuard&) {
  return std::make_unique<SlotImpl>(engine_->NewState());
}

std::vector<cache::ComponentPosition> Hy4CacheAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.valid) return {};
  return {cache::ComponentPosition{kState, state.position}};
}

std::vector<cache::Rows> Hy4CacheAdapter::PlanPrefill(
    const cache::Slot&, cache::Rows first, cache::Rows end) const {
  if (end <= first) return {};
  return {end};
}

void Hy4CacheAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  state.restoring = true;
  state.failed = false;
  state.loaded.clear();
  for (const auto& position : positions) {
    if (position.id == kState && position.valid_rows <= engine_->Context()) {
      state.position = position.valid_rows;
    }
  }
}

cache::Completion Hy4CacheAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream&) {
  const auto& state = As(slot);
  if (id != kState) throw std::invalid_argument("unknown Hy4 component");
  if (bytes.size() != component_.state_bytes)
    throw std::invalid_argument("incorrect Hy4 private buffer size");
  engine_->CaptureStatePiece(*state.state, 0, bytes);
  return Ready();
}

cache::Completion Hy4CacheAdapter::CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                               cache::Rows, cache::Rows, std::span<std::byte>,
                                               cache::Stream&) {
  throw std::logic_error("Hy4 state has no row components");
}

std::span<const std::byte> Hy4CacheAdapter::BorrowRowsView(
    const cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows) const {
  return {};
}

cache::Completion Hy4CacheAdapter::CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows,
                                              cache::Rows, std::span<const std::byte>,
                                              cache::Stream&) {
  throw std::logic_error("Hy4 state has no row components");
}

cache::Completion Hy4CacheAdapter::LoadPrivate(cache::Slot& slot, cache::ComponentId id,
                                               std::span<const std::byte> bytes,
                                               cache::Stream& stream) {
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion Hy4CacheAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream&) {
  const auto& state = As(slot);
  if (id != kState) throw std::invalid_argument("unknown Hy4 component");
  engine_->CaptureStatePiece(*state.state, offset, bytes);
  return Ready();
}

cache::Completion Hy4CacheAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream&) {
  auto& state = As(slot);
  if (!state.restoring || state.failed)
    throw std::logic_error("Hy4 load requires an unfailed restore");
  if (id != kState) throw std::invalid_argument("unknown Hy4 component");
  try {
    engine_->LoadStatePiece(*state.state, offset, bytes);
    state.loaded.emplace_back(offset, offset + bytes.size());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[hy4] load piece offset=%zu bytes=%zu failed: %s\n",
                 offset, bytes.size(), e.what());
    state.failed = true;
    throw;
  }
  return Ready();
}

bool Hy4CacheAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) return false;
  if (positions.size() != 1 || positions[0].id != kState) return false;
  std::sort(state.loaded.begin(), state.loaded.end());
  std::size_t covered = 0;
  for (const auto& [first, end] : state.loaded) {
    if (first > covered) break;
    covered = std::max(covered, end);
  }
  if (covered < component_.state_bytes) {
    std::fprintf(stderr,
                 "[hy4] restore coverage=%zu expected=%zu pieces=%zu failed=%d\n",
                 covered, component_.state_bytes, state.loaded.size(),
                 static_cast<int>(state.failed));
    return false;
  }
  engine_->CommitRestore(*state.state);
  state.restoring = false;
  state.valid = true;
  state.position = positions[0].valid_rows;
  return true;
}

bool Hy4CacheAdapter::Invalidate(cache::Slot& slot) noexcept {
  auto& state = As(slot);
  try {
    engine_->Reset(*state.state);
  } catch (...) {
    state.failed = true;
    return false;
  }
  state.valid = false;
  state.restoring = false;
  state.loaded.clear();
  state.position = 0;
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

cache::Completion Hy4CacheAdapter::Ready() const {
  return cache::Completion(std::make_unique<ReadySignal>());
}

}  // namespace gufo::models::hy4_flash
