#ifndef GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/models/hy4_flash/engine.hpp"

namespace gufo::models::hy4_flash {

/// One private-state component: the whole session (tokens, KV and indexer
/// rows). It is coarse, but it lets the component cache retain and restore a
/// conversation without a model-specific row layout.
class Hy4CacheAdapter final : public cache::Adapter {
 public:
  struct SlotImpl final : cache::Slot {
    explicit SlotImpl(std::shared_ptr<Hy4Engine::State> state)
        : state(std::move(state)) {}
    [[nodiscard]] bool IsValid() const noexcept override { return valid; }

    std::shared_ptr<Hy4Engine::State> state;
    bool valid{false};
    bool restoring{false};
    bool failed{false};
    cache::Rows position{0};
    std::vector<std::pair<std::size_t, std::size_t>> loaded;
  };

  Hy4CacheAdapter(std::shared_ptr<Hy4Engine> engine, cache::Identity identity);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t budget) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components() const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(const cache::Slot&, cache::Rows first,
                                              cache::Rows end) const override;
  void BeginRestore(cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(const cache::Slot&, cache::ComponentId,
                                          std::span<std::byte>,
                                          cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows,
                                       std::span<std::byte>, cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows,
                                      std::span<const std::byte>,
                                      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                       std::span<const std::byte>,
                                       cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(const cache::Slot&, cache::ComponentId,
                                               std::size_t,
                                               std::span<std::byte>,
                                               cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(cache::Slot&, cache::ComponentId, std::size_t,
                                            std::span<const std::byte>,
                                            cache::Stream&) override;
  [[nodiscard]] bool Validate(cache::Slot&,
                              std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

  [[nodiscard]] static SlotImpl& As(cache::Slot& slot);
  [[nodiscard]] static const SlotImpl& As(const cache::Slot& slot);

 private:
  [[nodiscard]] cache::Completion Ready() const;

  std::shared_ptr<Hy4Engine> engine_;
  cache::Identity identity_;
  cache::ComponentDescriptor component_{};
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_
