#ifndef GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_
#define GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/models/hy4_flash/engine.hpp"

namespace gufo::models::hy4_flash {

/// Row-granular continuation adapter: tokens plus each layer's KV, the
/// indexer iv/ig rows an open group still needs and the indexer pool rows.
/// A checkpoint carries only the rows its frontier needs, not the whole
/// 512K context.
class Hy4CacheAdapter final : public cache::Adapter {
 public:
  // Checkpoints on disk carry the chunking they were written with.  A change
  // to it is a new layout: the restore refuses files of another layout, and
  // the runner's compatibility identity keeps them out of the lookup.
  static constexpr std::uint32_t kCheckpointLayout = 5;
  // Step 26 Track 1B: layout 6 stores the full-attention MLA rows as 672-byte
  // Q8_0 rows and trims the SWA window component to one live window (512
  // rows) instead of a whole SWA ring (4,607).  Both are a different on-disk
  // row image, so layout 6 never shares a file with layout 5.
  static constexpr std::uint32_t kCheckpointLayoutQ8 = 6;
  // Step 29 Track 2A: layout 7 trims only the SWA window components to their
  // one live window (512 rows) and keeps the same 512-row chunks, while the
  // full-attention MLA rows stay 100% lossless FP16 at 1,152 bytes. The row
  // image therefore differs from layout 5 (untrimmed FP16) and from layout 6
  // (Q8_0 MLA rows), so layout 7 never shares a file with either.
  static constexpr std::uint32_t kCheckpointLayoutFp16Trim = 7;

  /// The on-disk layout this engine writes: 6 under Q8_0 MLA rows, 7 when the
  /// FP16 boot trims the SWA window components, else 5.
  [[nodiscard]] static std::uint32_t LayoutVersionFor(
      const Hy4Engine& engine) noexcept {
    if (engine.Q8KvEnabled()) return kCheckpointLayoutQ8;
    if (engine.SwaCheckpointTrimEnabled()) return kCheckpointLayoutFp16Trim;
    return kCheckpointLayout;
  }

  struct Spec {
    cache::ComponentId id;
    cache::ComponentKind kind{cache::ComponentKind::kAppendRows};
    std::uint32_t layer{0};
    // 0 tokens, 1 kv, 2 indexer iv, 3 indexer ig, 4 indexer pool.
    std::uint32_t part{0};
  };

  struct SlotImpl final : cache::Slot {
    SlotImpl(std::shared_ptr<Hy4Engine::State> state, std::size_t components)
        : state(std::move(state)),
          loaded(components),
          restore_end(components, 0) {}
    ~SlotImpl() override;
    [[nodiscard]] bool IsValid() const noexcept override { return valid; }

    std::shared_ptr<Hy4Engine::State> state;
    // Step 44 Track 44A: mutation guard installed by CreateSlot. Cleared and
    // released before `state` is destroyed.
    cache::MutationGuard* guard{nullptr};
    const Hy4CacheAdapter* owner{nullptr};
    bool valid{false};
    bool restoring{false};
    bool failed{false};
    bool invalidating{false};
    cache::Rows position{0};
    // Step 32: while an in-pass checkpoint capture is exposed, Positions()
    // reports the captured boundary instead of the live position.
    std::optional<cache::Rows> capture_override_pos;
    std::vector<std::vector<std::pair<cache::Rows, cache::Rows>>> loaded;
    std::vector<cache::Rows> restore_end;
  };

  Hy4CacheAdapter(std::shared_ptr<Hy4Engine> engine, cache::Identity identity);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t budget) const override;
  [[nodiscard]] std::size_t DiskCaptureStepBytes(
      std::size_t step_tokens) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard&) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot&) const override;
  [[nodiscard]] std::vector<cache::ComponentPosition>
  PrefillCheckpointPositions(const cache::Slot&, cache::Rows boundary)
      const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(const cache::Slot&,
                                                     cache::Rows first,
                                                     cache::Rows end) const override;
  void BeginRestore(cache::Slot&, std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] cache::Completion CapturePrivate(
      const cache::Slot&, cache::ComponentId, std::span<std::byte>,
      cache::Stream&) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot&, cache::ComponentId,
                                              cache::Rows, cache::Rows,
                                              std::span<std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot&, cache::ComponentId, cache::Rows, cache::Rows) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot&, cache::ComponentId,
                                             cache::Rows, cache::Rows,
                                             std::span<const std::byte>,
                                             cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot&, cache::ComponentId,
                                              std::span<const std::byte>,
                                              cache::Stream&) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      const cache::Slot&, cache::ComponentId, std::size_t, std::span<std::byte>,
      cache::Stream&) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot&, cache::ComponentId, std::size_t, std::span<const std::byte>,
      cache::Stream&) override;
  [[nodiscard]] bool Validate(cache::Slot&,
                              std::span<const cache::ComponentPosition>) override;
  [[nodiscard]] bool Invalidate(cache::Slot&) noexcept override;

  // Step 32: expose boundary `index`'s in-pass PrivateState and row positions
  // for the duration of a consumer callback.
  void SetCaptureOverride(cache::Slot& slot, cache::Rows boundary,
                          std::size_t index);
  void ClearCaptureOverride(cache::Slot& slot) noexcept;
  [[nodiscard]] std::size_t EstimateCheckpointBytes(
      cache::Rows boundary) const;
  [[nodiscard]] static std::size_t EstimateCheckpointBytesFor(
      const Hy4Engine& engine, cache::Rows boundary);

  [[nodiscard]] static SlotImpl& As(cache::Slot& slot);
  [[nodiscard]] static const SlotImpl& As(const cache::Slot& slot);

 private:
  [[nodiscard]] static std::vector<cache::ComponentDescriptor>
  BuildDescriptors(const Hy4Engine& engine, std::vector<Spec>* specs);
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      cache::Rows pos) const;
  [[nodiscard]] const Spec& Find(cache::ComponentId id) const;
  [[nodiscard]] cache::Completion Ready() const;
  // Step 44 Track 44A: guard every kAppendRows KV/indexer-pool component.
  void GuardAll(SlotImpl& slot) const;
  void ReleaseBorrowed(SlotImpl& slot) const noexcept;

  std::shared_ptr<Hy4Engine> engine_;
  cache::Identity identity_;
  std::vector<Spec> specs_;
  std::vector<cache::ComponentDescriptor> descriptors_;
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_CACHE_ADAPTER_HPP_
