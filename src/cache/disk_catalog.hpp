#ifndef GUFO_CACHE_DISK_CATALOG_HPP_
#define GUFO_CACHE_DISK_CATALOG_HPP_

#include <memory>

#include "src/cache/prefix_index.hpp"

namespace gufo::cache {
// The entry one EvictOne retired, and the eviction class that selected it.
struct DiskEviction {
  std::shared_ptr<const DiskDescription> description;
  // Superseded generated history, or reused within one disk turnover.
  bool superseded{}, reused{};
  explicit operator bool() const { return description != nullptr; }
};
// One lineage-aware catalog per store, including identities not currently
// loaded. Construct at quiescence after startup discovery; Track every
// successful new publication before exposing it through lookup. Operations are
// caller serialized. Store, index and ledger outlive the catalog. Touch records
// a successful use; startup ties and untouched publications use checkpoint ID.
class DiskCatalog {
public:
  DiskCatalog(ResourceLedger&, DiskStore&, PrefixIndex&,
              std::uint64_t turnover_bytes = UINT64_MAX);
  ~DiskCatalog();
  DiskCatalog(const DiskCatalog&) = delete;
  DiskCatalog& operator=(const DiskCatalog&) = delete;
  void Track(CheckpointId);
  [[nodiscard]] std::shared_ptr<const DiskDescription> Find(CheckpointId) const;
  void Touch(CheckpointId);
  // Quiescent maintenance/shutdown only: persist dirty advisory access history.
  // May perform filesystem I/O. Track and Touch only update in-memory history.
  // Returns the number of dirty records that could not be flushed.
  std::size_t FlushUses();
  // Evict an unpinned entry, superseded history before conversation frontiers.
  // Waits once for startup orphan reclamation when it holds the store, then
  // a still-busy store causes an immediate empty result.
  // When `incoming` is provided, never-read non-superseded ancestors of
  // `incoming` are skipped so admission does not evict a checkpoint in favour
  // of a write that extends it.
  // Returns the retired entry, or an empty result when nothing was retired.
  DiskEviction EvictOne(const DiskManifest* incoming = nullptr);
  // Reverse dependency quarantine is immediate, with no I/O-lock wait. Retire
  // quarantined manifests at a later idle boundary after reader pins settle.
  void Invalidate(bool private_file, DiskFileId);
  // Reconcile worker-discovered quarantine at a serialized caller boundary.
  // Lookup rejects quarantined descriptions immediately, even before this.
  void Reconcile();
  std::size_t ReclaimInvalid();
  [[nodiscard]] std::size_t Size() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::cache
#endif
