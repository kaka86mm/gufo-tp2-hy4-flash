#include "src/core/hip/component_cache_resources.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/cache/retention.hpp"
#include "src/cache/streaming.hpp"
#include "src/core/hip/committed_backing.hpp"
#include "src/core/hip/copy_engine.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/state_memory.hpp"
#include "src/core/hip/state_page_pool.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/mem/ledger.hpp"
#include "src/mem/lendable.hpp"
#include "src/mem/remap_barrier.hpp"

namespace gufo::hip {
namespace {
// Step 25: pre-commit a larger boot-time reserve (4 GiB) before StartServing()
// when the RAM cache is on (even if the adapter reports a non-zero disk_step
// for RAM-off sizing), avoiding early runtime backing growth without racing
// active GPU prefill kernels.
bool Step25BootReserveEnabled() {
  auto env_off = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  };
  auto file_exists = [](const char* path) {
    if (std::FILE* f = std::fopen(path, "r")) {
      std::fclose(f);
      return true;
    }
    return false;
  };
  if (env_off("HY4_NO_STEP25") || env_off("HY4_NO_STEP25_BOOTRES") ||
      file_exists("/tmp/hy4-no-step25") ||
      file_exists("/tmp/hy4-no-step25-bootres")) {
    return false;
  }
  return true;
}

// Step 40: pre-commit the RAM cache's own lender grant as lendable 2 MiB VMM
// state_pages at boot and refuse runtime fallback to non-lendable
// hipHostRegister userptr segments on lendable RAM-cache pools.
bool Step40StatePagesOnlyEnabled() {
  auto env_off = [](const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  };
  auto file_exists = [](const char* path) {
    if (std::FILE* f = std::fopen(path, "r")) {
      std::fclose(f);
      return true;
    }
    return false;
  };
  if (env_off("HY4_NO_STEP40") || env_off("HY4_NO_STEP40_STATE_PAGES") ||
      file_exists("/tmp/hy4-no-step40") ||
      file_exists("/tmp/hy4-no-step40-state-pages")) {
    return false;
  }
  return true;
}

std::size_t Step40BootReserveCapBytes() {
  constexpr std::size_t kDefaultGib = 16;
  const char* v = std::getenv("HY4_STEP40_BOOT_RESERVE_GIB");
  if (v == nullptr || v[0] == '\0')
    return kDefaultGib << 30;
  char* end = nullptr;
  const unsigned long gib = std::strtoul(v, &end, 10);
  if (end == v || *end != '\0' || gib < 1 || gib > 64)
    return kDefaultGib << 30;
  return static_cast<std::size_t>(gib) << 30;
}
}  // namespace

std::unique_ptr<cache::ComponentCacheResources>
CreateHipComponentCacheResources(std::unique_ptr<cache::Adapter> adapter,
                                 cache::ResourceLedger& ledger,
                                 ComponentCacheHooks hooks) {
  struct Backing {
    Backing(std::size_t streams, std::size_t leases)
        : streams(leases ? leases : streams, streams) {}
    hip::TransferPool streams;
    // Foreground restores: native streams at the greatest priority. A
    // restore's copies submit in milliseconds but used to complete only
    // after other sessions' captures and persistence queued on the shared
    // FIFO streams (up to 2.9 s measured); here 2.47 GB restore in 31 ms.
    // Six streams let a cold fleet join restore every follower at once
    // (deferred admission submits them before any waits). Restores beside
    // decode (cache::BesideDecodeScope) copy on the GPU's SDMA copy engine.
    hip::TransferPool restore{16, 6, -1, hip::DeviceCopyEngine()};
    // Disk persistence: its own stream, so writes never queue in front of a
    // restore or capture.
    hip::TransferPool background{8, 1};
    std::unique_ptr<hip::CommittedBackingPool> pool;
    std::map<std::uint32_t, std::size_t> component_classes;
    // The serving layer's eviction for borrowed pages. The state pool's
    // thread calls it under this mutex, so clearing waits for a call.
    std::mutex shed_mutex;
    std::function<bool()> shed;
  };
  auto result = std::make_unique<cache::ComponentCacheResources>();
  result->adapter = std::move(adapter);
  auto backing =
      std::make_shared<Backing>(hooks.transfer_streams, hooks.transfer_leases);
  if (hooks.info)
    hooks.info(
        "schema=component-cache-v1 event=transfer_resources "
        "native_streams=" +
        std::to_string(hooks.transfer_streams) + " event_leases=" +
        std::to_string(hooks.transfer_leases ? hooks.transfer_leases
                                             : hooks.transfer_streams) +
        " allocation=eager restore_engine=" +
        (backing->restore.HasEngine() ? "sdma" : "none"));
  result->transfer_batch_size = 16;
  const auto rounded = [](std::size_t bytes) {
    return (bytes + 4095) / 4096 * 4096;
  };
  for (const auto& d : result->adapter->Components()) {
    const auto bytes = rounded(d.kind == cache::ComponentKind::kPrivateState
                                   ? d.state_bytes
                                   : d.row_bytes * d.rows_per_chunk);
    backing->component_classes.emplace(d.id.value, bytes);
  }
  // An adapter that sizes its backing for disk captures retains nothing in
  // it: its pages commit as captures stage rows, and the reserves the pool
  // would otherwise prepare ahead are skipped for it.
  const auto disk_step = result->adapter->DiskCaptureStepBytes(
      static_cast<std::size_t>(cache::kGridStepTokens));
  // The remainder belongs to index, histories, disk catalog and queue
  // metadata. The pools charge their own per-block allocator headroom.
    result->commit_backing = [backing, &ledger, hooks, disk_step,
                            adapter =
                                result->adapter.get()](std::size_t budget) {
    // A sixteenth of the budget stays out of the backing. The ledger's limit
    // is the budget, and the index, the histories and the disk catalog
    // charge their bookkeeping to it for as long as the cache serves: a
    // backing that could take the whole budget leaves them nothing once it
    // fills, and a full cache then fails requests instead of declining
    // captures.
    const auto keep = budget / 16;
    const auto plan = adapter->BackingPlan(budget > keep ? budget - keep
                                                        : budget);
    if (plan.size() != 1)
      throw std::invalid_argument(
          "a RAM cache budget of " + std::to_string(budget) +
          " bytes is too small for its backing; use a larger "
          "--cache-ram-bytes, or --cache-ram-bytes off");
    const auto& allocation = plan.front();
    // Pages commit as captures need them. A payload cannot span segments,
    // so segments of about 128 MiB bound registration pauses and stranded
    // edge space, fitting at least two of the largest payloads. Prefill
    // chunks prepare backing before GPU work, after any fallback capture.
    // Growth stops when the host keeps less than its reserve.
    std::size_t largest = 0;
    for (const auto& [id, bytes] : backing->component_classes)
      largest = std::max(largest, bytes);
    const auto block = allocation.block_bytes;
    const auto target =
        std::max<std::size_t>(std::size_t{128} << 20, 2 * largest) / block;
    const auto parts =
        std::max<std::size_t>((allocation.blocks + target - 1) / target, 1);
    const auto segment = (allocation.blocks + parts - 1) / parts * block;
    struct Limited {
      std::mutex mutex;
      std::chrono::steady_clock::time_point refused;
      bool active{};
      // A registration was charged to the device heap; later segments are
      // checked against the reserve before they are committed.
      bool charged{};
    };
    const auto limited = std::make_shared<Limited>();
    // Commit segments from state pages that sessions can borrow back, when
    // the state backend can lend them. The pages are device heap pages, so
    // the heap reserve applies from the first segment.
    auto lendable = mem::CreateLendableRange(allocation.blocks * block);
    if (lendable)
      limited->charged = true;
    const bool lends = lendable != nullptr;
    const bool disk_only_sized =
        disk_step != 0 &&
        budget <= std::max<std::size_t>(std::size_t{2} << 30, disk_step * 4);
    const bool use_step40 = Step40StatePagesOnlyEnabled();
    // The cache grows only from free pages, above mem::HostFreeFloorBytes().
    // Below it the cache does not grow; sessions borrow its pages back
    // instead of making new ones.
    const auto floor = mem::HostFreeFloorBytes();
    // Once serving, a segment also needs free 2 MiB blocks: making pages by
    // compaction beside running work evicts the GPU queues.
    const auto serving = std::make_shared<std::atomic<bool>>(false);
    // Pressure retries ask once per capture; recheck at most once a second
    // while growth is refused. Call with the mutex held.
    const auto refuse = [limited, hooks](const std::string& reason) {
      if (!limited->active)
        hooks.warn("schema=component-cache-v1 event=backing_limited reason=" +
                   reason);
      limited->active = true;
      limited->refused = std::chrono::steady_clock::now();
      return false;
    };
    backing->pool = std::make_unique<hip::CommittedBackingPool>(
        ledger,
        hip::BackingPoolConfig{
            allocation.blocks * allocation.block_bytes +
                allocation.metadata_bytes,
            allocation.block_bytes, allocation.metadata_bytes, segment,
            [limited, refuse, hooks, lends, use_step40, disk_only_sized,
             weak = std::weak_ptr<Backing>(backing)](std::size_t bytes) {
              const std::lock_guard lock(limited->mutex);
              if (limited->active &&
                  std::chrono::steady_clock::now() - limited->refused <
                      std::chrono::seconds(1))
                return false;
              const auto ceiling = hooks.host_ceiling();
              if (ceiling < bytes)
                return refuse(
                    "host_reserve segment_bytes=" + std::to_string(bytes) +
                    " host_headroom_bytes=" + std::to_string(ceiling));
              // Step 40: refuse runtime fallback to non-lendable userptr
              // host pages once the lendable RAM cache has >= 2 GiB backed
              // by VMM state_pages, avoiding KFD MMU-notifier storms during
              // long-context KV growth.
              if (const auto owner = weak.lock();
                  use_step40 && lends && !disk_only_sized && owner &&
                  owner->pool &&
                  owner->pool->CommittedBytes() >= (std::size_t{2} << 30))
                return refuse("state_pages_only segment_bytes=" +
                              std::to_string(bytes) + " committed_bytes=" +
                              std::to_string(owner->pool->CommittedBytes()));
              // Pinned host pages beside state pages: within the cache's own
              // share, as without state pages. Only state pages borrow.
              if (const auto owner = weak.lock();
                  lends && owner && owner->pool &&
                  owner->pool->CommittedBytes() + bytes >
                      mem::StateLedger::Process().LenderGrantBytes())
                return refuse("own_share segment_bytes=" +
                              std::to_string(bytes) + " committed_bytes=" +
                              std::to_string(owner->pool->CommittedBytes()));
              if (!limited->charged)
                return true;
              // On a charging host, refuse before committing and registering
              // a segment that would only be released again.
              std::size_t heap_free = 0, heap_total = 0;
              if (mem::MemGetInfo(&heap_free, &heap_total) == hipSuccess &&
                  hip::HeapFitsAboveReserve(heap_free, bytes))
                return true;
              return refuse(
                  "device_heap_reserve segment_bytes=" + std::to_string(bytes) +
                  " device_heap_free_bytes=" + std::to_string(heap_free));
            },
            // Registered pages are charged to the device heap on some hosts
            // only. Where they are, keep its dispatch reserve so session and
            // scratch allocations do not fall back to managed memory.
            [limited, refuse](std::size_t bytes, std::size_t heap_before,
                              std::size_t heap_after) {
              const std::lock_guard lock(limited->mutex);
              if (hip::RegistrationCharged(bytes, heap_before, heap_after))
                limited->charged = true;
              if (hip::RegistrationKeepsReserve(heap_before, heap_after)) {
                limited->active = false;
                return true;
              }
              return refuse(
                  "device_heap_reserve segment_bytes=" + std::to_string(bytes) +
                  " device_heap_free_bytes=" + std::to_string(heap_before) +
                  " device_heap_after_bytes=" + std::to_string(heap_after));
            },
            std::move(lendable),
            // State pages: the cache's own share while loading, within the
            // host reserve and reclaiming page cache if it must (a
            // compaction stall costs nothing yet). Otherwise its own share or
            // state sessions were promised but have not written, leaving the
            // free floor. While loading, page cache counts as free: the
            // loader is still dropping the model files' pages (free pages read
            // 3.8 GB with 28 GB available). While serving, only free 2 MiB
            // blocks, so no page is made by compaction. A refusal is silent:
            // the segment takes pinned host pages instead.
            [hooks, floor, serving](std::size_t bytes) {
              const bool loaded = serving->load(std::memory_order_acquire);
              const auto& state = mem::StateLedger::Process();
              const auto ceiling = hooks.host_ceiling();
              if (!loaded &&
                  state.Totals().lendable_bytes + bytes <=
                      state.LenderGrantBytes() &&
                  ceiling >= bytes)
                return true;
              const auto free_bytes =
                  loaded ? mem::HostFreeBytes() : mem::HostAvailableBytes();
              return free_bytes >= floor && free_bytes - floor >= bytes &&
                     (!loaded || mem::CanCreatePagesWithoutReclaim(bytes)) &&
                     (ceiling >= bytes || state.OutstandingBytes() >= bytes);
            },
            [weak = std::weak_ptr<Backing>(backing)] {
              const auto owner = weak.lock();
              if (!owner)
                return false;
              const std::lock_guard lock(owner->shed_mutex);
              return owner->shed && owner->shed();
            },
            // Lend only to a cache that retains checkpoints, and so installs
            // a shed. With the RAM cache off the backing stages disk
            // captures only; idle sessions keep the pages they borrow, so
            // lending it would stop every later capture (#1260).
            [weak = std::weak_ptr<Backing>(backing)] {
              const auto owner = weak.lock();
              if (!owner)
                return false;
              const std::lock_guard lock(owner->shed_mutex);
              return bool(owner->shed);
            }});
    // Prepare a bounded reserve before readiness. The first shared-prefix
    // capture needs more than one segment; preparing 2 GiB avoids moving
    // registration onto that request's capture or decode path. For an
    // adapter that sizes its backing for disk captures, the reserve is what
    // the serving layer starts such a backing at.
    constexpr std::size_t kDiskCaptureReserve = std::size_t{512} << 20;
    // A backing sized for disk captures may still be the L1 RAM cache: a
    // serving run passes --cache-ram-bytes 16G on both ranks, so pre-commit
    // 4 GiB before StartServing() when memory is unfragmented (~0.7s) while
    // keeping genuinely small disk-only staging buffers at 512 MiB.
    // Scope the 4 GiB boot reserve strictly to adapters with non-zero disk_step
    // running with a full RAM cache (e.g. Hy4 --cache-ram-bytes 16G), keeping
    // disk_step == 0 models at upstream's exact 2 GiB reserve.
    const bool use_step25 =
        Step25BootReserveEnabled() && disk_step != 0 && !disk_only_sized;
    const std::size_t cap_bytes = allocation.blocks * allocation.block_bytes;
    std::size_t boot_reserve =
        use_step25 ? std::min<std::size_t>(4ULL << 30, budget / 2)
                   : (disk_step ? kDiskCaptureReserve : 2ULL << 30);
    if (use_step40 && lends && !disk_only_sized) {
      const std::size_t own_grant =
          mem::StateLedger::Process().LenderGrantBytes();
      const std::size_t target_grant =
          std::min(own_grant, Step40BootReserveCapBytes());
      boot_reserve =
          std::min(cap_bytes, std::max(boot_reserve, target_grant));
    }
    const auto prepared = std::chrono::steady_clock::now();
    backing->pool->GrowAhead(boot_reserve);
    backing->pool->WaitForGrowth();
    const auto prepare_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - prepared)
            .count();
    backing->pool->StartServing();
    serving->store(true, std::memory_order_release);
    {
      // A refusal while loading is not a refusal while serving.
      const std::lock_guard lock(limited->mutex);
      limited->active = false;
    }
    // Afterwards the cache grows as captures need it, as without state
    // pages: state pages from free 2 MiB blocks above the free floor, else
    // pinned host pages within its own share. Filling the whole capacity
    // ahead competed with the first requests' decode (+10-15% in a
    // functional run) and took memory nothing needed yet.
    hooks.info(
        "schema=component-cache-v1 event=backing_prepared committed_bytes=" +
        std::to_string(backing->pool->CommittedBytes()) +
        " long_term_pinned_bytes=" +
        std::to_string(backing->pool->LongTermPinnedBytes()) +
        " capacity_bytes=" +
        std::to_string(allocation.blocks * allocation.block_bytes) +
        " backing=" + (backing->pool->Lends() ? "state_pages" : "host_pages") +
        " prepare_ms=" + std::to_string(prepare_ms));
  };
  result->release_host = [backing](std::size_t bytes) -> std::size_t {
    return backing->pool ? backing->pool->Surrender(bytes) : 0;
  };
  result->set_shed = [backing](std::function<bool()> shed) {
    const std::lock_guard lock(backing->shed_mutex);
    backing->shed = std::move(shed);
  };
  result->returns_page = [backing](const void* data) -> bool {
    return backing->pool && backing->pool->OnStatePage(data);
  };
  result->lent_backing_bytes = [backing]() -> std::size_t {
    return backing->pool ? backing->pool->LentPages() * mem::kPageBytes : 0;
  };
  result->state_starved = [backing]() -> bool {
    if (!backing->pool || !backing->pool->Lends())
      return false;
    const auto pool = mem::PagePool::ForDevice(0);
    return pool && pool->Stats().starved;
  };
  result->prepare_prefill = [backing, disk_step](std::size_t tokens) {
    // Prepare after any fallback capture, alongside actual prefill work.
    // Short turns need a smaller reserve for private states and row tails.
    // Keep !disk_step gated: Step 25 A/B showed running GrowAhead(2 GiB)
    // concurrently with Hy4 48K GPU prefill stalls KFD/VMM by +17s
    // (1,515.6 -> 1,000.0 tok/s); boot-time 4 GiB pre-commit + PreviewFirstToken
    // eliminate TTFT spikes without contending with active prefill.
    if (!disk_step)
      backing->pool->GrowAhead((tokens >= 512 ? 2ULL : 1ULL) << 30);
  };
  result->await_capture = [backing] {
    if (backing->pool)
      backing->pool->WaitWhileGrowingAhead();
  };
  result->can_capture = [backing](auto payloads) {
    return backing->pool->CanFit(payloads);
  };
  result->owner = backing;
  result->stream = [backing]() -> std::unique_ptr<cache::Stream> {
    return backing->streams.TryAcquire();
  };
  result->restore_stream = [backing]() -> std::unique_ptr<cache::Stream> {
    return backing->restore.TryAcquire(cache::CopyingBesideDecode());
  };
  result->restore_beside_decode = backing->restore.HasEngine();
  result->background_stream = [backing]() -> std::unique_ptr<cache::Stream> {
    return backing->background.TryAcquire();
  };
  result->allocate = [backing, hooks](const cache::PayloadRequest& request) {
    // Bound the logical capture, then assign whole shared backing pages.
    const auto capacity =
        backing->component_classes.at(request.component.value);
    if (request.bytes > capacity)
      throw std::logic_error("component capture exceeds its backing class");
    const auto category =
        request.category == cache::ResourceCategory::kBackingAssigned
            ? cache::ResourceCategory::kBackingAssigned
            : request.category;
    const auto segments = backing->pool->PageCommitAllocations();
    const auto started = std::chrono::steady_clock::now();
    auto block = backing->pool->TryAcquire(category, request.bytes);
    // Backing committed where a page was given back to the host reaches the
    // device only after the remap barrier; two atomic reads otherwise.
    const bool settled =
        !mem::RemapBarrier::Pending() || mem::RemapBarrier::Settle();
    if (backing->pool->PageCommitAllocations() != segments)
      hooks.info(
          "schema=component-cache-v1 event=backing_grown committed_bytes=" +
          std::to_string(backing->pool->CommittedBytes()) + " segments=" +
          std::to_string(backing->pool->PageCommitAllocations()) +
          " long_term_pinned_bytes=" +
          std::to_string(backing->pool->LongTermPinnedBytes()) +
          " acquire_ms=" +
          std::to_string(std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count()));
    if (!block)
      throw cache::ResourceExhausted();
    if (!settled)
      throw std::runtime_error(
          "component backing not settled: the remap barrier failed");
    // Do not start registration between a capture's allocations and copies.
    // Each prefill chunk prepares its own reserve before GPU work.
    auto owner = std::make_shared<hip::BackingBlock>(std::move(*block));
    return cache::ComponentCaptureBuffer{
        owner->Bytes(),
        [owner] {
          owner->Convert();
          return std::move(*owner).TakePayload();
        },
        backing->pool.get(),
        [owner, request](cache::SlotLease& lease, auto source) {
          return cache::Payload::Borrowed(
              std::move(*owner).Borrow(lease, request.component, request.first,
                                       request.end, request.bytes, source));
        }};
  };
  result->staging = [](std::size_t bytes) {
    auto allocation = std::make_shared<hip::HostAllocations>();
    void* data = nullptr;
    const auto status =
        allocation->Allocate(&data, bytes, hipHostMallocCoherent);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    auto owner = std::shared_ptr<void>(std::move(allocation), data);
    std::memset(data, 0, bytes);
    return cache::StagingAllocation{std::move(owner),
                                    {static_cast<std::uint8_t*>(data), bytes}};
  };
  result->copy_observed_rows = [](auto source, auto destination,
                                  cache::Stream& stream) {
    return dynamic_cast<hip::TransferStream&>(stream).Copy(
        destination.data(), source.data(), destination.size(),
        hip::CopyDirection::kDeviceToHost, destination.size());
  };
  return result;
}
}  // namespace gufo::hip
