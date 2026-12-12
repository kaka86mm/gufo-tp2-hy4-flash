#include "src/core/hip/scratch_arena.hpp"

#include <algorithm>

#include "src/core/hip/address_space.hpp"
#include "src/core/hip/remap_barrier_device.hpp"
#include "src/core/hip/state_page_pool.hpp"
#include "src/mem/remap_barrier.hpp"

namespace gufo::mem {
namespace {

void SetError(std::string* error, std::string message) {
  if (error)
    *error = std::move(message);
}

[[nodiscard]] std::size_t Pages(std::size_t bytes) {
  return (bytes + ScratchArena::kPage - 1) / ScratchArena::kPage;
}

}  // namespace

std::unique_ptr<ScratchArena> ScratchArena::Reserve(std::size_t capacity,
                                                    std::string* error) {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    (void)hipGetLastError();
    return nullptr;
  }
  // Demand mapping is on exactly where the state pool is: the same
  // allocation properties, and device pages that are host RAM.
  const auto pool = PagePool::ForDevice(device);
  if (!pool || capacity == 0)
    return nullptr;
  std::unique_ptr<ScratchArena> arena(new ScratchArena());
  arena->prop_ = pool->prop();
  arena->access_ = pool->access();
  arena->capacity_ = Pages(capacity) * kPage;
  std::uint64_t freed_at = 0;
  void* const base = ReserveAddresses(arena->capacity_, &freed_at);
  if (base == nullptr) {
    SetError(error, "scratch address reservation failed");
    return nullptr;
  }
  arena->released_at_ = freed_at;
  arena->base_ = static_cast<std::uint8_t*>(base);
  arena->resident_.assign(arena->capacity_ / kPage, false);
  return arena;
}

ScratchArena::~ScratchArena() {
  if (base_ == nullptr)
    return;
  ReleaseTransient();
  for (const Run& run : resident_runs_)
    UnmapRun(run);
  FreeAddresses(base_, capacity_,
                resident_runs_.empty() ? released_at_ : RemapBarrier::Stamp());
}

bool ScratchArena::MapRun(std::size_t first, std::size_t pages, Run* run,
                          std::string* error) {
  // Allocate uniform kPage handles (ROCm 7.2.4 CLR hipMemSetAccess rejects
  // mixed handle sizes inside one virtual address reservation).
  run->handles.clear();
  run->handles.reserve(pages);
  std::size_t mapped = 0;
  const auto cleanup = [&]() {
    if (mapped != 0)
      (void)hipMemUnmap(base_ + first * kPage, mapped * kPage);
    for (const auto handle : run->handles)
      (void)hipMemRelease(handle);
    run->handles.clear();
    (void)hipGetLastError();
  };
  for (std::size_t i = 0; i < pages; ++i) {
    hipMemGenericAllocationHandle_t handle{};
    if (hipMemCreate(&handle, kPage, &prop_, 0) != hipSuccess) {
      cleanup();
      SetError(error, "scratch page allocation failed");
      return false;
    }
    run->handles.push_back(handle);
    if (hipMemMap(base_ + (first + i) * kPage, kPage, 0, handle, 0) !=
        hipSuccess) {
      cleanup();
      SetError(error, "scratch page map failed");
      return false;
    }
    ++mapped;
  }
  void* at = base_ + first * kPage;
  if (hipMemSetAccess(at, pages * kPage, &access_, 1) != hipSuccess) {
    cleanup();
    SetError(error, "scratch page access failed");
    return false;
  }
  if (!FlushTranslations()) {
    cleanup();
    SetError(error, "scratch page translation flush failed");
    return false;
  }
  run->first = first;
  run->pages = pages;
  return true;
}

void ScratchArena::UnmapRun(const Run& run) noexcept {
  (void)hipMemUnmap(base_ + run.first * kPage, run.pages * kPage);
  for (const auto handle : run.handles)
    (void)hipMemRelease(handle);
  (void)hipGetLastError();
}

void* ScratchArena::Take(std::size_t bytes, std::size_t resident,
                         std::string* error) {
  const std::size_t pages = Pages(std::max<std::size_t>(bytes, 1));
  if (transient_mapped_ || pages > resident_.size() - used_pages_) {
    SetError(error, "scratch arena exhausted");
    return nullptr;
  }
  void* pointer = base_ + used_pages_ * kPage;
  used_pages_ += pages;
  if (resident != 0 &&
      !MapResident(pointer, std::min(resident, pages * kPage), error))
    return nullptr;
  return pointer;
}

bool ScratchArena::MapResident(const void* pointer, std::size_t bytes,
                               std::string* error) {
  const auto* at = static_cast<const std::uint8_t*>(pointer);
  if (bytes == 0)
    return true;
  if (transient_mapped_ || at < base_ ||
      at + bytes > base_ + used_pages_ * kPage) {
    SetError(error, "scratch resident range is outside the arena");
    return false;
  }
  const std::size_t first = static_cast<std::size_t>(at - base_) / kPage;
  const std::size_t end =
      (static_cast<std::size_t>(at - base_) + bytes + kPage - 1) / kPage;
  const auto from = resident_.begin() + static_cast<std::ptrdiff_t>(first);
  const auto to = resident_.begin() + static_cast<std::ptrdiff_t>(end);
  if (std::find(from, to, false) != to && !RemapBarrier::Clean(released_at_) &&
      !RemapBarrier::Settle()) {
    SetError(error, "scratch pages not settled: the remap barrier failed");
    return false;
  }
  for (std::size_t p = first; p < end;) {
    if (resident_[p]) {
      ++p;
      continue;
    }
    std::size_t q = p;
    while (q < end && !resident_[q])
      ++q;
    Run run;
    if (!MapRun(p, q - p, &run, error))
      return false;
    resident_runs_.push_back(run);
    std::fill(resident_.begin() + static_cast<std::ptrdiff_t>(p),
              resident_.begin() + static_cast<std::ptrdiff_t>(q), true);
    resident_pages_ += q - p;
    p = q;
  }
  return true;
}

std::size_t ScratchArena::transient_bytes() const noexcept {
  return (used_pages_ - resident_pages_) * kPage;
}

bool ScratchArena::MapTransient(std::string* error) {
  if (transient_mapped_)
    return true;
  for (std::size_t p = 0; p < used_pages_;) {
    if (resident_[p]) {
      ++p;
      continue;
    }
    std::size_t q = p;
    while (q < used_pages_ && !resident_[q])
      ++q;
    Run run;
    if (!MapRun(p, q - p, &run, error)) {
      ReleaseTransient();
      return false;
    }
    transient_runs_.push_back(run);
    p = q;
  }
  transient_mapped_ = true;
  if (!transient_runs_.empty() && !RemapBarrier::Clean(released_at_) &&
      !RemapBarrier::Settle()) {
    ReleaseTransient();
    SetError(error, "scratch pages not settled: the remap barrier failed");
    return false;
  }
  return true;
}

void ScratchArena::ReleaseTransient() noexcept {
  for (const Run& run : transient_runs_)
    UnmapRun(run);
  if (!transient_runs_.empty())
    released_at_ = RemapBarrier::Stamp();
  transient_runs_.clear();
  transient_mapped_ = false;
}

}  // namespace gufo::mem
