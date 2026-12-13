#ifndef GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
#define GUFO_CORE_HIP_MANAGED_ALLOC_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/state_memory.hpp"

namespace gufo::hip {

/// True when `device` is a discrete GPU (its own VRAM) rather than an APU
/// whose memory is the host's. Defaults to the APU answer (integrated) when
/// the attribute is unavailable, so gfx1151 behavior never changes.
[[nodiscard]] inline bool IsDiscreteDevice(int device) {
  int integrated = 1;
  if (hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated,
                            device) != hipSuccess) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
    integrated = 1;
  }
  return integrated == 0;
}

/// Managed memory is fine-grain by default, so the GPU keeps it coherent
/// with the CPU during a kernel. Weights and state are filled with hipMemcpy
/// or by kernels, so coarse-grain is enough and lets the GPU cache the pages
/// the way hipMalloc memory is cached.
///
/// The advice is per-device: hipMemAdvise's last argument is the owning
/// device, and on a multi-GPU host device 0 is not necessarily the device the
/// allocation lives on. A discrete GPU also has to be told it may access the
/// range, since no CPU/GPU page sharing is implied there.
[[nodiscard]] inline hipError_t AllocateManaged(void** pointer,
                                                std::size_t bytes) {
  const hipError_t status =
      hipMallocManaged(pointer, bytes, hipMemAttachGlobal);
  if (status != hipSuccess || pointer == nullptr || *pointer == nullptr ||
      bytes == 0) {
    return status;
  }
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
    device = 0;
  }
  if (hipMemAdvise(*pointer, bytes, hipMemAdviseSetCoarseGrain, device) !=
      hipSuccess) {
    // The error is sticky; clear it so later calls do not see it.
    (void)hipGetLastError();
  }
  if (IsDiscreteDevice(device) &&
      hipMemAdvise(*pointer, bytes, hipMemAdviseSetAccessedBy, device) !=
          hipSuccess) {
    // Not every runtime accepts the hint for a discrete device; the
    // allocation is still valid, so clear the sticky error and carry on.
    (void)hipGetLastError();
  }
  return hipSuccess;
}

[[nodiscard]] inline hipError_t AllocateDeviceOrManaged(void** pointer,
                                                        std::size_t bytes) {
  hipError_t status = hipMalloc(pointer, bytes);
  if (status == hipErrorOutOfMemory) {
    // Clear the error as it remains sticky
    (void)hipGetLastError();
    status = AllocateManaged(pointer, bytes);
  }
  return status;
}

/// Session state and scratch. On a gfx1151 APU the device heap is a cap below
/// physical unified memory (ttm.pages_limit, half of RAM by default) while
/// managed allocations draw on the whole system pool. Both are the same DRAM,
/// so kernels see identical memory either way.
///
/// A discrete GPU (gfx1201 / Radeon AI PRO R9700) is the opposite trade: its
/// 32 GB of GDDR6 run at ~640 GB/s over the local memory controller, while a
/// managed allocation migrates pages across PCIe 5.0 at roughly a tenth of
/// that. So on a discrete device hipMalloc is always tried first and managed
/// memory is only the out-of-memory fallback.
[[nodiscard]] inline hipError_t AllocateDevice(void** pointer,
                                               std::size_t bytes) {
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess) {
    (void)hipGetLastError();
    device = 0;
  }
  if (IsDiscreteDevice(device)) {
    return AllocateDeviceOrManaged(pointer, bytes);
  }
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess ||
      !HeapFitsAboveReserve(free_bytes, bytes)) {
    return AllocateManaged(pointer, bytes);
  }
  return AllocateDeviceOrManaged(pointer, bytes);
}

/// Typed-pointer overloads; hipMalloc itself accepts T**, so match it.
template<typename T>
[[nodiscard]] inline hipError_t AllocateDevice(T** pointer, std::size_t bytes) {
  return AllocateDevice(reinterpret_cast<void**>(pointer), bytes);
}

/// Allocates the weights of one model load with a placement decided once,
/// from the bytes about to be uploaded and the heap free at construction.
class WeightAllocator {
public:
  explicit WeightAllocator(std::uint64_t total_weight_bytes)
      : placement_(Decide(total_weight_bytes)) {}

  [[nodiscard]] Placement placement() const noexcept { return placement_; }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t bytes) const {
    if (placement_ == Placement::kMalloc)
      return AllocateDeviceOrManaged(pointer, bytes);
    return AllocateManaged(pointer, bytes);
  }

  template<typename T>
  [[nodiscard]] hipError_t Allocate(T** pointer, std::size_t bytes) const {
    return Allocate(reinterpret_cast<void**>(pointer), bytes);
  }

private:
  static Placement Decide(std::uint64_t total_weight_bytes) {
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
      (void)hipGetLastError();
      device = 0;
    }
    if (IsDiscreteDevice(device)) {
      // Dedicated VRAM is the fast path and the APU's unified-memory trade
      // does not apply: take GDDR6 and spill per allocation on OOM.
      return Placement::kMalloc;
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess)
      return Placement::kManaged;
    return ChooseWeightPlacement(free_bytes, total_weight_bytes);
  }

  Placement placement_;
};

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_CORE_HIP_MANAGED_ALLOC_HPP_
