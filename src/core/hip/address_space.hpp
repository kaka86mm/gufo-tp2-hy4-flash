#ifndef GUFO_CORE_HIP_ADDRESS_SPACE_HPP_
#define GUFO_CORE_HIP_ADDRESS_SPACE_HPP_

#include <cstddef>
#include <cstdint>

namespace gufo::mem {

/// Device address ranges that pages are mapped into by hand (hipMemMap):
/// state regions, pass scratch, and the RAM cache's lendable range.
///
/// The driver may hand a range given back to the next reservation in the
/// process, and the device goes on reaching the pages last unmapped there
/// until a remap barrier (RemapBarrier).
[[nodiscard]] void* ReserveAddresses(std::size_t bytes,
                                     std::uint64_t* freed_at) noexcept;

void FreeAddresses(void* base, std::size_t bytes,
                   std::uint64_t unmapped_at) noexcept;

}  // namespace gufo::mem

#endif  // GUFO_CORE_HIP_ADDRESS_SPACE_HPP_
