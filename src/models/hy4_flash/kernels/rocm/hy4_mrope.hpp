#ifndef GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_MROPE_HPP_
#define GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_MROPE_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

namespace gufo::models::hy4_flash::rocm {

/// Maps physical token index and rotary pair index to M-RoPE position using
/// interleaved [12, 10, 10] sections (period-3 across pairs 0..29, T for 30+).
__device__ __forceinline__ std::int32_t Hy4RopePos(
    Hy4DeviceRope rope, std::uint32_t physical, std::uint32_t pair) {
  if (rope.image_count == 0 || rope.images == nullptr) {
    return static_cast<std::int32_t>(physical);
  }
  if (physical >= rope.prefix_len) {
    return static_cast<std::int32_t>(static_cast<std::int64_t>(physical) +
                                     rope.delta);
  }
  const std::uint32_t axis =
      (pair < 30U && (pair % 3U) == 1U)
          ? 1U
          : ((pair < 30U && (pair % 3U) == 2U) ? 2U : 0U);
  std::int64_t delta = 0;
  for (std::uint32_t i = 0; i < rope.image_count; ++i) {
    const Hy4DeviceImageGrid img = rope.images[i];
    if (physical < img.offset) break;
    const std::uint64_t count =
        static_cast<std::uint64_t>(img.height) * img.width;
    const std::uint32_t rel = physical - img.offset;
    if (static_cast<std::uint64_t>(rel) < count) {
      const std::int32_t start = static_cast<std::int32_t>(
          static_cast<std::int64_t>(img.offset) + delta);
      if (axis == 0U) return start;
      if (axis == 1U) return start + static_cast<std::int32_t>(rel / img.width);
      return start + static_cast<std::int32_t>(rel % img.width);
    }
    const std::uint32_t span = img.height > img.width ? img.height : img.width;
    delta += static_cast<std::int64_t>(span) - static_cast<std::int64_t>(count);
  }
  return static_cast<std::int32_t>(static_cast<std::int64_t>(physical) + delta);
}

}  // namespace gufo::models::hy4_flash::rocm

#endif  // GUFO_MODELS_HY4_FLASH_KERNELS_ROCM_HY4_MROPE_HPP_
