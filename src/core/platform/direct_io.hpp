#ifndef GUFO_CORE_PLATFORM_DIRECT_IO_HPP_
#define GUFO_CORE_PLATFORM_DIRECT_IO_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <system_error>

#include "src/core/platform/fs.hpp"

namespace gufo::platform {

inline constexpr std::size_t kDirectIoAlign = 4096;

[[nodiscard]] inline bool IsDirectAligned(const void* ptr) noexcept {
  return (reinterpret_cast<std::uintptr_t>(ptr) & (kDirectIoAlign - 1)) == 0;
}

[[nodiscard]] constexpr std::size_t AlignUpDirect(std::size_t bytes) noexcept {
  return (bytes + (kDirectIoAlign - 1)) & ~(kDirectIoAlign - 1);
}

[[nodiscard]] constexpr std::size_t AlignDownDirect(std::size_t bytes) noexcept {
  return bytes & ~(kDirectIoAlign - 1);
}

/// Live Step 35 escape hatch: true unless `HY4_NO_STEP35` or
/// `HY4_NO_STEP35_DIRECT_IO` is non-empty and not `"0"`, or `/tmp/hy4-no-step35`
/// or `/tmp/hy4-no-step35-direct-io` exists.
[[nodiscard]] bool Step35DirectIoEnabled() noexcept;

/// Single-lane Linux `io_uring` direct I/O executor with optional
/// `IORING_REGISTER_BUFFERS` fixed-buffer registration over `[registered_base,
/// registered_base + registered_bytes)` (sliced into `<= 8 MiB` iovecs).
///
/// Not concurrently usable without external synchronization; give each parallel
/// staging lane its own lightweight ring so concurrent readers/writers achieve
/// full NVMe queue depth without lock contention or duplicate page pinning.
///
/// Transparently falls back to `IORING_OP_READ`/`IORING_OP_WRITE` when buffers
/// are unregistered, and to `platform::ReadAt`/`platform::WriteAt` when
/// `io_uring` is unavailable or on non-Linux hosts.
class DirectIoRing {
public:
  DirectIoRing() = default;
  DirectIoRing(void* registered_base, std::size_t registered_bytes,
               std::uint32_t entries = 4) noexcept;
  ~DirectIoRing();
  DirectIoRing(DirectIoRing&& other) noexcept;
  DirectIoRing& operator=(DirectIoRing&& other) noexcept;
  DirectIoRing(const DirectIoRing&) = delete;
  DirectIoRing& operator=(const DirectIoRing&) = delete;

  [[nodiscard]] bool UsingUring() const noexcept;
  [[nodiscard]] bool BuffersRegistered() const noexcept;

  /// Reads up to `io_bytes` starting at `file_offset` into `dst`, retrying on
  /// `EINTR` and continuing across partial reads until `io_bytes` are filled or
  /// EOF is reached. Returns total bytes read; `ec` is clear on complete read
  /// or clean EOF (including an `O_DIRECT` short read at EOF) and set on error.
  [[nodiscard]] std::size_t ReadFull(PlatformFile file,
                                     std::uint64_t file_offset, void* dst,
                                     std::size_t io_bytes,
                                     std::error_code& ec) noexcept;

  /// Writes all `io_bytes` starting at `file_offset` from `src`, retrying on
  /// `EINTR` and continuing across partial writes. Returns true iff all
  /// `io_bytes` were written (`ec` clear on success, set on failure).
  [[nodiscard]] bool WriteFull(PlatformFile file, std::uint64_t file_offset,
                               const void* src, std::size_t io_bytes,
                               std::error_code& ec) noexcept;

private:
  struct State;
  State* state_{nullptr};
};

/// Owns a `kDirectIoAlign`-aligned zeroed host buffer (`posix_memalign` on
/// POSIX, `_aligned_malloc` on Windows) for standalone direct-I/O staging.
class AlignedDirectBuffer {
public:
  AlignedDirectBuffer() = default;
  explicit AlignedDirectBuffer(std::size_t bytes);
  ~AlignedDirectBuffer();
  AlignedDirectBuffer(AlignedDirectBuffer&& other) noexcept;
  AlignedDirectBuffer& operator=(AlignedDirectBuffer&& other) noexcept;
  AlignedDirectBuffer(const AlignedDirectBuffer&) = delete;
  AlignedDirectBuffer& operator=(const AlignedDirectBuffer&) = delete;

  [[nodiscard]] std::byte* data() noexcept { return data_; }
  [[nodiscard]] const std::byte* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::span<std::byte> bytes() noexcept { return {data_, size_}; }

private:
  std::byte* data_{nullptr};
  std::size_t size_{0};
};

}  // namespace gufo::platform

#endif  // GUFO_CORE_PLATFORM_DIRECT_IO_HPP_
