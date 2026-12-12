#ifndef GUFO_MEM_REMAP_BARRIER_HPP_
#define GUFO_MEM_REMAP_BARRIER_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>

namespace gufo::mem {

/// When a remapped device address reaches its new memory.
///
/// hipMemUnmap followed by hipMemMap with another handle returns at once,
/// but the device keeps the translation it cached for an address it has
/// used: kernels, runtime copies and copy-engine copies through that address
/// go on reading and writing the OLD page, with no error. The cause is the
/// kernel driver: where the GPU sees all of its memory, as on Strix Halo
/// (gfx1151), amdgpu updates compute page tables with the CPU and, before
/// Linux 7.4-rc3, invalidates no TLB after an unmap. While another process
/// (e.g. gufo-embed) keeps the GPU busy, idle time does not drop the
/// translations either. So Settle() has the device backend flush the
/// process's translations (SetTranslationFlush(): an allocation and free of a
/// 4 MiB block through the driver, which flushes them), and fails when it
/// cannot.
class RemapBarrier {
public:
  /// The stamp for an address that lost its mapping; never 0. Take it after
  /// the unmap returns: a Settle() that began before may have flushed before
  /// the page tables changed.
  [[nodiscard]] static std::uint64_t Stamp() noexcept;
  /// Whether an address with this stamp (0: never mapped) can be mapped and
  /// used without a Settle().
  [[nodiscard]] static bool Clean(std::uint64_t stamp) noexcept;
  /// Memory was mapped at an address that is not clean: Settle() must run
  /// before the device uses the address.
  static void NoteRemap() noexcept;
  /// Whether a NoteRemap() still waits for its Settle().
  [[nodiscard]] static bool Pending() noexcept;
  /// Waits for the device's work and flushes the process's translations
  /// where the backend installed a flush, or else keeps the device idle for
  /// kIdleMicros: every address stamped before the call is clean after it, and
  /// every NoteRemap() before it is answered. False, with neither, when the
  /// flush failed kFlushAttempts times.
  [[nodiscard]] static bool Settle() noexcept;
  /// Before a batch of unmaps on the thread that will Settle(): holds other
  /// threads' device work back from now on, after a short wait for what
  /// they have in flight.
  static void Hold() noexcept;
  static void Release() noexcept;
  /// Ends every Hold() of this thread, as Settle() does.
  static void ReleaseAll() noexcept;
  /// Around device work a thread submits and waits for on its own.
  static void Enter() noexcept;
  static void Leave() noexcept;

  struct Counts {
    std::uint64_t settles{0};
    std::uint64_t unquiet{0};
    std::uint64_t micros{0};
    std::uint64_t unflushed{0};
  };
  [[nodiscard]] static Counts Stats() noexcept;

  static void SetDeviceDrain(void (*drain)() noexcept) noexcept;
  static void SetTranslationFlush(bool (*flush)() noexcept) noexcept;

  static constexpr int kIdleMicros = 400;
  static constexpr std::chrono::milliseconds kHoldLimit{25};
  static constexpr std::size_t kHolders = 64;
  static constexpr int kFlushAttempts = 3;
};

/// Enter()/Leave() for a scope.
class DeviceWorkScope {
public:
  DeviceWorkScope() noexcept { RemapBarrier::Enter(); }
  ~DeviceWorkScope() { RemapBarrier::Leave(); }
  DeviceWorkScope(const DeviceWorkScope&) = delete;
  DeviceWorkScope& operator=(const DeviceWorkScope&) = delete;
};

}  // namespace gufo::mem

#endif  // GUFO_MEM_REMAP_BARRIER_HPP_
