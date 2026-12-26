#ifndef GUFO_MODELS_HY4_FLASH_HY4_FLAGS_HPP_
#define GUFO_MODELS_HY4_FLASH_HY4_FLAGS_HPP_

// Pure C++20 /tmp toggle helpers shared by the Hy4-Flash CPU and ROCm builds.
// No HIP/ROCm includes: CPU tests and Windows/macOS builds parse this cleanly.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace gufo::models::hy4_flash {

namespace detail {

inline bool EnvTruthy(const char* name) noexcept {
  const char* value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

inline std::int64_t ParseTmpToggleTtlMs() noexcept {
  const char* raw = std::getenv("HY4_TMP_TOGGLE_TTL_MS");
  if (raw == nullptr || raw[0] == '\0') return 500;
  char* end = nullptr;
  const long long parsed = std::strtoll(raw, &end, 10);
  if (end == raw || end == nullptr || *end != '\0') return 500;
  if (parsed < 0) return 0;
  return static_cast<std::int64_t>(parsed);
}

inline bool RawFileExists(const char* path) noexcept {
  if (path == nullptr || path[0] == '\0') return false;
#if defined(_WIN32)
  return ::_access(path, 0) == 0;
#else
  return ::access(path, F_OK) == 0;
#endif
}

inline bool FileExistsCached(const char* path, std::int64_t ttl_ms,
                             bool disabled) noexcept {
  if (disabled || path == nullptr || path[0] == '\0') return false;
  if (ttl_ms <= 0) return RawFileExists(path);
  const std::size_t length = std::strlen(path);
  if (length >= 128) return RawFileExists(path);

  struct Entry {
    char key[128];
    std::uint64_t hash;
    std::chrono::steady_clock::time_point checked_at;
    bool exists;
    bool used;
  };
  constexpr std::size_t kSlots = 128;
  static thread_local Entry cache[kSlots] = {};

  std::uint64_t hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < length; ++i) {
    hash ^= static_cast<unsigned char>(path[i]);
    hash *= 1099511628211ULL;
  }
  const auto now = std::chrono::steady_clock::now();
  const std::size_t start = static_cast<std::size_t>(hash) & (kSlots - 1);
  for (std::size_t probe = 0; probe < kSlots; ++probe) {
    Entry& entry = cache[(start + probe) & (kSlots - 1)];
    if (!entry.used) {
      const bool exists = RawFileExists(path);
      entry.hash = hash;
      std::memcpy(entry.key, path, length + 1);
      entry.checked_at = now;
      entry.exists = exists;
      entry.used = true;
      return exists;
    }
    if (entry.hash == hash && std::strncmp(entry.key, path, 128) == 0) {
      if (now - entry.checked_at < std::chrono::milliseconds(ttl_ms)) {
        return entry.exists;
      }
      const bool exists = RawFileExists(path);
      entry.checked_at = now;
      entry.exists = exists;
      return exists;
    }
  }
  return RawFileExists(path);
}

}  // namespace detail

inline bool Hy4TmpTogglesDisabled() noexcept {
  static const bool disabled = detail::EnvTruthy("HY4_NO_TMP_TOGGLES");
  return disabled;
}

inline std::int64_t Hy4TmpToggleTtlMs() noexcept {
  static const std::int64_t ttl = detail::ParseTmpToggleTtlMs();
  return ttl;
}

inline bool Hy4FileExists(const char* path) noexcept {
  return detail::FileExistsCached(path, Hy4TmpToggleTtlMs(),
                                  Hy4TmpTogglesDisabled());
}

inline std::uint64_t Step44ApplyStateCap(std::uint64_t host_left,
                                         std::size_t session_bytes,
                                         bool enabled) noexcept {
  if (!enabled) return host_left;
  constexpr std::uint64_t kCacheHeadroom = std::uint64_t{16} << 30;
  constexpr std::uint64_t kBasePromiseFloor = std::uint64_t{22} << 30;
  const std::uint64_t two_sessions_floor =
      (session_bytes <= std::numeric_limits<std::uint64_t>::max() / 2)
          ? static_cast<std::uint64_t>(session_bytes) * 2u
          : kBasePromiseFloor;
  const std::uint64_t min_floor =
      std::max(kBasePromiseFloor, two_sessions_floor);
  if (host_left <= min_floor) return host_left;
  return host_left > kCacheHeadroom + min_floor ? host_left - kCacheHeadroom
                                                : min_floor;
}

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_HY4_FLAGS_HPP_
