#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_VERBS_STEP41_DETAIL_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_VERBS_STEP41_DETAIL_HPP_

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace gufo::models::qwen38_flash_next::rocm::step41 {

namespace detail {

constexpr bool IsAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline std::string_view TrimAscii(std::string_view text) noexcept {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end && IsAsciiSpace(text[begin])) {
    ++begin;
  }
  while (end > begin && IsAsciiSpace(text[end - 1])) {
    --end;
  }
  return text.substr(begin, end - begin);
}

inline bool ParseNonNegativeInt(std::string_view token, int* value) {
  if (token.empty()) {
    return false;
  }
  for (const char c : token) {
    if (c < '0' || c > '9') {
      return false;
    }
  }
  int parsed = 0;
  const auto result = std::from_chars(
      token.data(), token.data() + token.size(), parsed);
  if (result.ec != std::errc{} ||
      result.ptr != token.data() + token.size() || parsed < 0) {
    return false;
  }
  *value = parsed;
  return true;
}

inline std::string ReadFirstLine(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return {};
  }
  std::string line;
  if (!std::getline(file, line)) {
    return {};
  }
  return line;
}

inline bool IsDirectoryNoThrow(const std::filesystem::path& path) {
  std::error_code ec;
  const bool directory = std::filesystem::is_directory(path, ec);
  return directory && !ec;
}

}  // namespace detail

/// Parses a Linux kernel CPU list (`"0,13-15,24-25\n"`) into sorted, unique
/// CPU numbers. Returns an empty vector for malformed or empty input.
inline std::vector<int> ParseLinuxCpuList(std::string_view text) {
  const std::string_view trimmed = detail::TrimAscii(text);
  if (trimmed.empty()) {
    return {};
  }
  std::vector<int> cpus;
  std::size_t start = 0;
  for (;;) {
    const std::size_t comma = trimmed.find(',', start);
    const std::size_t end =
        comma == std::string_view::npos ? trimmed.size() : comma;
    const std::string_view token =
        detail::TrimAscii(trimmed.substr(start, end - start));
    if (token.empty()) {
      return {};
    }
    const std::size_t dash = token.find('-');
    if (dash == std::string_view::npos) {
      int cpu = 0;
      if (!detail::ParseNonNegativeInt(token, &cpu)) {
        return {};
      }
      cpus.push_back(cpu);
    } else {
      const std::string_view lo_text =
          detail::TrimAscii(token.substr(0, dash));
      const std::string_view hi_text =
          detail::TrimAscii(token.substr(dash + 1));
      if (lo_text.find('-') != std::string_view::npos ||
          hi_text.find('-') != std::string_view::npos) {
        return {};
      }
      int lo = 0;
      int hi = 0;
      if (!detail::ParseNonNegativeInt(lo_text, &lo) ||
          !detail::ParseNonNegativeInt(hi_text, &hi) || lo > hi ||
          static_cast<long long>(hi) - static_cast<long long>(lo) > 4096) {
        return {};
      }
      for (long long cpu = lo; cpu <= hi; ++cpu) {
        cpus.push_back(static_cast<int>(cpu));
      }
    }
    if (comma == std::string_view::npos) {
      break;
    }
    start = comma + 1;
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

/// Collects the CPUs targeted by the MSI IRQ affinity masks below
/// `<sysfs_root>/class/infiniband/<ib_dev_name>` (reading procfs
/// `<procfs_root>/irq/<irq>/effective_affinity_list` first to match real Linux
/// sysfs where `msi_irqs/<irq>` entries are regular files, with sysfs fallbacks
/// for synthetic trees), expanding each collected CPU to its SMT siblings. Wide
/// all-core masks are ignored so an unbound IRQ does not exclude the whole
/// machine.
inline std::vector<int> CollectInterruptCpusFromSysfs(
    const std::filesystem::path& sysfs_root, std::string_view ib_dev_name,
    const std::filesystem::path& procfs_root = "/proc") {
  if (ib_dev_name.empty()) {
    return {};
  }
  std::error_code ec;
  const std::string device_name(ib_dev_name);
  const std::filesystem::path ib_root =
      sysfs_root / "class" / "infiniband" / device_name;
  if (!detail::IsDirectoryNoThrow(ib_root)) {
    return {};
  }
  const std::filesystem::path start = ib_root / "device";
  if (!std::filesystem::exists(start, ec) || ec) {
    return {};
  }
  std::filesystem::path resolved = std::filesystem::canonical(start, ec);
  if (ec) {
    ec.clear();
    resolved = std::filesystem::weakly_canonical(start, ec);
  }
  if (ec || resolved.empty()) {
    return {};
  }
  ec.clear();
  std::filesystem::path devices_root =
      std::filesystem::canonical(sysfs_root / "devices", ec);
  if (ec) {
    ec.clear();
    devices_root =
        std::filesystem::weakly_canonical(sysfs_root / "devices", ec);
  }
  if (ec) {
    devices_root.clear();
  }

  std::filesystem::path cur = resolved;
  while (cur != cur.parent_path() && cur != devices_root &&
         !detail::IsDirectoryNoThrow(cur / "msi_irqs")) {
    cur = cur.parent_path();
  }
  if (!detail::IsDirectoryNoThrow(cur / "msi_irqs")) {
    return {};
  }

  std::vector<int> cpus;
  std::filesystem::directory_iterator it(cur / "msi_irqs", ec);
  const std::filesystem::directory_iterator end;
  if (ec) {
    return {};
  }
  for (; !ec && it != end; it.increment(ec)) {
    const std::filesystem::path irq_dir = it->path();
    const std::string irq_name = irq_dir.filename().string();
    if (irq_name.empty() || irq_name[0] == '.') {
      continue;
    }
    const std::filesystem::path proc_irq = procfs_root / "irq" / irq_name;
    auto list = ParseLinuxCpuList(
        detail::ReadFirstLine(proc_irq / "effective_affinity_list"));
    if (list.empty()) {
      list = ParseLinuxCpuList(
          detail::ReadFirstLine(irq_dir / "effective_affinity_list"));
    }
    if (list.empty()) {
      list = ParseLinuxCpuList(
          detail::ReadFirstLine(proc_irq / "smp_affinity_list"));
    }
    if (list.empty()) {
      list = ParseLinuxCpuList(
          detail::ReadFirstLine(irq_dir / "smp_affinity_list"));
    }
    if (!list.empty() && list.size() <= 2) {
      cpus.insert(cpus.end(), list.begin(), list.end());
    }
  }

  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  std::vector<int> expanded = cpus;
  for (const int cpu : cpus) {
    const std::filesystem::path siblings_path =
        sysfs_root / "devices" / "system" / "cpu" /
        ("cpu" + std::to_string(cpu)) / "topology" /
        "thread_siblings_list";
    const auto siblings =
        ParseLinuxCpuList(detail::ReadFirstLine(siblings_path));
    if (siblings.size() <= 4) {
      expanded.insert(expanded.end(), siblings.begin(), siblings.end());
    }
  }
  std::sort(expanded.begin(), expanded.end());
  expanded.erase(std::unique(expanded.begin(), expanded.end()),
                 expanded.end());
  return expanded;
}

/// Returns the sorted, unique CPUs in `current_allowed` that are not in
/// `excluded`. If fewer than two CPUs remain, `current_allowed` is returned
/// unchanged so small VMs and containers are never starved.
inline std::vector<int> ComputeRemainingCpus(
    const std::vector<int>& current_allowed,
    const std::vector<int>& excluded) {
  std::vector<int> allowed = current_allowed;
  std::sort(allowed.begin(), allowed.end());
  allowed.erase(std::unique(allowed.begin(), allowed.end()), allowed.end());
  std::vector<int> blocked = excluded;
  std::sort(blocked.begin(), blocked.end());
  blocked.erase(std::unique(blocked.begin(), blocked.end()), blocked.end());
  std::vector<int> remaining;
  std::set_difference(allowed.begin(), allowed.end(), blocked.begin(),
                      blocked.end(), std::back_inserter(remaining));
  if (remaining.size() < 2) {
    return allowed;
  }
  return remaining;
}

/// Monotonic padded exchange lengths for the USB4 RDMA SEND_WITH_IMM receive
/// credit path. Lengths within one scope never shrink while below the
/// monotonic limit, keeping the peer's receive credit accounting stable.
struct ScopeLengths {
  static constexpr std::size_t kSmallFloor = 32U * 1024U;
  static constexpr std::size_t kMonotonicLimit = 1024U * 1024U;

  std::array<std::size_t, 256> max_by_scope{};

  void Reset() noexcept { max_by_scope.fill(0); }

  std::size_t PaddedBytes(std::uint8_t scope_id, std::size_t payload_bytes,
                          std::size_t window_cap) noexcept {
    if (window_cap == 0) {
      return 0;
    }
    const std::size_t aligned =
        (std::max<std::size_t>(payload_bytes, 1U) + 63U) & ~std::size_t{63U};
    const std::size_t n = (payload_bytes <= kSmallFloor)
                              ? std::min(kSmallFloor, window_cap)
                              : std::min(aligned, window_cap);
    if (n <= kMonotonicLimit) {
      max_by_scope[scope_id] =
          std::min(window_cap, std::max(max_by_scope[scope_id], n));
      return max_by_scope[scope_id];
    }
    return std::min(window_cap, payload_bytes);
  }
};

/// Step 43 Track 43D: pure host equivalents of the `hy4_stage_partial_kernel`
/// block checksum wire format (one 32-bit wrapping sum of every 8 KiB block's
/// full float quartets, exclusive-or'ed with a mask derived from the exchange
/// value and block index). Tail floats (`float_count % 4`) are not summed,
/// matching the device stage kernel.
constexpr std::size_t kStageSumBlockBytes = 8192U;

inline std::uint32_t StageSumMask(std::uint64_t value,
                                  std::uint32_t block) noexcept {
  std::uint64_t x = value * 0x9E3779B97F4A7C15ULL + block;
  x ^= x >> 29;
  x *= 0xBF58476D1CE4E5B9ULL;
  return static_cast<std::uint32_t>(x ^ (x >> 32));
}

inline std::uint32_t StageBlockQuartetSum(const float* data,
                                          std::size_t float_count,
                                          std::uint32_t block) noexcept {
  const std::size_t full_floats = (float_count / 4U) * 4U;
  const std::size_t floats_per_block = kStageSumBlockBytes / sizeof(float);
  const std::size_t first = static_cast<std::size_t>(block) * floats_per_block;
  const std::size_t end =
      std::min(full_floats, first + floats_per_block);
  std::uint32_t sum = 0;
  for (std::size_t i = first; i < end; ++i) {
    std::uint32_t word = 0;
    std::memcpy(&word, &data[i], sizeof(word));
    sum += word;
  }
  return sum;
}

inline std::size_t WriteHostStageSums(const float* data,
                                      std::size_t float_count,
                                      std::uint64_t value, std::uint32_t* sums,
                                      bool full_trailer,
                                      std::size_t max_trailer_words) noexcept {
  const std::size_t bytes = float_count * sizeof(float);
  const std::size_t n_blocks =
      (bytes + kStageSumBlockBytes - 1U) / kStageSumBlockBytes;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    sums[b] = StageBlockQuartetSum(data, float_count,
                                   static_cast<std::uint32_t>(b)) ^
              StageSumMask(value, static_cast<std::uint32_t>(b));
  }
  if (full_trailer) {
    for (std::size_t b = n_blocks; b < max_trailer_words; ++b) {
      sums[b] = StageSumMask(value, static_cast<std::uint32_t>(b));
    }
  }
  return n_blocks;
}

inline bool VerifyHostStageSums(const float* data, std::size_t float_count,
                                std::uint64_t value,
                                const std::uint32_t* sums) noexcept {
  const std::size_t bytes = float_count * sizeof(float);
  const std::size_t n_blocks =
      (bytes + kStageSumBlockBytes - 1U) / kStageSumBlockBytes;
  for (std::size_t b = 0; b < n_blocks; ++b) {
    if ((StageBlockQuartetSum(data, float_count,
                              static_cast<std::uint32_t>(b)) ^
         StageSumMask(value, static_cast<std::uint32_t>(b))) != sums[b]) {
      return false;
    }
  }
  return true;
}

}  // namespace gufo::models::qwen38_flash_next::rocm::step41

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_VERBS_STEP41_DETAIL_HPP_
