#include "src/cli/serve/tp_peer_store.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#if defined(__linux__)
#include <fcntl.h>
#endif

#include "src/cache/disk.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/core/platform/fs.hpp"

namespace gufo::server {
namespace {

constexpr std::uint32_t kFileMagic = 0x31535054U;  // "TPS1"
constexpr std::uint32_t kFileVersion = 1;
constexpr std::string_view kFileSuffix = ".tps";
constexpr std::string_view kIndexName = "files.idx";
constexpr std::string_view kMetaName = "entries.meta";
constexpr std::uint32_t kMetaMagic = 0x4d535054U;  // "TPSM"
constexpr std::uint32_t kMetaVersion = 1;
/// Index records are op, private flag, file id, key count, keys, checksum.
constexpr std::size_t kMaxIndexKeys = std::size_t{1} << 24;

struct MetaHeader {
  std::uint32_t magic{kMetaMagic};
  std::uint32_t version{kMetaVersion};
  std::uint64_t count{0};
};
static_assert(sizeof(MetaHeader) == 16);

struct MetaRecord {
  std::uint64_t key{0};
  std::uint32_t component{0};
  std::uint32_t is_private{0};
  std::uint64_t rows{0};
  std::uint64_t bytes{0};
  std::int64_t modified_ns{0};
};
static_assert(sizeof(MetaRecord) == 40);

[[nodiscard]] bool Step14CacheEnabled() noexcept {
  if (const char* v = std::getenv("HY4_NO_STEP14")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP14_CACHE")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step14", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step14-cache", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

[[nodiscard]] bool Step17PeerEnabled() noexcept {
  if (const char* v = std::getenv("HY4_NO_STEP17")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (const char* v = std::getenv("HY4_NO_STEP17_PEER")) {
    if (v[0] != '\0' && v[0] != '0') return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step17", "r")) {
    std::fclose(f);
    return false;
  }
  if (std::FILE* f = std::fopen("/tmp/hy4-no-step17-peer", "r")) {
    std::fclose(f);
    return false;
  }
  return true;
}

[[nodiscard]] std::int64_t SteadyNs() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

constexpr std::size_t kIndexFlushBatch = 64;
constexpr std::int64_t kLoadQuietNs = 100'000'000LL;  // 100 ms

[[nodiscard]] bool WriteAll(platform::PlatformFile fd, const void* data,
                            std::size_t bytes) noexcept {
  const auto* p = static_cast<const std::byte*>(data);
  std::size_t done = 0;
  while (done < bytes) {
    std::error_code ec;
    const std::size_t n = platform::Write(fd, p + done, bytes - done, ec);
    if (n == 0) {
      if (ec == std::errc::interrupted) continue;
      return false;
    }
    done += n;
  }
  return true;
}

[[nodiscard]] bool ReadAll(platform::PlatformFile fd, void* data,
                           std::size_t bytes) noexcept {
  auto* p = static_cast<std::byte*>(data);
  std::size_t done = 0;
  while (done < bytes) {
    std::error_code ec;
    const std::size_t n = platform::Read(fd, p + done, bytes - done, ec);
    if (n == 0) {
      if (ec == std::errc::interrupted) continue;
      return false;
    }
    done += n;
  }
  return true;
}

[[nodiscard]] std::optional<std::uint64_t> ParseHex16(
    std::string_view text) noexcept {
  if (text.size() != 16) return std::nullopt;
  std::uint64_t value = 0;
  for (const char ch : text) {
    std::uint64_t nibble = 0;
    if (ch >= '0' && ch <= '9') {
      nibble = static_cast<std::uint64_t>(ch - '0');
    } else if (ch >= 'a' && ch <= 'f') {
      nibble = static_cast<std::uint64_t>(10 + (ch - 'a'));
    } else {
      return std::nullopt;
    }
    value = (value << 4) | nibble;
  }
  return value;
}

/// The fixed header in front of every disk entry's bytes.
struct FileHeader {
  std::uint32_t magic{kFileMagic};
  std::uint32_t version{kFileVersion};
  std::uint64_t key{0};
  std::uint32_t component{0};
  std::uint32_t is_private{0};
  std::uint64_t rows{0};
  std::uint64_t bytes{0};
  std::uint64_t checksum{0};
  std::array<std::uint8_t, 16> reserved{};
};
static_assert(sizeof(FileHeader) == 64);
static_assert(TpPeerStore::kDiskHeaderBytes == sizeof(FileHeader));

[[nodiscard]] std::string Hex(std::uint64_t value) {
  std::array<char, 17> text{};
  std::snprintf(text.data(), text.size(), "%016llx",
                static_cast<unsigned long long>(value));
  return text.data();
}

[[nodiscard]] std::uint64_t Checksum(std::span<const std::byte> bytes) {
  return cache::DiskChecksum(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()));
}

[[nodiscard]] std::vector<std::byte> IndexRecord(
    char op, const TpDiskFile& file, std::span<const std::uint64_t> keys) {
  std::vector<std::byte> record;
  const auto append = [&](const void* data, std::size_t size) {
    const auto* bytes = static_cast<const std::byte*>(data);
    record.insert(record.end(), bytes, bytes + size);
  };
  const auto flag = static_cast<std::uint8_t>(file.first ? 1 : 0);
  const auto count = static_cast<std::uint32_t>(keys.size());
  append(&op, 1);
  append(&flag, 1);
  append(file.second.data(), file.second.size());
  append(&count, sizeof(count));
  append(keys.data(), keys.size_bytes());
  const auto checksum = Checksum(record);
  append(&checksum, sizeof(checksum));
  return record;
}

}  // namespace

TpPeerStore::TpPeerStore(Allocate allocate, TpPeerStoreOptions options)
    : allocate_(std::move(allocate)), options_(std::move(options)) {
  if (!allocate_) {
    throw std::invalid_argument("TP peer store needs an allocator");
  }
  if (!options_.disk_directory.empty()) {
    options_.disk_directory /= "tp2-peer";
    Recover();
    writer_ = std::thread([this] { Writer(); });
  }
}

TpPeerStore::~TpPeerStore() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  written_.notify_all();
  if (writer_.joinable()) {
    writer_.join();
  }
  if (!options_.disk_directory.empty()) {
    const std::lock_guard<std::mutex> lock(mutex_);
    FlushIndexLocked();
    if (Step14CacheEnabled()) {
      SaveMetaLocked();
    }
  }
  if (index_ != nullptr) {
    std::fclose(index_);
  }
}

std::filesystem::path TpPeerStore::PathOf(std::uint64_t key) const {
  return options_.disk_directory / (Hex(key) + std::string(kFileSuffix));
}

void TpPeerStore::Stash(std::uint64_t key, const cache::PayloadRequest& request,
                        std::size_t rows, const Fill& fill) {
  if (key == 0 || rows == 0 || request.bytes == 0 ||
      request.bytes % rows != 0) {
    throw std::invalid_argument("TP stash request is invalid");
  }
  for (;;) {
    cache::ComponentCaptureBuffer buffer;
    try {
      buffer = allocate_(request);
    } catch (const cache::ResourceExhausted&) {
      if (!MakeRoom()) {
        throw;
      }
      continue;
    } catch (const std::bad_alloc&) {
      if (!MakeRoom()) {
        throw;
      }
      continue;
    }
    if (buffer.bytes.size() < request.bytes || !buffer.finish) {
      throw std::logic_error("TP stash backing is smaller than its request");
    }
    const auto bytes = buffer.bytes.first(request.bytes);
    fill(bytes);
    auto ram = std::make_shared<Ram>(Ram{buffer.finish(), bytes});
    std::vector<std::string> to_unlink;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      if (entries_.contains(key)) {
        throw std::logic_error("TP stash key " + Hex(key) + " is already held");
      }
      Entry entry{.component = request.component.value,
                  .is_private = request.category ==
                                cache::ResourceCategory::kPrivateState,
                  .rows = rows,
                  .bytes = request.bytes,
                  .ram = std::move(ram),
                  .used = ++tick_};
      // Notices travel on another connection and may have come first.
      if (const auto early = early_.find(key); early != early_.end()) {
        entry.released = early->second.released;
        entry.files = early->second.files;
        early_.erase(early);
      }
      ram_bytes_ += request.bytes;
      auto [inserted_it, inserted_ok] = entries_.emplace(key, std::move(entry));
      if (inserted_ok) {
        SyncRamLruLocked(key, inserted_it->second);
      }
      SettleLocked(key, to_unlink);
    }
    UnlinkFiles(to_unlink);
    return;
  }
}

void TpPeerStore::UntrackRamLocked(Entry& entry) noexcept {
  if (entry.ram_list == RamListKind::kClean) {
    ram_clean_lru_.erase(entry.ram_pos);
  } else if (entry.ram_list == RamListKind::kDirty) {
    ram_dirty_lru_.erase(entry.ram_pos);
  }
  entry.ram_list = RamListKind::kNone;
}

void TpPeerStore::SyncRamLruLocked(std::uint64_t key, Entry& entry,
                                   bool touch) noexcept {
  const RamListKind desired =
      (entry.ram == nullptr || entry.writing)
          ? RamListKind::kNone
          : (entry.on_disk ? RamListKind::kClean : RamListKind::kDirty);
  if (entry.ram_list == desired) {
    if (touch) {
      if (desired == RamListKind::kClean) {
        ram_clean_lru_.splice(ram_clean_lru_.end(), ram_clean_lru_,
                              entry.ram_pos);
      } else if (desired == RamListKind::kDirty) {
        ram_dirty_lru_.splice(ram_dirty_lru_.end(), ram_dirty_lru_,
                              entry.ram_pos);
      }
    }
    return;
  }
  UntrackRamLocked(entry);
  if (desired == RamListKind::kClean) {
    ram_clean_lru_.push_back(key);
    entry.ram_pos = std::prev(ram_clean_lru_.end());
    entry.ram_list = RamListKind::kClean;
  } else if (desired == RamListKind::kDirty) {
    ram_dirty_lru_.push_back(key);
    entry.ram_pos = std::prev(ram_dirty_lru_.end());
    entry.ram_list = RamListKind::kDirty;
  }
}

void TpPeerStore::DrainDontNeed(std::vector<std::string> names) const noexcept {
  if (names.empty() || !dir_.valid()) return;
  for (const auto& name : names) {
    if (active_loads_.load(std::memory_order_acquire) > 0) {
      break;
    }
    std::error_code ec;
    const platform::PlatformFile fd =
        platform::OpenAt(dir_, name, platform::FileMode::kRead, ec);
    if (platform::FileValid(fd)) {
      platform::Advise(fd, platform::AdviseHint::kDontNeed, 0, 0);
      platform::CloseFile(fd);
    }
  }
}

void TpPeerStore::SettleLocked(std::uint64_t key,
                               std::vector<std::string>& to_unlink) noexcept {
  const auto found = entries_.find(key);
  if (found == entries_.end()) {
    return;
  }
  auto& entry = found->second;
  if (entry.writing) {
    SyncRamLruLocked(key, entry);
    return;  // the write settles it when done
  }
  const bool disk = !options_.disk_directory.empty();
  // Rank 0 refers to the key from RAM, or (with a disk tier) from a file.
  const bool referred = !entry.released || (disk && entry.files != 0);
  if (!referred) {
    if (entry.on_disk) {
      UnlinkLocked(key, entry, to_unlink);
    }
    if (entry.ram != nullptr) {
      ram_bytes_ -= entry.bytes;
    }
    UntrackRamLocked(entry);
    entries_.erase(found);
    return;
  }
  // A file refers to it, or its RAM copy spilled under pool pressure.
  const bool wants_disk = disk && (entry.files != 0 || entry.ram == nullptr);
  if (wants_disk && !entry.on_disk) {
    if (entry.ram == nullptr) {
      UntrackRamLocked(entry);
      entries_.erase(found);  // lost: its loads will miss
      ++counters_.dropped;
      return;
    }
    entry.writing = true;
    SyncRamLruLocked(key, entry);
    writes_.push_back(key);
    wake_.notify_one();
    return;
  }
  if (!wants_disk && entry.on_disk) {
    UnlinkLocked(key, entry, to_unlink);
  }
  if (entry.released && entry.ram != nullptr && entry.on_disk) {
    ram_bytes_ -= entry.bytes;
    entry.ram.reset();
  }
  SyncRamLruLocked(key, entry);
}

void TpPeerStore::UnlinkLocked(std::uint64_t key, Entry& entry,
                               std::vector<std::string>& to_unlink) noexcept {
  disk_bytes_ -= entry.bytes;
  entry.on_disk = false;
  try {
    to_unlink.push_back(Hex(key) + std::string(kFileSuffix));
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(PathOf(key), ignored);
  }
}

void TpPeerStore::UnlinkFiles(
    std::span<const std::string> names) const noexcept {
  if (names.empty()) return;
  const bool step17 = Step17PeerEnabled();
  std::size_t done = 0;
  for (const auto& name : names) {
    std::error_code ignored;
    if (!(dir_.valid() && platform::Unlink(dir_, name, ignored))) {
      std::filesystem::remove(options_.disk_directory / name, ignored);
    }
    if (step17 && names.size() > 16 && (++done % 16 == 0) &&
        active_loads_.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
}

bool TpPeerStore::MakeRoom(std::size_t* freed_bytes) {
  if (freed_bytes != nullptr) {
    *freed_bytes = 0;
  }
  std::unique_lock<std::mutex> lock(mutex_);
  std::uint64_t victim = 0;
  bool writing = false;
  if (Step17PeerEnabled()) {
    if (!ram_clean_lru_.empty()) {
      victim = ram_clean_lru_.front();
    } else if (!ram_dirty_lru_.empty()) {
      victim = ram_dirty_lru_.front();
    } else {
      writing = (active_ > 0) || !writes_.empty();
    }
  } else {
    std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
    bool written = false;
    // Written entries' RAM copies first, then the least recently used.
    for (const auto& [key, entry] : entries_) {
      if (entry.ram == nullptr) {
        continue;
      }
      if (entry.writing) {
        writing = true;
        continue;
      }
      if (std::pair{!entry.on_disk, entry.used} < std::pair{!written, oldest}) {
        written = entry.on_disk;
        oldest = entry.used;
        victim = key;
      }
    }
  }
  if (victim == 0) {
    if (!writing || stopping_) {
      return false;
    }
    written_.wait(lock);
    return true;
  }
  auto& entry = entries_.at(victim);
  if (entry.on_disk) {
    const std::size_t bytes = entry.bytes;
    ram_bytes_ -= bytes;
    entry.ram.reset();
    SyncRamLruLocked(victim, entry);
    ++counters_.spilled;
    if (freed_bytes != nullptr) {
      *freed_bytes = bytes;
    }
    return true;
  }
  if (options_.disk_directory.empty()) {
    const std::size_t bytes = entry.bytes;
    ram_bytes_ -= bytes;
    UntrackRamLocked(entry);
    entries_.erase(victim);
    ++counters_.dropped;
    if (freed_bytes != nullptr) {
      *freed_bytes = bytes;
    }
    return true;
  }
  entry.writing = true;
  SyncRamLruLocked(victim, entry);
  ++active_;
  ++counters_.spilled;
  auto ram = entry.ram;
  const auto header = entry;
  lock.unlock();
  Write(victim, std::move(ram), header, true);
  if (freed_bytes != nullptr) {
    *freed_bytes = header.bytes;
  }
  return true;
}

void TpPeerStore::Write(std::uint64_t key, std::shared_ptr<Ram> ram,
                        Entry header, bool drop_ram) {
  std::int64_t modified_ns = 0;
  bool was_direct = false;
  const bool written =
      WriteFile(key, header, ram->bytes, &modified_ns, &was_direct);
  ram.reset();
  std::vector<std::string> to_unlink;
  bool notify_dontneed = false;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    --active_;
    const auto found = entries_.find(key);
    if (found == entries_.end()) {
      if (written) {
        to_unlink.push_back(Hex(key) + std::string(kFileSuffix));
      }
    } else {
      auto& entry = found->second;
      entry.writing = false;
      if (written) {
        entry.on_disk = true;
        entry.modified_ns = modified_ns;
        disk_bytes_ += entry.bytes;
        if (drop_ram && entry.ram != nullptr) {
          ram_bytes_ -= entry.bytes;
          entry.ram.reset();
        }
        SyncRamLruLocked(key, entry);
        SettleLocked(key, to_unlink);
        if (!was_direct && Step17PeerEnabled() && dir_.valid() &&
            pending_dontneed_.size() < 4096) {
          pending_dontneed_.emplace_back(Hex(key) + std::string(kFileSuffix),
                                         std::chrono::steady_clock::now());
          notify_dontneed = pending_dontneed_.size() >= 64;
        }
      } else if (entry.released || drop_ram) {
        // Nothing more to try: a later load of it misses.
        if (entry.ram != nullptr) {
          ram_bytes_ -= entry.bytes;
        }
        UntrackRamLocked(entry);
        entries_.erase(found);
        ++counters_.dropped;
      } else {
        SyncRamLruLocked(key, entry);
      }
    }
  }
  UnlinkFiles(to_unlink);
  if (notify_dontneed) {
    wake_.notify_one();
  }
  written_.notify_all();
}

bool TpPeerStore::WriteFile(std::uint64_t key, const Entry& entry,
                            std::span<const std::byte> bytes,
                            std::int64_t* out_modified_ns,
                            bool* out_was_direct) const {
  struct ScopedFd {
    platform::PlatformFile value{platform::kInvalidFile};
    ~ScopedFd() { Close(); }
    void Close() noexcept {
      if (platform::FileValid(value)) {
        platform::CloseFile(value);
        value = platform::kInvalidFile;
      }
    }
    void Reset(platform::PlatformFile next) noexcept {
      Close();
      value = next;
    }
  };
  if (out_was_direct != nullptr) {
    *out_was_direct = false;
  }
  FileHeader header{.key = key,
                    .component = entry.component,
                    .is_private = entry.is_private ? 1U : 0U,
                    .rows = entry.rows,
                    .bytes = entry.bytes,
                    .checksum = Checksum(bytes)};
  const std::string fname = Hex(key) + std::string(kFileSuffix);
  if (Step17PeerEnabled() && dir_.valid()) {
    const std::string tmp_name = fname + ".tmp";
    std::error_code ec;
    const bool direct_enabled = platform::Step35DirectIoEnabled();
    bool is_direct = false;
    ScopedFd fd;
    fd.value =
        direct_enabled
            ? platform::OpenAtDirect(dir_, tmp_name,
                                     platform::FileMode::kCreateNew,
                                     &is_direct, ec)
            : platform::OpenAt(dir_, tmp_name, platform::FileMode::kCreateNew,
                               ec);
    if (!platform::FileValid(fd.value) && ec == std::errc::file_exists) {
      std::error_code rm_ec;
      platform::Unlink(dir_, tmp_name, rm_ec);
      ec.clear();
      is_direct = false;
      fd.value =
          direct_enabled
              ? platform::OpenAtDirect(dir_, tmp_name,
                                       platform::FileMode::kCreateNew,
                                       &is_direct, ec)
              : platform::OpenAt(dir_, tmp_name,
                                 platform::FileMode::kCreateNew, ec);
    }
    if (!platform::FileValid(fd.value)) {
      Logger::Warn("tp", "event=tp_peer_store_write_failed key=" + Hex(key));
      return false;
    }
    bool ok = false;
    if (direct_enabled && is_direct) {
      const std::size_t raw_total = sizeof(FileHeader) + bytes.size();
      const std::size_t io_total = platform::AlignUpDirect(raw_total);
      const auto pack = [&](std::byte* dst, std::size_t size) {
        std::memcpy(dst, &header, sizeof(header));
        if (!bytes.empty()) {
          std::memcpy(dst + sizeof(FileHeader), bytes.data(), bytes.size());
        }
        if (size > raw_total) {
          std::memset(dst + raw_total, 0, size - raw_total);
        }
      };
      std::error_code write_ec;
      try {
        std::unique_lock lock(direct_write_mutex_, std::try_to_lock);
        if (lock.owns_lock() && io_total <= (16ULL << 20)) {
          if (direct_write_buf_.size() < io_total) {
            const auto grown =
                std::max<std::size_t>(4ULL << 20, std::bit_ceil(io_total));
            direct_write_ring_ = platform::DirectIoRing();
            direct_write_buf_ = platform::AlignedDirectBuffer(grown);
            if (direct_write_buf_.size() >= grown) {
              direct_write_ring_ = platform::DirectIoRing(
                  direct_write_buf_.data(), direct_write_buf_.size(), 4u);
            }
          }
          if (direct_write_buf_.size() >= io_total) {
            pack(direct_write_buf_.data(), io_total);
            ok = direct_write_ring_.WriteFull(fd.value, 0,
                                              direct_write_buf_.data(),
                                              io_total, write_ec);
          } else {
            write_ec = std::make_error_code(std::errc::not_enough_memory);
          }
        } else {
          if (lock.owns_lock()) {
            lock.unlock();
          }
          platform::AlignedDirectBuffer local_buf(io_total);
          if (local_buf.size() >= io_total) {
            pack(local_buf.data(), io_total);
            platform::DirectIoRing local_ring(local_buf.data(),
                                              local_buf.size(), 2u);
            ok = local_ring.WriteFull(fd.value, 0, local_buf.data(), io_total,
                                      write_ec);
          } else {
            write_ec = std::make_error_code(std::errc::not_enough_memory);
          }
        }
      } catch (const std::bad_alloc&) {
        ok = false;
        write_ec = std::make_error_code(std::errc::not_enough_memory);
      }
      if (ok && (raw_total % platform::kDirectIoAlign != 0)) {
        std::error_code trunc_ec;
        ok = platform::Truncate(fd.value, raw_total, trunc_ec);
      }
      if (ok && out_was_direct != nullptr) {
        *out_was_direct = true;
      }
      if (!ok) {
        bool fallback = write_ec == std::errc::invalid_argument ||
                        write_ec == std::errc::not_enough_memory;
        if (!fallback) {
          platform::FileInfo info{};
          std::error_code stat_ec;
          fallback = platform::Stat(fd.value, &info, stat_ec) && !stat_ec &&
                     info.size == 0;
        }
        if (fallback) {
          fd.Close();
          std::error_code rm_ec;
          platform::Unlink(dir_, tmp_name, rm_ec);
          ec.clear();
          fd.Reset(platform::OpenAt(dir_, tmp_name,
                                    platform::FileMode::kCreateNew, ec));
          is_direct = false;
          if (platform::FileValid(fd.value)) {
            ok = WriteAll(fd.value, &header, sizeof(header)) &&
                 (bytes.empty() ||
                  WriteAll(fd.value, bytes.data(), bytes.size()));
          }
        }
      }
    } else {
      ok = WriteAll(fd.value, &header, sizeof(header)) &&
           (bytes.empty() || WriteAll(fd.value, bytes.data(), bytes.size()));
    }
    if (ok && !is_direct) {
      // Kick off async NVMe writeback without blocking on fsync so the
      // delayed Advise(kDontNeed) in Writer() sees clean pages and evicts them.
#if defined(__linux__) && defined(SYNC_FILE_RANGE_WRITE)
      (void)::sync_file_range(fd.value, 0, 0, SYNC_FILE_RANGE_WRITE);
#endif
    }
    fd.Close();
    if (!ok) {
      std::error_code rm_ec;
      platform::Unlink(dir_, tmp_name, rm_ec);
      Logger::Warn("tp", "event=tp_peer_store_write_failed key=" + Hex(key));
      return false;
    }
    ec.clear();
    if (!platform::Rename(dir_, tmp_name, dir_, fname, ec)) {
      std::error_code rm_ec;
      platform::Unlink(dir_, tmp_name, rm_ec);
      Logger::Warn("tp", "event=tp_peer_store_write_failed key=" + Hex(key));
      return false;
    }
    if (out_modified_ns != nullptr) {
      platform::FileInfo st{};
      std::error_code stat_ec;
      if (platform::StatAt(dir_, fname, false, &st, stat_ec) && st.regular) {
        *out_modified_ns = st.modified_ns;
      }
    }
    return true;
  }
  const auto path = PathOf(key);
  auto temporary = path;
  temporary += ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&header), sizeof(header));
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) {
      std::error_code ignored;
      std::filesystem::remove(temporary, ignored);
      Logger::Warn("tp", "event=tp_peer_store_write_failed key=" + Hex(key));
      return false;
    }
  }
  std::error_code error;
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary, error);
    Logger::Warn("tp", "event=tp_peer_store_write_failed key=" + Hex(key));
    return false;
  }
  if (out_modified_ns != nullptr) {
    platform::FileInfo st{};
    std::error_code stat_ec;
    if (dir_.valid()) {
      if (platform::StatAt(dir_, fname, false, &st, stat_ec) && st.regular) {
        *out_modified_ns = st.modified_ns;
      }
    } else {
      platform::Directory dir;
      if (dir.Open(options_.disk_directory, stat_ec) &&
          platform::StatAt(dir, fname, false, &st, stat_ec) && st.regular) {
        *out_modified_ns = st.modified_ns;
      }
    }
  }
  return true;
}

std::optional<std::size_t> TpPeerStore::DiskOnlyBytes(
    std::uint64_t key) const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto found = entries_.find(key);
  if (found == entries_.end()) {
    return std::nullopt;
  }
  const auto& entry = found->second;
  if (entry.ram != nullptr || !entry.on_disk) {
    return std::nullopt;
  }
  return entry.bytes;
}

void TpPeerStore::Load(std::uint64_t key, cache::ComponentId component,
                       bool is_private, std::size_t first, std::size_t end,
                       const Scratch& scratch, const Consume& consume,
                       platform::DirectIoRing* direct_ring) {
  std::shared_ptr<Ram> ram;
  Entry header;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(key);
    if (found == entries_.end()) {
      ++counters_.missed;
      throw std::runtime_error("TP stash key " + Hex(key) +
                               " is no longer stored");
    }
    auto& entry = found->second;
    if (entry.component != component.value || entry.is_private != is_private ||
        (!is_private && (first >= end || end > entry.rows))) {
      throw std::runtime_error("TP stash key " + Hex(key) +
                               " does not match the load");
    }
    entry.used = ++tick_;
    SyncRamLruLocked(key, entry, /*touch=*/true);
    ram = entry.ram;
    header = entry;
  }
  const std::size_t row_bytes = header.bytes / header.rows;
  const std::size_t offset = is_private ? 0 : first * row_bytes;
  const std::size_t length =
      is_private ? header.bytes : (end - first) * row_bytes;
  if (ram != nullptr) {
    consume(std::span<const std::byte>(ram->bytes).subspan(offset, length));
    return;
  }
  if (!header.on_disk) {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      ++counters_.missed;
    }
    throw std::runtime_error("TP stash key " + Hex(key) + " has no copy");
  }
  // Read and verify the whole entry: a partial load still checks every byte
  // its checksum covers. Signal foreground disk load so background Writer()
  // yields NVMe bandwidth on rank 1.
  struct DiskLoadGuard {
    std::atomic<std::uint32_t>& active;
    std::atomic<std::int64_t>& last_ns;
    DiskLoadGuard(std::atomic<std::uint32_t>& a, std::atomic<std::int64_t>& l)
        : active(a), last_ns(l) {
      active.fetch_add(1, std::memory_order_acq_rel);
    }
    ~DiskLoadGuard() {
      last_ns.store(SteadyNs(), std::memory_order_release);
      active.fetch_sub(1, std::memory_order_acq_rel);
    }
  } load_guard{active_loads_, last_disk_load_ns_};
  if (direct_ring != nullptr && Step17PeerEnabled() && dir_.valid() &&
      platform::Step35DirectIoEnabled()) {
    const std::size_t raw_total = sizeof(FileHeader) + header.bytes;
    const std::size_t aligned_total = platform::AlignUpDirect(raw_total);
    auto raw_buf = scratch(aligned_total);
    if (platform::IsDirectAligned(raw_buf.data()) &&
        raw_buf.size() >= aligned_total) {
      const std::string fname = Hex(key) + std::string(kFileSuffix);
      std::error_code ec;
      bool is_direct = false;
      const platform::PlatformFile fd =
          platform::OpenAtDirect(dir_, fname, platform::FileMode::kRead,
                                 &is_direct, ec);
      FileHeader file{};
      bool read_ok = false;
      bool fallback_buffered = false;
      std::span<const std::byte> payload_span;
      if (platform::FileValid(fd)) {
        const std::size_t req_bytes = is_direct ? aligned_total : raw_total;
        const std::size_t got =
            direct_ring->ReadFull(fd, 0, raw_buf.data(), req_bytes, ec);
        read_ok = !ec && (got == raw_total);
        const bool direct_einval =
            is_direct && ec == std::errc::invalid_argument;
        platform::CloseFile(fd);
        if (read_ok) {
          std::memcpy(&file, raw_buf.data(), sizeof(file));
          payload_span = std::span<const std::byte>(
              raw_buf.data() + sizeof(FileHeader), header.bytes);
          read_ok = file.magic == kFileMagic &&
                    file.version == kFileVersion && file.key == key &&
                    file.bytes == header.bytes &&
                    file.checksum == Checksum(payload_span);
        }
        fallback_buffered = !read_ok && direct_einval;
      }
      if (read_ok) {
        consume(payload_span.subspan(offset, length));
        return;
      }
      if (!fallback_buffered) {
        std::vector<std::string> to_unlink;
        {
          const std::lock_guard<std::mutex> lock(mutex_);
          const auto found = entries_.find(key);
          if (found != entries_.end() && found->second.on_disk &&
              found->second.ram == nullptr && !found->second.writing) {
            UnlinkLocked(key, found->second, to_unlink);
            UntrackRamLocked(found->second);
            entries_.erase(found);
          }
          ++counters_.missed;
        }
        UnlinkFiles(to_unlink);
        throw std::runtime_error("TP stash key " + Hex(key) +
                                 " failed its disk check");
      }
    }
  }
  const auto bytes = scratch(header.bytes);
  FileHeader file{};
  bool read_ok = false;
  if (Step17PeerEnabled() && dir_.valid()) {
    const std::string fname = Hex(key) + std::string(kFileSuffix);
    std::error_code ec;
    const platform::PlatformFile fd =
        platform::OpenAt(dir_, fname, platform::FileMode::kRead, ec);
    if (platform::FileValid(fd)) {
      read_ok = ReadAll(fd, &file, sizeof(file)) &&
                ReadAll(fd, bytes.data(), header.bytes);
      platform::CloseFile(fd);
    }
  } else {
    std::ifstream in(PathOf(key), std::ios::binary);
    in.read(reinterpret_cast<char*>(&file), sizeof(file));
    in.read(reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(header.bytes));
    read_ok = static_cast<bool>(in);
  }
  if (!read_ok || file.magic != kFileMagic || file.version != kFileVersion ||
      file.key != key || file.bytes != header.bytes ||
      file.checksum != Checksum(bytes.first(header.bytes))) {
    std::vector<std::string> to_unlink;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      const auto found = entries_.find(key);
      if (found != entries_.end() && found->second.on_disk &&
          found->second.ram == nullptr && !found->second.writing) {
        UnlinkLocked(key, found->second, to_unlink);
        UntrackRamLocked(found->second);
        entries_.erase(found);
      }
      ++counters_.missed;
    }
    UnlinkFiles(to_unlink);
    throw std::runtime_error("TP stash key " + Hex(key) +
                             " failed its disk check");
  }
  consume(std::span<const std::byte>(bytes).subspan(offset, length));
}

TpPeerStore::Early& TpPeerStore::EarlyLocked(std::uint64_t key) {
  auto [found, inserted] = early_.try_emplace(key);
  if (inserted) {
    // A key whose stash never comes (it failed) ages out.
    early_order_.push_back(key);
    if (early_order_.size() > kEarly) {
      early_.erase(early_order_.front());
      early_order_.pop_front();
    }
  }
  return early_.at(key);
}

void TpPeerStore::Release(std::uint64_t key) noexcept {
  std::vector<std::string> to_unlink;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    const auto found = entries_.find(key);
    if (found == entries_.end()) {
      try {
        EarlyLocked(key).released = true;
      } catch (...) {
      }
      return;
    }
    found->second.released = true;
    SettleLocked(key, to_unlink);
  }
  UnlinkFiles(to_unlink);
}

void TpPeerStore::Published(const TpDiskFile& file,
                            std::span<const std::uint64_t> keys) {
  std::vector<std::uint64_t> distinct(keys.begin(), keys.end());
  std::ranges::sort(distinct);
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  std::vector<std::string> to_unlink;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (options_.disk_directory.empty() || files_.contains(file)) {
      return;
    }
    AppendIndexLocked('P', file, distinct);
    AddFileLocked(file, std::move(distinct), to_unlink);
  }
  UnlinkFiles(to_unlink);
}

void TpPeerStore::AddFileLocked(const TpDiskFile& file,
                                std::vector<std::uint64_t> keys,
                                std::vector<std::string>& to_unlink) {
  for (const auto key : keys) {
    if (const auto found = entries_.find(key); found != entries_.end()) {
      ++found->second.files;
      SettleLocked(key, to_unlink);
    } else {
      ++EarlyLocked(key).files;
    }
  }
  files_.emplace(file, std::move(keys));
}

void TpPeerStore::Removed(const TpDiskFile& file) {
  std::vector<std::string> to_unlink;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (!files_.contains(file)) {
      return;
    }
    AppendIndexLocked('R', file, {});
    RemoveFileLocked(file, to_unlink);
  }
  UnlinkFiles(to_unlink);
}

void TpPeerStore::RemoveFileLocked(const TpDiskFile& file,
                                   std::vector<std::string>& to_unlink) {
  const auto found = files_.find(file);
  if (found == files_.end()) {
    return;
  }
  const auto keys = std::move(found->second);
  files_.erase(found);
  for (const auto key : keys) {
    if (const auto entry = entries_.find(key); entry != entries_.end()) {
      if (entry->second.files != 0) {
        --entry->second.files;
      }
      SettleLocked(key, to_unlink);
    } else if (const auto early = early_.find(key); early != early_.end()) {
      if (early->second.files != 0) {
        --early->second.files;
      }
    }
  }
}

void TpPeerStore::Live(std::span<const TpDiskFile> files) {
  const std::set<TpDiskFile> live(files.begin(), files.end());
  std::vector<std::string> to_unlink;
  std::size_t dropped_files = 0;
  std::size_t entry_count = 0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    std::vector<TpDiskFile> gone;
    for (const auto& [file, keys] : files_) {
      if (!live.contains(file)) {
        gone.push_back(file);
      }
    }
    dropped_files = gone.size();
    for (const auto& file : gone) {
      AppendIndexLocked('R', file, {});
      RemoveFileLocked(file, to_unlink);
    }
    FlushIndexLocked();
    entry_count = entries_.size();
  }
  UnlinkFiles(to_unlink);
  Logger::Info("tp", "event=tp_peer_store_reconciled live_files=" +
                         std::to_string(live.size()) +
                         " dropped_files=" + std::to_string(dropped_files) +
                         " entries=" + std::to_string(entry_count));
}

void TpPeerStore::FlushIndexLocked() noexcept {
  if (index_ == nullptr || index_dirty_ == 0) {
    return;
  }
  if (std::fflush(index_) != 0) {
    Logger::Warn("tp", "event=tp_peer_store_index_write_failed");
  }
  index_dirty_ = 0;
}

void TpPeerStore::AppendIndexLocked(char op, const TpDiskFile& file,
                                    std::span<const std::uint64_t> keys,
                                    bool force_flush) {
  if (index_ == nullptr) {
    return;
  }
  const auto record = IndexRecord(op, file, keys);
  // A lost record costs a miss after a crash, never a wrong restore: the
  // halves carry their own checksums and rank 0 validates what it restores.
  if (std::fwrite(record.data(), 1, record.size(), index_) != record.size()) {
    Logger::Warn("tp", "event=tp_peer_store_index_write_failed");
    return;
  }
  ++index_dirty_;
  if (force_flush || !Step17PeerEnabled() || index_dirty_ >= kIndexFlushBatch) {
    FlushIndexLocked();
  }
}

bool TpPeerStore::Flush(std::chrono::milliseconds timeout) {
  struct FlushGuard {
    std::atomic<bool>& flag;
    std::condition_variable& wake;
    FlushGuard(std::atomic<bool>& f, std::condition_variable& w)
        : flag(f), wake(w) {
      flag.store(true, std::memory_order_release);
      wake.notify_all();
    }
    ~FlushGuard() { flag.store(false, std::memory_order_release); }
  } guard{flushing_, wake_};
  std::unique_lock<std::mutex> lock(mutex_);
  FlushIndexLocked();
  return written_.wait_for(lock, timeout,
                           [&] { return writes_.empty() && active_ == 0; });
}

void TpPeerStore::Writer() {
  for (;;) {
    std::uint64_t key = 0;
    std::shared_ptr<Ram> ram;
    Entry header;
    std::vector<std::string> to_unlink;
    std::vector<std::string> to_dontneed;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      for (;;) {
        if (writes_.empty()) {
          FlushIndexLocked();
        }
        // Collect matured clean-page DONTNEED candidates when not serving loads.
        if (Step17PeerEnabled() && !stopping_ && !pending_dontneed_.empty() &&
            active_loads_.load(std::memory_order_acquire) == 0) {
          const auto now = std::chrono::steady_clock::now();
          while (!pending_dontneed_.empty() &&
                 (pending_dontneed_.size() > 256 ||
                  now - pending_dontneed_.front().second >=
                      std::chrono::seconds(2))) {
            to_dontneed.push_back(std::move(pending_dontneed_.front().first));
            pending_dontneed_.pop_front();
            if (to_dontneed.size() >= 128) break;
          }
          if (!to_dontneed.empty()) {
            break;
          }
        }
        if (writes_.empty() && !stopping_ && Step17PeerEnabled() &&
            !pending_dontneed_.empty()) {
          wake_.wait_for(lock, std::chrono::seconds(2),
                         [&] { return stopping_ || !writes_.empty(); });
          continue;
        }
        wake_.wait(lock, [&] { return stopping_ || !writes_.empty(); });
        // Queued writes finish before the store goes: rank 0's disk entries
        // may refer to them after a restart.
        if (writes_.empty()) {
          FlushIndexLocked();
          return;
        }
        if (Step17PeerEnabled() && !stopping_ &&
            !flushing_.load(std::memory_order_acquire)) {
          const bool load_busy =
              active_loads_.load(std::memory_order_acquire) > 0 ||
              (SteadyNs() - last_disk_load_ns_.load(std::memory_order_acquire) <
               kLoadQuietNs);
          if (load_busy) {
            wake_.wait_for(lock, std::chrono::milliseconds(10), [&] {
              return stopping_ || flushing_.load(std::memory_order_acquire);
            });
            continue;
          }
        }
        break;
      }
      if (!to_dontneed.empty()) {
        lock.unlock();
        DrainDontNeed(std::move(to_dontneed));
        continue;
      }
      key = writes_.front();
      writes_.pop_front();
      const auto found = entries_.find(key);
      if (found == entries_.end()) {
        continue;
      }
      if (found->second.ram == nullptr) {
        found->second.writing = false;
        SyncRamLruLocked(key, found->second);
        SettleLocked(key, to_unlink);
        lock.unlock();
        UnlinkFiles(to_unlink);
        written_.notify_all();
        continue;
      }
      ram = found->second.ram;
      header = found->second;
      ++active_;
    }
    Write(key, std::move(ram), header, false);
  }
}

void TpPeerStore::SaveMetaLocked() const noexcept {
  if (options_.disk_directory.empty()) return;
  try {
    std::vector<MetaRecord> records;
    records.reserve(entries_.size());
    for (const auto& [key, entry] : entries_) {
      if (!entry.on_disk || entry.modified_ns == 0) continue;
      records.push_back(MetaRecord{
          .key = key,
          .component = entry.component,
          .is_private = entry.is_private ? 1U : 0U,
          .rows = entry.rows,
          .bytes = entry.bytes,
          .modified_ns = entry.modified_ns,
      });
    }
    const MetaHeader header{.magic = kMetaMagic,
                            .version = kMetaVersion,
                            .count = records.size()};
    std::vector<std::byte> payload(
        sizeof(header) + records.size() * sizeof(MetaRecord));
    std::memcpy(payload.data(), &header, sizeof(header));
    if (!records.empty()) {
      std::memcpy(payload.data() + sizeof(header), records.data(),
                  records.size() * sizeof(MetaRecord));
    }
    const std::uint64_t checksum = Checksum(payload);
    const auto meta_path = options_.disk_directory / kMetaName;
    auto temporary = meta_path;
    temporary += ".tmp";
    {
      std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
      out.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
      out.close();
      if (!out) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return;
      }
    }
    std::error_code error;
    std::filesystem::rename(temporary, meta_path, error);
    if (error) {
      std::filesystem::remove(temporary, error);
    }
  } catch (...) {
  }
}

void TpPeerStore::Recover() {
  const auto recover_t0 = std::chrono::steady_clock::now();
  std::error_code error;
  std::filesystem::create_directories(options_.disk_directory, error);
  if (error) {
    throw std::runtime_error("cannot create TP peer store directory " +
                             options_.disk_directory.string() + ": " +
                             error.message());
  }
  {
    std::error_code open_ec;
    (void)dir_.Open(options_.disk_directory, open_ec);
  }
  // The file index first: which keys rank 0's files still refer to.
  const auto index_path = options_.disk_directory / kIndexName;
  std::size_t records = 0;
  {
    std::ifstream in(index_path, std::ios::binary);
    for (;;) {
      std::array<char, 2> head{};
      TpDiskFile file;
      std::uint32_t count = 0;
      if (!in.read(head.data(), 2) ||
          !in.read(reinterpret_cast<char*>(file.second.data()),
                   file.second.size()) ||
          !in.read(reinterpret_cast<char*>(&count), sizeof(count)) ||
          count > kMaxIndexKeys) {
        break;
      }
      std::vector<std::uint64_t> keys(count);
      std::uint64_t checksum = 0;
      if (!in.read(
              reinterpret_cast<char*>(keys.data()),
              static_cast<std::streamsize>(count * sizeof(std::uint64_t))) ||
          !in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum))) {
        break;
      }
      file.first = head[1] != 0;
      const auto record = IndexRecord(head[0], file, keys);
      std::uint64_t expected = 0;
      std::memcpy(&expected, record.data() + record.size() - sizeof(expected),
                  sizeof(expected));
      // A torn tail ends the index.
      if (expected != checksum || (head[0] != 'P' && head[0] != 'R')) {
        break;
      }
      ++records;
      if (head[0] == 'P') {
        files_[file] = std::move(keys);
      } else {
        files_.erase(file);
      }
    }
  }
  std::unordered_map<std::uint64_t, std::uint32_t> referred;
  for (const auto& [file, keys] : files_) {
    for (const auto key : keys) {
      ++referred[key];
    }
  }

  std::size_t discarded = 0;
  std::size_t meta_hits = 0;
  bool fast_recovered = false;
  if (Step14CacheEnabled()) {
    platform::Directory dir;
    std::error_code dir_ec;
    if (dir.Open(options_.disk_directory, dir_ec)) {
      std::unordered_map<std::uint64_t, MetaRecord> cached_meta;
      {
        const auto meta_path = options_.disk_directory / kMetaName;
        std::ifstream meta_in(meta_path, std::ios::binary | std::ios::ate);
        if (meta_in) {
          const auto total_bytes = meta_in.tellg();
          if (total_bytes >=
              static_cast<std::streamoff>(sizeof(MetaHeader) +
                                          sizeof(std::uint64_t))) {
            meta_in.seekg(0, std::ios::beg);
            const std::size_t payload_bytes =
                static_cast<std::size_t>(total_bytes) - sizeof(std::uint64_t);
            std::vector<std::byte> payload(payload_bytes);
            std::uint64_t stored_sum = 0;
            if (meta_in.read(reinterpret_cast<char*>(payload.data()),
                             static_cast<std::streamsize>(payload_bytes)) &&
                meta_in.read(reinterpret_cast<char*>(&stored_sum),
                             sizeof(stored_sum))) {
              MetaHeader mh{};
              std::memcpy(&mh, payload.data(), sizeof(mh));
              if (mh.magic == kMetaMagic && mh.version == kMetaVersion &&
                  mh.count <=
                      (payload_bytes - sizeof(MetaHeader)) /
                          sizeof(MetaRecord) &&
                  payload_bytes ==
                      sizeof(MetaHeader) + mh.count * sizeof(MetaRecord) &&
                  Checksum(payload) == stored_sum) {
                cached_meta.reserve(static_cast<std::size_t>(mh.count));
                const auto* recs = reinterpret_cast<const MetaRecord*>(
                    payload.data() + sizeof(MetaHeader));
                for (std::size_t i = 0; i < mh.count; ++i) {
                  cached_meta.emplace(recs[i].key, recs[i]);
                }
              }
            }
          }
        }
      }

      struct FastFound {
        std::uint64_t key;
        Entry entry;
        std::int64_t modified_ns;
      };
      struct VerifyItem {
        std::uint64_t key;
        std::string name;
        std::uint64_t size;
        std::int64_t modified_ns;
        std::uint32_t ref_count;
      };
      std::vector<FastFound> found;
      std::vector<VerifyItem> to_verify;
      found.reserve(referred.size());
      std::error_code list_ec;
      if (platform::ListDirectory(
              dir,
              [&](std::string_view name, const platform::FileInfo& st) {
                if (name == kIndexName || name == kMetaName) {
                  return;
                }
                const auto parsed_key =
                    (name.size() == 20 && name.substr(16) == kFileSuffix)
                        ? ParseHex16(name.substr(0, 16))
                        : std::nullopt;
                if (!parsed_key || *parsed_key == 0 || !st.regular ||
                    !referred.contains(*parsed_key)) {
                  std::error_code rm_ec;
                  if (!platform::Unlink(dir, name, rm_ec)) {
                    std::filesystem::remove(options_.disk_directory / name,
                                            rm_ec);
                  }
                  ++discarded;
                  return;
                }
                const std::uint64_t key = *parsed_key;
                const std::uint32_t ref_count = referred.at(key);
                if (const auto it = cached_meta.find(key);
                    it != cached_meta.end()) {
                  const MetaRecord& rec = it->second;
                  if (rec.rows != 0 && rec.bytes != 0 &&
                      rec.bytes % rec.rows == 0 &&
                      st.size == sizeof(FileHeader) + rec.bytes &&
                      st.modified_ns != 0 && st.modified_ns == rec.modified_ns) {
                    ++meta_hits;
                    found.push_back(
                        {key,
                         Entry{.component = rec.component,
                               .is_private = rec.is_private != 0,
                               .rows = static_cast<std::size_t>(rec.rows),
                               .bytes = static_cast<std::size_t>(rec.bytes),
                               .on_disk = true,
                               .released = true,
                               .files = ref_count,
                               .modified_ns = st.modified_ns},
                         st.modified_ns});
                    return;
                  }
                }
                to_verify.push_back(VerifyItem{
                    .key = key,
                    .name = std::string(name),
                    .size = st.size,
                    .modified_ns = st.modified_ns,
                    .ref_count = ref_count,
                });
              },
              list_ec)) {
        if (!to_verify.empty()) {
          const std::size_t n_workers =
              std::min<std::size_t>(16, to_verify.size());
          std::atomic<std::size_t> cursor{0};
          std::vector<std::vector<FastFound>> worker_found(n_workers);
          std::vector<std::size_t> worker_discarded(n_workers, 0);
          std::vector<std::thread> workers;
          workers.reserve(n_workers);
          for (std::size_t w = 0; w < n_workers; ++w) {
            workers.emplace_back([&, w]() {
              auto& local_found = worker_found[w];
              std::size_t local_discarded = 0;
              for (;;) {
                const std::size_t idx =
                    cursor.fetch_add(1, std::memory_order_relaxed);
                if (idx >= to_verify.size()) break;
                const VerifyItem& item = to_verify[idx];
                FileHeader header{};
                bool valid = false;
                std::error_code open_ec;
                const platform::PlatformFile fd = platform::OpenAt(
                    dir, item.name, platform::FileMode::kRead, open_ec);
                if (platform::FileValid(fd)) {
                  std::size_t got = 0;
                  while (got < sizeof(header)) {
                    std::error_code rd_ec;
                    const std::size_t n = platform::Read(
                        fd, reinterpret_cast<char*>(&header) + got,
                        sizeof(header) - got, rd_ec);
                    if (n == 0) break;
                    got += n;
                  }
                  platform::CloseFile(fd);
                  valid = got == sizeof(header) &&
                          header.magic == kFileMagic &&
                          header.version == kFileVersion &&
                          header.key == item.key && header.rows != 0 &&
                          header.bytes != 0 &&
                          header.bytes % header.rows == 0 &&
                          item.size == sizeof(header) + header.bytes;
                }
                if (!valid) {
                  std::error_code rm_ec;
                  if (!platform::Unlink(dir, item.name, rm_ec)) {
                    std::filesystem::remove(options_.disk_directory / item.name,
                                            rm_ec);
                  }
                  ++local_discarded;
                  continue;
                }
                local_found.push_back(
                    {header.key,
                     Entry{.component = header.component,
                           .is_private = header.is_private != 0,
                           .rows = static_cast<std::size_t>(header.rows),
                           .bytes = static_cast<std::size_t>(header.bytes),
                           .on_disk = true,
                           .released = true,
                           .files = item.ref_count,
                           .modified_ns = item.modified_ns},
                     item.modified_ns});
              }
              worker_discarded[w] = local_discarded;
            });
          }
          for (auto& t : workers) {
            t.join();
          }
          for (std::size_t w = 0; w < n_workers; ++w) {
            discarded += worker_discarded[w];
            for (auto& item : worker_found[w]) {
              found.push_back(std::move(item));
            }
          }
        }
        std::ranges::sort(found, {}, &FastFound::modified_ns);
        for (auto& item : found) {
          item.entry.used = ++tick_;
          disk_bytes_ += item.entry.bytes;
          entries_.emplace(item.key, std::move(item.entry));
        }
        fast_recovered = true;
      }
    }
  }

  if (!fast_recovered) {
    // Legacy single-threaded directory_iterator fallback.
    struct Found {
      std::uint64_t key;
      Entry entry;
      std::filesystem::file_time_type time;
    };
    std::vector<Found> found;
    for (const auto& item :
         std::filesystem::directory_iterator(options_.disk_directory, error)) {
      const auto path = item.path();
      if (path.filename() == kIndexName || path.filename() == kMetaName) {
        continue;
      }
      const bool ours = path.extension() == kFileSuffix;
      FileHeader header{};
      bool valid = false;
      if (ours && item.is_regular_file()) {
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        valid = static_cast<bool>(in) && header.magic == kFileMagic &&
                header.version == kFileVersion && header.key != 0 &&
                header.rows != 0 && header.bytes % header.rows == 0 &&
                item.file_size() == sizeof(header) + header.bytes &&
                path.stem() == Hex(header.key) && referred.contains(header.key);
      }
      if (!valid) {
        std::filesystem::remove(path, error);
        ++discarded;
        continue;
      }
      found.push_back({header.key,
                       Entry{.component = header.component,
                             .is_private = header.is_private != 0,
                             .rows = header.rows,
                             .bytes = header.bytes,
                             .on_disk = true,
                             .released = true,
                             .files = referred.at(header.key)},
                       item.last_write_time()});
    }
    std::ranges::sort(found, {}, &Found::time);
    for (auto& item : found) {
      item.entry.used = ++tick_;
      disk_bytes_ += item.entry.bytes;
      entries_.emplace(item.key, std::move(item.entry));
    }
  }

  // Rewrite the index whole, then append to it.
  auto temporary = index_path;
  temporary += ".tmp";
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    for (const auto& [file, keys] : files_) {
      const auto record = IndexRecord('P', file, keys);
      out.write(reinterpret_cast<const char*>(record.data()),
                static_cast<std::streamsize>(record.size()));
    }
    out.close();
    if (!out) {
      throw std::runtime_error("cannot write TP peer store index " +
                               temporary.string());
    }
  }
  std::filesystem::rename(temporary, index_path, error);
  if (error) {
    throw std::runtime_error("cannot write TP peer store index " +
                             index_path.string() + ": " + error.message());
  }
  index_ = std::fopen(index_path.c_str(), "ab");
  if (index_ == nullptr) {
    throw std::runtime_error("cannot open TP peer store index " +
                             index_path.string());
  }
  if (fast_recovered) {
    SaveMetaLocked();
  }
  const auto recover_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - recover_t0)
                              .count();
  Logger::Info("tp", "event=tp_peer_store_recovered entries=" +
                         std::to_string(entries_.size()) +
                         " bytes=" + std::to_string(disk_bytes_) +
                         " files=" + std::to_string(files_.size()) +
                         " records=" + std::to_string(records) +
                         " discarded=" + std::to_string(discarded) +
                         " meta_hits=" + std::to_string(meta_hits) +
                         " recover_ms=" + std::to_string(recover_ms));
}

bool TpPeerStore::Shed(std::size_t target_bytes) {
  if (target_bytes == 0) {
    target_bytes = 1;
  }
  std::size_t total_freed = 0;
  bool progress = false;
  while (total_freed < target_bytes) {
    std::size_t freed = 0;
    if (!MakeRoom(&freed)) {
      break;
    }
    progress = true;
    total_freed += freed;
  }
  return progress;
}

TpPeerStore::Stats TpPeerStore::Snapshot() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  Stats stats = counters_;
  for (const auto& [key, entry] : entries_) {
    if (entry.ram != nullptr) {
      ++stats.ram_entries;
    }
    if (entry.on_disk) {
      ++stats.disk_entries;
    }
  }
  stats.ram_bytes = ram_bytes_;
  stats.disk_bytes = disk_bytes_;
  stats.files = files_.size();
  return stats;
}

}  // namespace gufo::server
