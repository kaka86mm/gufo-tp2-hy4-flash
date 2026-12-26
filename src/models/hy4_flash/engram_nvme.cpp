#include "src/models/hy4_flash/engram_nvme.hpp"

#include "src/core/gguf_reader.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/models/hy4_flash/weights.hpp"

#include <fcntl.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <new>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gufo::models::hy4_flash {
namespace {

constexpr std::uint64_t kMaxWindowBytes = 256 * 1024;
constexpr std::uint64_t kMaxGapBytes = 64 * 1024;
constexpr std::size_t kKeepAwakeBytes = 4096;

std::size_t EngramCacheSet(std::uint64_t row_id, std::size_t sets_mask) {
  std::uint64_t h = row_id * 0x9e3779b97f4a7c15ULL;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  return static_cast<std::size_t>(h) & sets_mask;
}

struct ReadStats {
  std::uint64_t bytes_read{0};
  std::uint64_t read_ops{0};
};

bool PreadFull(int fd, void* destination, std::size_t length, std::uint64_t offset,
               ReadStats* stats) {
  auto* out = static_cast<std::uint8_t*>(destination);
  std::size_t done = 0;
  while (done < length) {
    if (offset + done > static_cast<std::uint64_t>(
                           std::numeric_limits<off_t>::max())) {
      return false;
    }
    const ssize_t got = pread(fd, out + done, length - done,
                              static_cast<off_t>(offset + done));
    if (got < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (got == 0) {
      return false;
    }
    done += static_cast<std::size_t>(got);
    stats->bytes_read += static_cast<std::uint64_t>(got);
    ++stats->read_ops;
  }
  return true;
}

void Fail(std::string* error_msg, std::string message) {
  if (error_msg != nullptr) {
    *error_msg = std::move(message);
  }
}

bool EngramEnvTruthy(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return false;
  }
  std::string lowered;
  lowered.reserve(std::strlen(value));
  for (const char* p = value; *p != '\0'; ++p) {
    lowered.push_back(
        static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
  }
  return lowered != "0" && lowered != "false" && lowered != "off" &&
         lowered != "no";
}

bool Step38EngramCacheAutoEnabled() {
  if (EngramEnvTruthy("HY4_NO_STEP38") ||
      EngramEnvTruthy("HY4_NO_STEP38_ENGRAM_CACHE")) {
    return false;
  }
  return access("/tmp/hy4-no-step38", F_OK) != 0 &&
         access("/tmp/hy4-no-step38-engram-cache", F_OK) != 0;
}

std::uint64_t EngramHostAvailableBytes() {
  std::ifstream file("/proc/meminfo");
  if (file) {
    std::optional<std::uint64_t> value_kib;
    std::uint64_t cma_free_kib = 0;
    for (std::string line; std::getline(file, line);) {
      std::istringstream fields(line);
      std::string key;
      std::uint64_t kib = 0;
      if (!(fields >> key >> kib)) {
        continue;
      }
      if (key == "MemAvailable:") {
        value_kib = kib;
      } else if (key == "CmaFree:") {
        cma_free_kib = kib;
      }
    }
    if (value_kib) {
      return (*value_kib > cma_free_kib ? *value_kib - cma_free_kib : 0) *
             1024ULL;
    }
  }
  return gufo::platform::AvailableMemoryBytes();
}

}  // namespace

EngramNvmeStore::~EngramNvmeStore() {
  keep_awake_stop_.store(true);
  if (keep_awake_thread_.joinable())
    keep_awake_thread_.join();
  StopWorkers();
#if defined(__linux__)
  if (cache_locked_) {
    if (!cache_tags_.empty()) {
      (void)munlock(cache_tags_.data(),
                    cache_tags_.size() * sizeof(std::uint64_t));
    }
    if (!cache_data_.empty()) {
      (void)munlock(cache_data_.data(), cache_data_.size());
    }
    if (!cache_clock_.empty()) {
      (void)munlock(cache_clock_.data(), cache_clock_.size());
    }
    cache_locked_ = false;
  }
#endif
  if (direct_fd_ >= 0) {
    close(direct_fd_);
  }
  std::free(keep_awake_buffer_);
  if (fd_ >= 0) {
    close(fd_);
  }
}

std::unique_ptr<EngramNvmeStore> EngramNvmeStore::Open(
    const std::string& path, std::uint64_t data_offset,
    std::uint64_t first_row, std::uint64_t row_count,
    std::uint32_t head_dim, std::uint32_t io_threads,
    std::string* error_msg) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    Fail(error_msg, "Failed to open Engram table " + path + ": " +
                        std::strerror(errno));
    return nullptr;
  }
  auto store = Adopt(fd, data_offset, first_row, row_count, head_dim,
                     io_threads, error_msg);
  if (store == nullptr) {
    close(fd);
    Fail(error_msg, (error_msg != nullptr && !error_msg->empty())
                        ? *error_msg
                        : "Engram table range is outside " + path);
  }
  return store;
}

std::unique_ptr<EngramNvmeStore> EngramNvmeStore::OpenFd(
    int source_fd, std::uint64_t data_offset, std::uint64_t first_row,
    std::uint64_t row_count, std::uint32_t head_dim,
    std::uint32_t io_threads, std::string* error_msg) {
  if (source_fd < 0) {
    Fail(error_msg, "Engram table source descriptor is invalid");
    return nullptr;
  }
  const int fd = fcntl(source_fd, F_DUPFD_CLOEXEC, 0);
  if (fd < 0) {
    Fail(error_msg, "Failed to duplicate the Engram table descriptor");
    return nullptr;
  }
  auto store = Adopt(fd, data_offset, first_row, row_count, head_dim,
                     io_threads, error_msg);
  if (store == nullptr) {
    close(fd);
  }
  return store;
}

std::unique_ptr<EngramNvmeStore> EngramNvmeStore::OpenFromTensor(
    const core::GgufReader& reader, const TensorRef& tensor,
    std::uint64_t first_row, std::uint64_t row_count,
    std::uint32_t io_threads, std::string* error_msg) {
  if (tensor.type != core::GgmlType::kF8_E4M3 || tensor.cols == 0 ||
      tensor.rows == 0) {
    Fail(error_msg, "Engram tensor is not a nonempty F8_E4M3 table");
    return nullptr;
  }
  if (first_row > tensor.rows || row_count > tensor.rows - first_row) {
    Fail(error_msg, "Engram row window is outside the bound tensor");
    return nullptr;
  }
  const auto regions = reader.GetMappedRegions();
  if (tensor.shard >= regions.size() || regions[tensor.shard].file_descriptor < 0) {
    Fail(error_msg, "Engram tensor is not backed by a file descriptor");
    return nullptr;
  }
  return OpenFd(regions[tensor.shard].file_descriptor, tensor.file_offset,
                first_row, row_count,
                static_cast<std::uint32_t>(tensor.cols), io_threads,
                error_msg);
}

std::unique_ptr<EngramNvmeStore> EngramNvmeStore::Adopt(
    int fd, std::uint64_t data_offset, std::uint64_t first_row,
    std::uint64_t row_count, std::uint32_t head_dim,
    std::uint32_t io_threads, std::string* error_msg) {
  if (head_dim == 0 || row_count == 0) {
    Fail(error_msg, "Engram NVMe store needs a nonzero row count and head width");
    return nullptr;
  }
  if (first_row > std::numeric_limits<std::uint64_t>::max() / head_dim ||
      row_count > std::numeric_limits<std::uint64_t>::max() / head_dim) {
    Fail(error_msg, "Engram byte range overflows");
    return nullptr;
  }
  const std::uint64_t start = data_offset + first_row * head_dim;
  if (start < data_offset) {
    Fail(error_msg, "Engram byte range overflows");
    return nullptr;
  }
  const std::uint64_t bytes = row_count * head_dim;
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size < 0 ||
      start + bytes > static_cast<std::uint64_t>(st.st_size)) {
    Fail(error_msg, "Engram table range is outside the file");
    return nullptr;
  }

  auto store = std::unique_ptr<EngramNvmeStore>(new EngramNvmeStore());
  store->fd_ = fd;
  store->data_offset_ = data_offset;
  store->first_row_ = first_row;
  store->row_count_ = row_count;
  store->head_dim_ = head_dim;
  store->io_threads_ =
      std::clamp<std::uint32_t>(io_threads == 0 ? 1 : io_threads, 1, 32);

  std::size_t cache_mb = 512;
  const char* cache_env = std::getenv("HY4_ENGRAM_CACHE_MB");
  if (cache_env != nullptr && *cache_env != '\0') {
    char* end = nullptr;
    const unsigned long val = std::strtoul(cache_env, &end, 10);
    if (end != cache_env && *end == '\0') {
      cache_mb = static_cast<std::size_t>(val);
    }
  } else if (Step38EngramCacheAutoEnabled()) {
    const std::uint64_t avail = EngramHostAvailableBytes();
    if (avail >= (96ULL << 30)) {
      cache_mb = 6912;
    } else if (avail >= (64ULL << 30)) {
      cache_mb = 3584;
    } else {
      cache_mb = 512;
    }
  } else {
    cache_mb = 512;
  }
  if (cache_mb > 0) {
    const std::size_t entry_bytes =
        static_cast<std::size_t>(head_dim) + sizeof(std::uint64_t);
    const std::uint64_t budget_bytes =
        static_cast<std::uint64_t>(cache_mb) * 1024ULL * 1024ULL;
    const std::uint64_t set_bytes =
        4ULL * static_cast<std::uint64_t>(entry_bytes) + 1ULL;
    const std::uint64_t max_sets_u64 = budget_bytes / set_bytes;
    if (max_sets_u64 >= 1) {
      std::size_t sets = 1;
      while ((sets << 1) != 0 &&
             static_cast<std::uint64_t>(sets << 1) <= max_sets_u64) {
        sets <<= 1;
      }
      while (sets > 1 &&
             static_cast<std::uint64_t>(sets) * 4ULL > row_count * 2ULL) {
        sets >>= 1;
      }
      try {
        store->cache_tags_.assign(
            sets * 4, std::numeric_limits<std::uint64_t>::max());
        store->cache_data_.assign(
            sets * 4 * static_cast<std::size_t>(head_dim), 0);
        store->cache_clock_.assign(sets, 0);
        store->cache_sets_ = sets;
      } catch (const std::bad_alloc&) {
        store->cache_tags_.clear();
        store->cache_tags_.shrink_to_fit();
        store->cache_data_.clear();
        store->cache_data_.shrink_to_fit();
        store->cache_clock_.clear();
        store->cache_clock_.shrink_to_fit();
        store->cache_sets_ = 0;
      }
    }
  }
#if defined(__linux__)
  if (store->cache_sets_ > 0 &&
      std::getenv("HY4_ENGRAM_NO_MLOCK") == nullptr) {
    const bool tags_ok =
        store->cache_tags_.empty() ||
        mlock(store->cache_tags_.data(),
              store->cache_tags_.size() * sizeof(std::uint64_t)) == 0;
    const bool data_ok =
        store->cache_data_.empty() ||
        mlock(store->cache_data_.data(), store->cache_data_.size()) == 0;
    const bool clock_ok =
        store->cache_clock_.empty() ||
        mlock(store->cache_clock_.data(), store->cache_clock_.size()) == 0;
    if (tags_ok && data_ok && clock_ok) {
      store->cache_locked_ = true;
    } else {
      if (tags_ok && !store->cache_tags_.empty()) {
        (void)munlock(store->cache_tags_.data(),
                      store->cache_tags_.size() * sizeof(std::uint64_t));
      }
      if (data_ok && !store->cache_data_.empty()) {
        (void)munlock(store->cache_data_.data(), store->cache_data_.size());
      }
      if (clock_ok && !store->cache_clock_.empty()) {
        (void)munlock(store->cache_clock_.data(), store->cache_clock_.size());
      }
    }
  }
#endif
  const std::size_t cache_rows = store->cache_sets_ * 4;
  const std::size_t total_cache_bytes =
      store->cache_tags_.size() * sizeof(std::uint64_t) +
      store->cache_data_.size() + store->cache_clock_.size();
  std::fprintf(stderr,
               "[hy4] engram cache: %zu rows (%.1f MiB), %u io threads, "
               "mlock=%s\n",
               cache_rows,
               static_cast<double>(total_cache_bytes) / (1024.0 * 1024.0),
               store->io_threads_, store->cache_locked_ ? "yes" : "no");

  store->StartWorkers();

#if defined(__linux__)
  (void)posix_fadvise(fd, static_cast<off_t>(start),
                      static_cast<off_t>(bytes), POSIX_FADV_RANDOM);
#endif
  return store;
}

void EngramNvmeStore::StartWorkers() {
  StopWorkers();
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    pool_stop_ = false;
  }
  pool_threads_.reserve(io_threads_);
  for (std::uint32_t w = 0; w < io_threads_; ++w) {
    pool_threads_.emplace_back([this, w] { WorkerLoop(w); });
  }
}

void EngramNvmeStore::StopWorkers() {
  {
    std::lock_guard<std::mutex> lock(pool_mu_);
    pool_stop_ = true;
  }
  pool_cv_.notify_all();
  for (std::thread& thread : pool_threads_) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  pool_threads_.clear();
}

void EngramNvmeStore::ProcessMissWindows(
    const std::vector<MissEntry>& misses,
    const std::vector<MissWindow>& windows, std::uint8_t* raw,
    std::atomic<std::size_t>& next_window, std::uint64_t* bytes_read,
    std::uint64_t* read_ops) const {
  ReadStats local;
  std::vector<std::uint8_t> window;
  for (;;) {
    const std::size_t wi = next_window.fetch_add(1, std::memory_order_relaxed);
    if (wi >= windows.size()) {
      break;
    }
    const MissWindow& w = windows[wi];
    const std::uint64_t bytes = (w.end_row - w.start_row) * head_dim_;
    window.resize(static_cast<std::size_t>(bytes));
    const std::uint64_t offset = data_offset_ + w.start_row * head_dim_;
    if (PreadFull(fd_, window.data(), window.size(), offset, &local)) {
      for (std::size_t k = w.miss_begin; k < w.miss_end; ++k) {
        const MissEntry& m = misses[k];
        const std::uint8_t* src =
            window.data() + (m.row_id - w.start_row) * head_dim_;
        std::memcpy(raw + m.orig_idx * head_dim_, src, head_dim_);
        if (cache_sets_ > 0) {
          const std::size_t set = EngramCacheSet(m.row_id, cache_sets_ - 1);
          std::lock_guard<std::mutex> lock(cache_locks_[set & 255]);
          const std::size_t base = set * 4;
          bool present = false;
          std::size_t empty_way = 4;
          for (std::size_t way = 0; way < 4; ++way) {
            const std::uint64_t tag = cache_tags_[base + way];
            if (tag == m.row_id) {
              present = true;
              break;
            }
            if (empty_way == 4 &&
                tag == std::numeric_limits<std::uint64_t>::max()) {
              empty_way = way;
            }
          }
          if (!present) {
            const std::size_t way =
                empty_way < 4
                    ? empty_way
                    : static_cast<std::size_t>(cache_clock_[set]++ & 3);
            cache_tags_[base + way] = m.row_id;
            std::memcpy(cache_data_.data() + (base + way) * head_dim_, src,
                        head_dim_);
          }
        }
      }
    }
  }
  *bytes_read = local.bytes_read;
  *read_ops = local.read_ops;
}

void EngramNvmeStore::WorkerLoop(std::size_t worker_id) {
  std::uint64_t seen_gen = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(pool_mu_);
      pool_cv_.wait(lock,
                    [&] { return pool_stop_ || pool_gen_ != seen_gen; });
      if (pool_stop_) {
        return;
      }
      seen_gen = pool_gen_;
      if (worker_id >= pool_active_workers_) {
        continue;
      }
    }
    std::uint64_t bytes = 0;
    std::uint64_t ops = 0;
    try {
      ProcessMissWindows(*pool_misses_, *pool_windows_, pool_raw_,
                         pool_next_window_, &bytes, &ops);
    } catch (...) {
    }
    {
      std::lock_guard<std::mutex> lock(pool_mu_);
      pool_bytes_read_ += bytes;
      pool_read_ops_ += ops;
      if (--pool_remaining_ == 0) {
        pool_done_cv_.notify_one();
      }
    }
  }
}

void EngramNvmeStore::GatherBatch(std::span<const EngramHash> hashes,
                                  std::vector<float>* out,
                                  EngramGatherStats* stats) const {
  if (out == nullptr) {
    return;
  }
  const std::size_t columns = hashes.empty() ? 0 : hashes[0].ids.size();
  if (columns != 0 && head_dim_ != 0 &&
      (hashes.size() > std::numeric_limits<std::size_t>::max() / columns ||
       hashes.size() * columns >
           std::numeric_limits<std::size_t>::max() / head_dim_)) {
    return;
  }
  out->assign(hashes.size() * columns * head_dim_, 0.0F);
  GatherBatch(hashes, std::span<float>(out->data(), out->size()), stats);
}

void EngramNvmeStore::GatherBatch(std::span<const EngramHash> hashes,
                                  std::span<float> out,
                                  EngramGatherStats* stats) const {
  const std::size_t columns = hashes.empty() ? 0 : hashes[0].ids.size();
  if (columns != 0 && head_dim_ != 0 &&
      (hashes.size() > std::numeric_limits<std::size_t>::max() / columns ||
       hashes.size() * columns >
           std::numeric_limits<std::size_t>::max() / head_dim_)) {
    return;
  }
  const std::size_t expected = hashes.size() * columns * head_dim_;
  if (out.size() != expected) {
    return;
  }
  std::fill(out.begin(), out.end(), 0.0F);
  EngramGatherStats local_stats;
  if (hashes.empty() || columns == 0) {
    if (stats != nullptr) {
      *stats = local_stats;
    }
    return;
  }
  for (const EngramHash& hash : hashes) {
    if (hash.ids.size() != columns || hash.valid.size() != columns) {
      // Mixed column counts cannot share one output; leave zeros rather than
      // producing a partially wrong batch.
      return;
    }
  }

  std::vector<std::int32_t> requested;
  requested.reserve(hashes.size() * columns);
  for (const EngramHash& hash : hashes) {
    for (std::size_t column = 0; column < columns; ++column) {
      if (hash.valid[column] == 0.0F) {
        continue;
      }
      ++local_stats.requested_rows;
      if (hash.ids[column] >= 0 &&
          static_cast<std::uint64_t>(hash.ids[column]) >= first_row_ &&
          static_cast<std::uint64_t>(hash.ids[column]) <
              first_row_ + row_count_) {
        requested.push_back(hash.ids[column]);
      }
    }
  }

  std::sort(requested.begin(), requested.end());
  requested.erase(std::unique(requested.begin(), requested.end()),
                  requested.end());
  local_stats.unique_rows = requested.size();
  if (requested.empty()) {
    if (stats != nullptr) {
      *stats = local_stats;
    }
    return;
  }

  if (requested.size() >
      std::numeric_limits<std::size_t>::max() / head_dim_) {
    return;
  }
  std::vector<std::uint8_t> raw(requested.size() * head_dim_);
  std::vector<MissEntry> misses;
  misses.reserve(requested.size());
  if (cache_sets_ > 0) {
    const std::size_t sets_mask = cache_sets_ - 1;
    for (std::size_t i = 0; i < requested.size(); ++i) {
      const std::uint64_t row_id = static_cast<std::uint64_t>(requested[i]);
      const std::size_t set = EngramCacheSet(row_id, sets_mask);
      std::lock_guard<std::mutex> lock(cache_locks_[set & 255]);
      const std::size_t base = set * 4;
      bool hit = false;
      for (std::size_t way = 0; way < 4; ++way) {
        if (cache_tags_[base + way] == row_id) {
          std::memcpy(raw.data() + i * head_dim_,
                      cache_data_.data() + (base + way) * head_dim_,
                      head_dim_);
          hit = true;
          ++local_stats.cache_hits;
          break;
        }
      }
      if (!hit) {
        misses.push_back(MissEntry{i, row_id});
      }
    }
  } else {
    for (std::size_t i = 0; i < requested.size(); ++i) {
      misses.push_back(MissEntry{i, static_cast<std::uint64_t>(requested[i])});
    }
  }

  if (!misses.empty()) {
    last_gather_ns_.store(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count(),
        std::memory_order_relaxed);

    std::vector<MissWindow> windows;
    windows.reserve(misses.size());
    std::size_t index = 0;
    while (index < misses.size()) {
      const std::uint64_t window_start = misses[index].row_id;
      std::uint64_t window_end = window_start + 1;
      std::size_t next = index + 1;
      while (next < misses.size()) {
        const std::uint64_t id = misses[next].row_id;
        const std::uint64_t gap = (id - window_end) * head_dim_;
        const std::uint64_t width = (id - window_start + 1) * head_dim_;
        if (gap > kMaxGapBytes || width > kMaxWindowBytes) {
          break;
        }
        window_end = id + 1;
        ++next;
      }
      windows.push_back(MissWindow{window_start, window_end, index, next});
      index = next;
    }

    if (misses.size() <= 4 || windows.size() <= 1 ||
        pool_threads_.size() <= 1) {
      std::atomic<std::size_t> next_window{0};
      ProcessMissWindows(misses, windows, raw.data(), next_window,
                         &local_stats.bytes_read, &local_stats.read_ops);
    } else {
      std::lock_guard<std::mutex> io_lock(gather_io_mu_);
      const std::size_t workers =
          std::min<std::size_t>(pool_threads_.size(), windows.size());
      {
        std::unique_lock<std::mutex> lock(pool_mu_);
        pool_misses_ = &misses;
        pool_windows_ = &windows;
        pool_raw_ = raw.data();
        pool_next_window_.store(0, std::memory_order_relaxed);
        pool_bytes_read_ = 0;
        pool_read_ops_ = 0;
        pool_active_workers_ = workers;
        pool_remaining_ = workers;
        ++pool_gen_;
      }
      pool_cv_.notify_all();
      {
        std::unique_lock<std::mutex> lock(pool_mu_);
        pool_done_cv_.wait(lock, [&] { return pool_remaining_ == 0; });
        local_stats.bytes_read += pool_bytes_read_;
        local_stats.read_ops += pool_read_ops_;
        pool_misses_ = nullptr;
        pool_windows_ = nullptr;
        pool_raw_ = nullptr;
      }
    }
  }

  if (stats != nullptr) {
    *stats = local_stats;
  }

  for (std::size_t token = 0; token < hashes.size(); ++token) {
    const EngramHash& hash = hashes[token];
    for (std::size_t column = 0; column < columns; ++column) {
      if (hash.valid[column] == 0.0F || hash.ids[column] < 0 ||
          static_cast<std::uint64_t>(hash.ids[column]) < first_row_ ||
          static_cast<std::uint64_t>(hash.ids[column]) >=
              first_row_ + row_count_) {
        continue;
      }
      const auto it = std::lower_bound(requested.begin(), requested.end(),
                                       hash.ids[column]);
      if (it == requested.end() || *it != hash.ids[column]) {
        continue;
      }
      const std::size_t unique_index =
          static_cast<std::size_t>(it - requested.begin());
      const std::uint8_t* row = raw.data() + unique_index * head_dim_;
      float* destination = out.data() + (token * columns + column) * head_dim_;
      for (std::uint32_t i = 0; i < head_dim_; ++i) {
        destination[i] = EngramHasher::Fp8E4M3ToFloat(row[i]);
      }
    }
  }
}

void EngramNvmeStore::EvictPageCache() const {
#if defined(__linux__)
  if (fd_ < 0) {
    return;
  }
  const std::uint64_t start = data_offset_ + first_row_ * head_dim_;
  const std::uint64_t bytes = row_count_ * head_dim_;
  (void)posix_fadvise(fd_, static_cast<off_t>(start),
                      static_cast<off_t>(bytes), POSIX_FADV_DONTNEED);
#endif
}

bool EngramNvmeStore::KeepAwake(std::chrono::milliseconds period) {
#if defined(__linux__)
  keep_awake_stop_.store(true);
  if (keep_awake_thread_.joinable())
    keep_awake_thread_.join();
  keep_awake_stop_.store(false);
  if (period.count() <= 0)
    return true;
  // The same file through /proc/self/fd: a new description with O_DIRECT, as
  // the store has a descriptor only, never the path. A direct read of the
  // first page drops nothing a gather needs from the page cache.
  const std::string path = "/proc/self/fd/" + std::to_string(fd_);
  const int direct = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (direct < 0)
    return false;
  if (keep_awake_buffer_ == nullptr &&
      posix_memalign(&keep_awake_buffer_, kKeepAwakeBytes, kKeepAwakeBytes) !=
          0) {
    keep_awake_buffer_ = nullptr;
    close(direct);
    return false;
  }
  direct_fd_ = direct;
  keep_awake_thread_ = std::thread([this, period] { RunKeepAwake(period); });
  return true;
#else
  (void)period;
  return false;
#endif
}

void EngramNvmeStore::RunKeepAwake(std::chrono::milliseconds period) {
  constexpr auto kActive = std::chrono::seconds(2);
  while (!keep_awake_stop_.load()) {
    std::this_thread::sleep_for(period);
    if (keep_awake_stop_.load())
      return;
    const std::int64_t last = last_gather_ns_.load(std::memory_order_relaxed);
    if (last == 0)
      continue;
    const std::chrono::steady_clock::time_point last_gather{
        std::chrono::nanoseconds(last)};
    if (std::chrono::steady_clock::now() - last_gather > kActive)
      continue;
    (void)pread(direct_fd_, keep_awake_buffer_, kKeepAwakeBytes, 0);
  }
}

}  // namespace gufo::models::hy4_flash
