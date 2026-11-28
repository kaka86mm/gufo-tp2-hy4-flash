#include "src/models/hy4_flash/engram_nvme.hpp"

#include "src/core/gguf_reader.hpp"
#include "src/models/hy4_flash/weights.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gufo::models::hy4_flash {
namespace {

constexpr std::uint64_t kMaxWindowBytes = 256 * 1024;
constexpr std::uint64_t kMaxGapBytes = 64 * 1024;
constexpr std::size_t kKeepAwakeBytes = 4096;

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

}  // namespace

EngramNvmeStore::~EngramNvmeStore() {
  keep_awake_stop_.store(true);
  if (keep_awake_thread_.joinable())
    keep_awake_thread_.join();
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

#if defined(__linux__)
  (void)posix_fadvise(fd, static_cast<off_t>(start),
                      static_cast<off_t>(bytes), POSIX_FADV_RANDOM);
#endif
  return store;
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
  last_gather_ns_.store(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count(),
      std::memory_order_relaxed);

  if (requested.size() >
      std::numeric_limits<std::size_t>::max() / head_dim_) {
    return;
  }
  std::vector<std::uint8_t> raw(requested.size() * head_dim_);
  // Four rows a worker: a decode pass asks for a few dozen rows, and a
  // thread each would cost more than the reads.
  const std::size_t workers =
      std::min<std::size_t>(io_threads_, (requested.size() + 3) / 4);
  std::vector<ReadStats> thread_stats(workers);
  std::vector<std::thread> threads;
  threads.reserve(workers);
  for (std::size_t worker = 0; worker < workers; ++worker) {
    threads.emplace_back([&, worker] {
      const std::size_t begin = requested.size() * worker / workers;
      const std::size_t end = requested.size() * (worker + 1) / workers;
      ReadStats local;
      std::vector<std::uint8_t> window;
      std::size_t index = begin;
      while (index < end) {
        const std::uint64_t window_start =
            static_cast<std::uint64_t>(requested[index]);
        std::uint64_t window_end = window_start + 1;
        std::size_t next = index + 1;
        while (next < end) {
          const std::uint64_t id = static_cast<std::uint64_t>(requested[next]);
          const std::uint64_t gap = (id - window_end) * head_dim_;
          const std::uint64_t width = (id - window_start + 1) * head_dim_;
          if (gap > kMaxGapBytes || width > kMaxWindowBytes) {
            break;
          }
          window_end = id + 1;
          ++next;
        }
        const std::uint64_t bytes = (window_end - window_start) * head_dim_;
        window.resize(static_cast<std::size_t>(bytes));
        const std::uint64_t offset =
            data_offset_ + window_start * head_dim_;
        if (PreadFull(fd_, window.data(), window.size(), offset, &local)) {
          for (std::size_t k = index; k < next; ++k) {
            const std::uint64_t id =
                static_cast<std::uint64_t>(requested[k]);
            std::memcpy(raw.data() + k * head_dim_,
                        window.data() + (id - window_start) * head_dim_,
                        head_dim_);
          }
        }
        index = next;
      }
      thread_stats[worker] = local;
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  for (const ReadStats& local : thread_stats) {
    local_stats.bytes_read += local.bytes_read;
    local_stats.read_ops += local.read_ops;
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
