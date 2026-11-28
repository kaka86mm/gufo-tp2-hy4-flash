#ifndef GUFO_MODELS_HY4_FLASH_ENGRAM_NVME_HPP_
#define GUFO_MODELS_HY4_FLASH_ENGRAM_NVME_HPP_

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "src/models/hy4_flash/engram.hpp"

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::hy4_flash {

struct TensorRef;

struct EngramGatherStats {
  std::uint64_t requested_rows{0};
  std::uint64_t unique_rows{0};
  std::uint64_t bytes_read{0};
  std::uint64_t read_ops{0};
};

/// A rank's file-backed view of the F8_E4M3 Engram table. The table stays on
/// local NVMe; only the rows a batch hashes to are read into a pinned host
/// staging vector and decoded to float.
///
/// The gather batches and sorts every row id before reading, so repeated
/// n-grams cost one read and nearby rows share one pread. Rows outside this
/// rank's [first_row, first_row + row_count) range are emitted as zeros; the
/// caller's TP2 projection then sums the two ranks' partials.
class EngramNvmeStore {
public:
  ~EngramNvmeStore();

  EngramNvmeStore(const EngramNvmeStore&) = delete;
  EngramNvmeStore& operator=(const EngramNvmeStore&) = delete;

  /// `data_offset` is the first byte of the table payload inside `path`
  /// (GGUF tensor offset + shard data offset). The constructor validates that
  /// the requested row range lies inside the file.
  [[nodiscard]] static std::unique_ptr<EngramNvmeStore> Open(
      const std::string& path, std::uint64_t data_offset,
      std::uint64_t first_row, std::uint64_t row_count,
      std::uint32_t head_dim, std::uint32_t io_threads = 8,
      std::string* error_msg = nullptr);

  /// Same as Open(), but borrows an already-open file descriptor (the GGUF
  /// shard fd exposed by GgufMappedRegion). The store owns a dup().
  [[nodiscard]] static std::unique_ptr<EngramNvmeStore> OpenFd(
      int source_fd, std::uint64_t data_offset, std::uint64_t first_row,
      std::uint64_t row_count, std::uint32_t head_dim,
      std::uint32_t io_threads = 8, std::string* error_msg = nullptr);

  /// Opens the file-backed table from a bound GGUF tensor. The tensor must be
  /// the F8_E4M3 `per_layer_token_embd`, and its shard must be file-backed.
  [[nodiscard]] static std::unique_ptr<EngramNvmeStore> OpenFromTensor(
      const core::GgufReader& reader, const TensorRef& tensor,
      std::uint64_t first_row, std::uint64_t row_count,
      std::uint32_t io_threads = 8, std::string* error_msg = nullptr);

  [[nodiscard]] std::uint64_t first_row() const noexcept { return first_row_; }
  [[nodiscard]] std::uint64_t row_count() const noexcept { return row_count_; }
  [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }

  /// Gathers one module's hashes. `out` receives
  /// `hashes.size() * columns * head_dim` floats in token-major order.
  void GatherBatch(std::span<const EngramHash> hashes,
                   std::vector<float>* out,
                   EngramGatherStats* stats = nullptr) const;

  /// Same gather into caller-owned storage (for example a pinned staging
  /// buffer). `out` must hold exactly hashes.size()*columns*head_dim floats.
  void GatherBatch(std::span<const EngramHash> hashes, std::span<float> out,
                   EngramGatherStats* stats = nullptr) const;

  /// Drops this range from the page cache. Call periodically when the table
  /// is much larger than the memory budget; it does not affect correctness.
  void EvictPageCache() const;

  /// The table's disk sleeps after a few hundred milliseconds without a
  /// command and takes milliseconds to wake (6 ms measured on this
  /// deployment's NVMe, against 0.09 ms awake), and a gather pays it on its
  /// first uncached row. With a nonzero `period`, a thread reads the file's
  /// first page (the GGUF header, never a row) straight from the disk every
  /// `period` while gathers were asked for in the last two seconds: the disk
  /// stays awake for the whole of a request and sleeps between requests.
  /// False when the file cannot be read directly; gathers work as before.
  bool KeepAwake(std::chrono::milliseconds period);

private:
  EngramNvmeStore() = default;

  [[nodiscard]] static std::unique_ptr<EngramNvmeStore> Adopt(
      int fd, std::uint64_t data_offset, std::uint64_t first_row,
      std::uint64_t row_count, std::uint32_t head_dim,
      std::uint32_t io_threads, std::string* error_msg);
  void RunKeepAwake(std::chrono::milliseconds period);

  int fd_{-1};
  /// The same file opened O_DIRECT for the keep-awake reads.
  int direct_fd_{-1};
  void* keep_awake_buffer_{nullptr};
  std::thread keep_awake_thread_;
  std::atomic<bool> keep_awake_stop_{false};
  /// Steady-clock nanoseconds of the last gather with rows to read.
  mutable std::atomic<std::int64_t> last_gather_ns_{0};
  std::uint64_t data_offset_{0};
  std::uint64_t first_row_{0};
  std::uint64_t row_count_{0};
  std::uint32_t head_dim_{0};
  std::uint32_t io_threads_{1};
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_ENGRAM_NVME_HPP_
