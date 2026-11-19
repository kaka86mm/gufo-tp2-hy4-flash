#ifndef GUFO_MODELS_HY4_FLASH_ENGRAM_HPP_
#define GUFO_MODELS_HY4_FLASH_ENGRAM_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "src/models/hy4_flash/config.hpp"

namespace gufo::models::hy4_flash {

/// Row ids and validity flags for one token's Engram n-gram hash. `ids` has
/// one entry per Engram column in the shared table; `valid` is zero only when
/// the current token has no n-gram at all (an image/embedding position). A
/// short history is padded, not invalidated, matching the reference.
struct EngramHash {
  std::vector<std::int32_t> ids;
  std::vector<float> valid;

  void Resize(std::size_t columns) {
    ids.resize(columns);
    valid.resize(columns);
  }
};

/// A rank's view of the F8_E4M3 Engram table. `data` points at the first row
/// of this rank's contiguous global-row range; rows outside the range are not
/// touched. The table is row-major with `head_dim` bytes per row.
struct EngramTableView {
  const std::uint8_t* data{nullptr};
  std::uint64_t first_row{0};
  std::uint64_t row_count{0};
  std::uint32_t head_dim{0};

  [[nodiscard]] bool Valid() const noexcept {
    return data != nullptr && head_dim != 0 && row_count != 0;
  }
  [[nodiscard]] bool OwnsRow(std::int32_t global_row) const noexcept {
    return global_row >= 0 &&
           static_cast<std::uint64_t>(global_row) >= first_row &&
           static_cast<std::uint64_t>(global_row) < first_row + row_count;
  }
  [[nodiscard]] const std::uint8_t* RowData(std::int32_t global_row) const noexcept {
    return data + (static_cast<std::uint64_t>(global_row) - first_row) * head_dim;
  }
};

/// Gathers one module's hash rows into `out` as `columns * head_dim` floats.
/// A row this rank does not own, or a column whose valid flag is zero, is
/// written as zeros. The result is the input to the fused engram_kv projection;
/// a TP2 rank therefore contributes only the columns whose table rows it holds.
void GatherEngramRows(const EngramTableView& table, const EngramHash& hash,
                      std::vector<float>* out);

/// The host-side n-gram hash. It owns the token map and the per-module
/// multipliers/bucket ranges, and is safe to call concurrently: all state is
/// immutable after construction.
class EngramHasher {
public:
  explicit EngramHasher(const Config& config);

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }
  [[nodiscard]] std::uint32_t columns() const noexcept { return columns_; }
  [[nodiscard]] std::uint32_t ngram() const noexcept { return ngram_; }
  [[nodiscard]] std::uint32_t modules() const noexcept { return modules_; }

  /// Hashes one token. `prior` holds up to `ngram - 1` preceding tokens in
  /// sequence order (oldest first); a shorter span is padded with the Engram
  /// pad token. `position` is the token's absolute position and selects how
  /// many entries of `prior` are real.
  void HashToken(std::uint32_t module, std::int32_t token,
                 std::span<const std::int32_t> prior,
                 std::uint32_t position, EngramHash* out) const;

  /// Hashes a whole contiguous batch. `tokens` are the new tokens and
  /// `history` the tokens immediately before them. `history` may be shorter
  /// than `tokens.size() + ngram - 1`; missing context is treated as padding.
  void HashBatch(std::uint32_t module, std::span<const std::int32_t> tokens,
                 std::span<const std::int32_t> history,
                 std::uint32_t first_position,
                 std::vector<EngramHash>* out) const;

  /// Converts one FP8 E4M3 (FN) byte to float. Exposed for the table loader.
  [[nodiscard]] static float Fp8E4M3ToFloat(std::uint8_t value) noexcept;

private:
  bool enabled_{false};
  std::uint32_t ngram_{0};
  std::uint32_t columns_{0};
  std::uint32_t heads_per_ngram_{0};
  std::uint32_t modules_{0};
  std::uint32_t pad_id_{0};
  std::vector<std::uint32_t> token_map_;
  std::vector<std::uint64_t> multipliers_;
  std::vector<std::uint64_t> offsets_;
  std::vector<std::uint64_t> vocab_sizes_;
};

}  // namespace gufo::models::hy4_flash

#endif  // GUFO_MODELS_HY4_FLASH_ENGRAM_HPP_
