#ifndef GUFO_MODELS_HY4_FLASH_DISTRIBUTED_TP_PARTITION_HPP_
#define GUFO_MODELS_HY4_FLASH_DISTRIBUTED_TP_PARTITION_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "src/models/hy4_flash/weights.hpp"

namespace gufo::models::hy4_flash::distributed {

/// Routed experts are split by their intermediate width, the same scheme as
/// the MiMo TP2 engine: every rank holds units [ff_begin, ff_begin+ff_count)
/// of every expert's gate/up rows and down columns. Each rank computes its
/// share for every selected expert and the MoE exchange sums the shares.
struct ExpertPartition {
  std::uint32_t rank{0};
  std::uint32_t world_size{1};
  std::uint32_t expert_ff{0};
  std::uint32_t ff_begin{0};
  std::uint32_t ff_count{0};

  [[nodiscard]] bool distributed() const noexcept { return world_size > 1; }
  [[nodiscard]] bool Valid() const noexcept {
    return expert_ff != 0 && world_size != 0 && rank < world_size &&
           expert_ff % world_size == 0 &&
           ff_count == expert_ff / world_size &&
           ff_begin == ff_count * rank;
  }
};

/// The Engram table is the largest single allocation (63.4 GB in the Q3_K
/// artifact). It is sharded by global row range, so each rank only maps and
/// faults its half. Hash ids stay global: a rank tests OwnsRow() and converts
/// with LocalRow() before gathering.
struct EngramPartition {
  std::uint64_t table_rows{0};
  std::uint32_t head_dim{0};
  std::uint32_t rank{0};
  std::uint32_t world_size{1};
  std::uint64_t row_begin{0};
  std::uint64_t row_count{0};

  [[nodiscard]] bool distributed() const noexcept { return world_size > 1; }
  [[nodiscard]] bool Valid() const noexcept {
    if (table_rows == 0 && head_dim == 0) {
      // Engram disabled: the plan still carries a valid rank identity.
      return world_size != 0 && rank < world_size && row_count == 0 &&
             row_begin == 0;
    }
    return table_rows != 0 && head_dim != 0 && world_size != 0 &&
           rank < world_size && table_rows % world_size == 0 &&
           row_count == table_rows / world_size &&
           row_begin == row_count * rank;
  }
  [[nodiscard]] bool OwnsRow(std::int32_t global_row) const noexcept {
    return global_row >= 0 &&
           static_cast<std::uint64_t>(global_row) >= row_begin &&
           static_cast<std::uint64_t>(global_row) < row_begin + row_count;
  }
  [[nodiscard]] std::uint32_t LocalRow(std::int32_t global_row) const noexcept {
    return static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(global_row) - row_begin);
  }
  /// Byte offset of this rank's first table row in the GGUF payload.
  [[nodiscard]] std::uint64_t TableByteOffset() const noexcept {
    return row_begin * head_dim;
  }
  [[nodiscard]] std::uint64_t TableBytes() const noexcept {
    return row_count * head_dim;
  }
};

struct TpPlan {
  ExpertPartition experts;
  EngramPartition engram;

  [[nodiscard]] bool Valid() const noexcept {
    return experts.Valid() && engram.Valid();
  }

  [[nodiscard]] static std::optional<TpPlan> Create(
      const Config& config, std::uint32_t rank, std::uint32_t world_size,
      std::string* error_msg);
};

/// Encoded bytes of the routed expert tensors and of this rank's share. The
/// local share must land on quantization-block boundaries because the runtime
/// slices the source encoding without re-quantizing.
struct RoutedWeightPlan {
  std::size_t full_encoded_bytes{0};
  std::size_t local_encoded_bytes{0};
};

[[nodiscard]] std::optional<RoutedWeightPlan> PlanRoutedBytes(
    const ModelWeights& weights, const ExpertPartition& partition,
    std::string* error_msg);

/// Per-rank residency estimate for the whole artifact. Expert tensors and
/// the Engram table are charged at their local share; every other tensor is
/// replicated on both ranks. This is an encoded-byte estimate; the device
/// uploader remains the authority on post-conversion memory.
struct ResidencyPlan {
  std::uint64_t full_bytes{0};
  std::uint64_t replicated_bytes{0};
  std::uint64_t expert_full_bytes{0};
  std::uint64_t expert_local_bytes{0};
  std::uint64_t engram_full_bytes{0};
  std::uint64_t engram_local_bytes{0};
  std::uint64_t local_bytes{0};
};

[[nodiscard]] std::optional<ResidencyPlan> PlanResidency(
    const ModelWeights& weights, const TpPlan& plan,
    std::string* error_msg);

}  // namespace gufo::models::hy4_flash::distributed

#endif  // GUFO_MODELS_HY4_FLASH_DISTRIBUTED_TP_PARTITION_HPP_
