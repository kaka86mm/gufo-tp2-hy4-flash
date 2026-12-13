#ifndef GUFO_MODELS_HY4_FLASH_DISTRIBUTED_IPC_COMM_HPP_
#define GUFO_MODELS_HY4_FLASH_DISTRIBUTED_IPC_COMM_HPP_

#include <cstdint>
#include <memory>
#include <string>

#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"

namespace gufo::models::hy4_flash::distributed {

struct IpcConfig {
  std::uint32_t rank{0};
  std::uint32_t world_size{2};
  int device_index{0};
  /// Shared channel name or key prefix (e.g. from bootstrap_host:port or
  /// HY4_IPC_CHANNEL). Both ranks must pass the same key.
  std::string channel_name;
  /// Force host-pinned POSIX SHM staging even if P2P is available.
  bool force_shm_staging{false};
  /// Exchange timeout in milliseconds.
  std::uint32_t timeout_ms{30000};
};

/// Creates a single-host two-rank HIP IPC/P2P communicator (with automatic
/// host-pinned POSIX shared-memory staging fallback when P2P peer access is
/// unavailable or force_shm_staging is true). Does not require libibverbs.
[[nodiscard]] std::shared_ptr<qwen38_flash_next::rocm::Communicator>
CreateIpcCommunicator(const IpcConfig& config, std::string* error);

}  // namespace gufo::models::hy4_flash::distributed

#endif  // GUFO_MODELS_HY4_FLASH_DISTRIBUTED_IPC_COMM_HPP_
