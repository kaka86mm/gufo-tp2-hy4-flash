#pragma once

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/npu/npu.hpp"

namespace gufo::models::hy4_flash {

enum class Hy4NpuOp : std::uint8_t {
  kAttnGate = 0,
  kEngramKv = 1,
  kAttnWo = 2,
  kShexpGateUp = 3,  // stacked [gate_shexp(1536x3072); up_shexp(1536x3072)] -> [3072, 3072]
  kShexpDown = 4,    // down_shexp [3072, 1536]
  kRoutedUp = 5,     // routed_up [3072, 1536]
  kWqA = 6,          // wq_a [1024, 3072]
  kWqB = 7,          // wq_b [4096, 1024]
};

struct Hy4NpuTensorDesc {
  const void* q8_data{nullptr};
  gufo::core::GgmlType type{gufo::core::GgmlType::kF32};
  std::uint32_t rows{0};
  std::uint32_t cols{0};
};

struct Hy4NpuLayerConfig {
  bool is_swa{false};
  Hy4NpuTensorDesc attn_gate{};
  Hy4NpuTensorDesc engram_kv{};
  Hy4NpuTensorDesc wo{};
  Hy4NpuTensorDesc gate_shexp{};
  Hy4NpuTensorDesc up_shexp{};
  Hy4NpuTensorDesc down_shexp{};
  Hy4NpuTensorDesc routed_up{};
  Hy4NpuTensorDesc wq_a{};
  Hy4NpuTensorDesc wq_b{};
};

/// Dual-slot zero-copy XDNA2 BFP16 offload for prefill GEMMs (`attn_gate`,
/// `engram_kv`, and co-executed `wo`), plus a Stage-30 second weight arena for
/// the dense shared-expert / latent-QKV ops (`kShexpGateUp`, `kShexpDown`,
/// `kRoutedUp`, `kWqA`, `kWqB`).
///
/// Opens the NPU device and loads bfpgemm.xclbin at model load time without
/// allocating large DMA buffers. On the first eligible prefill chunk
/// (T >= 1024, after ram_admission finishes), lazily allocates the weight arena
/// (tiered up to <= 2 GiB) + 2 zero-copy BO staging slots and uploads weights
/// once via GPU Q8_0->bfp16ebs8 conversion.
class Hy4NpuOffload {
public:
  struct ChunkPolicy {
    bool enabled{false};
    bool swa_only{false};
    bool mla_only{false};
    bool engram_enabled{false};
    std::uint32_t min_op_rows{512u};
    std::uint32_t own_swa_max_rows{UINT32_MAX};
    std::uint32_t peer_swa_max_rows{UINT32_MAX};
    std::uint32_t own_mla_max_rows{UINT32_MAX};
    std::uint32_t peer_mla_max_rows{UINT32_MAX};
    std::uint32_t engram_min_rows{512u};
    std::uint32_t wo_max_rows{512u};
    std::uint32_t wo_min_total_rows{1536u};
    // Stage-30 Arena-2 (dense shared-expert / latent-QKV) toggles.
    bool shexp_enabled{false};
    bool routed_up_enabled{false};
    bool wqa_enabled{false};
    bool wqb_enabled{false};
    std::uint32_t shexp_max_rows{UINT32_MAX};
    std::uint32_t routed_up_max_rows{512u};
    std::uint32_t wqa_max_rows{512u};
    std::uint32_t wqb_max_rows{512u};
  };

  struct PendingJob {
    bool active{false};
    Hy4NpuOp op{Hy4NpuOp::kAttnGate};
    std::uint32_t layer_idx{0};
    const void* x_f16{nullptr};
    std::uint32_t total_rows{0};
    std::uint32_t npu_rows{0};
    std::uint32_t n{0};
    std::uint32_t k{0};
    int slot{-1};
  };

  static std::unique_ptr<Hy4NpuOffload> Open(
      std::span<const Hy4NpuLayerConfig> layers);

  ~Hy4NpuOffload();

  Hy4NpuOffload(const Hy4NpuOffload&) = delete;
  Hy4NpuOffload& operator=(const Hy4NpuOffload&) = delete;

  /// Evaluates per-chunk toggles (/tmp/hy4-no-npu, etc.) and lazily uploads the
  /// NPU weight arena if enabled and T meets the threshold.
  ChunkPolicy BeginChunk(std::uint32_t chunk_tokens);

  /// Queries whether `BeginChunk`'s policy wants NPU offload for a given op and
  /// returns how many rows [0, npu_rows) should execute on XDNA2.
  [[nodiscard]] std::uint32_t PlannedRows(const ChunkPolicy& policy,
                                          Hy4NpuOp op,
                                          std::uint32_t layer_idx,
                                          bool is_peer,
                                          std::uint32_t rows) const noexcept;

  /// Enqueues async GPU pack + background XDNA2 execution onto `slot` (0 or 1).
  /// `max_rows_override` (0 = use `PlannedRows`) bounds rows per job when a
  /// caller splits an op across both slots (e.g. `engram_kv` [0..1024) + tail).
  PendingJob Enqueue(const ChunkPolicy& policy, Hy4NpuOp op,
                     std::uint32_t layer_idx, int slot, bool is_peer,
                     const void* x_f16_dev, std::uint32_t rows,
                     hipStream_t gpu_stream = nullptr,
                     std::uint32_t max_rows_override = 0u);

  /// Waits for `job` (`kAttnGate`) on XDNA2 and launches the fused GPU
  /// sigmoid_mul epilogue for `job.npu_rows` rows into `out_gate_f16`.
  bool FinishAttnGate(PendingJob* job, const void* attn_proj, bool proj_is_half,
                      void* out_gate_f16, std::uint32_t* out_completed_rows,
                      hipStream_t gpu_stream = nullptr);

  /// Waits for `job` (`kEngramKv` or `kAttnWo`) on XDNA2 and unpacks BF16 tiles
  /// (+ optional `bias_f32`) directly into `out_f32`.
  bool FinishLinear(PendingJob* job, const float* bias_f32, float* out_f32,
                    std::uint32_t* out_completed_rows,
                    hipStream_t gpu_stream = nullptr);

  /// Waits for `job` (`kShexpGateUp`) on XDNA2 and launches the fused GPU
  /// SwiGLU epilogue (silu(gate) * up) writing FP16 [npu_rows, n/2] directly
  /// into `out_mid_f16`.
  bool FinishShexpGateUp(PendingJob* job, void* out_mid_f16,
                         std::uint32_t* out_completed_rows,
                         hipStream_t gpu_stream = nullptr);

  /// Waits for `job` (`kRoutedUp`, `kShexpDown`, etc.) on XDNA2 and unpacks
  /// BF16 tiles, ADDING (`out_f32[i] += val`) into `out_f32` (for residual
  /// accumulation such as `sh_out += routed_up(x)`).
  bool FinishLinearAdd(PendingJob* job, float* out_f32,
                       std::uint32_t* out_completed_rows,
                       hipStream_t gpu_stream = nullptr);

  /// Cancels/waits for any unfinished worker jobs at chunk boundary / error.
  void DrainAll() noexcept;

  /// Resident arena bytes (0 before lazy arena upload).
  [[nodiscard]] std::size_t ResidentBytes() const noexcept {
    return resident_bytes_.load(std::memory_order_acquire);
  }

  [[nodiscard]] bool Healthy() const noexcept {
    return !permanently_failed_.load(std::memory_order_acquire);
  }

private:
  static constexpr int kNumOps = 8;

  struct OpMeta {
    bool eligible{false};
    bool loaded{false};
    const void* q8_data{nullptr};
    /// Second weight half of a stacked op (`kShexpGateUp`: `up_shexp`).
    const void* q8_data2{nullptr};
    std::uint32_t n{0};
    std::uint32_t k{0};
    std::uint32_t b_words{0};
    std::size_t arena_offset{0};
    std::size_t arena_bytes{0};
    /// 0 = Tier-0 `arena_`, 1 = Stage-30 `arena2_`.
    std::uint8_t arena_idx{0};
  };

  struct LayerMeta {
    bool is_swa{false};
    OpMeta ops[kNumOps];
  };

  struct Slot {
    gufo::npu::Buffer a_bo;
    gufo::npu::Buffer c_bo;
    gufo::npu::Instructions ins;
    void* dev_a{nullptr};
    void* dev_c{nullptr};
    bool zero_copy_a{false};
    bool zero_copy_c{false};
    std::uint8_t* pin_a{nullptr};
    std::uint16_t* pin_c{nullptr};
    hipEvent_t ev_src_ready{nullptr};
    hipEvent_t ev_packed{nullptr};
    hipEvent_t ev_c_consumed{nullptr};
    bool c_consumed_armed{false};
    bool in_use{false};
    bool done{true};
    bool error{false};
  };

  struct WorkerJob {
    int slot{-1};
    std::uint32_t b_words{0};
    std::uint32_t rows{0};
    std::uint32_t n{0};
    std::uint32_t k{0};
    bool wait_c_consumed{false};
    bool zero_copy_a{false};
    bool zero_copy_c{false};
    std::uint8_t arena_idx{0};
  };

  struct InsKey {
    std::uint32_t b_words{0};
    std::uint32_t kb{0};
    std::uint32_t bands{0};
    std::uint32_t groups{0};
    bool operator==(const InsKey& o) const noexcept {
      return b_words == o.b_words && kb == o.kb && bands == o.bands &&
             groups == o.groups;
    }
  };

  struct InsKeyHash {
    std::size_t operator()(const InsKey& k) const noexcept {
      std::size_t h = std::hash<std::uint32_t>{}(k.b_words);
      h ^= std::hash<std::uint32_t>{}(k.kb) + 0x9e3779b9u + (h << 6) + (h >> 2);
      h ^= std::hash<std::uint32_t>{}(k.bands) + 0x9e3779b9u + (h << 6) +
           (h >> 2);
      h ^= std::hash<std::uint32_t>{}(k.groups) + 0x9e3779b9u + (h << 6) +
           (h >> 2);
      return h;
    }
  };

  Hy4NpuOffload() = default;

  std::size_t BuildTierLayout(bool allow_eng, bool allow_wo_swa,
                              bool allow_wo_mla,
                              std::size_t* out_max_layer_bytes,
                              std::uint32_t* out_loaded_ops);
  std::size_t BuildArena2Layout(bool allow_shexp, bool allow_routed_up,
                                bool allow_wqa, bool allow_wqb,
                                std::uint32_t* out_loaded_ops);
  bool EnsureArenaUploaded();
  std::span<const std::uint32_t> GetOrBuildInstructions(std::uint32_t b_words,
                                                        std::uint32_t bands,
                                                        std::uint32_t groups,
                                                        std::uint32_t k);
  void WorkerLoop();
  void CopyWorkerLoop(int helper_idx);
  void ParallelMemcpy(void* dst, const void* src, std::size_t bytes);

  std::vector<LayerMeta> meta_;
  std::size_t arena_bytes_{0};
  std::size_t arena2_bytes_{0};
  std::uint32_t eligible_ops_{0};

  gufo::npu::Device dev_;
  gufo::npu::Program prog_;
  gufo::npu::DispatchLibrary gen_;
  gufo::npu::Buffer arena_;
  gufo::npu::Buffer arena2_;
  Slot slots_[2];
  hipStream_t pack_stream_{nullptr};

  std::unordered_map<InsKey, std::vector<std::uint32_t>, InsKeyHash> ins_cache_;

  std::mutex init_mu_;
  std::atomic<bool> arena_ready_{false};
  std::atomic<bool> arena2_ready_{false};
  std::atomic<bool> permanently_failed_{false};
  std::atomic<std::size_t> resident_bytes_{0};

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<WorkerJob> queue_;
  bool stop_{false};
  std::thread worker_;

  // Persistent 3-thread helper pool (combined with worker_ = 4 threads) to
  // accelerate >= 2 MiB host<->BO copies when zero-copy is unavailable/disabled.
  static constexpr int kCopyHelpers = 3;
  std::mutex copy_mu_;
  std::condition_variable copy_cv_;
  bool copy_stop_{false};
  std::uint64_t copy_gen_{0};
  std::uint8_t* copy_dst_{nullptr};
  const std::uint8_t* copy_src_{nullptr};
  std::size_t copy_bytes_{0};
  std::atomic<int> copy_pending_{0};
  std::thread copy_workers_[kCopyHelpers];
};

}  // namespace gufo::models::hy4_flash
