#pragma once
// Hy4-Flash TP2 engine extracted from the standalone bring-up runner.
#include "src/models/hy4_flash/engine.hpp"
#include "src/models/hy4_flash/hy4_flags.hpp"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

#include "gufo/ext/experimental/state_memory.hpp"
#include "src/families/qwen/kernels/ops/prefill_fp16.hpp"
#include "src/models/hy4_flash/byte_pld.hpp"

extern "C" void qfn_mmq_set_routed_tile_cols(int cols);
extern "C" int hy4_f32_to_q8_0(const float* x, void* out,
                                 std::uint64_t elements, hipStream_t stream);
extern "C" int hy4_bf16_to_q8_0(const void* x, void* out,
                                 std::uint64_t elements, hipStream_t stream);
extern "C" int hy4_f16_to_q8_0(const void* x, void* out,
                                std::uint64_t elements, hipStream_t stream);
extern "C" int hy4_stage_partial_f16(const float* partial, void* send,
                                      std::uint32_t count,
                                      std::uint32_t* sums,
                                      std::uint32_t* arrivals,
                                      std::uint64_t* ready,
                                      std::uint64_t value);
extern "C" int hy4_add_rows_f16_peer(float* dst, const void* peer,
                                      std::uint32_t count);
extern "C" int hy4_gate(const void* peer, std::uint32_t payload_bytes,
                        std::uint64_t value, std::uint32_t max_tries,
                        std::uint32_t note, std::uint32_t* counters);
extern "C" int hy4_hc_norm_mix(const float* x, const float* w, float* out,
                               std::uint32_t tokens, std::uint32_t cols,
                               std::uint32_t rows, float eps);
extern "C" int hy4_hc_reduce_norm(const float* x, const float* weights,
                                  const float* weight, float* out,
                                  std::uint32_t hc, std::uint32_t hidden,
                                  std::uint32_t tokens, float eps);
extern "C" int hy4_hc_post_norm_mix(const float* residual, const float* block,
                                    const float* post, const float* w,
                                    float* out, float* mixes, std::uint32_t hc,
                                    std::uint32_t hidden, std::uint32_t tokens,
                                    std::uint32_t rows, float eps);
extern "C" int hy4_check_finite(const float* x, std::uint32_t n,
                                 unsigned int* flag);
extern "C" int hy4_spin_us(std::uint64_t micros);
extern "C" int hy4_noop();
extern "C" int hy4_copy_bytes(const void* src, void* dst, std::size_t bytes);
extern "C" int hy4_copy_floats(const float* src, float* dst, std::size_t count);
extern "C" int hy4_copy_if(const float* src, float* dst, std::size_t count,
                           const unsigned int* flag, unsigned int* noted,
                           unsigned int note);
extern "C" int hy4_recheck(const float* local, std::uint32_t count, int half,
                           const void* sums, std::uint64_t value,
                           std::uint32_t note, std::uint32_t* counters);
extern "C" int hy4_check_finite_half(const void* x, std::uint32_t n,
                                     unsigned int* flag);
// Probes per layer while HY4_NAN_CHECK is on; see PrefillChunk.
constexpr std::uint32_t kNanProbes = 16;
// Layers at most that HY4_NAN_FOCUS reads on every row.
constexpr std::uint32_t kFocusLayers = 8;
extern "C" int hy4_check_finite_note(const void* x, std::uint32_t n, int half,
                                     unsigned int* slots, std::uint32_t note,
                                     int* maxabs);

extern "C" int hy4_attn_prefill_masked(
    const float* q, const void* k_cache, const float* sinks,
    std::uint32_t n_tokens, std::uint32_t n, std::uint32_t q_pos0,
    const std::uint32_t* key_mask, std::uint32_t heads,
    std::uint32_t kv_width, std::uint32_t v_width, float scale, float* scores,
    float* out, hipStream_t stream);

extern "C" int hy4_attn_gemm_f32(const float* x, const float* w, float* out,
                                 std::uint32_t tokens, std::uint32_t rows,
                                 std::uint32_t cols, bool fast,
                                 hipStream_t stream);
extern "C" int hy4_f32_to_f16_flat(const float* src, void* dst,
                                   std::uint64_t count);
extern "C" int hy4_mla_prefill_f16(
    const void* q, const void* keys, std::uint32_t ring, std::int32_t lo,
    std::int32_t q_pos0, std::uint32_t window, const std::int32_t* sel,
    std::uint32_t n_sel, const float* sinks, float scale, float* out,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);
extern "C" int hy4_gemv(int type, const void* w, const float* x, float* y,
                        std::uint32_t m, std::uint32_t k, std::uint32_t n,
                        void* scratch, hipStream_t stream);
extern "C" std::uint64_t hy4_gemv_scratch_bytes(void);
extern "C" int hy4_gemv_swiglu(int type, const void* gate, const void* up,
                              const float* x, float* y, std::uint32_t m,
                              std::uint32_t k, float limit, std::uint32_t n,
                              void* scratch, hipStream_t stream);
extern "C" int hy4_gemv_pair(int type, const void* w1, float* y1,
                             std::uint32_t m1, const void* w2, float* y2,
                             std::uint32_t m2, const float* x, std::uint32_t k,
                             std::uint32_t n, void* scratch,
                             hipStream_t stream);
extern "C" int hy4_gemv_triple(int type, const void* w1, float* y1,
                               std::uint32_t m1, const void* w2, float* y2,
                               std::uint32_t m2, const void* w3, float* y3,
                               std::uint32_t m3, const float* x,
                               std::uint32_t k, std::uint32_t n, void* scratch,
                               hipStream_t stream);
extern "C" int hy4_gemv_gate(int type, const void* w, const float* x, float* y,
                             std::uint32_t m, std::uint32_t k, std::uint32_t n,
                             void* scratch, hipStream_t stream);
extern "C" int hy4_gemv_add(int type, const void* w, const float* x,
                            const float* add, float* y, std::uint32_t m,
                            std::uint32_t k, std::uint32_t n, void* scratch,
                            hipStream_t stream);
extern "C" int hy4_gemv_experts(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const float* x, std::uint32_t slots_per_x, const std::int32_t* ids,
    const float* route_w, float limit, float* y, std::uint32_t m,
    std::uint32_t k, std::uint32_t n_slots, std::uint32_t max_cols,
    hipStream_t stream);
extern "C" int hy4_f16_dense(int type, const void* w, const void* x,
                              void* out, std::uint32_t m, std::uint32_t n,
                              std::uint32_t k, std::uint32_t groups,
                              std::uint32_t io, hipStream_t stream);
extern "C" int hy4_f16_dense_attn_gate(int type, const void* w, const void* x,
                                        void* out, std::uint32_t m,
                                        std::uint32_t n, std::uint32_t k,
                                        std::uint32_t groups, std::uint32_t io,
                                        const float* proj, hipStream_t stream);
extern "C" int hy4_f16_dense_pair(int type, const void* w1, void* out1,
                                   std::uint32_t m1, const void* w2, void* out2,
                                   std::uint32_t m2, const void* x,
                                   std::uint32_t n, std::uint32_t k,
                                   std::uint32_t io, hipStream_t stream);
extern "C" int hy4_f16_dense_triple(int type, const void* w1, void* out1,
                                     std::uint32_t m1, const void* w2,
                                     void* out2, std::uint32_t m2,
                                     const void* w3, void* out3,
                                     std::uint32_t m3, const void* x,
                                     std::uint32_t n, std::uint32_t k,
                                     std::uint32_t io, hipStream_t stream);
extern "C" int hy4_f16_dense_add(int type, const void* w, const void* x,
                                  void* out, std::uint32_t m, std::uint32_t n,
                                  std::uint32_t k, std::uint32_t groups,
                                  std::uint32_t io, const float* add,
                                  hipStream_t stream);
extern "C" int hy4_f16_absorb_q_f16(const float* q_nope, const float* q_pe,
                                     const void* wk_b, std::uint32_t n_tokens,
                                     std::uint32_t heads, std::uint32_t nope,
                                     std::uint32_t kv_width, std::uint32_t rot,
                                     void* out_f16, hipStream_t stream);
extern "C" int hy4_f16_absorb_q_packed_f16(
    const float* q_packed, const void* wk_b, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t nope, std::uint32_t kv_width,
    std::uint32_t rot, const std::uint32_t* rope_pos, float rope_theta,
    void* out_f16, hipStream_t stream);
extern "C" int hy4_f16_absorb_q_packed_pos0_f16(
    const float* q_packed, const void* wk_b, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t nope, std::uint32_t kv_width,
    std::uint32_t rot, std::uint32_t pos0, float rope_theta, void* out_f16,
    hipStream_t stream);
extern "C" int hy4_f16_wv_b_f16(const float* attn, const void* wv_b,
                                std::uint32_t n_tokens, std::uint32_t heads,
                                std::uint32_t kv_width,
                                std::uint32_t v_head_dim, void* out_f16,
                                hipStream_t stream);
extern "C" int hy4_f16_routed(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, hipStream_t stream);
extern "C" int hy4_f16_routed_small(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, hipStream_t stream);
extern "C" int hy4_f16_routed_wide(
    int type, const void* w, const void* w_up, std::uint64_t expert_bytes,
    const void* x, std::uint32_t x_div, const std::int32_t* rows,
    const std::int32_t* bounds, const std::int32_t* tiles,
    std::uint32_t n_tiles, const float* route_w, float limit, void* y,
    std::uint32_t m, std::uint32_t k, int out_half, hipStream_t stream);
extern "C" int hy4_f16_routed_tiles_gpu(const std::uint32_t* counts,
                                        std::uint32_t n_experts,
                                        std::int32_t* tiles,
                                        std::uint32_t max_tiles,
                                        hipStream_t stream);
extern "C" int hy4_f16_routed_tiles_gpu_sized(const std::uint32_t* counts,
                                              std::uint32_t n_experts,
                                              std::uint32_t tile_slots,
                                              std::int32_t* tiles,
                                              std::uint32_t max_tiles,
                                              hipStream_t stream);

extern "C" int hy4_moe_grouped_ffn(const void* W, int q4, const void* xq_f32,
                                   void* xq_out, const std::int32_t* ids,
                                   std::int32_t* gidx, std::uint32_t* gcnt,
                                   float* out, int rows, int K, int n_pairs,
                                   int experts, int pairs_per_token,
                                   int n_act_rows, int act_div,
                                   hipStream_t stream);

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fcntl.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <gufo/ext/json.hpp>

#include "qfn_mmq.h"

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/snapshot_copy.hpp"
#include "src/core/hip/transfer_pool.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/distributed/tp_partition.hpp"
#include "src/models/hy4_flash/engram.hpp"
#include "src/models/hy4_flash/engram_nvme.hpp"
#include "src/models/hy4_flash/kernels/rocm/hy4_ops.hpp"

#ifndef HY4_STEP37_CAUSAL_OPS_DECLARED
#define HY4_STEP37_CAUSAL_OPS_DECLARED
extern "C" int hy4_dfly_mla_f16_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);
extern "C" int hy4_dfly_mla_q8kv_causal(
    const void* q_abs_f16, const void* block_kv_f16,
    const Hy4DflyMlaMeta12* meta, std::uint32_t n_sessions,
    std::uint32_t block_size, std::uint32_t ring, const float* sinks,
    float scale, float* out, std::uint32_t heads, std::uint32_t dk,
    std::uint32_t dv);
extern "C" int hy4_dfly_cells_causal(
    const std::int32_t* selected, std::uint32_t n_sel, std::uint32_t block,
    std::int32_t* cells, std::uint32_t stride);
#endif  // HY4_STEP37_CAUSAL_OPS_DECLARED

#ifndef HY4_STEP38_BATCH_GRAPH_OPS_DECLARED
#define HY4_STEP38_BATCH_GRAPH_OPS_DECLARED
extern "C" int hy4_f32_to_f16_flat_stream(const float* src, void* dst,
                                          std::uint64_t count,
                                          void* stream = nullptr);
extern "C" int hy4_dfly_slot_prep_batch_dev(
    const float* dfly_xn, const void* token_embd, std::uint32_t embd_type,
    std::uint32_t vocab, const float* hnorm, const float* enorm,
    const Hy4DflySlotMeta* dev_meta, std::uint32_t na,
    std::uint32_t block_size, std::uint32_t slot_k, std::uint32_t hidden,
    float eps, float* hs_out, float* cat_out, void* stream = nullptr);
// WARNING: hy4_dfly21_lc_*_dev return 0 on success and 1 on error.
extern "C" int hy4_dfly21_lc_argmax_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx, float* tp_buf, std::uint32_t tp_rank,
    void* stream = nullptr);
extern "C" int hy4_dfly21_lc_top2_dev(
    int type, const void* out_proj, const float* lc_low,
    const float* base_logits, const std::uint32_t* dev_base_rows,
    std::uint32_t rows, std::uint32_t tokens, std::uint32_t rank_cols,
    std::int32_t* out_idx1, float* out_val1, std::int32_t* out_idx2,
    float* out_val2, float* tp_buf, std::uint32_t tp_rank,
    void* stream = nullptr);
#endif  // HY4_STEP38_BATCH_GRAPH_OPS_DECLARED

#ifndef HY4_STEP41_HEAD_SCREEN_OPS_DECLARED
#define HY4_STEP41_HEAD_SCREEN_OPS_DECLARED
extern "C" std::size_t hy4_head_sketch_bytes(int type, std::uint32_t rows,
                                             std::uint32_t cols);
extern "C" int hy4_head_sketch_build(int type, const void* w,
                                     std::uint32_t rows, std::uint32_t cols,
                                     void* sketch,
                                     void* stream_ptr = nullptr);
extern "C" std::size_t hy4_head_screen_scratch_bytes(std::uint32_t rows,
                                                     std::uint32_t cols);
extern "C" int hy4_head_argmax_screened(
    int type, const void* w, const void* sketch, void* scratch,
    std::size_t scratch_bytes, const float* x, std::uint32_t rows,
    std::uint32_t tokens, std::uint32_t cols, std::int32_t* out_idx,
    float* tp_buf, std::uint32_t rank, void* stream_ptr = nullptr,
    std::uint32_t* out_rescored_blocks = nullptr);
#endif  // HY4_STEP41_HEAD_SCREEN_OPS_DECLARED

#include "src/models/hy4_flash/npu_offload.hpp"
#include "src/models/hy4_flash/suffix_automaton.hpp"
#include "src/models/hy4_flash/vision_encoder.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"
#include "src/models/hy4_flash/weights.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/communicator.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"

namespace hy4 = gufo::models::hy4_flash;
namespace tp = gufo::models::hy4_flash::distributed;
using Communicator = gufo::models::qwen38_flash_next::rocm::Communicator;
namespace qrocm = gufo::models::qwen38_flash_next::rocm;
using gufo::core::GgmlType;

namespace gufo::models::hy4_flash {

using gufo::models::hy4_flash::Hy4FileExists;

inline void Check(hipError_t status, const char* what) {
  if (status != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(status));
  }
}

inline void CheckKernel(int ok, const char* what) {
  if (ok == 0) {
    throw std::runtime_error(std::string("kernel failed: ") + what);
  }
}

inline bool Step41Enabled() {
  const char* v = std::getenv("HY4_NO_STEP41");
  if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  return !Hy4FileExists("/tmp/hy4-no-step41");
}

inline bool Step41HeadScreenEnabled() {
  if (!Step41Enabled()) return false;
  const char* v = std::getenv("HY4_NO_STEP41_HEAD_SCREEN");
  if (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) return false;
  return !Hy4FileExists("/tmp/hy4-no-step41-head-screen");
}

// The fused hyper-connection norm-and-mix kernel, unless an A/B asks for the
// separate norm and mix GEMM.
inline bool HcFused() {
  return std::getenv("HY4_NO_HC_FUSED") == nullptr &&
         !Hy4FileExists("/tmp/hy4-no-hc-fused");
}

// Layer dumps of every batch pass, for an A/B of a kernel change: while
// HY4_DUMP_BATCH_LAYERS is set or /tmp/hy4-dump-batch-layers exists.
inline bool Hy4DumpBatchLayers() {
  return std::getenv("HY4_DUMP_BATCH_LAYERS") != nullptr ||
         Hy4FileExists("/tmp/hy4-dump-batch-layers");
}

inline int LayerTraceTargetPos() {
  std::FILE* f = std::fopen("/tmp/hy4-layer-trace", "r");
  if (f == nullptr) return -1;
  int pos = -1;
  if (std::fscanf(f, "%d", &pos) != 1 || pos < 0) {
    pos = -1;
  }
  std::fclose(f);
  return pos;
}

// HY4_POISON_DEVICE: fill every device buffer the engine allocates with NaN
// (0x7F bytes are NaN as F32 and as F16), or with zeros as
// HY4_POISON_DEVICE=0. A kernel that reads a location nothing has written
// then fails the finiteness probes on every run, where stale memory fails
// only the runs whose garbage happens to be non-finite.
inline int Hy4PoisonByte() {
  static const int byte = [] {
    const char* mode = std::getenv("HY4_POISON_DEVICE");
    if (mode == nullptr) return -1;
    return (std::strcmp(mode, "0") == 0 || std::strcmp(mode, "zero") == 0)
               ? 0x00
               : 0x7f;
  }();
  return byte;
}

inline void PoisonDevice(void* ptr, std::size_t bytes) {
  const int byte = Hy4PoisonByte();
  if (ptr != nullptr && bytes != 0 && byte >= 0) {
    Check(hipMemset(ptr, byte, bytes), "device poison");
  }
}
struct DflyQ8Block {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(DflyQ8Block) == 34);

inline float DflyBf16ToFloat(std::uint16_t v) {
  const std::uint32_t bits = static_cast<std::uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return f;
}

// A mapped safetensors file; only BF16 tensors are read by the DFly2 loader.
class DflySafeTensors {
 public:
  ~DflySafeTensors() {
    if (map_ != MAP_FAILED) munmap(map_, size_);
  }
  bool Open(const std::string& path, std::string* error) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return Fail(error, "cannot open " + path);
    struct stat st {};
    if (fstat(fd, &st) != 0 || st.st_size < 8) {
      close(fd);
      return Fail(error, "cannot read " + path);
    }
    size_ = static_cast<std::size_t>(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map_ == MAP_FAILED) return Fail(error, "cannot map " + path);
    std::uint64_t header = 0;
    std::memcpy(&header, map_, 8);
    if (header > size_ - 8) return Fail(error, "bad safetensors header");
    data_ = static_cast<const std::uint8_t*>(map_) + 8 + header;
    try {
      header_ = gufo::json::parse(std::string_view(
          static_cast<const char*>(map_) + 8, header));
    } catch (const std::exception& e) {
      return Fail(error, std::string("bad safetensors header: ") + e.what());
    }
    return true;
  }
  [[nodiscard]] bool Has(const std::string& name) const {
    return header_.find(name) != nullptr;
  }
  // The tensor's own shape, for geometry the loader reads rather than checks.
  [[nodiscard]] bool Shape(const std::string& name,
                           std::vector<std::uint64_t>* dims) const {
    const gufo::json::Value* t = header_.find(name);
    if (t == nullptr || dims == nullptr) return false;
    const gufo::json::Value* shape = t->find("shape");
    if (shape == nullptr) return false;
    dims->clear();
    for (const auto& d : shape->items()) dims->push_back(d.as_size());
    return true;
  }
  // A window of a tensor's elements, for tensors too large to read whole.
  bool ReadSlice(const std::string& name, std::uint64_t offset,
                 std::uint64_t count, std::vector<float>* out,
                 std::string* error) const {
    const gufo::json::Value* t = header_.find(name);
    if (t == nullptr) return Fail(error, "missing tensor " + name);
    const std::string dtype = t->member_str("dtype");
    const bool f32 = dtype == "F32";
    if (!f32 && dtype != "BF16") return Fail(error, name + " is not BF16 or F32");
    const gufo::json::Value* dims = t->find("shape");
    const gufo::json::Value* offsets = t->find("data_offsets");
    if (dims == nullptr || offsets == nullptr) return Fail(error, "bad entry " + name);
    std::uint64_t total = 1;
    for (const auto& d : dims->items()) total *= d.as_size();
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    if (end - begin != total * (f32 ? 4 : 2) || offset > total ||
        count > total - offset ||
        data_ + end > static_cast<const std::uint8_t*>(map_) + size_)
      return Fail(error, "bad extent of " + name);
    out->resize(count);
    const std::uint8_t* src = data_ + begin + offset * (f32 ? 4 : 2);
    if (f32) {
      std::memcpy(out->data(), src, static_cast<std::size_t>(count) * 4);
      return true;
    }
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint16_t v;
      std::memcpy(&v, src + 2 * i, 2);
      (*out)[i] = DflyBf16ToFloat(v);
    }
    return true;
  }
  bool Read(const std::string& name,
            std::initializer_list<std::uint64_t> shape,
            std::vector<float>* out, std::string* error) const {
    const gufo::json::Value* t = header_.find(name);
    if (t == nullptr) return Fail(error, "missing tensor " + name);
    const std::string dtype = t->member_str("dtype");
    const bool f32 = dtype == "F32";
    if (!f32 && dtype != "BF16") {
      return Fail(error, name + " is not BF16 or F32");
    }
    const gufo::json::Value* dims = t->find("shape");
    const gufo::json::Value* offsets = t->find("data_offsets");
    if (dims == nullptr || offsets == nullptr ||
        offsets->items().size() != 2) {
      return Fail(error, "bad entry " + name);
    }
    std::vector<std::uint64_t> want(shape);
    if (dims->items().size() != want.size()) {
      return Fail(error, "unexpected shape of " + name);
    }
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (dims->items()[i].as_size() != want[i]) {
        return Fail(error, "unexpected shape of " + name);
      }
      count *= want[i];
    }
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    if (end - begin != count * (f32 ? 4 : 2) ||
        data_ + end > static_cast<const std::uint8_t*>(map_) + size_) {
      return Fail(error, "bad extent of " + name);
    }
    out->resize(count);
    const std::uint8_t* src = data_ + begin;
    if (f32) {
      std::memcpy(out->data(), src, static_cast<std::size_t>(count) * 4);
      return true;
    }
    for (std::uint64_t i = 0; i < count; ++i) {
      std::uint16_t v;
      std::memcpy(&v, src + 2 * i, 2);
      (*out)[i] = DflyBf16ToFloat(v);
    }
    return true;
  }
  // Raw BF16 words, for tensors that must stay at checkpoint precision.
  bool ReadBf16Raw(const std::string& name,
                   std::initializer_list<std::uint64_t> shape,
                   std::vector<std::uint16_t>* out,
                   std::string* error) const {
    const gufo::json::Value* t = header_.find(name);
    if (t == nullptr) return Fail(error, "missing tensor " + name);
    const std::string dtype = t->member_str("dtype");
    if (dtype != "BF16") return Fail(error, name + " is not BF16");
    const gufo::json::Value* dims = t->find("shape");
    const gufo::json::Value* offsets = t->find("data_offsets");
    if (dims == nullptr || offsets == nullptr ||
        offsets->items().size() != 2) {
      return Fail(error, "bad entry " + name);
    }
    std::vector<std::uint64_t> want(shape);
    if (dims->items().size() != want.size()) {
      return Fail(error, "unexpected shape of " + name);
    }
    std::uint64_t count = 1;
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (dims->items()[i].as_size() != want[i]) {
        return Fail(error, "unexpected shape of " + name);
      }
      count *= want[i];
    }
    const std::uint64_t begin = offsets->items()[0].as_size();
    const std::uint64_t end = offsets->items()[1].as_size();
    if (end < begin || end - begin != count * 2 ||
        data_ + end > static_cast<const std::uint8_t*>(map_) + size_) {
      return Fail(error, "bad extent of " + name);
    }
    out->resize(count);
    std::memcpy(out->data(), data_ + begin,
                static_cast<std::size_t>(count) * sizeof(std::uint16_t));
    return true;
  }

 private:
  static bool Fail(std::string* error, const std::string& what) {
    if (error != nullptr) *error = what;
    return false;
  }
  void* map_{MAP_FAILED};
  std::size_t size_{0};
  const std::uint8_t* data_{nullptr};
  gufo::json::Value header_;
};


inline std::uint32_t BlockSize(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
    case GgmlType::kF16:
    case GgmlType::kBF16:
    case GgmlType::kF8_E4M3:
      return 1;
    case GgmlType::kQ8_0:
      return 32;
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
    case GgmlType::kQ3_K:
    case GgmlType::kQ2_K:
      return 256;
    default:
      return 0;
  }
}

inline std::uint32_t BlockBytes(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return 4;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return 2;
    case GgmlType::kF8_E4M3:
      return 1;
    case GgmlType::kQ8_0:
      return 34;
    case GgmlType::kQ4_K:
      return 144;
    case GgmlType::kQ5_K:
      return 176;
    case GgmlType::kQ6_K:
      return 210;
    case GgmlType::kQ3_K:
      return 110;
    case GgmlType::kQ2_K:
      return 84;
    default:
      return 0;
  }
}

inline bool MmqMoeRawSupported(GgmlType type) {
  return type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
         type == GgmlType::kQ6_K || type == GgmlType::kQ8_0;
}

inline int MmqMoeRaw(GgmlType type, const void* w, const float* x,
                     const std::int32_t* ids, float* out, int m, int k,
                     int n_tokens, int n_experts, int n_used) {
  switch (type) {
    case GgmlType::kQ4_K:
      return qfn_mmq_q4_K_moe_raw(w, x, ids, out, m, k, n_tokens, n_experts,
                                  n_used, nullptr);
    case GgmlType::kQ5_K:
      return qfn_mmq_q5_K_moe_raw(w, x, ids, out, m, k, n_tokens, n_experts,
                                  n_used, nullptr);
    case GgmlType::kQ6_K:
      return qfn_mmq_q6_K_moe_raw(w, x, ids, out, m, k, n_tokens, n_experts,
                                  n_used, nullptr);
    case GgmlType::kQ8_0:
      return qfn_mmq_q8_0_moe_raw(w, x, ids, out, m, k, n_tokens, n_experts,
                                  n_used, nullptr);
    default:
      return -1;
  }
}

inline std::size_t RowBytes(GgmlType type, std::uint64_t elements) {
  const std::uint32_t block = BlockSize(type);
  const std::uint32_t bytes = BlockBytes(type);
  if (block == 0 || bytes == 0 || elements % block != 0) {
    throw std::runtime_error("unsupported quantized row");
  }
  return static_cast<std::size_t>(elements / block) * bytes;
}

inline std::uint32_t TypeCode(GgmlType type) {
  switch (type) {
    case GgmlType::kF32:
      return 0;
    case GgmlType::kF16:
      return 1;
    case GgmlType::kBF16:
      return 2;
    case GgmlType::kQ8_0:
      return 3;
    default:
      throw std::runtime_error("dense tensor is not a supported dense format");
  }
}

struct GpuBuffer {
  void* ptr{nullptr};
  std::size_t bytes{0};
  GpuBuffer() = default;
  explicit GpuBuffer(std::size_t n) : bytes(n) {
    Check(hipMalloc(&ptr, n == 0 ? 1 : n), "hipMalloc");
    PoisonDevice(ptr, n == 0 ? 1 : n);
  }
  ~GpuBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct DeviceTensor {
  void* data{nullptr};
  GgmlType type{GgmlType::kF32};
  std::uint32_t cols{0};
  std::uint32_t rows{0};
  std::uint32_t experts{1};
  [[nodiscard]] bool empty() const { return data == nullptr; }
  template <typename T>
  T* as() const { return static_cast<T*>(data); }
};

struct DeviceLayer {
  bool is_swa{false};
  bool dense_ffn{false};
  bool owns_indexer{false};
  std::uint32_t heads{0};
  int engram_index{-1};
  DeviceTensor attn_norm, attn_sinks, wq_a, q_a_norm, wq_b, wkv_a_mqa,
      kv_a_norm, wk_b, wv_b, wo, attn_gate, attn_post_norm;
  DeviceTensor ffn_norm, ffn_post_norm;
  DeviceTensor dense_gate, dense_up, dense_down;
  DeviceTensor router, router_f32, router_bias, routed_down, routed_up;
  DeviceTensor gate_exps, up_exps, down_exps;
  DeviceTensor gate_shexp, up_shexp, down_shexp;
  DeviceTensor engram_kv, engram_kv_b, engram_gate, engram_lookup_norm,
      engram_pre_gamma, engram_hc_scale;
  DeviceTensor hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn,
      hc_ffn_base, hc_ffn_scale;
  DeviceTensor nextn_eh_proj, nextn_enorm, nextn_hnorm, nextn_shared_head_norm;
  DeviceTensor indexer_attn_k, indexer_k_norm, indexer_kpool_value,
      indexer_kpool_gate, indexer_kpool_ape, indexer_kpool_norm,
      indexer_attn_q_b, indexer_proj;
};

struct DflyLayer {
  DeviceTensor attn_norm, q_a, q_a_norm, q_b, kv_a, kv_a_norm, wk_b, wv_b,
      gate, o, o_tp, post_proj_norm, sinks;
  DeviceTensor ffn_norm, ffn_gate, ffn_up, ffn_down, ffn_down_tp;
  // Step 30 Track 1B: Q4_K mirrors of the five large backbone matrices (and
  // of the two TP2-sliced copies), populated once at load time and kept
  // beside the Q8_0 originals so `/tmp/hy4-no-step30-dfly-q4k` can flip the
  // drafter back to Q8_0 in the same boot. Every one of these has
  // `cols % 256 == 0`, so a Q4_K row is exactly `(cols / 256) * 144` bytes and
  // the existing per-row slicing keeps working through `RowBytes(type, cols)`.
  DeviceTensor gate_q4k, o_q4k, o_tp_q4k, ffn_gate_q4k, ffn_up_q4k,
      ffn_down_q4k, ffn_down_tp_q4k;
  // MoE drafter layers (the published DFly2-B6): a sigmoid router over
  // `experts`, a latent bottleneck, fused gate/up expert rows and a shared
  // expert; `combine_norm` replaces the plain residual.
  bool moe{false};
  DeviceTensor moe_router, moe_bias, moe_gate_up, moe_down, moe_routed_down,
      moe_routed_up, moe_shared_gate, moe_shared_up, moe_shared_down,
      moe_combine_norm;
  std::uint32_t moe_experts{0}, moe_used{0}, moe_latent{0}, moe_ff{0};
  float moe_scale{1.0F};
};

struct IndexerState {
  float* iv{nullptr};
  float* ig{nullptr};
  float* pool{nullptr};
  __half* pool_f16{nullptr};
  float* pool_norm{nullptr};
  std::uint32_t pool_count{0};
  std::uint32_t pool_f16_synced{0};
};


// Rows of target-indexer selections the DFly2 drafter can read after a pass
// (the reference keeps the last 16). The frontier row is selected after a
// verify batch accepts only a prefix.
constexpr std::uint32_t kHy4DflyTapRows = 16;

// Rows a session backs past its frontier: one attention tile, the most a
// kernel reads beyond the keys it has.
constexpr std::uint32_t kStateMarginTokens = 32;

// ---- Step 26 Track 1B: Q8_0 MLA K/V rows ---------------------------------
// A Q8 row is a fixed 672 bytes (int8 qs[512], 16 group scales, 64 FP16 RoPE
// keys). SWA layers and a Q8-disabled boot keep the 1152-byte FP16 row.
constexpr std::size_t kQ8KvRowBytes = 672u;
// Sessions one batched decode pass may carry. Sized by the Q8 block reader
// (`Hy4DflyMlaMeta12`), the batched verify rows and the runner's width caps;
// both the DFly2 kernels (`Hy4DflyMlaMeta`/`hy4_dfly_slot_prep_batch`) and the
// Q8 block reader accept up to 16 after Step 44.
constexpr std::uint32_t kMaxBatchSessions = 16;

struct Hy4Engine::State {
  ~State() {
    if (rope_images_dev != nullptr) (void)hipFree(rope_images_dev);
  }
  // Step 44 Track 44A: cache-adapter mutation hooks. on_overwrite is called
  // before any KV/indexer row in [first_tok, end_tok) may be written;
  // on_reset before Reset or BeginRowRestore replaces the state.
  std::function<void(std::size_t, std::size_t)> on_overwrite;
  std::function<void()> on_reset;
  std::vector<IndexerState> indexers;
  std::vector<void*> kv_cache;
  std::vector<std::int32_t> tokens;
  mutable std::vector<std::int32_t> token_scratch;
  std::uint64_t restored_tokens{0};
  // The K/V rows of the full-attention layers, one segment each, and the
  // indexer pool rows. kv_cache[il] and indexers[il].pool point into them.
  std::shared_ptr<gufo::mem::Region> kv_region;
  std::shared_ptr<gufo::mem::Region> pool_region;
  std::shared_ptr<gufo::mem::Region> pool_f16_region;
  // Pages of the two regions against the sessions' shared budget; null
  // where the regions are allocated whole.
  std::shared_ptr<gufo::mem::StateAccount> account;
  // DFly2 draft taps: one cell list per target layer and pass row.
  std::vector<std::int32_t*> dfly_taps;
  std::vector<std::uint8_t> dfly_tap_has_sel;
  std::uint32_t dfly_tap_stride{0};
  std::uint32_t dfly_tap_rows{0};
  std::uint32_t dfly_tap_row{0};
  std::uint32_t dfly_tap_base{0};
  std::uint32_t dfly_batch_row{0};
  // Per-session hidden row (post output_norm) the MTP/DFly2 drafter consumes.
  float* spec_h{nullptr};
  bool spec_valid{false};
  bool restored_spec_valid{false};
  std::vector<float> restored_logits;
  // Per-request vision prompt, lazy encoded ViT outputs, and M-RoPE layout.
  std::shared_ptr<const Hy4VisionPrompt> vision_prompt;
  std::vector<std::shared_ptr<const Hy4VisionEncoder::Embedding>> encoded_images;
  Hy4RopeLayout rope;
  std::uint32_t rope_prefix_len{0};
  std::int32_t rope_delta{0};
  Hy4DeviceImageGrid* rope_images_dev{nullptr};
  std::uint32_t rope_images_cap{0};
  std::uint32_t rope_images_count{0};
  // Step 15 incremental CPU context N-gram suffix index for zero-cost hybrid
  // prompt-lookup speculation (lazily allocated on first speculative step).
  static constexpr std::uint32_t kNgramBuckets = 16384u;
  std::vector<std::int32_t> ngram_head;
  std::vector<std::int32_t> ngram_prev;
  std::uint32_t ngram_indexed{0};
  std::uint32_t ngram_crc_pos{0};
  std::uint32_t tokens_crc_acc{2166136261u};
  std::uint32_t tokens_crc6{0};
  std::int32_t ngram_last_tok{-1};
  std::uint32_t pld_cooldown{0};
  std::uint32_t pld_streak{0};
  std::uint32_t pld_fail_shift{0};
  bool pld_just_broke_streak{false};
  std::uint32_t spec_acc_ema_milli{3200u};
  SessionSam sam;
  // Step 43 Track A: byte-aligned token-healing PLD index over this session.
  SessionByteIndex byte_pld;
  // Step 26 boundary fix: per-state staging buffer for batched decode commits
  // on Rank 0 so concurrent 2..12-session batches flush contiguous >= 32-token
  // blocks into shared_corpus_ instead of fencing every 2-5 tokens with -1.
  std::vector<std::int32_t> corpus_buf;
  std::uint64_t corpus_buf_base{0};
  // Step 32 transient in-pass checkpoint capture: the absolute positions of the
  // last pass's captured boundaries, each boundary's packed PrivateState bytes,
  // and the boundary CopyPrivateOut currently exposes (set by
  // SetCaptureBoundary, cleared at the next pass/reset).
  std::vector<std::uint32_t> in_pass_positions;
  std::vector<std::vector<std::byte>> in_pass_privates;
  std::optional<std::size_t> capture_boundary_index;

  [[nodiscard]] bool HasVisionRope() const noexcept {
    return rope_images_count > 0;
  }
  [[nodiscard]] Hy4DeviceRope DeviceRope() const noexcept {
    return {rope_images_dev, rope_images_count, rope_prefix_len, rope_delta};
  }
  [[nodiscard]] std::uint32_t TextRopePos(std::uint32_t physical) const noexcept {
    const std::int64_t shifted = static_cast<std::int64_t>(physical) + rope_delta;
    return shifted > 0 ? static_cast<std::uint32_t>(shifted) : 0U;
  }
};

struct Hy4Engine::Impl {
  struct EngramPrefetch {
    std::vector<hy4::EngramHash> hashes;
    std::vector<float> rows;
    std::vector<float> valid;
    float* pinned_rows{nullptr};
    std::size_t rows_count{0};
    float* pinned_valid{nullptr};
    std::size_t valid_count{0};
    hipEvent_t upload_ev{nullptr};
    hy4::EngramGatherStats stats;
    std::promise<void> ready;
    std::shared_future<void> ready_future;
    double gather_ms{0.0};
  };

  struct PinnedEngramSlot {
    float* rows{nullptr};
    std::size_t rows_cap{0};
    float* valid{nullptr};
    std::size_t valid_cap{0};
    hipEvent_t ev{nullptr};
  };

  // Step 34 Track 1: W1 adds rope_delta to the commit metas; keep compiling
  // against the pre-W1 header and activate it automatically after merge.
  template <typename Meta>
  static void SetCommitRopeDelta(Meta& meta, std::int32_t delta) {
    if constexpr (requires { meta.rope_delta; }) meta.rope_delta = delta;
  }
  template <typename Meta>
  static void SetCommitBatchRopeDelta(Meta& meta, std::uint32_t session,
                                      std::int32_t delta) {
    if constexpr (requires { meta.rope_delta[session]; }) {
      meta.rope_delta[session] = delta;
    }
  }

 public:
  Impl(std::string model_path, std::uint32_t rank, std::uint32_t world,
       std::uint32_t context, std::uint32_t layers, std::uint32_t pad_gib,
       std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm,
       std::string vision_model_path, std::uint32_t vision_max_pixels);

  ~Impl();

  void Load();

  bool EnsureF16Ar(std::uint32_t count);

  void StageQueued(const Communicator::QueuedPartial& queued,
                   float* device, std::uint32_t count);

  // The block sums a staged partial carries right after its payload.
  static std::uint32_t* SumsOf(void* send, std::size_t bytes);

  void FinishQueued(const Communicator::QueuedPartial& queued, float* device,
                    std::uint32_t count);

  // Starts the exchange of `count` floats of `data` and returns: the stream
  // stages the partial as ExchangeStage does, in F16 when `half` is set, and
  // only FinishSliced holds it.
  //
  // Order on the stream: the add of exchange k - 2 before the stage of
  // exchange k, see ProjectOutSliced.
  void StartSliced(float* data, std::uint32_t count,
                   Communicator::QueuedPartial* queued, bool half,
                   hipEvent_t profile[4] = nullptr);

  // Holds the stream until the peer partial of a staged exchange has
  // arrived, then adds it.
  void FinishSliced(const Communicator::QueuedPartial& queued, float* data,
                    std::uint32_t count, bool half, int site,
                    hipEvent_t profile[4] = nullptr);

  // The attention output of a prompt pass: the value projection, its gate
  // and the output projection slice by slice, a slice's all-reduce in flight
  // while the next slice multiplies. Projected whole, the pass gave the
  // exchange its full row count and then waited for all of it; slice by
  // slice the wire time of every slice but the last two hides under the
  // projection of the slices behind it. The slices follow the chunks
  // AllReduce would exchange the pass in, each in the precision AllReduce
  // gives its chunk, and each element is summed exactly as AllReduce sums
  // it (this rank's float with the peer's half): the same bits as the
  // whole-row exchange.
  //
  // Two exchanges in flight, never three. Sending exchange k hands the peer
  // the receive window of exchange k + 1, which is exchange k - 2's window
  // (see Communicator), and the worker sends k once the stream has staged
  // k: so the add of k - 2 has to be queued before the stage of k. That is
  // the loop's order: slice s is projected, slice s - 2 is added, slice s
  // is staged. Staging a third exchange before the first is added would
  // hand its window over unread, for the peer's fourth exchange to
  // overwrite.
  void LogLayerTrace(const char* tag, const char* mode, std::uint32_t pos,
                     std::uint32_t T, std::uint32_t il, const float* d_row,
                     std::uint32_t n);

  bool ProjectAttnGateOnly(const DeviceLayer& l, std::uint32_t rows,
                           std::size_t v_off, std::size_t heads_off,
                           std::uint32_t hidden, std::uint32_t layer_v_dim,
                           std::uint32_t v_head, const void* gate_f16,
                           bool allow_wv_f16, bool heads_is_half);

  void RunAttnWoRows(const DeviceLayer& l, std::uint32_t rows,
                     const void* gate_f16, float* out_f32,
                     std::uint32_t layer_v_dim, std::uint32_t hidden,
                     int npu_wo_slot);

  void ProjectAttnOutRows(const DeviceLayer& l, std::uint32_t rows,
                          std::size_t h_off, std::size_t v_off,
                          std::size_t heads_off, std::uint32_t hidden,
                          std::uint32_t layer_v_dim, std::uint32_t v_head,
                          const float* gate_in, const void* gate_q8,
                          const void* gate_f16, bool allow_wv_f16,
                          bool heads_is_half = false, int npu_wo_slot = -1);

  void ProjectOutSliced(const DeviceLayer& l, std::uint32_t T,
                        std::uint32_t hidden, std::uint32_t layer_v_dim,
                        std::uint32_t v_head, const float* gate_input,
                        const void* gate_input_f16 = nullptr);

  // The exchange chunk size. The RDMA receive window is smaller than a
  // 1024-token engram batch's reduce buffer, and the USB4 write-striping path
  // has a sharp large-message cliff, so the best size is a deployment
  // property; the file is re-read at most every quarter second.
  /// The largest partial one exchange carries, in floats. Read once: the
  /// number decides how a reduce is sliced, so it is wire format. Two ranks
  /// that read different values post different exchanges under the same
  /// operation ids and poison the communicator, which used to happen when one
  /// host's file changed while the pair ran.
  std::uint32_t ArChunkFloats();

  /// Diagnostics that read whole buffers must not change the exchange plan:
  /// the plan is wire format, and one rank running with a probe armed while
  /// the other does not would post different exchanges for the same ids.
  /// Kept as a named predicate so the remaining, shared inputs are explicit.
  [[nodiscard]] bool SlicedExchangeEligible(std::uint32_t rows,
                                            std::uint32_t min_rows);

  // Where an exchange comes from, for the in-situ profile below.
  enum ArSite {
    kArAttnOut = 0,  // the attention output of a batched pass
    kArEngram,       // the Engram projection
    kArSync,         // draft counts and ids, rank 0's to rank 1
    kArLogits,       // the output head
    kArLatent,       // the MoE latent, staged before the shared expert runs
    kArAttnRow,      // the attention output of a one-row pass
    kArLatentRow,    // the MoE latent of a one-row pass
    kArSites
  };
  static constexpr const char* kArSiteNames[kArSites] = {
      "attn-out", "engram", "sync", "logits", "latent", "attn-row",
      "latent-row"};

  [[nodiscard]] bool UseArF16(int site, std::uint32_t count) const;

  // A count in /tmp/hy4-ar-profile (read at most every quarter second, then
  // consumed) starts a profile of that many exchanges.
  void ArmArProfile();

  // In-situ exchange profile, GUFO_AR_PROFILE=<exchanges> or a count in
  // /tmp/hy4-ar-profile: GPU events around the stage and the wait of that
  // many exchanges, read back once the stream has passed them, so the pass
  // keeps its own timing. One line when the last sample has been read, with
  // every exchange's site (ArSite) and size class: how many, the stage, the
  // wait per exchange, the wait in all, and the longest wait. The wait is
  // the wait kernel's own time (wait_start to wait_end): in a sliced pass
  // the stream does other work between a slice's stage and its wait, and
  // that time is the queue, printed apart.
  struct ArSample {
    hipEvent_t start;
    hipEvent_t stage_end;
    hipEvent_t wait_start;
    hipEvent_t wait_end;
    int bucket;
    int site;
  };

  void DrainArProfile();

  // The profile events of one exchange, when a profile is armed: four
  // events, the first recorded now, before the stage.
  void ArmExchange(hipEvent_t profile[4]);

  // The last event of the exchange `profile`, recorded now, after its add.
  void CloseExchange(hipEvent_t profile[4], int site, std::uint32_t count);

  // One queued exchange of `count` floats of `data` over one rail. Hidden-space
  // reductions exchange the peer partial as F16, which halves the RDMA bytes;
  // the local partial stays F32.
  struct Exchange {
    Communicator* comm;
    Communicator::QueuedPartial queued;
    float* data;
    std::uint32_t count;
    bool half;
    // Probe bookkeeping: the layer times 128, plus the chunk's rank in it.
    std::uint32_t note;
    // The probe switches and the pause, as they were when this was queued.
    bool probe_before;
    bool probe_after;
    std::uint64_t settle_us;
    // The gate switch, as it was when this was queued.
    bool gate;
    // What runs right before the stage: an empty launch, a pause, both.
    bool pre_noop;
    std::uint64_t pre_us;
    // The recheck switch, as it was when this was queued.
    bool recheck;
    // For an Engram reduce, the chunk's rank in it; else -1.
    std::int32_t engram_chunk;
    int site = -1;
  };

  // All-reduce probes, while HY4_NAN_CHECK is on: per exchange the local
  // partial as staged, the peer partial as it arrived, then their sum, each a
  // flag with the first bad note and element, and the largest |value| the
  // local side ever staged. Nothing runs between the wait and the add unless
  // a pause is asked for, as that alone was seen to hide the fault.
  static constexpr std::uint32_t kArProbeSlots = 10;

  // Hot switches, read at most every quarter second: /tmp/hy4-ar-probes
  // holds a mask, 1 for the probe of the local partial before its stage and
  // 2 for those of the peer partial and the sum after the add;
  // /tmp/hy4-ar-settle-us holds a pause, in
  // microseconds, between the wait and the add; /tmp/hy4-ar-gate holding 1
  // checks every peer partial against the sender's block sums before the
  // add, with /tmp/hy4-ar-gate-tries the most reads one block takes.
  void ArmArProbes();

  // The recheck's counters: see hy4_recheck.
  void ResetRecheckCounters();

  // Prints the blocks whose values differed under the stage kernel, and the
  // blocks that did not read the same twice, then re-arms the counters.
  void ReportRecheck(const char* where);

  // Engram exchanges keep what arrived and what they added, and an Engram
  // layer whose gate made a row non-finite keeps its buffers too, all for a
  // look once the chunk ends. /tmp/hy4-engram-copy holding 1 turns it on.
  static constexpr std::uint32_t kEngramDumpChunks = 24;

  bool EngramDumpReady(std::uint32_t chunk_floats);

  // After an Engram chunk's add: what arrived, and the sum it went into.
  void EngramDumpChunk(const Exchange& exchange);

  // With an Engram layer's gate done and its probe enqueued: keep the
  // layer's buffers if that probe found a row non-finite.
  void EngramKeepLayer(std::uint32_t il, std::uint32_t count);

  // Writes what an Engram layer kept to a new directory under ~/gufo-ops/hy4,
  // then forgets it.
  void EngramDumpWrite(std::uint32_t T);

  // A small hot-switch file holding one integer, or `fallback`.
  static int ArSwitch(const char* path, int fallback);

  void ResetArProbes();

  // The gate's counters, eight words: see hy4_gate.
  static constexpr std::uint32_t kGateWords = 8;

  void ResetGateCounters();

  // Prints what the gate had to do since its last report, then resets it.
  void ReportGate(const char* where);

  // Prints the all-reduce probes when any of them tripped, or the largest
  // staged value for a prefill chunk, then re-arms them.
  void ReportArProbes(const char* where);

  // Queues the exchange and stages the partial into the RDMA window, the
  // registered MR the worker sends from. Returns without waiting.
  void ExchangeStage(Exchange& exchange);

  // Holds the stream until the peer partial has arrived, then adds it.
  void ExchangeFinish(const Exchange& exchange);

  void ExchangeChunk(float* data, std::uint32_t count,
                     std::int32_t engram_chunk, int site);

  // The all-reduce of `device`: exchanged in place, chunk for chunk, each
  // chunk staged, waited for and added. `site` names the caller for the
  // exchange profile.
  void AllReduce(float* device, std::uint32_t count, int site,
                 std::int32_t engram_layer = -1);

  bool AllReduceDeferAdd(float* device, std::uint32_t count, int site,
                         const void** peer_out, int* peer_mode_out);

  // Step 43 Track D: host-side TP2 all-reduce for small rank-0 control packets
  // and fused DFly2 output-head slots. Only used when the communicator provides
  // a host implementation and the regular GPU exchange path is quiescent.
  bool CanUseHostAr(std::uint32_t count, int site) const;

  bool TryAllReduceHost(float* host_ptr, std::uint32_t count, int site,
                        hipStream_t drain_stream = nullptr);

  void AllReduceHostSpan(float* host_ptr, std::uint32_t count, int site,
                         float* fallback_dev_buf, const char* upload_label,
                         const char* download_label);

  void AllReduceDeviceToPinnedHost(float* dev_buf, float* pinned_host,
                                   std::uint32_t count, int site,
                                   hipStream_t prod_stream,
                                   const char* download_label);

  void StartOverlappedAllReduce(float* device, std::uint32_t count,
                                Communicator::QueuedPartial* queued);

  void FinishOverlappedAllReduce(float* device, std::uint32_t count,
                                 const Communicator::QueuedPartial& queued);

  void Prefill(State& state, std::span<const int> tokens, bool want_logits,
               std::span<const std::uint32_t> capture_boundaries = {});
  void SetCaptureBoundary(State& state, std::size_t index);
  void ClearCaptureBoundary(State& state) noexcept;
  void PrefillBatch(std::span<State*> states, std::span<const int> tokens,
                    std::vector<std::int32_t>* argmax,
                    std::span<const std::uint32_t> positions = {});

  /// One pass over rows that may belong to different states, several rows of
  /// one state allowed: a prefill slice (consecutive positions of one state)
  /// beside one decode row per other state. `PrefillBatch` is this call with
  /// one row per state.
  void PrefillBatchRows(std::span<State*> states,
                        std::span<const int> tokens,
                        std::span<const std::uint32_t> state_indices,
                        std::span<const std::uint32_t> positions,
                        std::vector<std::int32_t>* argmax,
                        bool need_full_logits = false,
                        std::uint32_t argmax_first = 0,
                        bool rank0_only_logits = false,
                        bool want_prefill_logits = false,
                        std::span<const std::uint32_t> capture_boundaries = {});

  /// Step 27: one pass that advances several prompt slices. Every slice's rows
  /// are consecutive, so the pass rows are `[slice0 rows][slice1 rows]...` and
  /// `b_hc_state_` holds one output row per pass row. The slices that reach
  /// their prompt's end get the output head on their last row, which is what
  /// lets two prompts prefill in one pass instead of two.
  void PrefillBatchMulti(
      std::span<State*> states, std::span<const int> tokens,
      std::span<const std::uint32_t> state_indices,
      std::span<const std::uint32_t> positions,
      std::span<const std::uint32_t> finish_state_indices,
      std::span<const std::uint32_t> finish_last_rows,
      std::vector<std::vector<float>>* out_logits);

  void SaveBatchSpecRow(State& state, std::uint32_t row);

  std::size_t StateTokenCount(const State& state) const;
  bool HasSpecHidden(const State& state) const;
  bool HasVisionPrompt(const State& state) const;

  void PrepareBatchSpecState(State& state, std::uint32_t rows);

  void CommitBatchSpecState(State& state, std::size_t keep,
                            std::uint32_t accepted,
                            bool allow_corpus = true);
  void CopyBatchLogits(std::size_t tokens, std::span<float> out) const;
  void CopyBatchLogitsRange(std::size_t row_offset, std::size_t rows,
                            std::span<float> out) const;
  void SyncBatchVerifyDecisions(
      std::span<Hy4Engine::BatchVerifyDecision> decisions);

  // ---- Step 28 Track 2: C=2..6 Batched Mini-Tree Speculative Decoding ----
  bool CanDflyBatchTree() const;

  bool StateHasVisionRope(const State& state) const;

  // Step 34 Track 1: an image that has not been encoded yet and whose token
  // span overlaps the queried window is still pending (unsafe for 1D RoPE or
  // tree verification until all of its tokens are behind the cursor).
  std::optional<std::size_t> FirstUnencodedImageOffsetInSpan(
      const State& state, std::size_t offset, std::size_t count) const;

  bool HasUnencodedImageInSpan(const State& state, std::size_t offset,
                               std::size_t count) const;

  // Pure rank-symmetric geometry check (never reads rank-local /tmp files, so
  // callers may safely use it before a TP2 collective gate; the live Step 34
  // toggle is evaluated on Rank 0 inside SyncRank0Flag / SyncRank0Int).
  bool PostImageTreeSafe(const State& state) const;

  void SetNextVerifyLogitRows(std::span<const std::uint32_t> row_indices);

  void SyncBatchTrees(std::span<int> firsts,
                      std::span<Hy4Engine::DraftTree> trees);

  void SyncBatchTreeDecisions(
      std::span<Hy4Engine::BatchTreeDecision> decisions);

  void PrefillBatchTreeRows(std::span<State*> states,
                            std::span<const Hy4Engine::DraftTree> trees,
                            std::vector<std::int32_t>* argmax,
                            bool need_full_logits = false,
                            bool rank0_only_logits = false);

  void CommitBatchTreeState(std::uint32_t sidx, State& state,
                            const Hy4Engine::DraftTree& tree,
                            std::span<const std::uint32_t> path_nodes,
                            std::uint32_t row0, bool allow_corpus = true);

  // Step 29 Track 3: one fused commit for every accepted tree path of a batched
  // tree verify. The per-session CommitBatchTreeState above launches two D2D
  // copies and up to three kernels per session; this launches one KV compact
  // and one indexer commit for the whole batch, then does the per-session host
  // bookkeeping (tokens, corpus, DFly tap remap, spec row) exactly as the loop
  // does. Anything the fused shape cannot carry falls back to that loop, so the
  // committed state is always the per-session arithmetic.
  void CommitBatchTreeStates(
      std::span<const Hy4Engine::BatchTreeCommitItem> items);

  std::vector<float> Evaluate(State& state, int token, bool want_logits = true);

  // Debug: append the current logit row to $HY4_DUMP_LOGITS as
  // "<tag>\n" + vocab floats, so two runs can be compared bit for bit.
  void DumpLogits(const char* tag);

  void DumpInt(const std::string& path, const std::int32_t* ptr,
               std::size_t count);

  void DumpRaw(const std::string& path, const void* ptr, std::size_t bytes);

  void DumpBuffer(const std::string& path, const void* ptr,
                  std::size_t count);

  // Writes what the probes kept of every layer's last row, and the KV cache
  // of the layers around `bad`, to a new directory under ~/gufo-ops/hy4, for
  // a look at why the chunk's attention went non-finite.
  void DumpBadLayer(std::uint32_t bad, std::uint32_t T);

  void DumpState(State& state, const std::string& path);

  void PrintFinalStats();

  void DebugOutputPipeline();

  void CheckQueuedExchanges(const char* where) const;

  // Waits for a Step 34 half-vocab StartSliced exchange, runs the gate when
  // enabled, and stitches both ranks' local halves into `out_logits`.
  void WaitGateAndStitchTp2Vocab(const Communicator::QueuedPartial& q_head,
                                 const float* local_half,
                                 const std::uint32_t* out_sel_rows,
                                 float* out_logits, std::uint32_t rows,
                                 std::uint32_t local_rows,
                                 const char* wait_msg, const char* gate_msg,
                                 const char* stitch_msg);

  std::vector<float> LogitsHost();

  std::vector<float> LogitsHost(const State& state);

  void SetStateLogits(State& state, std::span<const float> values);

  void PushToken(int token);
  static bool SpeculationEnabled();

  static void DebugStream(const char* tag);

  void RememberSpecH();

  // Step 26 boundary fix: batched decode commits arrive 2-5 tokens at a time
  // per state, interleaved across up to 12 sessions. Feeding them straight into
  // the cross-session corpus would push a -1 fence into the ring between every
  // pair of commits (the tag switches on each turn through the batch), so no
  // run of more than a few tokens would ever be indexed. These two helpers
  // stage one state's commits and flush them as one contiguous continuation.
  void IngestStateContinuation(State& state, std::uint64_t base,
                               std::span<const std::int32_t> fed);

  void FlushCorpusBuffer(State& state);

  void BufferCorpusTokens(State& state, std::uint64_t base,
                          std::span<const std::int32_t> toks);

  static void ResetSpecPldState(State& s) noexcept;

  static void ResetNgramIndex(State& s) noexcept;

  static std::uint32_t Hash3Gram(std::int32_t t0, std::int32_t t1,
                                 std::int32_t t2) noexcept;

  // Step 34 Track 1: image tokens act as hard boundaries in the PLD N-gram
  // index (never indexed into a 3-gram and never returned as a continuation).
  static std::int32_t NgramTokenAt(const State& s, std::uint32_t idx) noexcept;

  static void SyncNgramIndex(State& s);

  // Step 26 Track 2: the state scan now reaches 24 tokens (an exact code/JSON
  // suffix) instead of stopping at 8, which made the `ng_mlen >= 10` triggers in
  // DflyDraftTree unreachable dead code. When the shared cross-session corpus
  // is on, a session that cannot explain its own tail also probes the corpus
  // (a >= 6-token cross-session match only).
  void LookupPromptNgram(State& s, std::span<const int> tail,
                         std::uint32_t max_out,
                         std::vector<int>* out_cont,
                         std::uint32_t* out_match_len,
                         std::vector<int>* out_alt_cont = nullptr,
                         bool* out_from_byte_pld = nullptr,
                         bool* out_subtoken_healed = nullptr);

  // Step 36 Track 2: rank-symmetric local-history pre-filter.  Scans only the
  // session's own tokens (masking image-rope positions exactly like
  // LookupPromptNgram), never the shared corpus or pld_cooldown/pld_streak.
  bool HasRankSymmetricSelfPld6(State& s, int anchor,
                                bool collective_env_only = false);

  bool CanBytePldHealDuringCooldown(const State& s) const noexcept;
  void SetStateMutationHooks(
      State& state,
      std::function<void(std::size_t, std::size_t)> on_overwrite,
      std::function<void()> on_reset);
  std::span<const std::byte> BorrowKvRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept;
  std::span<const std::byte> BorrowIndexerPoolRowsView(
      const State& state, std::uint32_t layer, std::size_t first,
      std::size_t end) const noexcept;
  void Reset(State& state);
  [[nodiscard]] std::uint32_t Context() const;
  [[nodiscard]] std::uint32_t RunLayers() const;
  [[nodiscard]] std::size_t WeightBytes() const;
  [[nodiscard]] bool HasVision() const;
  [[nodiscard]] const Hy4VisionConfig& VisionConfig() const;
  [[nodiscard]] const std::string& VisionIdentity() const;
  void PrepareVisionForServing();
  void SetVocabPieces(
      std::span<const std::string> pieces,
      std::span<const std::uint8_t> valid_mask,
      std::function<std::vector<int>(std::string_view)> raw_encode = {});
  void ClearVocabPieces() noexcept;
  void ConfigureVision(State& state,
                       std::shared_ptr<const Hy4VisionPrompt> prompt);

  // Step 24 Track C: in TP2 both ranks used to run the whole ViT on every
  // image, so an N-image prompt paid N encodes per rank. Below, rank 0
  // encodes the even image of a pair and rank 1 the odd one, and each rank's
  // own embedding crosses the RDMA window in chunks, halving the ViT cost.
  //
  // The pair list is derived only from the prompt layout and the session's
  // encode state, both identical on the two ranks, and every pair always runs
  // its full chunked exchange (a rank that already held the peer image in its
  // LRU cache still sends and receives it), so neither rank can skip a
  // collective and spin the peer into a timeout.
  void EncodeImagesDataParallel(State& state, std::uint64_t start_pos);

  void InjectImageEmbeddings(State& state, std::uint32_t start_pos,
                             std::uint32_t T);

  [[nodiscard]] std::span<const std::int32_t> MaskEngramHistory(
      const State& s, std::vector<std::int32_t>* scratch) const;

  [[nodiscard]] std::span<const std::int32_t> MaskEngramSlice(
      const State& s, std::span<const std::int32_t> tokens,
      std::uint32_t start_pos, std::vector<std::int32_t>* scratch) const;

  void ApplyRopePairs(const State& s, float* x, std::uint32_t n_tokens,
                      std::uint32_t heads, std::uint32_t rot,
                      std::uint32_t pos0, float theta, const char* what) const;

  void StoreKvRingF16(const State& s, const float* kv, const float* norm_weight,
                      void* cache, std::uint32_t n_tokens,
                      std::uint32_t kv_width, std::uint32_t v_width,
                      std::uint32_t rot, std::uint32_t pos0,
                      std::uint32_t cache_row0, std::uint32_t ring_capacity,
                      float theta, float eps, const char* what) const;

  /// Step 26 Track 1B: the layer's own row layout chooses the store kernel.
  /// A Q8_0 MLA row (672 B) stores c_kv quantised and the 64 RoPE keys exact;
  /// every SWA layer and an FP16 boot keep `StoreKvRingF16` untouched.
  void StoreKvRows(const State& s, std::uint32_t layer, const float* kv,
                   const float* norm_weight, void* cache,
                   std::uint32_t n_tokens, std::uint32_t kv_width,
                   std::uint32_t v_width, std::uint32_t rot,
                   std::uint32_t pos0, std::uint32_t cache_row0,
                   std::uint32_t ring_capacity, float theta, float eps,
                   const char* what) const;

  void RopeTailTokens(const State& s, float* x, std::uint32_t tokens,
                      std::uint32_t heads, std::uint32_t width,
                      std::uint32_t rot, std::uint32_t pos0, float theta,
                      const char* what) const;

  void IndexerPoolOne(const State& s, const float* iv, const float* ig,
                      const float* ape, const float* norm_weight,
                      float* pool_out, std::uint32_t group_start,
                      std::uint32_t kpool, std::uint32_t width,
                      std::uint32_t rot, float theta, float eps,
                      const char* what) const;
  [[nodiscard]] const hy4::Config& config() const;
  [[nodiscard]] const gufo::core::GgufReader* reader_for_tokenizer() const;

 private:
  template <typename T>
  T* NewDevice(std::size_t count, bool managed = false) {
    auto b = std::make_unique<GpuBuffer>();
    b->bytes = count * sizeof(T);
    if (managed) {
      Check(hipMallocManaged(&b->ptr, b->bytes == 0 ? 1 : b->bytes),
            "hipMallocManaged");
    } else {
      Check(hipMalloc(&b->ptr, b->bytes == 0 ? 1 : b->bytes), "hipMalloc");
    }
    PoisonDevice(b->ptr, b->bytes);
    T* p = static_cast<T*>(b->ptr);
    buffers_.push_back(std::move(b));
    return p;
  }

  void DebugHash(const char* label, const void* ptr, std::size_t count);

  // Transient multi-threaded double-buffered pinned host staging pool used
  // only during LoadWeights(). Copies from mmap'd GGUF through pinned host
  // memory (never directly from file mappings, preserving the SVM invariant)
  // while 8 worker threads saturate NVMe page-fault queue depth and overlap
  // CPU slicing with asynchronous H2D DMA.
  struct FastUploadPool {
    static constexpr std::size_t kChunk = std::size_t{32} << 20;  // 32 MiB
    hipStream_t stream{nullptr};
    std::uint8_t* pinned[2]{nullptr, nullptr};
    hipEvent_t ev[2]{nullptr, nullptr};
    bool inflight[2]{false, false};
    int slot{0};

    // Step 23 Track 3: the shard's mmap regions, kept so a weight upload can
    // read the file directly (::pread) instead of faulting the mapping. The
    // mmap copy is capped by mmap_lock serialisation, 128 KiB readahead and
    // TLB shootdowns on MADV_DONTNEED; 16 concurrent preads on the same file
    // reach ~3.5x that rate.
    struct MappedRegionView {
      const std::uint8_t* base;
      std::size_t size;
      int fd;
    };
    std::vector<MappedRegionView> regions_;
    bool use_pread{false};

    // Step 24 Track C: one reusable host staging buffer per participant
    // (worker `wi`, and `workers.size()` for the calling thread). A fresh
    // ~2 MiB vector per 32 MiB chunk cost ~7,200 mmap/munmap pairs and ~3.6M
    // minor faults across LoadWeights().
    std::vector<std::vector<std::uint8_t>> worker_scratch;

    bool HasPreadRegions() const { return use_pread && !regions_.empty(); }

    void SetRegions(const std::span<const gufo::core::GgufMappedRegion> regs) {
#if !defined(_WIN32)
      regions_.clear();
      if (!use_pread) return;
      regions_.reserve(regs.size());
      for (const auto& r : regs) {
        if (r.data == nullptr || r.size == 0u ||
            r.file_descriptor == gufo::platform::kInvalidFile ||
            r.file_descriptor < 0) {
          continue;
        }
        regions_.push_back(MappedRegionView{
            static_cast<const std::uint8_t*>(r.data), r.size,
            static_cast<int>(r.file_descriptor)});
      }
      std::sort(regions_.begin(), regions_.end(),
                [](const MappedRegionView& a, const MappedRegionView& b) {
                  return std::less<const std::uint8_t*>{}(a.base, b.base);
                });
#else
      (void)regs;
#endif
    }

    // Maps [ptr, ptr + bytes) to the shard file: the descriptor to read and
    // the offset of ptr inside it. False means "copy from the mapping".
    bool ResolveFileSpan(const void* ptr, std::size_t bytes, int* out_fd,
                         std::uint64_t* out_off) const noexcept {
#if !defined(_WIN32)
      if (!use_pread || regions_.empty() || ptr == nullptr || bytes == 0u ||
          out_fd == nullptr || out_off == nullptr) {
        return false;
      }
      const auto* p = static_cast<const std::uint8_t*>(ptr);
      std::size_t lo = 0;
      std::size_t hi = regions_.size();
      while (lo < hi) {
        const std::size_t mid = lo + (hi - lo) / 2u;
        if (!std::less<const std::uint8_t*>{}(p, regions_[mid].base)) {
          lo = mid + 1u;
        } else {
          hi = mid;
        }
      }
      if (lo == 0u) return false;
      const MappedRegionView& r = regions_[lo - 1u];
      const std::size_t off = static_cast<std::size_t>(p - r.base);
      if (off > r.size || bytes > r.size - off) return false;
      *out_fd = r.fd;
      *out_off = static_cast<std::uint64_t>(off);
      return true;
#else
      (void)ptr;
      (void)bytes;
      (void)out_fd;
      (void)out_off;
      return false;
#endif
    }

    static bool PreadExact(int fd, std::uint8_t* dst, std::size_t bytes,
                           std::uint64_t offset) noexcept {
#if !defined(_WIN32)
      std::size_t done = 0;
      while (done < bytes) {
        const ssize_t got = ::pread(fd, dst + done, bytes - done,
                                    static_cast<off_t>(offset + done));
        if (got > 0) {
          done += static_cast<std::size_t>(got);
          continue;
        }
        if (got < 0 && errno == EINTR) continue;
        return false;
      }
      return true;
#else
      (void)fd;
      (void)dst;
      (void)bytes;
      (void)offset;
      return false;
#endif
    }

    // Drops the file's pages from the page cache without the mmap_lock and
    // the TLB shootdown MADV_DONTNEED on the mapping costs.
    void EvictPageCache(const void* ptr, std::size_t bytes) const noexcept {
      int fd = -1;
      std::uint64_t off = 0;
      if (ResolveFileSpan(ptr, bytes, &fd, &off)) {
#if !defined(_WIN32)
        (void)::posix_fadvise(fd, static_cast<off_t>(off),
                              static_cast<off_t>(bytes),
                              POSIX_FADV_DONTNEED);
#endif
        return;
      }
      AdviseInterior(ptr, bytes, MADV_DONTNEED);
    }

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(std::size_t, std::uint64_t, std::uint64_t)> task_fn;
    std::uint64_t task_total{0};
    std::uint64_t task_gen{0};
    std::size_t active_workers{0};
    std::size_t done_workers{0};
    bool stop{false};

    FastUploadPool() = default;
    FastUploadPool(const FastUploadPool&) = delete;
    FastUploadPool& operator=(const FastUploadPool&) = delete;

    bool Init(bool pread_enabled = false) {
      use_pread = pread_enabled;
      if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) !=
          hipSuccess) {
        stream = nullptr;
        return false;
      }
      for (int i = 0; i < 2; ++i) {
        void* p = nullptr;
        if (hipHostMalloc(&p, kChunk, hipHostMallocDefault) != hipSuccess ||
            p == nullptr) {
          Destroy();
          return false;
        }
        pinned[i] = static_cast<std::uint8_t*>(p);
        if (hipEventCreateWithFlags(&ev[i], hipEventDisableTiming) !=
            hipSuccess) {
          ev[i] = nullptr;
          Destroy();
          return false;
        }
      }
      const unsigned hw = std::thread::hardware_concurrency();
      // Direct ::pread has no mmap_lock to serialise on, so it scales with the
      // NVMe queue depth: 16 threads instead of 8 when pread is active.
      const unsigned n_workers =
          use_pread
              ? std::max<unsigned>(
                    3u, std::min<unsigned>(15u, hw > 1u ? hw / 2u : 3u))
              : std::max<unsigned>(
                    3u, std::min<unsigned>(7u, hw > 1u ? hw / 4u : 3u));
      workers.reserve(n_workers);
      worker_scratch.assign(static_cast<std::size_t>(n_workers) + 1u, {});
      for (unsigned wi = 0; wi < n_workers; ++wi) {
        workers.emplace_back([this, wi]() { WorkerMain(wi); });
      }
      return true;
    }

    void WorkerMain(unsigned wi) {
      std::uint64_t seen_gen = 0;
      for (;;) {
        std::function<void(std::size_t, std::uint64_t, std::uint64_t)> fn;
        std::uint64_t total = 0;
        std::size_t n_part = 1;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv_work.wait(lk, [&]() { return stop || task_gen != seen_gen; });
          if (stop) return;
          seen_gen = task_gen;
          fn = task_fn;
          total = task_total;
          n_part = active_workers + 1u;
        }
        // Calling thread takes partition 0; worker wi takes partition wi + 1.
        const std::size_t part = static_cast<std::size_t>(wi) + 1u;
        if (part < n_part) {
          const std::uint64_t begin = (total * part) / n_part;
          const std::uint64_t end = (total * (part + 1u)) / n_part;
          if (begin < end) fn(static_cast<std::size_t>(wi), begin, end);
          std::lock_guard<std::mutex> lk(mu);
          ++done_workers;
          if (done_workers == active_workers) cv_done.notify_one();
        }
      }
    }

    // `fn` also receives the caller's stable scratch slot: `tid` is the worker
    // index `wi`, and `workers.size()` for the thread that called here. Slots
    // never collide, so per-chunk host buffers can be reused across chunks.
    void ParallelForIndexed(
        std::uint64_t total,
        std::function<void(std::size_t, std::uint64_t, std::uint64_t)> fn) {
      if (total == 0) return;
      if (workers.empty() || total < 8u) {
        fn(workers.size(), 0, total);
        return;
      }
      const std::size_t n_use =
          std::min<std::size_t>(workers.size(), static_cast<std::size_t>(total - 1u));
      const std::size_t n_part = n_use + 1u;
      {
        std::lock_guard<std::mutex> lk(mu);
        task_fn = fn;
        task_total = total;
        active_workers = n_use;
        done_workers = 0;
        ++task_gen;
      }
      cv_work.notify_all();
      const std::uint64_t end0 = total / n_part;
      if (end0 > 0) fn(workers.size(), 0, end0);
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&]() { return done_workers == active_workers; });
        task_fn = nullptr;
      }
    }

    void ParallelFor(std::uint64_t total,
                     std::function<void(std::uint64_t, std::uint64_t)> fn) {
      ParallelForIndexed(
          total,
          [&fn](std::size_t, std::uint64_t i0, std::uint64_t i1) {
            fn(i0, i1);
          });
    }

    static void AdviseInterior(const void* base, std::size_t bytes,
                               int advice) noexcept {
      if (base == nullptr || bytes < 8192u) return;
      constexpr std::uintptr_t kPage = 4096u;
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(base);
      const std::uintptr_t first = (addr + kPage - 1u) & ~(kPage - 1u);
      const std::uintptr_t last = (addr + bytes) & ~(kPage - 1u);
      if (last > first) {
        (void)::madvise(reinterpret_cast<void*>(first), last - first, advice);
      }
    }

    std::uint8_t* AcquireSlot(const char* label) {
      if (inflight[slot]) {
        Check(hipEventSynchronize(ev[slot]), label);
        inflight[slot] = false;
      }
      return pinned[slot];
    }

    void SubmitSlot(void* dst_dev, std::size_t n, const char* label) {
      Check(hipMemcpyAsync(dst_dev, pinned[slot], n, hipMemcpyHostToDevice,
                           stream),
            label);
      Check(hipEventRecord(ev[slot], stream), label);
      inflight[slot] = true;
      slot ^= 1;
    }

    void Sync(const char* label = "fast weight upload sync") {
      if (stream != nullptr) {
        Check(hipStreamSynchronize(stream), label);
      }
      inflight[0] = false;
      inflight[1] = false;
    }

    void Destroy() noexcept {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      cv_work.notify_all();
      for (auto& th : workers) {
        if (th.joinable()) th.join();
      }
      workers.clear();
      if (stream != nullptr) {
        (void)hipStreamSynchronize(stream);
      }
      for (int i = 0; i < 2; ++i) {
        if (ev[i] != nullptr) {
          (void)hipEventDestroy(ev[i]);
          ev[i] = nullptr;
        }
        if (pinned[i] != nullptr) {
          (void)hipHostFree(pinned[i]);
          pinned[i] = nullptr;
        }
        inflight[i] = false;
      }
      if (stream != nullptr) {
        (void)hipStreamDestroy(stream);
        stream = nullptr;
      }
    }

    ~FastUploadPool() {
      Destroy();
      worker_scratch.clear();
      worker_scratch.shrink_to_fit();
    }
  };

  DeviceTensor UploadFull(const hy4::TensorRef& t, const char* label);

  // Copies `bytes` of the model's file mapping to the device in pieces
  // through a host buffer, never straight from the mapping. A device copy
  // from a file mapping registers its pages with the GPU driver's shared
  // virtual memory; once the kernel reclaims them, the driver reads the
  // mapping back in, and every virtual-memory call made meanwhile (a
  // session state page mapped) waits for that: minutes of disk reads on
  // one rank while the other rank waits at its exchange.
  void UploadMapped(const void* source, void* dest, std::size_t bytes,
                    const char* label);

  // A Q8_0 mirror of a BF16/F16/F32 tensor. Used only by the draft block and by
  // the draft's LM head: the target path keeps its original weights.
  DeviceTensor MakeQ8Mirror(const DeviceTensor& src, const char* label);

  DeviceTensor MakeQ4KFromQ8Mirror(const DeviceTensor& src, const char* label);

  const DeviceTensor& DflyHead() const;

  const DeviceTensor& DflyCorrGate() const;

  const DeviceTensor& DflyCorrUp() const;

  const DeviceTensor& DflyCorrDown() const;

  // ---- Step 37: DFly2.1 (`Hy4.1-flash`) helpers --------------------------
  // Number of draft steps a block may produce. Legacy DFly2 steps occupy
  // slots 1..block-1; DFly2.1 starts from the anchor slot 0 and has one
  // logit-correction slot scale per draft step (7 for the published block 8).
  [[nodiscard]] std::uint32_t DflyMaxDrafts() const noexcept;

  [[nodiscard]] bool UseDfly21Lc() const;

  [[nodiscard]] bool UseDflyCausalAttn() const;

  [[nodiscard]] const DeviceTensor& DflyLcOutProj() const;

  [[nodiscard]] int DflyLcOutTypeCode(GgmlType t) const;

  [[nodiscard]] DeviceTensor DflyLcOutLocal(const DeviceTensor& lc_out,
                                            std::uint32_t head_rows,
                                            bool tp_shard) const;

  // lm_head over `tokens` rows of `x_rows` into `dfly_lc_base_logits_`. In TP2
  // each rank computes only its row shard (`head_rows / 2` columns).
  void DflyComputeBaseLogits(const DeviceTensor& head,
                             std::uint32_t head_rows, bool tp_shard,
                             const float* x_rows, std::uint32_t tokens);

  void DflyComputeBatchBaseLogits(const DeviceTensor& head,
                                  std::uint32_t head_rows, bool tp_shard,
                                  std::uint32_t ns,
                                  const std::vector<std::uint32_t>& capped,
                                  std::uint32_t* sess_base_off);

  // Scale lc_low in place and (optionally) compute the 3200-dim confidence
  // dot. conf_mode: 1 computes on rank 0 / single GPU, 2 clears on rank 1,
  // 0 leaves conf_out untouched (scaling still happens).
  bool DflyLcScaleAndConf(float s_scale, const float* hs, float* conf_out,
                          int conf_mode, std::uint32_t na,
                          hipStream_t stream = nullptr);

  void DflyLcArgmaxRows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                        bool tp_shard, std::uint32_t tokens,
                        std::uint32_t uniform_base_row,
                        const Hy4Dfly21BaseMap* base_map,
                        std::int32_t* out_idx_dev);

  void DflyLcTop2Rows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                      bool tp_shard, std::uint32_t tokens,
                      std::uint32_t uniform_base_row,
                      const Hy4Dfly21BaseMap* base_map,
                      std::int32_t* out_idx1_host, float* out_val1_host,
                      std::int32_t* out_idx2_host, float* out_val2_host);

  bool DflyLcTop4Rows(const DeviceTensor& lc_out, std::uint32_t head_rows,
                      std::uint32_t tokens,
                      std::uint32_t uniform_base_row,
                      const Hy4Dfly21BaseMap* base_map,
                      std::vector<std::int32_t>* out_idx,
                      std::vector<float>* out_val);

  // Step 30 Track 1B: the five dense DFly2 backbone matrices as this rank's
  // draft block sees them. When the live Q4_K hatch is open and the load-time
  // mirror exists, the mirror replaces the Q8_0 tensor; the row shards are cut
  // through `RowBytes(type, cols)` so a Q4_K row (`(cols / 256) * 144` bytes)
  // lands exactly where the Q8_0 row would. Both draft paths (single and
  // batch) share this view builder, so they can never disagree about which
  // quantisation the drafter ran.
  struct DflyBackboneViews {
    DeviceTensor gate;
    DeviceTensor o;
    DeviceTensor ffn_gate;
    DeviceTensor ffn_up;
    DeviceTensor ffn_down;
  };

  DflyBackboneViews DflyBackbone(const DflyLayer& l, bool tp_dfly,
                                 std::uint32_t head_begin,
                                 std::uint32_t cur_heads,
                                 std::uint32_t head_v,
                                 std::uint32_t inter_begin,
                                 std::uint32_t cur_inter);

  // Quantize a [experts, rows, cols] tensor expert by expert into one Q8
  // buffer, reading each expert through a window so the file is never fully
  // resident.
  DeviceTensor UploadDflyExperts(DflySafeTensors& st, const std::string& name,
                                 std::uint32_t experts, std::uint64_t rows,
                                 std::uint64_t cols, const char* label);

  void MirrorDraftLayerToQ8(DeviceLayer& d);

  DeviceTensor UploadDfly(const std::vector<float>& host, std::uint64_t rows,
                          std::uint64_t cols, bool quantize,
                          const char* label);

  DeviceTensor UploadDflyBf16(const std::vector<std::uint16_t>& host,
                              std::uint64_t rows, std::uint64_t cols,
                              const char* label);

  void LoadDfly(const std::string& path);

  DeviceTensor UploadExpertRows(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label);

  DeviceTensor UploadExpertCols(const hy4::TensorRef& t,
                                std::uint32_t ff_begin,
                                std::uint32_t ff_count, const char* label);

  void LoadWeights();

  void AllocateScratch();

  struct StateRegion {
    std::size_t offset{0};
    std::size_t bytes{0};
    const void* data{nullptr};
    bool host{false};
  };

  std::uint32_t MaxIndexerPools() const;

  // An indexer row is read once, when the pool closes over its group of
  // kpool rows, so the values and the gates live in a ring rather than in
  // one row per token of the context. A prefill chunk stores all its rows
  // before it pools them, and the rows of its last, open group wait for the
  // next chunk: the ring holds a chunk and a group. It is a multiple of
  // kpool, so a group never wraps around it.
  std::uint32_t IndexerRingRows() const;

  /// Rows the prefill scratch is sized for. A lowered HY4_CHUNK_TOKENS (< 4096)
  /// keeps its own memory bound; at >= 4096, widens to kElasticChunkTokens
  /// (capped by kMaxChunkTokens) so cold 2048x2048 vision runs in one pass.
  std::uint32_t scratch_chunk_tokens() const;


  std::size_t RingRow(std::uint32_t pos) const;

  std::size_t TokensBytes() const;

  std::size_t KvBytesFor(std::uint32_t il) const;

  // What a session holds from its creation: tokens, the sliding-window K/V
  // rings and the indexer value, gate and pool-norm buffers.
  std::size_t FixedStateBytesImpl() const;

  // What a session holds in its regions at the full context.
  std::size_t DemandStateBytesImpl() const;

  std::size_t SerializedStateBytesImpl() const;

  std::size_t StateBytesImpl() const;

  template <typename Fn>
  void ForEachRegion(const State& state, bool capture, Fn&& fn) const {
    std::size_t offset = 0;
    fn(StateRegion{offset, sizeof(std::uint64_t),
                   capture ? static_cast<const void*>(&capture_count_)
                           : static_cast<const void*>(&state.restored_tokens),
                   true});
    offset += sizeof(std::uint64_t);
    fn(StateRegion{offset,
                   static_cast<std::size_t>(context_) * sizeof(std::int32_t),
                   state.token_scratch.data(), true});
    offset += static_cast<std::size_t>(context_) * sizeof(std::int32_t);
    for (std::uint32_t il = 0; il < run_layers_; ++il) {
      const std::size_t bytes = KvBytesFor(il);
      fn(StateRegion{offset, bytes, state.kv_cache[il], false});
      offset += bytes;
      if (layers_[il].owns_indexer) {
        const std::size_t width = config_.indexer_head_dim;
        const std::size_t iv = static_cast<std::size_t>(IndexerRingRows()) *
                               width * sizeof(float);
        const std::size_t pool = static_cast<std::size_t>(MaxIndexerPools()) *
                                 width * sizeof(float);
        fn(StateRegion{offset, iv, state.indexers[il].iv, false});
        offset += iv;
        fn(StateRegion{offset, iv, state.indexers[il].ig, false});
        offset += iv;
        fn(StateRegion{offset, pool, state.indexers[il].pool, false});
        offset += pool;
      }
    }
  }

  void CopyRegionOut(const StateRegion& region, std::size_t offset,
                     std::span<std::byte> out) const;

  void CopyRegionIn(StateRegion region, std::size_t offset,
                    std::span<const std::byte> in);

 public:
  std::size_t RoundedStateBytes() const;

  std::size_t StateBytes() const;

  void CaptureStatePiece(const State& state, std::size_t offset,
                         std::span<std::byte> out) const;

  void LoadStatePiece(State& state, std::size_t offset,
                      std::span<const std::byte> in);

  void CommitRestore(State& state);

  void CopyRowsDevice(const void* src, std::size_t row_bytes,
                      std::size_t ring_rows, std::size_t first,
                      std::size_t end, std::span<std::byte> out,
                      gufo::hip::TransferStream* transfer = nullptr) const;

  void CopyRowsDeviceIn(void* dst, std::size_t row_bytes,
                        std::size_t ring_rows, std::size_t first,
                        std::size_t end, std::span<const std::byte> in,
                        gufo::hip::TransferStream* transfer = nullptr,
                        std::size_t valid_rows = 0);

 public:
  /// Rows one elastic single-chunk pass may carry: the prefill scratch bound,
  /// capped by SwaRows() (4,607 at chunk=4,096 / window=512) so a cold single
  /// pass starting at offset 0 can never wrap and overwrite pos=0 in the SWA
  /// ring before SWA attention reads it, while keeping SwaRows() and L2
  /// checkpoint layout bit-identical.
  std::uint32_t ElasticChunkTokens() const;
  std::size_t LayerCount() const;
  bool LayerIsSwa(std::uint32_t layer) const;
  bool LayerHasIndexer(std::uint32_t layer) const;
  std::size_t KvRowBytes() const;
  // ---- Step 26 Track 1B: Q8_0 MLA K/V rows -------------------------------
  bool Q8KvEnabled() const;
  // ---- Step 29 Track 2A: default lossless FP16 512-row SWA trim ----------
  // Yes when this boot keeps one live window of every SWA ring in its
  // checkpoints (layout 7) while its full-attention MLA rows stay FP16 1,152
  // bytes. Sampled once in Load(); never changes again.
  bool SwaCheckpointTrimEnabled() const;
  // Only full-attention MLA layers are quantised.  A sliding-window layer's
  // ring stays FP16 (its stores run the SWA kernels either way), and rows
  // past the trunk (the MTP block's `draft_kv_`) are not cache rows.
  bool LayerUsesQ8Kv(std::uint32_t layer) const;
  std::size_t KvRowBytes(std::uint32_t layer) const;
  // The Q8 kernels serve exactly this geometry: 576-byte MLA rows (512 c_kv +
  // 64 RoPE), 16 or 32 query heads (per TP rank) and the fixed 672-byte row.
  bool Q8KvGeometryOk() const;
  // The SWA rows a layout-6 checkpoint has to keep: a continuation reads at
  // most one sliding window past its frontier.
  std::uint32_t SwaCheckpointRows() const;
  // SWA layers keep a full chunk plus one window of rows.  Prefill stores a
  // whole chunk before it attends, so a bare sliding_window ring would evict
  // the lookback that the first tokens of the chunk still need.
  std::uint32_t SwaRows() const;
  std::size_t KvRows(std::uint32_t layer) const;
  std::size_t IndexerRowBytes() const;
  std::size_t IndexerPoolRows() const;
  std::uint32_t IndexerRingRowCount() const;
  std::size_t FixedStateBytes() const;
  std::size_t DemandStateBytes() const;

  void CopyKvRowsOut(const State& state, std::uint32_t layer,
                     std::size_t first, std::size_t end,
                     std::span<std::byte> out,
                     gufo::hip::TransferStream* transfer = nullptr) const;
  void CopyKvRowsIn(State& state, std::uint32_t layer, std::size_t first,
                    std::size_t end, std::span<const std::byte> in,
                    gufo::hip::TransferStream* transfer = nullptr,
                    std::size_t valid_rows = 0);
  void CopyIndexerRowsOut(const State& state, std::uint32_t layer,
                          std::uint32_t which, std::size_t first,
                          std::size_t end, std::span<std::byte> out,
                          gufo::hip::TransferStream* transfer = nullptr) const;
  void CopyIndexerRowsIn(State& state, std::uint32_t layer,
                         std::uint32_t which, std::size_t first,
                         std::size_t end, std::span<const std::byte> in,
                         gufo::hip::TransferStream* transfer = nullptr,
                         std::size_t valid_rows = 0);
  void CopyTokenRowsOut(const State& state, std::size_t first,
                        std::size_t end, std::span<std::byte> out) const;
  void CopyTokenRowsIn(State& state, std::size_t first, std::size_t end,
                       std::span<const std::byte> in);
  void BeginRowRestore(State& state, std::size_t valid_rows = 0);
  void CommitRowRestore(
      State& state,
      std::size_t valid_rows = static_cast<std::size_t>(-1));
  void ReconcilePosition(State& state, std::size_t valid_rows);
  std::size_t LogitsBytes() const;
  void CopyLogitsOut(std::span<std::byte> out) const;
  void CopyLogitsIn(std::span<const std::byte> in);
  std::size_t PrivateStateBytes() const;
  void CopyPrivateOut(const State& state, std::span<std::byte> out) const;
  void CopyPrivateIn(State& state, std::span<const std::byte> in,
                     gufo::hip::TransferStream* transfer = nullptr);

 public:
  std::uint32_t IndexerCellCapacity() const;

  /// The batch selection's score buffer, room for `bytes`, grown in
  /// quarter-GiB steps: grown to the need alone, a 128K prompt freed and
  /// allocated it three times per indexer layer per chunk instead of three
  /// times in all. `/tmp/hy4-scores-alloc-exact` grows it to the need.
  /// Returns the host time the allocation took, for the caller's `[idx]` line.
  double EnsureIndexerScores(std::size_t bytes);

  int DflyTapSlot(std::uint32_t il) const;

  // Store one row of a layer's target-indexer selection. `has_sel == false`
  // means the target attended to the whole prefix and the drafter must use
  // the iota fallback, exactly like the reference drafter.
  void CaptureDflySelection(State& state, std::uint32_t il,
                            const std::int32_t* cells, bool has_sel);

  // Store one row of a layer's cell list at an explicit per-session row.
  // Batched speculative verify passes use this to leave the taps for every
  // proposed row; the runner later selects the accepted frontier row.
  void CaptureDflySelectionRow(State& state, std::uint32_t il,
                               const std::int32_t* cells, bool has_sel,
                               std::uint32_t row);

  void CaptureDflySelectionRun(State& state, std::uint32_t il,
                               const std::int32_t* cells,
                               std::uint32_t cell_stride,
                               std::uint32_t first_row,
                               std::uint32_t count);

  // Store up to 16 rows of a layer's cell lists from a prefill/verify pass.
  // `indexed_by_t` says whether the pass wrote rows at their absolute chunk
  // index (the sparse batch path) or compactly after `fast`.
  void CaptureDflyBatchSelections(State& state, std::uint32_t il,
                                  std::uint32_t T, std::uint32_t fast,
                                  const std::int32_t* cells,
                                  std::uint32_t cell_stride,
                                  bool indexed_by_t);

  void AllocateState(State& state);

  // Backs the rows of a session's regions through token `end` (exclusive),
  // the margin past them included, before a pass writes or restores them.
  // Nothing is done once they are backed. Throws when the session's budget
  // cannot pay for a page.
  void EnsureState(const State& state, std::uint32_t end);

  // llama.cpp's MMVQ path (one wave per output row, activation quantized per
  // call) measured 20-60% faster than the MMQ 16-row tile for every Q8_0
  // projection in this model, so it is the default for single-token decode.
  void QuantizeX(const float* x, std::uint32_t cols);

  // HY4_NAN_CHECK: per-layer finiteness probes.  They only read the last
  // token's row, so they are cheap and do not serialize the layer loop until
  // the single host copy at the end of the chunk. HY4_NAN_CHECK=all probes
  // every row of the batch instead: the rows a pass reads before writing.
  // That was seen to slow the GPU enough to hide the fault the probes are
  // after; HY4_NAN_FOCUS=n probes every row of the first n layers only and
  // keeps, per probe, the first bad element.
  void NanProbe(std::uint32_t slot, const float* x, std::uint32_t n);

  void NanProbeHalf(std::uint32_t slot, const void* x, std::uint32_t n);

  // The probe's three focus words, or null when its layer is not focused or
  // HY4_NAN_FOCUS_MASK leaves that probe on the last row.
  std::uint32_t* FocusSlot(std::uint32_t slot);

  // The rows of a batch that probe `probe` of layer `il` reads.
  std::uint32_t NanProbeRows(std::uint32_t count, std::uint32_t il,
                             std::uint32_t probe) const;

  void DenseMatvec(const DeviceTensor& w, const float* x, float* out,
                   std::uint32_t rows, std::uint32_t cols);

  void RunIndexer(const DeviceLayer& l, std::uint32_t il,
                  std::uint32_t pos);

  const DeviceTensor& RouterFor(const DeviceLayer& l,
                                 std::uint32_t tokens) const;

  // A prefill block's normalized activation in the W8A8 route's tiled Q8
  // form, made once for the projections that all read the same rows. Each
  // projection quantized its input itself, so the FFN block's input went
  // through the pass four times and the attention block's three to five;
  // the pass and its input are the same ones, only launched earlier.
  // /tmp/hy4-no-q8-hoist restores a quantization per projection. nullptr
  // when the projections would not take the W8A8 route.
  const void* QuantizeOnce(const float* x, void** buffer, std::size_t* capacity,
                           std::uint32_t tokens, std::uint32_t cols);

  void* EnsureFp16Buf(void** buffer, std::size_t* capacity,
                      std::size_t elements);

  PinnedEngramSlot& AcquirePinnedEngramSlot(std::uint32_t gen,
                                            std::size_t slot_idx,
                                            std::size_t n_rows,
                                            std::size_t n_valid);

  void UploadEngramPrefetch(const EngramPrefetch& pf);

  const void* ConvertFp16Once(const float* x, void** buffer,
                                std::size_t* capacity, std::uint32_t tokens,
                                std::uint32_t cols);

  void EnsureExpertMid(std::size_t elems);

  void EnsureExpertGateUp(std::size_t elems);

  DeviceTensor MaybeMirrorF32AsQ8(DeviceTensor w, std::uint32_t rows,
                                  std::uint32_t tokens, std::uint32_t cols);

  // `x_q8t`: `x` already in the W8A8 route's tiled Q8 form (QuantizeOnce),
  // `x_f16`: `x` already converted to IEEE FP16 (ConvertFp16Once), for the
  // projections that read the same normalized activation.
  void DenseMatmulN(const DeviceTensor& w_in, const float* x, float* out,
                    std::uint32_t rows, std::uint32_t tokens,
                    std::uint32_t cols, const void* x_q8t = nullptr,
                    const void* x_f16 = nullptr,
                    hipStream_t stream = nullptr);

  const DeviceTensor& TargetHead() const;

  void BuildStep41HeadSketch();

  void EnsureHeadTpScratch(std::uint32_t rows);

  void EnsureTreeScratch();

  void EnsureBatchTreeScratch();

  void EnsureBatchDflyPinned();

  void EnsureDflyH2dScratch();

  void DestroyDflyGraphs();

  // Step 36: first call warms the chain eagerly (lazy allocations land before
  // capture); second call captures/starts the graph and every later call
  // replays it.  Any failure disables this key permanently and falls back to
  // the eager path on the legacy default stream.
  template <typename Fn>
  bool RunOrCaptureDflyGraph(std::uint64_t key, Fn&& fn,
                             hipStream_t* out_exec_stream = nullptr) {
    if (out_exec_stream != nullptr) *out_exec_stream = nullptr;
    if (!Step36DflyGraphEnabled()) return fn(nullptr);
    DflyGraphEntry* entry = nullptr;
    for (auto& item : dfly_graphs_) {
      if (item.key == key) {
        entry = &item;
        break;
      }
    }
    if (entry == nullptr) {
      if (dfly_graphs_.size() >= kMaxDflyGraphEntries) return fn(nullptr);
      dfly_graphs_.push_back(DflyGraphEntry{key, 0u, false, nullptr});
      entry = &dfly_graphs_.back();
    }
    if (entry->disabled) return fn(nullptr);
    if (entry->hits == 0u) {
      entry->hits = 1u;
      return fn(nullptr);
    }
    if (entry->exec != nullptr) {
      if (hipGraphLaunch(entry->exec, dfly_graph_stream_) == hipSuccess) {
        if (out_exec_stream != nullptr) {
          *out_exec_stream = dfly_graph_stream_;
        }
        return true;
      }
      (void)hipGraphExecDestroy(entry->exec);
      entry->exec = nullptr;
      entry->disabled = true;
      (void)hipGetLastError();
      return fn(nullptr);
    }
    if (dfly_graph_stream_ == nullptr) {
      if (hipStreamCreate(&dfly_graph_stream_) != hipSuccess) {
        (void)hipGetLastError();
        entry->disabled = true;
        return fn(nullptr);
      }
    }
    hipError_t begin_err =
        hipStreamBeginCapture(dfly_graph_stream_, hipStreamCaptureModeRelaxed);
    if (begin_err != hipSuccess) {
      (void)hipGetLastError();
      entry->disabled = true;
      return fn(nullptr);
    }
    bool ok = false;
    try {
      ok = fn(dfly_graph_stream_);
    } catch (...) {
      hipGraph_t graph = nullptr;
      (void)hipStreamEndCapture(dfly_graph_stream_, &graph);
      if (graph != nullptr) (void)hipGraphDestroy(graph);
      (void)hipGetLastError();
      entry->disabled = true;
      return fn(nullptr);
    }
    hipGraph_t graph = nullptr;
    hipError_t end_err = hipStreamEndCapture(dfly_graph_stream_, &graph);
    if (!ok || end_err != hipSuccess || graph == nullptr) {
      if (graph != nullptr) (void)hipGraphDestroy(graph);
      (void)hipGetLastError();
      entry->disabled = true;
      return fn(nullptr);
    }
    hipGraphExec_t exec = nullptr;
    hipError_t inst_err = gufo::hip::InstantiateGraph(&exec, graph);
    (void)hipGraphDestroy(graph);
    if (inst_err != hipSuccess || exec == nullptr) {
      if (exec != nullptr) (void)hipGraphExecDestroy(exec);
      (void)hipGetLastError();
      entry->disabled = true;
      return fn(nullptr);
    }
    entry->exec = exec;
    entry->hits = 2u;
    if (hipGraphLaunch(entry->exec, dfly_graph_stream_) != hipSuccess) {
      (void)hipGraphExecDestroy(entry->exec);
      entry->exec = nullptr;
      entry->disabled = true;
      (void)hipGetLastError();
      return fn(nullptr);
    }
    if (out_exec_stream != nullptr) *out_exec_stream = dfly_graph_stream_;
    return true;
  }

  static bool Top2HostBetter(float av, std::int32_t ai, float bv,
                             std::int32_t bi);

  static void Top2HostMerge(float& v1, std::int32_t& i1, float& v2,
                            std::int32_t& i2, float cv, std::int32_t ci);

  static bool HeadTop2Supports(GgmlType type, std::uint32_t rows,
                               std::uint32_t tokens, std::uint32_t cols);

  void HeadTop2Rows(const DeviceTensor& head, const float* x,
                    float* logits_buf, std::uint32_t head_rows,
                    std::uint32_t rows, std::uint32_t hidden,
                    std::int32_t* out_idx1_host, float* out_val1_host,
                    std::int32_t* out_idx2_host, float* out_val2_host,
                    bool allow_tp_shard);

  // ---- Step 30 Track 2: sampled Top-4 head rows ---------------------------
  // A `/tmp` tuning value read once per call, with a fallback. The Step 30
  // sampled-tree knobs use it so an operator can retune a running pair.
  static float SampleFloatFile(const char* path, float fallback);

  static std::uint32_t SampleUintFile(const char* path,
                                      std::uint32_t fallback);

  // `out_idx`/`out_val` are s-major: `[s * rows + t]` for s = 0..3, exactly the
  // layout `hy4_head_top4` writes for a single-GPU call. Returns false when the
  // kernel cannot take this dtype/shape, and the caller keeps its Top-2 result.
  bool HeadTop4Rows(const DeviceTensor& head, const float* x,
                    std::uint32_t head_rows, std::uint32_t rows,
                    std::uint32_t hidden, std::vector<std::int32_t>* out_idx,
                    std::vector<float>* out_val);

  void HeadArgmaxRows(const DeviceTensor& head, const float* x,
                      float* logits_buf, std::uint32_t head_rows,
                      std::uint32_t rows, std::uint32_t hidden,
                      std::int32_t* out_idx_dev, bool allow_tp_shard);

  void OutputHead(const float* state);

  // Same draft step but with the trunk state supplied by the caller, so the
  // MTP block can be checked against llama.cpp's graph on identical inputs.
  int MtpPredictFrom(const float* h_host, int token, std::uint32_t pos);

  // One MTP draft step. `final_` holds the trunk hidden state of the last
  // consumed token; `token` is the token at `pos`. Predicts the token after it.
  int MtpPredictNext(int token, std::uint32_t pos);

  int MtpPredictNextImpl(int token, std::uint32_t pos, const float* h_state,
                         bool want_host_logits = true);

  // DFly2 block draft: one 8-slot pass over 5 MLA layers, attending to the
  // target's dense KV rows at five sparse layers.  Only positions that fit in
  // kDflyMaxKeys take this path; longer contexts keep the single-layer MTP.
  // One MoE drafter layer over `n` rows: sigmoid router with the bias used for
  // selection only, renormalized weights times the training scale, three
  // experts through the fused gate/up rows, a shared SwiGLU expert, and the
  // sandwich norm the published DFly2-B6 applies to the sum.
  void DflyMoeRows(const DflyLayer& l, const float* x, float* out,
                   std::uint32_t n);

  /// Step 26 Track 1B: gather target context rows into the shared FP16
  /// `dfly_keys_` scratch so the DFly correction kernels keep their FP16
  /// arithmetic.  A Q8 layer dequantises inside the kernel (for both a
  /// selection list and the unselected 0..n_sel prefix); an FP16 layer keeps
  /// the gather kernel with a selection and a plain copy without one.
  void DflyGatherTargetKeys(const void* cache, std::uint32_t layer,
                            const std::int32_t* sel, std::uint32_t n_sel,
                            std::uint32_t key_rows, const char* what);

  // The attentive correction's read of the context for one slot: an MLA
  // attention queried from [norm(h); norm(e_prev)] against the context rows
  // the draft layer gathered, projected back and added to the hidden.
  void DflyCorrRow(const DflyLayer& l, const float* inputs,
                   const float* block_inputs, std::uint32_t pos,
                   std::uint32_t pos0, std::uint32_t block_slots,
                   std::uint32_t n_sel, float base, float* delta);

  // Batched form of the attentive correction for one slot of every active
  // session.  The dense query/absorb/o projections and the block-key
  // projection run once over all sessions; only the per-session context
  // gather/attention and block softmax stay separate.
  void DflyCorrBatch(const DflyLayer& l,
                     const std::vector<std::uint32_t>& active,
                     std::span<State*> states, std::uint32_t slot,
                     const float* cat_batch, float* block_in,
                     float* hk_batch,
                     const std::vector<const std::int32_t*>& sel_ptr,
                     const std::vector<std::uint32_t>& sel_n,
                     const std::vector<std::uint32_t>& sel_pos,
                     std::uint32_t corr_kv_layer, float base);

  static constexpr std::uint32_t kMaxTreeNodes = 16;
  // Step 26 Track 2 wide tree: the frontier grows to 6 (verified below against
  // every buffer that is sized by it: dfly_hs_batch_/dfly_cat_batch_/
  // dfly_hk_batch_/dfly_prev_tokens_ carry kDflyMaxSessions (= 16) rows,
  // dfly_ff{a,b,c}_ carry kDflyBatchRows (= 128) rows, hy4_dfly_slot_prep_batch
  // accepts na <= 16 and hy4_head_top2 accepts tokens <= 16).
  static constexpr std::uint32_t kMaxTreeFrontier = 6;
  // Step 26 Track 2: the zero-DFly2 PLD bypass may propose up to 15 tokens
  // (kMaxTreeNodes - 1), one linear verify pass of T = 16 rows.
  static constexpr std::uint32_t kMaxPldChain = 15;

  using DraftTree = Hy4Engine::DraftTree;

  static void RebuildDraftTreeMeta(DraftTree* tree);

  static bool BuildPldBypassTree(int anchor, std::uint32_t mode,
                                 std::uint32_t len, const int* toks,
                                 DraftTree* tree);

  struct DflySingleCtx {
    std::chrono::steady_clock::time_point t0{};
    std::chrono::steady_clock::time_point t1{};
    std::chrono::steady_clock::time_point t2{};
    std::uint32_t count{0};
    bool timing{false};
    bool step6_dfly{false};
    bool dfly_gemv{false};
    bool corr_dump{false};
    const DflyLayer* corr_layer{nullptr};
    std::uint32_t corr_sel{0};
    std::uint32_t corr_pos{0};
    std::uint32_t dump_n_sel{0};
    std::uint32_t dump_pos{0};
  };

  bool PrepareDflyBlock(State& state, int anchor, std::uint32_t count,
                        bool allow_dump, DflySingleCtx* ctx,
                        bool force_tp_off = false);

  std::vector<int> DflyDraft(State& state, int anchor, std::uint32_t count,
                             float min_accept);

  bool DflyDraftTree(State& state, int anchor, std::uint32_t count,
                     float min_accept, DraftTree* tree,
                     bool* out_tp_synced = nullptr,
                     bool allow_pld_bypass = false,
                     bool* out_pld_bypass = nullptr,
                     std::uint32_t pld_max_k = 0u,
                     bool allow_pld = true,
                     bool sampled_tree = false,
                     bool allow_pld_pre_sync = false,
                     std::uint32_t* out_next_local_mode = nullptr);

  bool DflyDraftBatch(std::span<State*> states, std::span<const int> anchors,
                      std::span<const std::uint32_t> counts,
                      std::span<std::vector<int>> drafts, float min_accept,
                      bool* out_tp_synced = nullptr,
                      std::span<DraftTree>* out_trees = nullptr,
                      bool sampled_micro_tree = false);

  // wk_b / wv_b are Q8_0 in the trunk but plain BF16 in the MTP block; the
  // Q8 kernels interpret raw Q8 blocks, so unquantized layers need the dense
  // path per head.
  [[nodiscard]] std::size_t ElemBytes(GgmlType type) const;

  void AbsorbQ(const DeviceLayer& l, const float* q_nope, const float* q_pe,
               float* out);

  void ApplyWv(const DeviceLayer& l, const float* attn, float* out);

  void Attention(const DeviceLayer& l, std::uint32_t il, std::uint32_t pos,
                 void* kv_override = nullptr);

  void HashEngramTree(const DeviceLayer& l, const DraftTree& tree,
                      std::uint32_t start_pos,
                      std::vector<hy4::EngramHash>* hashes) const;

  void AddEngramBatch(const DeviceLayer& l, std::uint32_t il,
                      std::span<const int> tokens, std::uint32_t start_pos,
                      const DraftTree* tree = nullptr);

  // Each session's contiguous row run of a batch, hashed against that
  // session's own history. Passing the whole run lets HashBatch use earlier
  // rows of the same verify block as prior context instead of treating every
  // row as a one-token pass over the pre-batch history.
  void HashEngramRuns(const DeviceLayer& l, std::span<const int> tokens,
                      const std::vector<std::uint32_t>& tok_state,
                      const std::vector<std::uint32_t>& tok_pos,
                      std::vector<hy4::EngramHash>* hashes) const;

  void ProjectEngramSliced(const DeviceLayer& l, std::uint32_t il,
                           std::uint32_t count);

  void ApplyEngramPrefetch(const DeviceLayer& l, std::uint32_t il,
                           const EngramPrefetch& pf, std::uint32_t count);

  // One projection/gate for a batch of Engram rows already gathered.
  void ApplyEngramRows(const DeviceLayer& l, std::uint32_t il,
                       const std::vector<float>& rows,
                       const std::vector<float>& valid, std::uint32_t count);

  // The same for hashes gathered here, on the engine's thread.
  void ApplyEngramHashes(const DeviceLayer& l, std::uint32_t il,
                         const std::vector<hy4::EngramHash>& hashes,
                         std::uint32_t count);

  void AddEngram(const DeviceLayer& l, std::uint32_t il,
                 int token, std::uint32_t pos);

  // Per-position argmax for a speculative verify batch: run the head once over
  // all T rows (one pass over the vocab weights) and reduce on the host.
  // Step 27: 96-row verify capacity (12 sessions x 8 rows). The head runs in
  // 64-row chunks (see hy4_head_argmax), so no kernel's VGPR/LDS/scratch
  // grows; only these host/device buffers scale.
  static constexpr std::uint32_t kMaxBatchVerifyRows = 96;
  // The runner plans its verify rows against Hy4Engine::kMaxVerifyRows and these
  // buffers are sized from the figure below, so the two may never drift apart.
  static_assert(kMaxBatchVerifyRows == Hy4Engine::kMaxVerifyRows);
  // Floats a rank-0 batch control packet may carry: `max_drafts + 2` words per
  // session at the widest possible draft width (`kMaxBatchVerifyRows`).  The
  // runner's 12-session plan passes its plan width (<= 12) to SyncBatchSpec, so
  // the earlier `2 * kMaxBatchVerifyRows` (128 floats) was too small for
  // 12 * 13.
  static constexpr std::uint32_t kMaxBatchSyncWords =
      kMaxBatchSessions * (kMaxBatchVerifyRows + 2);
  static constexpr std::uint32_t kTpLogitsShardMaxRows = 4u;

  void EnsureVerifyScratch();

  void EnsureHeadLocalHalf();

  void EnsureVerifyLogitScratch();

  void EnsureVerifyScatterLogits();

  void EnsureVerifyLogitsPinned() const;

  void CopyVerifyLogitsToHost(float* out, std::size_t row_offset,
                              std::size_t rows) const;

  // Step 34 Track 3: batched output head. K == 1 delegates to OutputHead so
  // single-stream DenseMatvec accumulation stays bit-exact; K >= 2 runs one
  // half-head DenseMatmulN and one StartSliced/stitch on TP2.
  void OutputHeadBatch(std::span<const std::uint32_t> pass_rows,
                       float* out_full_logits, float* out_final_norms);

  void ChunkArgmax(std::uint32_t T, std::vector<std::int32_t>* out,
                   bool need_full_logits = false, std::uint32_t first = 0,
                   bool rank0_only_logits = false);

  std::vector<int> DraftNext(State& state, int anchor, std::uint32_t count);

  void SyncBatchSpec(std::span<int> firsts,
                     std::span<std::vector<int>> drafts,
                     std::uint32_t max_drafts);

  bool SyncRank0Flag(bool local_flag);

  // Step 26 Track 2 + Step 34: one full 32-bit integer from Rank 0 across TP2
  // in a single 8-byte (two 16-bit halves) AllReduce, eliminating 24-bit FP32
  // mantissa rounding on wide bitmasks while keeping a single collective.
  int SyncRank0Int(int local_value);

  // Step 26 Track 2 hybrid batch PLD: Rank 0 only. Looks the anchor's suffix up
  // in the session history first and then in the shared cross-session corpus,
  // and only reports a high-confidence, unique continuation.
  bool LookupBatchPld(State& state, int anchor, std::uint32_t max_out,
                      std::vector<int>* out_tokens,
                      std::uint32_t* out_match_len, bool* out_unique);

  static void UpdatePldBypassCooldown(State& state,
                                      std::uint32_t accepted) noexcept;

  // Step 26 Track 2: identical streak/cooldown rules to the single-stream
  // bypass, applied per batch member on Rank 0 after verification.
  void NoteBatchPldOutcome(State& state, bool used_pld,
                           std::uint32_t accepted);

  // Step 24/25: ONE 4-byte AllReduce makes the multi-image DP entry decision
  // deadlock-free even if /tmp/hy4-no-step24-imgdp is set on one rank only.
  bool SyncTp2BoolAnd(bool local_enable);

  // Step 25/26: ONE 12-byte AllReduce makes the TP2 ViT decision deadlock-free
  // even if a toggle or an LRU eviction happens asymmetrically on one rank.
  // Both ranks agree on whether to use TP2 and, when they do, on the int8
  // all-reduce mode and on whether both already hold the embedding (a cache
  // hit skips the collectives entirely).
  void SyncTpVitDecision(bool local_enable, bool local_hit, bool local_int8,
                         bool* both_enable, bool* both_hit, bool* both_int8);

  // One speculative cycle. `token` is the next token to emit. In the steady
  // state it was produced by the previous verify row and `spec_h_` already
  // holds the target hidden state of the token before it. The MTP head drafts
  // from that pair, then a single batched trunk pass verifies the pending token
  // and all drafts together. Keeping the hidden row of the accepted prefix lets
  // the next cycle reuse the same batched forward instead of feeding the pending
  // token separately.
  // Step 26 Track 2: exception-safe guard for spec_verify_pass_. A throw inside
  // PrefillChunk (NaN check, row-count guard, allocation) must never leave the
  // flag stuck true, or every later prompt chunk would stop feeding the corpus.
  struct ScopedSpecVerifyFlag {
    bool& flag;
    bool prev;
    explicit ScopedSpecVerifyFlag(bool& f) : flag(f), prev(f) { flag = true; }
    ~ScopedSpecVerifyFlag() { flag = prev; }
    ScopedSpecVerifyFlag(const ScopedSpecVerifyFlag&) = delete;
    ScopedSpecVerifyFlag& operator=(const ScopedSpecVerifyFlag&) = delete;
  };

  std::vector<int> SpeculativeDecode(
      State& state, int token, std::uint32_t k, std::uint32_t* accepted_out,
      std::uint32_t* drafted_out, const Hy4Engine::ConstraintPicker* picker,
      bool first_fresh, int* synced_first = nullptr,
      const Hy4Engine::SampleVerifier* verifier = nullptr,
      std::uint32_t pld_max_k = 0u);

  void PrefillChunk(std::span<const int> tokens, bool want_logits,
                    std::vector<std::int32_t>* chunk_argmax = nullptr,
                    bool need_full_logits = false,
                    std::uint32_t argmax_first = 0,
                    const DraftTree* tree = nullptr,
                    bool rank0_only_logits = false,
                    bool want_prefill_logits = false,
                    std::span<const std::uint32_t> capture_boundaries = {});

  void DenseFfn(const DeviceLayer& l, std::uint32_t il);

  void MoE(const DeviceLayer& l, std::uint32_t il);

  // Routed MoE for the one-token unquantized MTP block: BF16 expert matrices
  // have no MMQ path, so each selected expert runs a plain coalesced matvec.
  void MoeBf16(const DeviceLayer& l, std::uint32_t il);

  std::string model_path_;
  std::string vision_model_path_;
  std::uint32_t vision_max_pixels_{0};
  std::shared_ptr<Hy4VisionEncoder> vision_encoder_;
  struct NpuChunkState {
    Hy4NpuOffload* offload{nullptr};
    Hy4NpuOffload::ChunkPolicy policy{};
    Hy4NpuOffload::PendingJob active_jobs[2]{};
    void Begin(Hy4NpuOffload* off, std::uint32_t T) {
      offload = off;
      active_jobs[0] = {};
      active_jobs[1] = {};
      policy = offload != nullptr ? offload->BeginChunk(T)
                                  : Hy4NpuOffload::ChunkPolicy{};
    }
    Hy4NpuOffload::PendingJob EnqueueDirect(Hy4NpuOp op, std::uint32_t il,
                                            int slot, bool is_peer,
                                            const void* x_f16,
                                            std::uint32_t rows,
                                            std::uint32_t max_rows = 0u) {
      if (offload != nullptr && policy.enabled && slot >= 0 && slot <= 1) {
        return offload->Enqueue(policy, op, il, slot, is_peer, x_f16, rows,
                                nullptr, max_rows);
      }
      return Hy4NpuOffload::PendingJob{};
    }
    void TryEnqueue(std::uint32_t il, int slot, bool is_peer,
                    const void* x_f16, std::uint32_t rows,
                    std::uint32_t max_rows = 0u) {
      if (offload != nullptr && policy.enabled && slot >= 0 && slot <= 1) {
        active_jobs[slot] = offload->Enqueue(
            policy, Hy4NpuOp::kAttnGate, il, slot, is_peer, x_f16, rows,
            nullptr, max_rows);
      }
    }
    std::uint32_t PlannedRows(Hy4NpuOp op, std::uint32_t il, bool is_peer,
                              std::uint32_t rows) const noexcept {
      return offload != nullptr
                 ? offload->PlannedRows(policy, op, il, is_peer, rows)
                 : 0u;
    }
    bool WillOffload(std::uint32_t il, bool is_peer,
                     std::uint32_t rows) const noexcept {
      return PlannedRows(Hy4NpuOp::kAttnGate, il, is_peer, rows) > 0u;
    }
    bool WillOffload(Hy4NpuOp op, std::uint32_t il, bool is_peer,
                     std::uint32_t rows) const noexcept {
      return PlannedRows(op, il, is_peer, rows) > 0u;
    }
    Hy4NpuOffload::PendingJob* FindJob(Hy4NpuOp op, std::uint32_t il,
                                       const void* x_f16,
                                       std::uint32_t rows) noexcept {
      for (int i = 0; i < 2; ++i) {
        auto& j = active_jobs[i];
        if (j.active && j.op == op && j.layer_idx == il &&
            j.x_f16 == x_f16 && j.total_rows == rows) {
          return &j;
        }
      }
      return nullptr;
    }
    Hy4NpuOffload::PendingJob* FindJob(std::uint32_t il, const void* x_f16,
                                       std::uint32_t rows) noexcept {
      return FindJob(Hy4NpuOp::kAttnGate, il, x_f16, rows);
    }
    void Drain() noexcept {
      active_jobs[0] = {};
      active_jobs[1] = {};
      policy = {};
      if (offload != nullptr) offload->DrainAll();
    }
  };
  struct NpuChunkDrainGuard {
    NpuChunkState* state{nullptr};
    ~NpuChunkDrainGuard() {
      if (state != nullptr) state->Drain();
    }
  };
  std::unique_ptr<Hy4NpuOffload> npu_offload_;
  NpuChunkState npu_chunk_;
  std::uint32_t rank_{0};
  std::uint32_t world_{1};
  std::uint32_t context_{0};
  std::uint32_t run_layers_{0};
  std::uint32_t pad_gib_{0};
  std::string bootstrap_host_;
  std::uint16_t bootstrap_port_{18517};
  std::unique_ptr<gufo::core::GgufReader> reader_;
  std::optional<hy4::ModelWeights> weights_;
  hy4::Config config_;
  // ---- Step 26 Track 1B: Q8_0 MLA K/V mode -------------------------------
  // `kv_q8_toggle_` samples the escape hatch once, at construction, so a
  // diagnostic file toggled later can never change a boot mid-flight.  The
  // live `use_q8_kv_` narrows it once in Load(), when the checkpoint geometry
  // and the per-rank head counts are known, and stays fixed: the session
  // regions, their row strides and the cache descriptors all derive from it.
  const bool kv_q8_toggle_{Step26KvQ8Enabled()};
  bool use_q8_kv_{false};
  // Step 29 Track 2A: live for the engine's lifetime, sampled in Load() beside
  // `use_q8_kv_`. It only changes how much of an SWA layer's ring a checkpoint
  // carries (512 rows instead of 4,607) and which layout it is written under.
  bool swa_checkpoint_trim_{false};
  std::shared_ptr<gufo::models::qwen38_flash_next::rocm::Communicator> comm_;
  State* current_{nullptr};
  std::span<State*> batch_states_{};
  std::vector<std::uint32_t> batch_token_state_;
  std::vector<std::uint32_t> batch_token_pos_;
  mutable std::uint64_t capture_count_{0};
  double dbg_ar_ms_{0.0};
  std::uint64_t dbg_ar_calls_{0};
  std::uint64_t ar_count_{0};
  std::uint32_t ar_chunk_floats_{2304u * 3072u};
  std::once_flag ar_chunk_once_;
  std::chrono::steady_clock::time_point ar_chunk_read_{};
  std::deque<ArSample> ar_samples_;
  std::uint32_t ar_profile_left_{0};
  std::uint32_t ar_profile_total_{0};
  std::chrono::steady_clock::time_point ar_profile_read_{};
  std::uint64_t ar_profile_n_[kArSites][3] = {};
  double ar_profile_ms_[kArSites][3][3] = {};
  double ar_profile_wait_max_[kArSites][3] = {};
  bool ar_profile_done_{false};
  std::uint32_t last_consumed_{0};
  // Rows at or above this take the fused per-run path (see the batch indexer
  // and attention); 0 means "read the default once".
  std::uint32_t long_run_rows_{0};
  double dbg_attn_ms_{0.0};
  double dbg_moe_ms_{0.0};
  hipEvent_t eval_start_{nullptr};
  hipEvent_t eval_end_{nullptr};
  bool overlapped_ar_pending_{false};
  tp::TpPlan plan_;
  class EngramPrefetchPool {
   public:
    static constexpr std::size_t kWorkers = 4;
    ~EngramPrefetchPool() { Shutdown(); }

    void Submit(hy4::EngramNvmeStore* store,
                std::span<const std::shared_ptr<EngramPrefetch>> items) {
      if (store == nullptr || items.empty()) return;
      EnsureStarted();
      {
        std::lock_guard<std::mutex> lock(mu_);
        store_ = store;
        for (const auto& pf : items) {
          queue_.push_back(pf);
        }
        in_flight_ += items.size();
      }
      cv_.notify_all();
    }

    void WaitIdle() {
      std::unique_lock<std::mutex> lock(mu_);
      idle_cv_.wait(lock,
                    [this]() { return queue_.empty() && in_flight_ == 0; });
    }

    void Shutdown() {
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (!started_) return;
        stop_ = true;
      }
      cv_.notify_all();
      for (auto& t : workers_) {
        if (t.joinable()) t.join();
      }
      workers_.clear();
      std::lock_guard<std::mutex> lock(mu_);
      started_ = false;
      stop_ = false;
    }

   private:
    void EnsureStarted() {
      std::lock_guard<std::mutex> lock(mu_);
      if (started_) return;
      stop_ = false;
      workers_.reserve(kWorkers);
      for (std::size_t i = 0; i < kWorkers; ++i) {
        workers_.emplace_back([this]() { WorkerLoop(); });
      }
      started_ = true;
    }

    void WorkerLoop() {
      for (;;) {
        std::shared_ptr<EngramPrefetch> pf;
        hy4::EngramNvmeStore* store = nullptr;
        {
          std::unique_lock<std::mutex> lock(mu_);
          cv_.wait(lock, [this]() { return stop_ || !queue_.empty(); });
          if (stop_ && queue_.empty()) return;
          pf = std::move(queue_.front());
          queue_.pop_front();
          store = store_;
        }
        try {
          const auto g0 = std::chrono::steady_clock::now();
          std::span<float> dst =
              pf->pinned_rows != nullptr
                  ? std::span<float>(pf->pinned_rows, pf->rows_count)
                  : std::span<float>(pf->rows);
          store->GatherBatch(std::span<const hy4::EngramHash>(pf->hashes), dst,
                             &pf->stats);
          pf->gather_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - g0)
                  .count();
          pf->ready.set_value();
        } catch (...) {
          try {
            pf->ready.set_exception(std::current_exception());
          } catch (...) {
          }
        }
        {
          std::lock_guard<std::mutex> lock(mu_);
          --in_flight_;
          if (queue_.empty() && in_flight_ == 0) {
            idle_cv_.notify_all();
          }
        }
      }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    std::deque<std::shared_ptr<EngramPrefetch>> queue_;
    hy4::EngramNvmeStore* store_{nullptr};
    std::size_t in_flight_{0};
    bool started_{false};
    bool stop_{false};
    std::vector<std::thread> workers_;
  };
  std::unique_ptr<hy4::EngramHasher> hasher_;
  std::unique_ptr<hy4::EngramNvmeStore> engram_store_;
  EngramPrefetchPool engram_prefetch_pool_;
  std::vector<std::shared_ptr<EngramPrefetch>> engram_prefetch_;
  std::future<void> engram_prefetch_worker_;
  std::vector<DeviceLayer> layers_;
  std::vector<std::unique_ptr<GpuBuffer>> buffers_;
  // The host piece UploadMapped() copies the model's file mapping through.
  std::vector<std::uint8_t> upload_staging_;
  std::unique_ptr<FastUploadPool> fast_upload_;
  DeviceTensor draft_head_;
  DeviceTensor dfly_head_q4k_;
  // Step 30 Track 1B: bytes of the DFly2 Q4_K backbone mirrors, logged once
  // after LoadDfly so a boot shows exactly what the mirror costs per rank.
  double dfly_backbone_q4k_mib_{0.0};
  // DFly2 block drafter (replicated on both TP ranks).  See LoadDfly().
  // Geometry lives in the drafter file: the layer count, the block size and
  // the target layer each draft layer reads are properties of the checkpoint.
  // These maxima only size buffers.
  static constexpr std::uint32_t kDflyLayersMax = 8;
  static constexpr std::uint32_t kDflyBlockMax = 8;
  static constexpr std::uint32_t kDflyMaxKeys = 4096;
  // Step 26 Track 1B: the Q8 block reader (`Hy4DflyMlaMeta12`) and the batched
  // verify rows serve 12 sessions.  The FP16 DFly2 fast path itself keeps its
  // 8-session kernels (see DflyDraftBatch).
  static constexpr std::uint32_t kDflyMaxSessions = kMaxBatchSessions;
  static constexpr std::uint32_t kDflyBatchRows =
      kDflyMaxSessions * kDflyBlockMax;
  // Pinned host staging for one batched DFly2 round. The fused head packet
  // (`4*na + conf_len + meta_len`, 145 words at na = ns = 16) lands at the
  // front; the rank-0 decision meta staging starts at kDflyBatchMetaPinOff and
  // spans `1 + 4*ns` words. Both offsets are named and checked here instead of
  // being literals at their use sites.
  static constexpr std::uint32_t kMaxBatchTreeSessions = 6u;
  static constexpr std::uint32_t kDflyBatchPinnedWords = 512u;
  static constexpr std::uint32_t kDflyBatchMetaPinOff = 96u;
  static constexpr std::uint32_t kDflyBatchTreeMetaPinOff = 256u;
  static_assert(kDflyBatchMetaPinOff >= 5u * kDflyMaxSessions);
  static_assert(kDflyBatchMetaPinOff + 1u + 4u * kDflyMaxSessions <=
                kDflyBatchPinnedWords);
  float* batch_tree_idx_iv_{nullptr};
  float* batch_tree_idx_ig_{nullptr};
  // Step 29 Track 3: true when the last batched tree pass staged its indexer
  // iv/ig rows contiguously at `(layer * kMaxBatchVerifyRows + row0) * width`
  // instead of per session at `(session * tree_idx_layers_ + layer) *
  // kMaxTreeNodes * width`. The fused tree commit reads the same offsets.
  bool batch_tree_fused_idx_layout_{false};
  Hy4IdxTreeMeta* batch_tree_meta_dev_{nullptr};
  std::int32_t* batch_tree_q_pos_dev_{nullptr};
  std::uint64_t* batch_tree_anc_dev_{nullptr};
  std::span<const DraftTree> batch_trees_;
  std::vector<std::uint32_t> batch_tree_rope_pos_;
  std::vector<std::uint32_t> batch_tree_start_pos_;
  std::vector<std::array<std::uint32_t, 3>> batch_tree_runs_;
  bool dfly_loaded_{false};
  std::uint32_t step39_local_dfly_mode_{0u};
  std::uint32_t dfly_block_{kDflyBlockMax};
  std::uint32_t dfly_inter_{9216};
  std::vector<std::uint32_t> dfly_taps_{25, 29, 33, 37, 41};
  [[nodiscard]] std::uint32_t DflyLayerCount() const noexcept;
  std::vector<DflyLayer> dfly_layers_;
  DeviceTensor dfly_fuse_enorm_, dfly_fuse_hnorm_, dfly_fuse_eh_,
      dfly_fuse_gate_;
  bool dfly_fuse012_{false};
  bool dfly_attn_causal_{false};
  DeviceTensor dfly_fuse_gate1_, dfly_fuse_gate2_;
  bool dfly_sample_from_anchor_{false};
  bool dfly_logit_corr_{false};
  bool dfly_conf_with_lc_{false};
  std::uint32_t dfly_lc_rank_{0u};
  std::uint32_t dfly_lc_num_slots_{0u};
  DeviceTensor dfly_lc_down_, dfly_lc_out_proj_, dfly_lc_out_proj_q8_;
  std::vector<float> dfly_lc_slot_scale_;
  float* dfly_lc_low_{nullptr};
  float* dfly_lc_base_logits_{nullptr};
  DeviceTensor dfly_corr_hnorm_, dfly_corr_enorm_, dfly_corr_gate_,
      dfly_corr_up_, dfly_corr_down_;
  DeviceTensor dfly_corr_gate_q4k_, dfly_corr_up_q4k_, dfly_corr_down_q4k_;
  // Attentive hidden correction (the published DFly2-B6): an MLA read of the
  // same context, queried from [norm(h); norm(e_prev)] and gated per head.
  bool dfly_corr_attn_{false};
  float* dfly_corr_in_{nullptr};      // per block slot [h;e], 2*hidden each
  float* dfly_corr_blk_{nullptr};     // per block slot latent (576)
  float* dfly_corr_block_out_{nullptr};  // heads x kv_lora
  float* dfly_corr_keys_batch_{nullptr};   // sessions x block slots x latent
  float* dfly_corr_block_in_batch_{nullptr};  // sessions x slots x 2*hidden
  DeviceTensor dfly_corr_q_in_, dfly_corr_q_norm_, dfly_corr_q_b_,
      dfly_corr_kv_in_, dfly_corr_kv_norm_, dfly_corr_kv_b_, dfly_corr_wk_b_,
      dfly_corr_wv_b_, dfly_corr_o_,
      dfly_corr_block_gate_, dfly_corr_block_gate_bias_,
      dfly_corr_block_rel_bias_, dfly_corr_block_sink_;
  DeviceTensor dfly_final_norm_, dfly_conf_w_;
  // MoE drafter scratch, sized for the batch maximum in LoadDfly.
  float* dfly_moe_logits_{nullptr};
  float* dfly_moe_routed_{nullptr};
  float* dfly_moe_gate_{nullptr};
  float* dfly_moe_up_{nullptr};
  float* dfly_moe_mid_{nullptr};
  float* dfly_moe_down_{nullptr};
  float* dfly_moe_wts_{nullptr};
  float* dfly_moe_sum_{nullptr};
  float* dfly_moe_routed_up_{nullptr};
  float* dfly_moe_shared_gate_{nullptr};
  float* dfly_moe_shared_up_{nullptr};
  float* dfly_moe_shared_mid_{nullptr};
  float* dfly_moe_shared_out_{nullptr};
  float* dfly_moe_gather_{nullptr};
  float* dfly_moe_gate2_{nullptr};
  float* dfly_moe_up2_{nullptr};
  std::uint32_t* dfly_moe_src_{nullptr};
  std::int32_t* dfly_moe_expert_{nullptr};
  bool dfly_conf_enabled_{false};
  // The single-session drafter's per-slot confidence (dfly_block_ floats) and
  // drafted token (dfly_block_ int32), read back together after the last slot.
  float* dfly_slot_out_{nullptr};
  float dfly_conf_b_{0.0F};
  float* dfly_f_batch_{nullptr};
  float* dfly_hs_batch_{nullptr};
  float* dfly_prev_embed_{nullptr};
  float* dfly_cat_batch_{nullptr};
  float* dfly_hk_batch_{nullptr};
  float* dfly_conf_batch_{nullptr};
  float* dfly_logits_batch_{nullptr};
  std::int32_t* dfly_argmax_batch_{nullptr};
  std::int32_t* dfly_prev_tokens_{nullptr};
  std::vector<float> dfly_host_;
  float* dfly_x_{nullptr};
  float* dfly_xn_{nullptr};
  float* dfly_y_{nullptr};
  float* dfly_qr_{nullptr};
  float* dfly_q_{nullptr};
  float* dfly_q_nope_{nullptr};
  float* dfly_q_pe_{nullptr};
  float* dfly_kva_{nullptr};
  float* dfly_qfull_{nullptr};
  float* dfly_att_{nullptr};
  float* dfly_attv_{nullptr};
  float* dfly_gate_{nullptr};
  float* dfly_ffa_{nullptr};
  float* dfly_ffb_{nullptr};
  float* dfly_ffc_{nullptr};
  float* dfly_hs_{nullptr};
  float* dfly_hk_{nullptr};
  float* dfly_cat_{nullptr};
  float* dfly_f_{nullptr};
  float* dfly_conf_{nullptr};
  float* dfly_logits_{nullptr};
  std::int32_t* dfly_argmax_{nullptr};
  std::int32_t* dfly_tokens_{nullptr};
  std::int32_t* dfly_cells_{nullptr};
  float* draft_count_{nullptr};
  // Step 25/26: 3-float device scratch for the lockstep TP2 ViT decision
  // (enable, cache hit, int8 all-reduce mode). Allocated lazily through
  // NewDevice(), so it is released with every other tracked buffer (like
  // draft_count_) when Impl is destroyed.
  float* tp_vit_sync_{nullptr};
  __half* dfly_keys_{nullptr};
  float* dfly_scores_{nullptr};
  __half* dfly_q_abs_f16_{nullptr};
  __half* dfly_block_kv_f16_{nullptr};
  std::uint32_t* dfly_rope_pos_{nullptr};
  std::uint64_t weight_bytes_{0};
  void* x_q8_{nullptr};
  std::size_t x_q8_cap_{0};
  void* moe_xq_{nullptr};
  std::size_t moe_xq_cap_{0};
  void* dense_x_q8t_{nullptr};
  std::size_t dense_x_q8t_cap_{0};
  // The two normalized activations of a prefill layer in that Q8 form
  // (QuantizeOnce) or IEEE FP16 form (ConvertFp16Once).
  void* b_norm_q8t_{nullptr};
  std::size_t b_norm_q8t_cap_{0};
  void* b_qr_norm_q8t_{nullptr};
  std::size_t b_qr_norm_q8t_cap_{0};
  void* dense_x_f16_{nullptr};
  std::size_t dense_x_f16_cap_{0};
  void* b_norm_f16_{nullptr};
  std::size_t b_norm_f16_cap_{0};
  void* b_qr_norm_f16_{nullptr};
  std::size_t b_qr_norm_f16_cap_{0};
  void* b_engram_rows_f16_{nullptr};
  std::size_t b_engram_rows_f16_cap_{0};
  void* sp2_kv_f16_{nullptr};
  std::size_t sp2_kv_f16_cap_{0};
  void* sp2_pack_buf_{nullptr};
  std::size_t sp2_pack_buf_cap_{0};
  void* sp2_kv_all_{nullptr};
  std::size_t sp2_kv_all_cap_{0};

  void* EnsureSp2Buf(void** buffer, std::size_t* capacity, std::size_t bytes);
  bool up16_enabled_{true};
  bool q8_hoist_off_{false};
  bool w8a8_enabled_{false};
  bool tp_attn_{false};
  bool step5b_idx_f16pool_{true};
  bool step5b_idx_prep_opt_{true};
  bool step5b_f32_proj_fast_{true};
  std::int32_t* moe_gidx_{nullptr};
  std::uint32_t* moe_gcnt_{nullptr};
  float output_hc_scale_value_{0.0F};

  DeviceTensor token_embd_, output_, output_norm_, output_hc_fn_,
      output_hc_base_, output_hc_scale_;
  float* hc_state_{nullptr};
  float* hc_next_{nullptr};
  float* flat_norm_{nullptr};
  float* hc_mixes_{nullptr};
  float* hc_pre_{nullptr};
  float* hc_post_{nullptr};
  float* cur_{nullptr};
  float* norm_{nullptr};
  float* qr_{nullptr};
  float* qr_norm_{nullptr};
  float* q_{nullptr};
  float* q_nope_{nullptr};
  float* q_pe_{nullptr};
  float* q_abs_{nullptr};
  float* kv_{nullptr};
  float* attn_heads_{nullptr};
  float* attn_out_{nullptr};
  float* attn_gate_{nullptr};
  float* attn_proj_{nullptr};
  float* ffn_out_{nullptr};
  float* router_logits_{nullptr};
  std::int32_t* selected_{nullptr};
  float* router_weights_{nullptr};
  float* routed_in_{nullptr};
  float* expert_gate_{nullptr};
  float* expert_up_{nullptr};
  float* expert_mid_{nullptr};
  float* expert_down_{nullptr};
  float* moe_latent_{nullptr};
  float* shared_gate_{nullptr};
  float* shared_up_{nullptr};
  float* shared_mid_{nullptr};
  float* shared_out_{nullptr};
  float* dense_gate_{nullptr};
  float* dense_up_{nullptr};
  float* dense_mid_{nullptr};
  float* engram_rows_dev_{nullptr};
  float* engram_valid_dev_{nullptr};
  float* engram_kv_dev_{nullptr};
  float* final_{nullptr};
  float* final_norm_{nullptr};
  float* logits_{nullptr};
  float* scores_{nullptr};
  // The widest prefill pass; HY4_CHUNK_TOKENS lowers it (chunk_tokens_).
  static constexpr std::uint32_t kMaxChunkTokens = 8192;
  std::uint32_t chunk_tokens_{kMaxChunkTokens};
  // Step 28: rows one elastic chunk may carry. A 2048x2048 image is 4,189
  // tokens, which a 4,096-row pass splits into 4,096 + 93; the 93-row pass
  // costs a whole extra layer sweep. Every prefill scratch buffer is sized
  // for this many rows instead of chunk_tokens_, so such a prompt runs in
  // one pass while the stream cache identity stays keyed on chunk_tokens_.
  // 4,608 is 256- and 16-aligned (half = 2,304 rows is 128-aligned), and its
  // exchange chunk (half the rows times hidden floats) still fits the RDMA
  // partial window.
  static constexpr std::uint32_t kElasticChunkTokens = 4608u;
  // Whether session regions map pages on demand: asked of the device once,
  // before the first session; HY4_NO_DEMAND_STATE keeps whole allocations.
  bool DemandMapped();
  bool demand_mapped_{false};
  bool demand_mapped_decided_{false};
  // Scratch budget for the score buffer stays at the old 2K span; the
  // causal passes split their query blocks to fit it.
  static constexpr std::uint32_t kScoreTokens = 2048;
  static constexpr std::uint32_t kMaxDraft = 8;
  // Above this key count a masked dense pass costs more than the per-token
  // cells path; the group is then left to the pruned path.
  static constexpr std::uint32_t kMaskedKeyLimit = 16384;
  // Rows from which the hyper-connection fusions pay (see PrefillChunk).
  static constexpr std::uint32_t kHcFusedMinTokens = 128;
  std::int32_t* b_tokens_{nullptr};
  std::uint32_t* b_rope_pos_{nullptr};
  float* b_hc_state_{nullptr};
  float* b_hc_next_{nullptr};
  float* b_flat_{nullptr};
  float* b_hc_mixes_{nullptr};
  float* b_hc_pre_{nullptr};
  float* b_hc_post_{nullptr};
  float* b_cur_{nullptr};
  float* b_norm_{nullptr};
  float* b_qr_{nullptr};
  float* b_qr_norm_{nullptr};
  float* b_q_{nullptr};
  float* b_q_nope_{nullptr};
  float* b_q_pe_{nullptr};
  float* b_q_abs_{nullptr};
  __half* b_q_abs_half_{nullptr};
  void* gemv_scratch_{nullptr};
  float* b_kv_{nullptr};
  float* b_attn_heads_{nullptr};
  float* b_attn_proj_{nullptr};
  float* b_attn_gate_{nullptr};
  float* b_attn_out_{nullptr};
  float* b_ffn_out_{nullptr};
  float* b_router_logits_{nullptr};
  std::int32_t* b_selected_{nullptr};
  float* b_router_weights_{nullptr};
  float* b_routed_in_{nullptr};
  float* b_expert_gate_{nullptr};
  float* b_expert_up_{nullptr};
  float* b_expert_mid_{nullptr};
  std::size_t b_expert_gate_up_cap_{0};
  std::size_t b_expert_mid_cap_{0};
  float* b_expert_down_{nullptr};
  float* b_moe_latent_{nullptr};
  std::uint32_t* moe_counts_{nullptr};
  std::int32_t* moe_pad_bounds_{nullptr};
  std::int32_t* moe_cursors_{nullptr};
  std::int32_t* moe_rows_token_{nullptr};
  std::int32_t* moe_rows_slot_{nullptr};
  std::int32_t* moe_tiles_{nullptr};
  __half* moe_x_half_{nullptr};
  __half* moe_up_half_{nullptr};
  float* b_shared_gate_{nullptr};
  float* b_shared_up_{nullptr};
  float* b_shared_mid_{nullptr};
  __half* b_shared_mid_f16_{nullptr};
  float* b_shared_out_{nullptr};
  float* b_dense_gate_{nullptr};
  float* b_dense_up_{nullptr};
  float* b_dense_mid_{nullptr};
  float* b_engram_rows_{nullptr};
  float* b_engram_valid_{nullptr};
  float* b_engram_kv_{nullptr};
  float* b_idx_ik_{nullptr};
  float* b_idx_iv_{nullptr};
  float* b_idx_ig_{nullptr};
  float* b_idx_iq_{nullptr};
  float* b_idx_weights_{nullptr};
  float* b_scores_{nullptr};
  std::uint32_t* nan_flags_{nullptr};
  std::uint32_t* ar_diag_{nullptr};  // the all-reduce probe slots
  int* ar_maxabs_{nullptr};
  std::uint32_t ar_note_{0};
  std::uint32_t ar_probe_mode_{3};  // 1 before the stage, 2 after the add
  bool layer_probes_{false};
  std::uint32_t* ar_gate_counters_{nullptr};
  // Every layer's last row of the last prefill chunk, while the probes are
  // on: the attention input norm and output before its reduce (hidden each),
  // the absorbed query (F16, heads x kv_row_width), the attention core's
  // output (heads x kv_lora_rank) and the selected cells.
  float* row_norm_{nullptr};
  float* row_out_{nullptr};
  std::uint16_t* row_q_{nullptr};
  float* row_heads_{nullptr};
  std::int32_t* row_cells_{nullptr};
  std::uint32_t archive_heads_{0};
  std::uint32_t archive_cells_{0};
  // Per probe of the focused layers: a flag and the first bad element.
  std::uint32_t* focus_{nullptr};
  int* focus_maxabs_{nullptr};
  std::uint32_t focus_layers_{0};
  std::uint32_t focus_mask_{0xffffu};  // probes on every row, one bit each
  // Per layer, its place among the focused layers, or -1.
  std::vector<int> focus_index_;

  void ArmFocus();
  bool ar_gate_on_{false};
  std::uint32_t ar_gate_tries_{400};
  bool ar_pre_noop_{false};
  std::uint64_t ar_pre_us_{0};
  bool ar_recheck_{false};
  std::uint32_t ar_recheck_reports_{0};
  std::uint32_t* ar_recheck_counters_{nullptr};
  // What the Engram exchanges and the Engram layers kept, see EngramDumpReady.
  bool engram_copy_{false};
  std::uint32_t engram_chunk_floats_{0};
  float* engram_post_{nullptr};      // per chunk, the sum after its add
  std::uint16_t* engram_peer_{nullptr};  // per chunk, what arrived, F16
  float* engram_final_{nullptr};     // the Engram KV after its bias
  float* engram_state_{nullptr};     // the residual after the gate
  float* engram_rows_kept_{nullptr};  // the normalized rows
  std::uint32_t* engram_kept_{nullptr};  // the kept layer plus one, or 0
  std::uint64_t ar_settle_us_{0};
  std::chrono::steady_clock::time_point ar_probe_read_{};
  std::vector<hipEvent_t> eval_ev_;
  std::unordered_map<const void*, void*> f32_q8_cache_;
  void* f16_ar_{nullptr};
  std::size_t f16_ar_cap_{0};
  double ar_engram_ms_{0.0};
  float* idx_ik_{nullptr};
  float* idx_iv_{nullptr};
  float* idx_ig_{nullptr};
  float* idx_iq_{nullptr};
  float* idx_weights_{nullptr};
  float* idx_scores_{nullptr};
  std::int32_t* idx_selected_{nullptr};
  std::uint8_t* idx_used_{nullptr};
  std::int32_t* idx_cells_{nullptr};
  std::int32_t* b_mask_cells_{nullptr};
  std::uint32_t* b_cell_counts_{nullptr};
  std::uint32_t* b_idx_pool_counts_{nullptr};
  std::int32_t* b_idx_selected_batch_{nullptr};
  float* b_idx_scores_batch_{nullptr};
  std::size_t b_idx_scores_batch_cap_{0};
  std::vector<float> mtp_logits_;
  float* self_h_{nullptr};
  float* verify_hc_mixes_{nullptr};
  float* verify_hc_pre_{nullptr};
  float* verify_final_{nullptr};
  float* verify_rows_{nullptr};
  float* verify_logits_{nullptr};
  std::int32_t* verify_argmax_{nullptr};
  // Step 34 Track 2/3 scratch (allocated lazily, freed in ~Impl).
  std::vector<std::uint32_t> next_verify_logit_rows_;
  float* verify_sub_rows_{nullptr};
  std::uint32_t* verify_sel_dev_{nullptr};
  float* verify_half_logits_{nullptr};
  float* verify_scatter_logits_{nullptr};
  float* head_local_half_{nullptr};
  float* verify_hc_rows_{nullptr};
  float* sync_int_pair_{nullptr};
  mutable float* verify_logits_pinned_{nullptr};
  mutable std::size_t verify_logits_pinned_floats_{0};
  std::int32_t* step_argmax_{nullptr};
  float* head_argmax_val_{nullptr};
  std::int32_t* head_argmax_idx_{nullptr};
  float* head_tp_buf_{nullptr};
  std::uint32_t head_tp_cap_{0};
  // Step 41 Track B: Q8_0 output-head sketch and screening scratch.
  void* head_sketch_{nullptr};
  std::size_t head_sketch_bytes_{0};
  const void* head_sketch_w_ptr_{nullptr};
  std::uint32_t head_sketch_rows_{0};
  std::uint32_t head_sketch_cols_{0};
  void* head_screen_scratch_{nullptr};
  std::size_t head_screen_scratch_bytes_{0};
  float* draft_ids_{nullptr};
  float* tree_idx_iv_{nullptr};
  float* tree_idx_ig_{nullptr};
  std::uint32_t tree_idx_layers_{0};
  Hy4IdxTreeMeta* tree_meta_dev_{nullptr};
  std::int32_t* tree_q_pos_dev_{nullptr};
  std::uint64_t* tree_anc_dev_{nullptr};
  std::int32_t* tree_top2_idx1_{nullptr};
  std::int32_t* tree_top2_idx2_{nullptr};
  float* tree_top2_val1_{nullptr};
  float* tree_top2_val2_{nullptr};
  // Step 30 Track 2: single-GPU sampled Top-4 rows (`[s * rows + t]`).
  std::int32_t* tree_top4_idx_{nullptr};
  float* tree_top4_val_{nullptr};
  float* dfly_tree_pinned_{nullptr};
  std::int32_t* dfly_prev_pinned_{nullptr};
  // Step 26 Track 2: rank-0 cross-session suffix corpus (lazy, ~4.3 MiB).
  mutable std::mutex shared_corpus_mu_;
  SharedNgramCorpus shared_corpus_;
  std::mutex reset_stream_mu_;
  hipStream_t reset_stream_{nullptr};
  // Step 43 Track A: token-healing byte-aligned PLD vocabulary table.
  VocabByteTable vocab_bytes_;
  // True while a SpeculativeDecode cycle feeds a draft/verify block through
  // PrefillChunk, so only genuinely committed prompt tokens reach the corpus.
  bool spec_verify_pass_{false};
  float* dfly_batch_pinned_{nullptr};
  struct DflyH2dPinned {
    std::int32_t tokens[kDflyBatchRows];
    std::uint32_t rope_pos[kDflyBatchRows];
    const float* spec_h_ptrs[kDflyMaxSessions];
  };
  DflyH2dPinned* dfly_h2d_pinned_{nullptr};
  struct DflyBatchSlotPinned {
    Hy4DflySlotMeta slot_meta;
    std::uint32_t base_rows[16];
  };
  DflyBatchSlotPinned* dfly_batch_slot_pinned_{nullptr};
  DflyBatchSlotPinned* dfly_batch_slot_dev_{nullptr};
  hipEvent_t dfly_slot_h2d_ev_{nullptr};
  bool dfly_slot_h2d_ev_recorded_{false};
  const float** dfly_spec_h_ptrs_dev_{nullptr};
  hipEvent_t dfly_h2d_ev_{nullptr};
  // Step 36: cached hipGraph executables for the pure-local DFly2 chains.
  struct DflyGraphEntry {
    std::uint64_t key{0};
    std::uint32_t hits{0};
    bool disabled{false};
    hipGraphExec_t exec{nullptr};
  };
  static constexpr std::size_t kMaxDflyGraphEntries = 512u;
  std::vector<DflyGraphEntry> dfly_graphs_;
  hipStream_t dfly_graph_stream_{nullptr};
  float* spec_h_{nullptr};
  bool spec_valid_{false};
  float* batch_draft_ids_{nullptr};
  float* batch_draft_counts_{nullptr};
  float* mtp_e_{nullptr};
  float* mtp_en_{nullptr};
  float* mtp_hn_{nullptr};
  float* mtp_cat_{nullptr};
  __half* draft_kv_{nullptr};
  std::uint32_t* b_key_mask_{nullptr};
  // Step 27: one batched pass may carry up to kMaxBatchVerifyRows rows, so the
  // per-token metadata (state, position, rope position, indexer run/pools)
  // spans the same 96 rows.
  static constexpr std::uint32_t kBatchMetaMaxTokens = 96;
  static constexpr std::uint32_t kBatchMetaMaxStates = 64;
  static constexpr std::uint32_t kBatchKvMaxLayers = 64;
  struct BatchLayerMeta {
    Hy4IdxMultiMeta idx;
    Hy4IdxPrepMultiMeta prep;
    const void* kv_by_state[kBatchMetaMaxStates];
    std::uint32_t tok_state[kBatchMetaMaxTokens];
    std::int32_t q_pos[kBatchMetaMaxTokens];
  };
  struct BatchKvTables {
    std::uint32_t tok_state[kBatchMetaMaxTokens];
    std::int32_t q_pos[kBatchMetaMaxTokens];
    std::uint32_t rope_pos[kBatchMetaMaxTokens];
    std::int32_t tree_base_by_state[kBatchMetaMaxStates];
    std::int32_t tree_end_by_state[kBatchMetaMaxStates];
    void* kv_by_layer[kBatchKvMaxLayers][kBatchMetaMaxStates];
  };
  BatchLayerMeta* batch_meta_host_{nullptr};
  BatchLayerMeta* batch_meta_dev_{nullptr};
  BatchKvTables* batch_kv_host_{nullptr};
  BatchKvTables* batch_kv_dev_{nullptr};
  std::uint32_t batch_meta_slot_{0};
  std::vector<PinnedEngramSlot> eng_pinned_[2];
  std::int32_t* tokens_pinned_[2]{nullptr, nullptr};
  std::size_t tokens_pinned_cap_[2]{0, 0};
  hipEvent_t tokens_upload_ev_[2]{nullptr, nullptr};
  std::uint32_t pinned_gen_{0};

  static bool NoStep6();

  static bool NoStep6Policy();

  static bool NoStep7();

  static bool NoStep7Pipe();

  static bool NoStep7Moe();

  static bool NoStep7Proj();

  static bool NoStep9();

  static bool NoStep9Hc();

  static bool NoStep9Swiglu();

  static bool NoStep9Idx();

  static bool NoStep9Dfly();

  static bool NoStep10();

  static bool NoStep10Prep();

  static bool NoStep10Moe();

  static bool NoStep10MoeF16();

  static bool NoStep10Wvb();

  static bool NoStep12();

  static bool NoStep13();

  static bool NoStep13Moe();

  static bool NoStep13Dfly();

  static bool NoStep13Ar();

  static bool NoStep14();

  static bool NoStep14Head();

  static bool NoStep14Proj();

  static bool NoStep14Eng();

  static bool NoStep15();

  static bool NoStep15Dfly();

  static bool NoStep15Mixed();

  static bool NoStep15Pld();

  static bool NoStep16();

  static bool NoStep16KvMulti();

  static bool NoStep16HeadsF16();

  static bool NoStep18();

  static bool Step18TreeEnabled();

  static bool NoStep20();

  static bool Step20GrammarEnabled();

  static bool NoStep21();

  static bool Step21FastLoadEnabled();

  static bool Step21VisionSp2Enabled();

  static bool Step21AdaptKEnabled();

  static bool NoStep22();

  static bool Step22Sp2MidEnabled();

  static bool Step22FastLoadEnabled();

  // Smallest prompt that still pays off the SP2 split: mid-T prompts (>=256)
  // join the pipeline now that the split rounds to 16 rows instead of 128
  // (ABBA verified -15.2% at 312 tok, -18.2% at 452 tok, -16.3% at 872 tok).
  static std::optional<std::uint32_t> Step22Sp2MinTokensOverride();

  static std::uint32_t Step22Sp2MinTokens();

  // ---- Step 23 ------------------------------------------------------------
  // 16-thread direct ::pread weight loading (Track 3; Track 2 mid-T small-tile
  // MoE was honestly rejected after +2.1%..+12.3% same-boot ABBA slowdown).
  static bool NoStep23();

  static bool Step23PreadEnabled();

  // ---- Step 24 ------------------------------------------------------------
  // Track C: FastUploadPool per-worker host scratch (no per-chunk mmap) and
  // lockstep TP2 data-parallel ViT (rank 0 encodes the even image of a pair,
  // rank 1 the odd one, each rank's embedding exchanged over RDMA).
  // (POSIX_FADV_RANDOM was benchmarked +9s slower on cold boot because it
  // disabled async kernel readahead overlap in UploadExpertCols; rejected.)
  static bool NoStep24();

  static bool Step24MultiImgDpEnabled();

  // ---- Step 25 ------------------------------------------------------------
  // Track 3: single high-res image TP2 parallel ViT. The 27 ViT layers are
  // split across the two ranks (8 heads/rank attention, 2160/2144 FFN) with a
  // BF16 AllReduce after attn_out and ffn_down. Only images at or above
  // Step25TpVitMinPatches() take this path; a 1024x1024 image stays single-GPU
  // and pays zero RDMA. Multi-image pairs keep using Step 24 data parallelism.
  static bool NoStep25();

  static bool Step25TpVitEnabled();

  // ---- Step 26 -----------------------------------------------------------
  // Track 2: 100% lossless wide-tree speculation plus cross-session suffix
  // PLD. Every sub-feature has its own escape hatch so the coordinator can
  // A/B it (and diff exact hashes) without rebuilding.
  static bool NoStep26();

  static bool Step26PldEnabled();

  static bool Step26CorpusEnabled();

  static bool Step26WideTreeEnabled();

  static bool Step26BatchPldEnabled();

  // ---- Step 27 -----------------------------------------------------------
  // Track 2: batched prefill (several prompts per pass, final-token logits in
  // the same pass), 96-row verify capacity with adaptive per-session draft
  // width, and the batch-mode FP16 attention-heads path at T >= 128. Each
  // sub-feature keeps its own escape hatch so the coordinator can A/B it (and
  // diff exact hashes) without rebuilding; every one of them is exact.
  static bool NoStep27();

  static bool Step27BatchHalfEnabled();

  static bool Step27Verify96Enabled();

  static bool Step27MixedFinalEnabled();

  static bool Step27BatchPrefillEnabled();

  // ---- Step 28 -----------------------------------------------------------
  // Track 1: the sequence-parallel prefill pipeline also serves a batched
  // pass (`batch_mode`: several prompts, or a prefill beside decodes), where
  // both ranks used to run every row. Track 3b: one elastic prefill chunk for
  // a whole image prompt, so a 2,048x2,048 image (4,189 tokens) no longer
  // spends a whole extra layer sweep on its trailing 93 rows. Both are
  // exact, and each keeps its own escape hatch for A/B timing and exact-hash
  // diffs. The chunk count a pass runs at is a wire shape, so the runner
  // agrees the elastic one across ranks before it uses it.
  static bool NoStep28();

  static bool Step28BatchSp2Enabled();

  // ---- Step 29 -----------------------------------------------------------
  // Track 2A: the lossless FP16 512-row SWA checkpoint trim (layout 7).
  // Track 3: one fused multi-session tree attention + KV/indexer commit
  // instead of a serial launch per session. Same env-var + /tmp sentinel
  // convention as Steps 25-28; each keeps its own escape hatch so the
  // coordinator can run a clean same-boot ABBA and exact-hash diff.
  static bool NoStep29();

  static bool Step29SwaTrimEnabled();

  static bool Step29FusedTreeEnabled();

  static bool Step28ElasticChunkEnabled();

  // ---- Step 30 -----------------------------------------------------------
  // Track 1A: the FP16 all-reduce gap for a 96-row verify block and short
  // prefill bursts. Track 1B: DFly2 backbone Q4_K. Track 2: sampling-aware
  // Top-4 stochastic tree. Track 3 (arena 2): shared-expert, routed_up, wq_a
  // and wq_b co-execution on the NPU. Each keeps its own env-var + /tmp
  // sentinel so a running TP2 pair flips one track at a time for a same-boot
  // ABBA and an exact-hash diff. None of them changes an arithmetic result:
  // Track 1A only widens the FP16 exchange window, Track 1B feeds the same
  // drafter with a Q4_K mirror of the same weights (a draft-quality knob), and
  // Tracks 2/3 are behind the runner's greedy and grammar guards.
  static bool NoStep30();

  static bool Step30ArF16GapEnabled();

  static bool Step30DflyQ4KOptIn();

  static bool Step30DflyQ4KEnabled();

  static bool Step30SampledTreeEnabled();

  // ---- Step 31 -----------------------------------------------------------
  // Honesty-gated mid-T dispatch fixes for conc 12 (T = 49..127) without
  // changing arithmetic:
  //   Default ON (verified wins + 100% bit-exact 4K-64 / 4K-256 hashes):
  //     - Track 1D: FP16 attention heads output + WMMA wv_b for T <= 127
  //       (+4.0% at T=84; closes the T=65..127 fallback to scalar hy4_apply_wv).
  //     - Track 1E: hyper-connection fused norm/step + FP16 norm for T <= 96
  //       (+1.4% at T=84; closes the T=49..63 Norm+FP16 hole).
  //     - Track 1F: fused indexer triple (T <= 96) / wq_b pair (T <= 128)
  //       (+0.5% at T=84; fixes dense_f16_kernel m3 support above T=64).
  //   Opt-in (default OFF after same-boot ABBA Honesty Gate):
  //     - Track 1A (HY4_STEP31_MOE=1 / /tmp/hy4-step31-moe): hy4_f16_routed
  //       already skips empty sub-tiles via `live` and reads hot experts once,
  //       beating 16/32-slot splitting by 3% on T=139/210 while preserving the
  //       canonical 4K-256 hash at its T=254 trailing chunk.
  //     - Track 1G SwiGLU (HY4_STEP31_SWIGLU=1 / /tmp/hy4-step31-swiglu):
  //       y_tiles=3 weight re-read regressed conc 12 by -2.6%.
  //     - Track 1G DFly corr_down (HY4_STEP31_DFLY_CORR=1 /
  //       /tmp/hy4-step31-dfly-corr): regressed conc 12 ABBA by -1.9%.
  static bool NoStep31();

  static bool Step31OptIn(const char* env_name, const char* path);

  static bool Step31MoeWideEnabled();

  static bool Step31HeadsF16MidEnabled();

  static bool Step31HcMidEnabled();

  static bool Step31IdxMidEnabled();

  static bool Step31SwigluMidEnabled();

  static bool Step31DflyCorrEnabled();

  // ---- Step 37 -----------------------------------------------------------
  // DFly2.1 (`Hy4.1-flash`) escape hatches.
  // `UseDfly21Lc()` gates the low-rank logit-correction draft path (falling
  // back to the uncorrected anchor hidden when disabled); in TP2 it ignores
  // the unsynchronized per-host `/tmp/hy4-no-step37` sentinel because `use_lc`
  // changes the AllReduce collective size.
  // `UseDflyCausalAttn()` toggles the intra-block causal MLA/cell dispatch.
  // ---- Step 38 -----------------------------------------------------------
  // `Step38Dfly21LcQ8Enabled()` selects the always-resident 15.65 MiB Q8_0
  // mirror of the BF16 logit-correction out_proj. Default ON; the env var
  // overrides the `/tmp/hy4-dfly21-lc-q8` sentinel (including explicit opt-out
  // values), and `/tmp/hy4-no-step38-lc-q8` reverts the live default. The Q8
  // and BF16 out_proj emit the same `8*na` / `4*na` TP2 floats, so toggling
  // this on both ranks never changes a collective byte count.
  static bool NoStep38();

  static bool Step38BatchDflyGraphEnabled();

  static bool Step38Dfly21LcQ8Enabled();

  // ---- Step 42 -----------------------------------------------------------
  static bool NoStep42();

  static bool Step42SlotIsolationEnabled();

  static bool Step42VerifyFp32ArEnabled();

  static bool Step42DualBranchPldEnabled();

  static bool Step42GreedyTreeEnabled();

  static bool Step42CrossCorpusDefaultOff();

  // ---- Step 43 -----------------------------------------------------------
  // Track A: token-healing byte-aligned PLD. Track B: DFly2 base-logit GEMV
  // for small token counts. Track D: host-side TP2 all-reduce for small
  // control packets and fused output-head slots. Every toggle keeps its own
  // escape hatch; collective-shape decisions use the env-only variant so both
  // TP2 ranks always agree.
  static bool Step43Enabled();

  static bool Step43BytePldEnabled();

  static bool Step43BytePldCollectiveEnvEnabled();

  // Step 43 Honesty Gate: on gfx1151, 60,416x3,072 Q4_K (104 MiB/rank) is
  // +0.20 ms/round faster on 16x16 WMMA hy4_f16_dense than hy4_gemv at
  // tokens=4..8 (4.67 ms vs 4.87 ms); keep >3-token GEMV opt-in.
  static bool Step43DflyEnabled();

  // Step 43 Honesty Gate: pure-CPU AllReduceHostSpan measured 0.00% neutral
  // (47.62 vs 47.62 tok/s) on unified-memory Strix Halo zero-copy mapped
  // host windows; keep explicit opt-in via HY4_STEP43_HOST_AR=1.
  static bool Step43HostArEnabled();

  // Step 43 Honesty Gate: GPU-produced DFly2.1 slots (k=1..6) were +0.47 ms/r
  // slower through D2H + host AR (6x hipStreamSynchronize) than zero-copy
  // QueuePartial; keep slot host-AR explicit opt-in.
  static bool Step43HostArSlotsEnabled();

  // ---- Step 44 -----------------------------------------------------------
  // Track 44A: zero-copy BorrowRowsView + race-free mutation guard.
  // Track 44C: 16-session batched decode. Track 44D: short-tail T=160..384
  // SP2 and cold byte-PLD guard. Track 44E: KV_Q8 auto-long policy hook.
  // Same env-var + /tmp sentinel convention as Steps 25-43; every sub-track
  // keeps its own escape hatch for a same-boot ABBA and exact-hash diff.
  static bool Step44Enabled();

  static bool Step44BorrowRowsEnabled();

  static bool Step44ShortSp2Enabled();

  static bool Step44BytePldColdGuardEnabled();

  static bool Step44AsciiEqualsIgnoreCase(const char* value,
                                          const char* literal);

  // Track 44E: opt-in KV_Q8 auto policy for ultra-long contexts. Default
  // stays lossless FP16 layout 7 until the Stage 3B accuracy gate accepts
  // Q8_0; `HY4_KV_Q8=auto` (or HY4_STEP44_AUTO_KVQ8=1) enables layout 6 only
  // when context >= HY4_KV_Q8_AUTO_MIN_CTX (default 1048576). Explicit
  // HY4_KV_Q8=0 and every HY4_NO_STEP44_KVQ8 / HY4_NO_STEP26_KVQ8 opt-out
  // always force FP16.
  static bool Step44AutoKvQ8Enabled(std::uint32_t context);

  // ---- Step 39 -----------------------------------------------------------
  static bool NoStep39();

  static std::uint32_t EnvInitialStep39LocalDflyMode();

  static std::uint32_t QueryRank0DesiredLocalDflyMode();

  static bool Step39MoeTreePruneEnabled();

  static bool Step39SamEnabled();

  static bool Step39SamEagerEnabled();

  static bool Step39SamGraftEnabled();

  static bool EnvFlag(const char* name);

  // ---- Step 33 -----------------------------------------------------------
  // Live escape hatches for the Step 33 dispatch and mixed-pass riders.
  // Same env-var + /tmp sentinel convention as Steps 25-32; every sub-track
  // is independently toggleable for a same-boot ABBA and exact-hash diff.
  static bool NoStep33();

  static bool Step33MixedSampleEnabled();

  static bool Step33MixedInPassEnabled();

  static bool Step33MoePrep128Enabled();

  // Step 33 Honesty Gate: at T=65..96 on TP2, 1-launch fused MoE prep
  // (Step33MoePrep128Enabled, default ON) wins -1.8% with 128-slot MoE, whereas
  // 16/32-slot small-tile MoE above T=64 was +1.0%..+3.4% slower than prep-only;
  // keep small-tile 65..96 as an explicit opt-in.
  static bool Step33MoeSmall96Enabled();

  // Step 33 Honesty Gate: 512-expert MoE bandwidth growth on extra branch rows
  // outweighed acceptance gains at bw=2..4 (-5.4%..-0.6% on same-boot ABBA);
  // keep batched sampled micro-trees as an explicit opt-in.
  static bool Step33BatchSampledTreeEnabled();

  // ---- Step 34 -----------------------------------------------------------
  // Track 1: post-image tree/PLD unlock + immediate image memory release.
  // Track 2: per-row subset full logits + TP2-sharded verify logits + pinned
  // D2H. Track 3: batched output head with half-vocab StartSliced stitch.
  // Collective-shape toggles are env-only so both TP2 ranks always agree even
  // when /tmp sentinels are asymmetric.
  static bool Hy4EnvTruthy(const char* name);

  static bool NoStep34();

  static bool NoStep34EnvOnly();

  static bool Step34PostVisionSpecEnabled();

  // Env-only: decides whether ChunkArgmax/OutputHead/OutputHeadBatch run the
  // StartSliced half-vocab stitch. Both TP2 ranks must enter or skip it
  // together, so no rank-local /tmp file may influence it.
  static bool Step34TpHeadEnvEnabled();

  static bool Step34HeadStitchEnvEnabled();

  // ---- Step 36 -----------------------------------------------------------
  // Track 1 (opt-in OFF): native hipGraph replay for DFly2 local chains. On
  // ROCm 7.2.4 gfx1151, eager AQL launch is 1.34 us/kernel while cross-stream
  // implicit barriers between stream 0 RDMA collectives and dfly_graph_stream_
  // cost ~2.6 ms/step (-3.7%..-7.7% in same-boot ABBA), so keep opt-in via
  // HY4_STEP36_DFLY_GRAPH=1 or /tmp/hy4-step36-dfly-graph.
  // Track 2 (default ON with self-gate): zero-DFly2 high-confidence PLD
  // pre-bypass (+3.87% cold 4K-256 code, +2.54% code refactor, 0 extra RDMA
  // collectives on 0%-PLD prose).
  static bool NoStep36();

  static bool Step36DflyGraphEnabled();

  static bool Step36PldPreBypassEnabled();

  static bool Step36PldSelfGateEnabled();

  static bool Step36PldPreBypassCollectiveEnvEnabled();

  static bool Step36PldSelfGateCollectiveEnvEnabled();

  // Track 1B: Q8_0 KV rows (672 B/row) + 512-row SWA checkpoint trim (layout 6)
  // for ultra-long multi-session capacity (5x 512K full-context slots, -47%
  // checkpoint footprint). Opt-in via `HY4_KV_Q8=1` or `/tmp/hy4-kv-q8` so the
  // production default remains 100% mathematically lossless FP16 (49/49 harness,
  // 4/4 exact hashes, zero layout-5 cache invalidation). Sampled once at
  // construction; `Load()` further requires the 576-byte MLA row geometry.
  static bool Step26KvQ8Enabled();

  // 8192 patches = 1536x1536; 1024x1024 (4096 patches) stays single-GPU.
  static std::uint32_t Step25TpVitMinPatches();

  static bool NoStep16Triple9();

  void RefreshStep5bToggles();

  void SyncIndexerPoolF16(IndexerState& st, std::uint32_t target,
                          std::uint32_t width);

  void EnsureBatchMeta();

  void EnsureBatchKvTables();

  /// Populates and asynchronously uploads the per-token state/position and
  /// KV-cache pointer tail of `BatchLayerMeta` for layer `il`.
  BatchLayerMeta* UploadMlaBatchMeta(
      std::uint32_t il, std::span<const std::uint32_t> tok_state,
      std::span<const std::uint32_t> tok_pos, std::uint32_t* max_pos_out);
};

}  // namespace gufo::models::hy4_flash
